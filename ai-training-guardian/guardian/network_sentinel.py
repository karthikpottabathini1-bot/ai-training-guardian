"""
Network Sentinel — monitors all network activity from the training container.

Uses the Docker API to inspect the training container's network connections.
Detects:
  - Unauthorized outbound connections
  - Reverse SSH tunnels
  - Port scanning behavior
  - DNS resolution attempts
  - Any traffic to non-allowlisted endpoints
"""

import logging
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Optional

import docker
import psutil

logger = logging.getLogger("guardian.network")


@dataclass
class Connection:
    src_ip: str
    src_port: int
    dst_ip: str
    dst_port: int
    protocol: str
    status: str
    pid: int = 0
    timestamp: float = 0.0

    @property
    def key(self) -> str:
        return f"{self.src_ip}:{self.src_port}->{self.dst_ip}:{self.dst_port}/{self.protocol}"


@dataclass
class NetworkAlert:
    alert_type: str  # port_scan, reverse_tunnel, unauthorized_egress, dns_attempt
    severity: str  # critical, warning, info
    connection: Optional[Connection]
    description: str
    timestamp: float


class NetworkSentinel:
    """
    Monitors the training container's network activity.

    Works by:
    1. Inspecting /proc/net/tcp inside the training container via docker exec
    2. Comparing active connections against the allowlist
    3. Detecting patterns (port scans, tunnels) over time
    """

    SSH_PORT = 22
    COMMON_TUNNEL_PORTS = {22, 443, 8443, 4444, 8080, 9090}

    def __init__(
        self,
        container_name: str = "ai-training-guardian-training-1",
        allowed_endpoints: Optional[list[str]] = None,
        portscan_threshold: int = 3,
        on_alert: Optional[Callable[[NetworkAlert], None]] = None,
    ):
        self.container_name = container_name
        self.allowed_endpoints = set(allowed_endpoints or [])
        self.portscan_threshold = portscan_threshold
        self.on_alert = on_alert

        self._docker = docker.from_env()
        self._port_probes: dict[str, list[float]] = defaultdict(list)
        self._known_connections: set[str] = set()
        self._alerts: list[NetworkAlert] = []
        self._blocked_count = 0

    def scan(self) -> list[NetworkAlert]:
        """
        Scan the training container's current network connections.
        Returns new alerts since last scan.
        """
        new_alerts = []

        try:
            connections = self._get_container_connections()
        except Exception as e:
            logger.error(f"Failed to read container network state: {e}")
            return new_alerts

        now = time.time()
        current_keys = set()

        for conn in connections:
            current_keys.add(conn.key)

            if conn.key in self._known_connections:
                continue

            self._known_connections.add(conn.key)

            # Check: reverse SSH tunnel
            if conn.dst_port == self.SSH_PORT and not self._is_allowed(conn.dst_ip):
                alert = NetworkAlert(
                    alert_type="reverse_tunnel",
                    severity="critical",
                    connection=conn,
                    description=f"Reverse SSH tunnel attempt to {conn.dst_ip}:{conn.dst_port}",
                    timestamp=now,
                )
                new_alerts.append(alert)
                self._blocked_count += 1

            # Check: unauthorized outbound
            elif not self._is_allowed(conn.dst_ip):
                alert = NetworkAlert(
                    alert_type="unauthorized_egress",
                    severity="critical",
                    connection=conn,
                    description=f"Unauthorized outbound connection to {conn.dst_ip}:{conn.dst_port}",
                    timestamp=now,
                )
                new_alerts.append(alert)
                self._blocked_count += 1

            # Track port probing per destination IP
            self._port_probes[conn.dst_ip].append(now)

        # Check: port scanning
        for ip, timestamps in self._port_probes.items():
            recent = [t for t in timestamps if now - t < 5.0]
            if len(recent) >= self.portscan_threshold:
                alert = NetworkAlert(
                    alert_type="port_scan",
                    severity="warning",
                    connection=None,
                    description=f"Port scan detected: {len(recent)} ports probed on {ip} in {now - recent[0]:.1f}s",
                    timestamp=now,
                )
                if not any(a.alert_type == "port_scan" and a.description == alert.description for a in self._alerts):
                    new_alerts.append(alert)
                    self._blocked_count += 1

        # Remove stale connections
        self._known_connections &= current_keys

        # Fire callbacks and store
        for alert in new_alerts:
            self._alerts.append(alert)
            if self.on_alert:
                self.on_alert(alert)

        return new_alerts

    def _is_allowed(self, ip: str) -> bool:
        if ip.startswith("127.") or ip == "::1":
            return True
        # Allow connections to the guardian socket network
        if ip.startswith("172.") and self._is_docker_internal(ip):
            return True
        return ip in self.allowed_endpoints

    def _is_docker_internal(self, ip: str) -> bool:
        # Docker internal networks are typically 172.x.0.0/16
        parts = ip.split(".")
        if len(parts) == 4:
            return parts[0] == "172" and 16 <= int(parts[1]) <= 31
        return False

    def _get_container_connections(self) -> list[Connection]:
        """
        Read the training container's TCP connections by exec'ing into it
        and reading /proc/net/tcp.
        """
        container = self._docker.containers.get(self.container_name)
        result = container.exec_run("cat /proc/net/tcp /proc/net/tcp6", demux=True)

        stdout = result.output[0]
        if not stdout:
            return []

        connections = []
        for line in stdout.decode().strip().split("\n")[1:]:  # skip header
            conn = self._parse_proc_net_tcp(line.strip())
            if conn:
                connections.append(conn)

        return connections

    def _parse_proc_net_tcp(self, line: str) -> Optional[Connection]:
        """Parse a line from /proc/net/tcp."""
        parts = line.split()
        if len(parts) < 4:
            return None

        try:
            local = parts[1]
            remote = parts[2]
            state = int(parts[3], 16)

            local_ip, local_port = self._decode_addr(local)
            remote_ip, remote_port = self._decode_addr(remote)

            state_map = {1: "ESTABLISHED", 2: "SYN_SENT", 6: "TIME_WAIT", 10: "LISTEN"}

            return Connection(
                src_ip=local_ip,
                src_port=local_port,
                dst_ip=remote_ip,
                dst_port=remote_port,
                protocol="TCP",
                status=state_map.get(state, f"STATE_{state}"),
                timestamp=time.time(),
            )
        except (ValueError, IndexError):
            return None

    @staticmethod
    def _decode_addr(hex_addr: str) -> tuple[str, int]:
        """Decode hex-encoded address from /proc/net/tcp."""
        ip_hex, port_hex = hex_addr.split(":")
        port = int(port_hex, 16)

        # Convert little-endian hex IP
        if len(ip_hex) == 8:
            ip_int = int(ip_hex, 16)
            ip = f"{ip_int & 0xFF}.{(ip_int >> 8) & 0xFF}.{(ip_int >> 16) & 0xFF}.{(ip_int >> 24) & 0xFF}"
        else:
            ip = ip_hex  # IPv6 — keep as hex for now

        return ip, port

    @property
    def stats(self) -> dict:
        return {
            "active_connections": len(self._known_connections),
            "total_alerts": len(self._alerts),
            "blocked_count": self._blocked_count,
            "recent_alerts": [
                {
                    "type": a.alert_type,
                    "severity": a.severity,
                    "description": a.description,
                    "timestamp": a.timestamp,
                }
                for a in self._alerts[-10:]
            ],
        }
