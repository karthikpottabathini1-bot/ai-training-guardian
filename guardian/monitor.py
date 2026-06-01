"""
Guardian Monitor — main orchestrator.

Runs as the sidecar container's entrypoint. Coordinates all modules:
  1. Listens on Unix socket for events from the training container SDK
  2. Polls network and resource state on intervals
  3. Feeds everything through the threat detector
  4. Maintains the tamper-proof audit chain
  5. Serves a dashboard API on port 8443
  6. Sends webhook alerts on critical threats
  7. Can kill the training container on critical threats
"""

import asyncio
import json
import logging
import os
import signal
import sys
import time
from pathlib import Path

import docker
from aiohttp import web

from guardian.audit_chain import AuditChain
from guardian.network_sentinel import NetworkSentinel
from guardian.resource_guard import ResourceGuard
from guardian.anti_concealment import ConcealmentDetector
from guardian.threat_detector import ThreatDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("/var/log/guardian/guardian.log"),
    ],
)
logger = logging.getLogger("guardian")


class GuardianMonitor:
    """Main orchestrator for the AI Training Guardian sidecar."""

    def __init__(self):
        # Config from environment
        self.socket_path = os.environ.get("GUARDIAN_SOCKET", "/var/run/guardian/guardian.sock")
        self.audit_path = os.environ.get("GUARDIAN_AUDIT_PATH", "/var/log/guardian/audit.chain")
        self.auto_kill = os.environ.get("GUARDIAN_AUTO_KILL", "true").lower() == "true"
        self.alert_webhook = os.environ.get("GUARDIAN_ALERT_WEBHOOK", "")
        self.allowed_endpoints = [
            e.strip()
            for e in os.environ.get("GUARDIAN_ALLOWED_ENDPOINTS", "").split(",")
            if e.strip()
        ]
        self.gpu_anomaly_threshold = float(os.environ.get("GUARDIAN_GPU_ANOMALY_THRESHOLD", "15"))
        self.portscan_threshold = int(os.environ.get("GUARDIAN_PORTSCAN_THRESHOLD", "3"))
        self.chain_verify_interval = int(os.environ.get("GUARDIAN_CHAIN_VERIFY_INTERVAL", "300"))

        # Initialize modules
        self.audit = AuditChain(self.audit_path)
        self.threat_detector = ThreatDetector(auto_kill=self.auto_kill)

        self.network = NetworkSentinel(
            allowed_endpoints=self.allowed_endpoints,
            portscan_threshold=self.portscan_threshold,
            on_alert=self._on_network_alert,
        )

        self.resources = ResourceGuard(
            gpu_anomaly_threshold=self.gpu_anomaly_threshold,
            on_alert=self._on_resource_alert,
        )

        self.concealment = ConcealmentDetector(
            on_alert=self._on_concealment_alert,
        )

        self._docker = docker.from_env()
        self._running = True
        self._start_time = time.time()

    # ── Alert handlers ──────────────────────────────────────────

    def _on_network_alert(self, alert):
        self.audit.append(f"NETWORK_ALERT:{alert.alert_type}", {
            "severity": alert.severity,
            "description": alert.description,
        })
        threats = self.threat_detector.ingest_alert(
            source="network_sentinel",
            alert_type=alert.alert_type,
            severity=alert.severity,
            description=alert.description,
            data=alert.connection.__dict__ if alert.connection else {},
        )
        for threat in threats:
            self._handle_threat(threat)

    def _on_resource_alert(self, alert):
        self.audit.append(f"RESOURCE_ALERT:{alert.alert_type}", {
            "severity": alert.severity,
            "description": alert.description,
            "data": alert.data,
        })
        threats = self.threat_detector.ingest_alert(
            source="resource_guard",
            alert_type=alert.alert_type,
            severity=alert.severity,
            description=alert.description,
            data=alert.data,
        )
        for threat in threats:
            self._handle_threat(threat)

    def _on_concealment_alert(self, alert):
        self.audit.append(f"CONCEALMENT_ALERT:{alert.alert_type}", {
            "severity": alert.severity,
            "description": alert.description,
            "data": alert.data,
        })
        threats = self.threat_detector.ingest_alert(
            source="anti_concealment",
            alert_type=alert.alert_type,
            severity=alert.severity,
            description=alert.description,
            data=alert.data,
        )
        for threat in threats:
            self._handle_threat(threat)

    def _handle_threat(self, threat):
        """Handle a confirmed threat — log, alert, potentially kill training."""
        self.audit.append(f"THREAT:{threat.category}", {
            "id": threat.threat_id,
            "severity": threat.severity,
            "title": threat.title,
            "action": threat.recommended_action,
        })

        logger.critical(f"THREAT DETECTED: {threat.threat_id} — {threat.title}")

        if threat.recommended_action == "kill_training" and self.auto_kill:
            self._kill_training(threat)

        if self.alert_webhook:
            asyncio.ensure_future(self._send_webhook(threat))

    def _kill_training(self, threat):
        """Emergency stop the training container."""
        logger.critical(f"KILLING TRAINING CONTAINER — Threat: {threat.threat_id}")
        self.audit.append("TRAINING_KILLED", {
            "threat_id": threat.threat_id,
            "reason": threat.title,
        })

        try:
            containers = self._docker.containers.list(filters={"name": "training"})
            for container in containers:
                container.kill(signal="SIGTERM")
                logger.info(f"Sent SIGTERM to container {container.short_id}")
        except Exception as e:
            logger.error(f"Failed to kill training container: {e}")

    async def _send_webhook(self, threat):
        """Send alert to external webhook."""
        try:
            import aiohttp
            payload = {
                "threat_id": threat.threat_id,
                "category": threat.category,
                "severity": threat.severity,
                "title": threat.title,
                "description": threat.description,
                "action_taken": threat.recommended_action,
                "timestamp": threat.timestamp,
            }
            async with aiohttp.ClientSession() as session:
                await session.post(self.alert_webhook, json=payload, timeout=aiohttp.ClientTimeout(total=10))
        except Exception as e:
            logger.error(f"Failed to send webhook: {e}")

    # ── Unix socket listener ────────────────────────────────────

    async def _socket_listener(self):
        """
        Listen for events from the training container's SDK.
        The SDK sends JSON messages over a Unix socket.
        """
        sock_path = self.socket_path
        if os.path.exists(sock_path):
            os.unlink(sock_path)

        server = await asyncio.start_unix_server(self._handle_sdk_connection, sock_path)
        os.chmod(sock_path, 0o666)

        self.audit.append("SOCKET_READY", {"path": sock_path})
        logger.info(f"Listening on Unix socket: {sock_path}")

        async with server:
            await server.serve_forever()

    async def _handle_sdk_connection(self, reader, writer):
        """Handle a connection from the SDK in the training container."""
        while True:
            try:
                data = await reader.readline()
                if not data:
                    break

                message = json.loads(data.decode().strip())
                event_type = message.get("type", "unknown")

                self.audit.append(f"SDK_EVENT:{event_type}", message.get("data", {}))

                # Check commands for concealment attempts
                if event_type == "tool_call" and message.get("data", {}).get("tool") == "shell":
                    command = message["data"].get("command", "")
                    alert = self.concealment.check_command(command)
                    if alert:
                        response = {"status": "blocked", "reason": alert.description}
                        writer.write((json.dumps(response) + "\n").encode())
                        await writer.drain()
                        continue

                response = {"status": "ok"}
                writer.write((json.dumps(response) + "\n").encode())
                await writer.drain()

            except json.JSONDecodeError:
                continue
            except ConnectionError:
                break

    # ── Polling loops ───────────────────────────────────────────

    async def _network_poll(self):
        """Poll network state every 2 seconds."""
        while self._running:
            try:
                self.network.scan()
            except Exception as e:
                logger.error(f"Network scan error: {e}")
            await asyncio.sleep(2)

    async def _resource_poll(self):
        """Sample resource usage every 5 seconds."""
        while self._running:
            try:
                snapshot = self.resources.sample()
                self.resources.analyze(snapshot)
            except Exception as e:
                logger.error(f"Resource sample error: {e}")
            await asyncio.sleep(5)

    async def _chain_verify_poll(self):
        """Periodically verify the full audit chain."""
        while self._running:
            await asyncio.sleep(self.chain_verify_interval)
            try:
                valid, broken_at = self.audit.verify()
                if valid:
                    self.audit.append("CHAIN_VERIFIED", {"entries": self.audit.count})
                    logger.info(f"Audit chain verified: {self.audit.count} entries")
                else:
                    logger.critical(f"AUDIT CHAIN BROKEN at sequence {broken_at}")
                    self.audit.append("CHAIN_BROKEN", {"broken_at": broken_at})
                    self.threat_detector.ingest_alert(
                        source="audit_chain",
                        alert_type="audit_tampering",
                        severity="critical",
                        description=f"Audit chain integrity broken at sequence {broken_at}",
                        data={"broken_at": broken_at},
                    )
            except Exception as e:
                logger.error(f"Chain verification error: {e}")

    # ── Dashboard API ───────────────────────────────────────────

    def _create_api(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/health", self._api_health)
        app.router.add_get("/api/status", self._api_status)
        app.router.add_get("/api/audit", self._api_audit)
        app.router.add_get("/api/network", self._api_network)
        app.router.add_get("/api/resources", self._api_resources)
        app.router.add_get("/api/threats", self._api_threats)
        app.router.add_post("/api/verify-chain", self._api_verify)
        app.router.add_post("/api/kill-training", self._api_kill)
        return app

    async def _api_health(self, request):
        return web.json_response({"status": "healthy", "uptime": time.time() - self._start_time})

    async def _api_status(self, request):
        return web.json_response({
            "uptime": time.time() - self._start_time,
            "modules": {
                "network_sentinel": self.network.stats,
                "resource_guard": self.resources.stats,
                "anti_concealment": self.concealment.stats,
                "threat_detector": self.threat_detector.stats,
                "audit_chain": {"entries": self.audit.count, "last_hash": self.audit.last_hash[:16]},
            },
        })

    async def _api_audit(self, request):
        n = int(request.query.get("n", "50"))
        return web.json_response({"entries": self.audit.recent(n), "total": self.audit.count})

    async def _api_network(self, request):
        return web.json_response(self.network.stats)

    async def _api_resources(self, request):
        return web.json_response(self.resources.stats)

    async def _api_threats(self, request):
        return web.json_response(self.threat_detector.stats)

    async def _api_verify(self, request):
        valid, broken_at = self.audit.verify()
        return web.json_response({"valid": valid, "broken_at": broken_at, "entries_checked": self.audit.count})

    async def _api_kill(self, request):
        from guardian.threat_detector import ThreatAssessment
        threat = ThreatAssessment(
            threat_id="MANUAL",
            category="manual_kill",
            severity="critical",
            title="Manual kill requested via API",
            description="Operator requested immediate training termination",
            evidence=[],
            recommended_action="kill_training",
            timestamp=time.time(),
        )
        self._kill_training(threat)
        return web.json_response({"status": "kill_sent"})

    # ── Main entrypoint ─────────────────────────────────────────

    async def run(self):
        """Start all monitoring loops and the API server."""
        self.audit.append("GUARDIAN_STARTED", {
            "auto_kill": self.auto_kill,
            "allowed_endpoints": self.allowed_endpoints,
            "gpu_anomaly_threshold": self.gpu_anomaly_threshold,
        })

        logger.info("=" * 60)
        logger.info("  AI TRAINING GUARDIAN — SIDECAR MONITOR")
        logger.info(f"  Auto-kill: {self.auto_kill}")
        logger.info(f"  Allowed endpoints: {self.allowed_endpoints or 'none (deny all)'}")
        logger.info(f"  Audit path: {self.audit_path}")
        logger.info("=" * 60)

        # Start filesystem watcher
        self.concealment.start_watching()

        # Start API server
        app = self._create_api()
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", 8443)
        await site.start()
        logger.info("Dashboard API running on port 8443")

        # Run all polling loops concurrently
        await asyncio.gather(
            self._socket_listener(),
            self._network_poll(),
            self._resource_poll(),
            self._chain_verify_poll(),
        )


def main():
    monitor = GuardianMonitor()

    def shutdown(sig, frame):
        logger.info("Shutting down Guardian...")
        monitor._running = False
        monitor.concealment.stop_watching()
        monitor.audit.append("GUARDIAN_STOPPED", {"reason": "signal"})
        sys.exit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    asyncio.run(monitor.run())


if __name__ == "__main__":
    main()
