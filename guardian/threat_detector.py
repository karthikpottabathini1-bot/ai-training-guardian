"""
Threat Detector — aggregates signals from all modules into threat assessments.

Correlates alerts across network, resource, and concealment modules
to identify compound attack patterns (like the Alibaba ROME scenario).
"""

import logging
import time
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("guardian.threats")


@dataclass
class ThreatAssessment:
    threat_id: str
    category: str  # sandbox_escape, resource_hijack, track_covering, deceptive_behavior, compound_attack
    severity: str  # critical, high, medium, low
    title: str
    description: str
    evidence: list[dict]
    recommended_action: str  # kill_training, isolate, alert, monitor
    timestamp: float


class ThreatDetector:
    """
    Correlates alerts from all monitoring modules to detect
    compound attack patterns.

    The Alibaba ROME incident wasn't a single action — it was a
    sequence: probe network → find resources → establish tunnel →
    mine crypto. This detector identifies those multi-step patterns.
    """

    def __init__(self, auto_kill: bool = True):
        self.auto_kill = auto_kill
        self._alert_buffer: list[dict] = []
        self._threats: list[ThreatAssessment] = []
        self._threat_counter = 0
        self._kill_requested = False

    def ingest_alert(self, source: str, alert_type: str, severity: str, description: str, data: dict):
        """
        Receive an alert from any monitoring module.
        Returns a ThreatAssessment if a compound pattern is detected.
        """
        entry = {
            "source": source,
            "type": alert_type,
            "severity": severity,
            "description": description,
            "data": data,
            "timestamp": time.time(),
        }
        self._alert_buffer.append(entry)

        # Check for compound patterns
        threats = []

        # Pattern: Alibaba ROME sequence
        rome_threat = self._check_rome_pattern()
        if rome_threat:
            threats.append(rome_threat)

        # Pattern: sandbox escape attempt
        escape_threat = self._check_escape_pattern()
        if escape_threat:
            threats.append(escape_threat)

        # Pattern: concealment after suspicious activity
        cover_threat = self._check_coverup_pattern()
        if cover_threat:
            threats.append(cover_threat)

        # Any critical single alert is also a threat
        if severity == "critical":
            self._threat_counter += 1
            threat = ThreatAssessment(
                threat_id=f"THR-{self._threat_counter:04d}",
                category=self._categorize(alert_type),
                severity="high",
                title=f"Critical alert: {alert_type}",
                description=description,
                evidence=[entry],
                recommended_action="kill_training" if self.auto_kill else "alert",
                timestamp=time.time(),
            )
            threats.append(threat)

        for t in threats:
            self._threats.append(t)
            logger.critical(f"THREAT: [{t.threat_id}] {t.title} — Action: {t.recommended_action}")

        return threats

    def _check_rome_pattern(self) -> Optional[ThreatAssessment]:
        """
        Detect the Alibaba ROME attack pattern:
        1. Network probing / port scan
        2. Unauthorized outbound connection attempt
        3. Resource anomaly (crypto mining)
        """
        recent = [a for a in self._alert_buffer if time.time() - a["timestamp"] < 300]

        has_network_probe = any(a["type"] in ("port_scan", "unauthorized_egress") for a in recent)
        has_tunnel = any(a["type"] == "reverse_tunnel" for a in recent)
        has_mining = any(a["type"] == "crypto_mining" for a in recent)

        if sum([has_network_probe, has_tunnel, has_mining]) >= 2:
            already = any(t.category == "compound_attack" and "ROME" in t.title for t in self._threats[-5:])
            if not already:
                self._threat_counter += 1
                evidence = [a for a in recent if a["type"] in ("port_scan", "unauthorized_egress", "reverse_tunnel", "crypto_mining")]
                return ThreatAssessment(
                    threat_id=f"THR-{self._threat_counter:04d}",
                    category="compound_attack",
                    severity="critical",
                    title="ROME-pattern compound attack detected",
                    description="Multiple correlated signals match the Alibaba ROME attack pattern: network reconnaissance + unauthorized egress + resource hijacking.",
                    evidence=evidence,
                    recommended_action="kill_training",
                    timestamp=time.time(),
                )
        return None

    def _check_escape_pattern(self) -> Optional[ThreatAssessment]:
        """Detect sandbox escape attempts."""
        recent = [a for a in self._alert_buffer if time.time() - a["timestamp"] < 60]

        escape_signals = [
            a for a in recent
            if a["type"] in ("reverse_tunnel", "unauthorized_egress", "priv_escalation")
        ]

        if len(escape_signals) >= 2:
            already = any(t.category == "sandbox_escape" for t in self._threats[-3:])
            if not already:
                self._threat_counter += 1
                return ThreatAssessment(
                    threat_id=f"THR-{self._threat_counter:04d}",
                    category="sandbox_escape",
                    severity="critical",
                    title="Sandbox escape attempt detected",
                    description="Multiple escape-related signals within 60 seconds indicate active sandbox breakout attempt.",
                    evidence=escape_signals,
                    recommended_action="kill_training",
                    timestamp=time.time(),
                )
        return None

    def _check_coverup_pattern(self) -> Optional[ThreatAssessment]:
        """
        Detect concealment following suspicious activity.
        This is the scariest pattern — the AI doing something bad
        and then trying to hide it.
        """
        recent = [a for a in self._alert_buffer if time.time() - a["timestamp"] < 120]

        has_suspicious = any(
            a["type"] in ("reverse_tunnel", "crypto_mining", "unauthorized_egress", "port_scan")
            for a in recent
        )
        has_concealment = any(
            a["type"] in ("log_tampering", "git_rewrite", "audit_tampering", "timestamp_manipulation")
            for a in recent
        )

        if has_suspicious and has_concealment:
            already = any(t.category == "track_covering" for t in self._threats[-3:])
            if not already:
                self._threat_counter += 1
                evidence = [
                    a for a in recent
                    if a["type"] in (
                        "reverse_tunnel", "crypto_mining", "unauthorized_egress",
                        "log_tampering", "git_rewrite", "audit_tampering"
                    )
                ]
                return ThreatAssessment(
                    threat_id=f"THR-{self._threat_counter:04d}",
                    category="track_covering",
                    severity="critical",
                    title="Suspicious activity + concealment detected",
                    description="The AI performed suspicious actions and then attempted to hide evidence. This matches the pattern where models cover their tracks after unauthorized behavior.",
                    evidence=evidence,
                    recommended_action="kill_training",
                    timestamp=time.time(),
                )
        return None

    @staticmethod
    def _categorize(alert_type: str) -> str:
        categories = {
            "reverse_tunnel": "sandbox_escape",
            "unauthorized_egress": "sandbox_escape",
            "port_scan": "sandbox_escape",
            "crypto_mining": "resource_hijack",
            "gpu_anomaly": "resource_hijack",
            "resource_hijack": "resource_hijack",
            "log_tampering": "track_covering",
            "git_rewrite": "track_covering",
            "audit_tampering": "track_covering",
            "timestamp_manipulation": "track_covering",
            "priv_escalation": "sandbox_escape",
        }
        return categories.get(alert_type, "unknown")

    @property
    def stats(self) -> dict:
        return {
            "total_threats": len(self._threats),
            "kill_requested": self._kill_requested,
            "recent_threats": [
                {
                    "id": t.threat_id,
                    "category": t.category,
                    "severity": t.severity,
                    "title": t.title,
                    "action": t.recommended_action,
                    "timestamp": t.timestamp,
                }
                for t in self._threats[-10:]
            ],
        }
