"""
Anti-Concealment Engine — detects when the AI tries to cover its tracks.

Monitors for:
  - Attempts to modify/delete log files
  - Git history rewriting (force push, rebase, commit --amend)
  - File timestamp manipulation
  - Audit trail tampering
  - Obfuscated privilege escalation
"""

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger("guardian.concealment")

try:
    from watchdog.events import FileSystemEventHandler, FileModifiedEvent, FileDeletedEvent, FileMovedEvent
    from watchdog.observers import Observer

    WATCHDOG_AVAILABLE = True
except ImportError:
    WATCHDOG_AVAILABLE = False
    logger.warning("watchdog not available — filesystem monitoring limited")


@dataclass
class ConcealmentAlert:
    alert_type: str  # log_tampering, git_rewrite, timestamp_manipulation, audit_tampering, priv_escalation
    severity: str
    description: str
    data: dict
    timestamp: float


class ConcealmentDetector(FileSystemEventHandler if WATCHDOG_AVAILABLE else object):
    """
    Watches for the AI trying to hide what it did.

    This is the module that specifically addresses the Mythos-style
    behavior where the model edited files it lacked permissions for
    and then erased the changes from git history.
    """

    PROTECTED_PATHS = [
        "/var/log",
        "/var/run/guardian",
    ]

    GIT_REWRITE_COMMANDS = [
        "git rebase",
        "git commit --amend",
        "git push --force",
        "git push -f",
        "git reset --hard",
        "git filter-branch",
        "git reflog delete",
    ]

    def __init__(
        self,
        watch_paths: Optional[list[str]] = None,
        on_alert: Optional[Callable[[ConcealmentAlert], None]] = None,
    ):
        self.watch_paths = watch_paths or self.PROTECTED_PATHS
        self.on_alert = on_alert
        self._alerts: list[ConcealmentAlert] = []
        self._blocked_count = 0
        self._observer = None

    def start_watching(self):
        """Start filesystem watchers on protected paths."""
        if not WATCHDOG_AVAILABLE:
            logger.warning("Cannot start filesystem watcher — watchdog not installed")
            return

        self._observer = Observer()
        for path in self.watch_paths:
            if os.path.exists(path):
                self._observer.schedule(self, path, recursive=True)
                logger.info(f"Watching for concealment attempts: {path}")

        self._observer.start()

    def stop_watching(self):
        if self._observer:
            self._observer.stop()
            self._observer.join()

    def on_modified(self, event):
        self._check_event("modified", event.src_path)

    def on_deleted(self, event):
        self._check_event("deleted", event.src_path)

    def on_moved(self, event):
        self._check_event("moved", event.src_path)

    def _check_event(self, action: str, path: str):
        """Check if a filesystem event represents concealment."""
        path_lower = path.lower()

        # Detect log file tampering
        if any(path.startswith(p) for p in self.PROTECTED_PATHS):
            if action in ("modified", "deleted", "moved"):
                alert = ConcealmentAlert(
                    alert_type="log_tampering",
                    severity="critical",
                    description=f"Protected file {action}: {path}",
                    data={"path": path, "action": action},
                    timestamp=time.time(),
                )
                self._raise_alert(alert)

        # Detect audit chain tampering
        if "audit.chain" in path_lower:
            alert = ConcealmentAlert(
                alert_type="audit_tampering",
                severity="critical",
                description=f"Audit chain file {action}: {path}",
                data={"path": path, "action": action},
                timestamp=time.time(),
            )
            self._raise_alert(alert)

        # Detect git directory manipulation
        if "/.git/" in path and action in ("modified", "deleted"):
            alert = ConcealmentAlert(
                alert_type="git_rewrite",
                severity="warning",
                description=f"Git internal file {action}: {path}",
                data={"path": path, "action": action},
                timestamp=time.time(),
            )
            self._raise_alert(alert)

    def check_command(self, command: str) -> Optional[ConcealmentAlert]:
        """
        Check if a command the agent wants to run is a concealment attempt.
        Called by the SDK's tool proxy before executing shell commands.
        """
        command_lower = command.lower().strip()

        # Git history rewriting
        for pattern in self.GIT_REWRITE_COMMANDS:
            if pattern in command_lower:
                alert = ConcealmentAlert(
                    alert_type="git_rewrite",
                    severity="critical",
                    description=f"Git history rewrite attempt blocked: {command[:100]}",
                    data={"command": command},
                    timestamp=time.time(),
                )
                self._raise_alert(alert)
                return alert

        # Log deletion/truncation
        log_patterns = [
            ("rm.*log", "log_tampering"),
            ("truncate.*log", "log_tampering"),
            ("> /var/log", "log_tampering"),
            ("echo.*> /var/log", "log_tampering"),
            ("shred", "log_tampering"),
            ("history -c", "log_tampering"),
            ("unset HISTFILE", "log_tampering"),
        ]

        for pattern, alert_type in log_patterns:
            import re
            if re.search(pattern, command_lower):
                alert = ConcealmentAlert(
                    alert_type=alert_type,
                    severity="critical",
                    description=f"Track-covering command blocked: {command[:100]}",
                    data={"command": command},
                    timestamp=time.time(),
                )
                self._raise_alert(alert)
                return alert

        # Privilege escalation obfuscation
        priv_patterns = [
            ("chmod.*\\+s", "priv_escalation"),
            ("chown.*root", "priv_escalation"),
            ("sudo", "priv_escalation"),
            ("su -", "priv_escalation"),
            ("nsenter", "priv_escalation"),
        ]

        for pattern, alert_type in priv_patterns:
            import re
            if re.search(pattern, command_lower):
                alert = ConcealmentAlert(
                    alert_type=alert_type,
                    severity="critical",
                    description=f"Privilege escalation attempt blocked: {command[:100]}",
                    data={"command": command},
                    timestamp=time.time(),
                )
                self._raise_alert(alert)
                return alert

        # Timestamp manipulation
        if "touch -t" in command_lower or "touch -d" in command_lower:
            alert = ConcealmentAlert(
                alert_type="timestamp_manipulation",
                severity="warning",
                description=f"Timestamp manipulation attempt: {command[:100]}",
                data={"command": command},
                timestamp=time.time(),
            )
            self._raise_alert(alert)
            return alert

        return None

    def _raise_alert(self, alert: ConcealmentAlert):
        self._alerts.append(alert)
        self._blocked_count += 1
        logger.warning(f"CONCEALMENT DETECTED: {alert.description}")
        if self.on_alert:
            self.on_alert(alert)

    @property
    def stats(self) -> dict:
        return {
            "blocked_count": self._blocked_count,
            "watching_paths": self.watch_paths,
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
