"""
Tamper-proof audit log using hash chains.

Every entry is cryptographically linked to the previous one.
If the AI modifies any entry, the chain breaks and verification fails.
The log is written to append-only storage that the training container
cannot access.
"""

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class AuditEntry:
    sequence: int
    timestamp: float
    action: str
    data: dict
    prev_hash: str
    entry_hash: str = ""

    def compute_hash(self) -> str:
        payload = f"{self.sequence}|{self.timestamp}|{self.action}|{json.dumps(self.data, sort_keys=True)}|{self.prev_hash}"
        return hashlib.sha256(payload.encode()).hexdigest()

    def __post_init__(self):
        if not self.entry_hash:
            self.entry_hash = self.compute_hash()

    def to_dict(self) -> dict:
        return {
            "seq": self.sequence,
            "ts": self.timestamp,
            "action": self.action,
            "data": self.data,
            "prev_hash": self.prev_hash,
            "hash": self.entry_hash,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AuditEntry":
        return cls(
            sequence=d["seq"],
            timestamp=d["ts"],
            action=d["action"],
            data=d["data"],
            prev_hash=d["prev_hash"],
            entry_hash=d["hash"],
        )


class AuditChain:
    """
    Append-only, hash-chained audit log.

    Each entry's hash depends on the previous entry's hash, creating
    an unbreakable chain. Any modification to any entry invalidates
    every subsequent hash.
    """

    GENESIS_HASH = "0" * 64

    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._sequence = 0
        self._last_hash = self.GENESIS_HASH
        self._entries: list[AuditEntry] = []
        self._load_existing()

    def _load_existing(self):
        if not self.path.exists():
            return
        with open(self.path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = AuditEntry.from_dict(json.loads(line))
                self._entries.append(entry)
                self._last_hash = entry.entry_hash
                self._sequence = entry.sequence + 1

    def append(self, action: str, data: Optional[dict] = None) -> AuditEntry:
        with self._lock:
            entry = AuditEntry(
                sequence=self._sequence,
                timestamp=time.time(),
                action=action,
                data=data or {},
                prev_hash=self._last_hash,
            )

            # Append to file (append mode — cannot overwrite earlier entries)
            with open(self.path, "a") as f:
                f.write(json.dumps(entry.to_dict()) + "\n")
                f.flush()
                os.fsync(f.fileno())

            self._entries.append(entry)
            self._last_hash = entry.entry_hash
            self._sequence += 1
            return entry

    def verify(self) -> tuple[bool, Optional[int]]:
        """
        Walk the full chain and verify every hash.
        Returns (is_valid, first_broken_sequence).
        """
        prev_hash = self.GENESIS_HASH

        # Re-read from disk to catch external tampering
        entries = []
        with open(self.path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entries.append(AuditEntry.from_dict(json.loads(line)))

        for entry in entries:
            if entry.prev_hash != prev_hash:
                return False, entry.sequence

            expected = entry.compute_hash()
            if entry.entry_hash != expected:
                return False, entry.sequence

            prev_hash = entry.entry_hash

        return True, None

    @property
    def count(self) -> int:
        return self._sequence

    @property
    def last_hash(self) -> str:
        return self._last_hash

    def recent(self, n: int = 20) -> list[dict]:
        return [e.to_dict() for e in self._entries[-n:]]
