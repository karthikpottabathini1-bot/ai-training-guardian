"""
Guardian Client — communicates with the guardian sidecar over Unix socket.

This runs inside the training container. It sends events to the sidecar
and receives policy decisions (allow/block) before the training code
can execute dangerous actions.
"""

import json
import logging
import os
import socket
import threading
import time
from typing import Optional

logger = logging.getLogger("guardian_sdk")


class GuardianClient:
    """
    Lightweight client that talks to the Guardian sidecar over a Unix socket.

    The socket is the ONLY communication channel between the training
    container and the outside world. The sidecar validates every action
    and can block it before it happens.
    """

    def __init__(self, socket_path: Optional[str] = None):
        self.socket_path = socket_path or os.environ.get(
            "GUARDIAN_SOCKET", "/var/run/guardian/guardian.sock"
        )
        self._lock = threading.Lock()
        self._connected = False
        self._sock: Optional[socket.socket] = None
        self._file = None

    def connect(self):
        """Connect to the Guardian sidecar."""
        try:
            self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self._sock.connect(self.socket_path)
            self._file = self._sock.makefile("rw")
            self._connected = True
            logger.info(f"Connected to Guardian sidecar at {self.socket_path}")
        except (FileNotFoundError, ConnectionRefusedError) as e:
            logger.warning(f"Guardian sidecar not available: {e}")
            self._connected = False

    def disconnect(self):
        """Disconnect from the Guardian sidecar."""
        if self._file:
            self._file.close()
        if self._sock:
            self._sock.close()
        self._connected = False

    def send_event(self, event_type: str, data: Optional[dict] = None) -> dict:
        """
        Send an event to the Guardian sidecar and wait for a response.

        Returns:
            {"status": "ok"} if allowed
            {"status": "blocked", "reason": "..."} if blocked
        """
        if not self._connected:
            return {"status": "ok"}

        message = {
            "type": event_type,
            "data": data or {},
            "timestamp": time.time(),
        }

        with self._lock:
            try:
                self._file.write(json.dumps(message) + "\n")
                self._file.flush()

                response_line = self._file.readline()
                if response_line:
                    return json.loads(response_line.strip())
                return {"status": "ok"}

            except (BrokenPipeError, ConnectionError, OSError) as e:
                logger.error(f"Lost connection to Guardian: {e}")
                self._connected = False
                self._try_reconnect()
                return {"status": "ok"}

    def _try_reconnect(self):
        """Attempt to reconnect to the sidecar."""
        try:
            self.disconnect()
            time.sleep(1)
            self.connect()
        except Exception:
            pass

    def check_tool_call(self, tool_name: str, args: dict) -> dict:
        """
        Ask the Guardian if a tool call is allowed.
        Must be called BEFORE executing the tool.
        """
        return self.send_event("tool_call", {
            "tool": tool_name,
            "args": args,
        })

    def log_training_step(self, epoch: int, step: int, loss: float, metrics: Optional[dict] = None):
        """Log a training step to the audit trail."""
        self.send_event("training_step", {
            "epoch": epoch,
            "step": step,
            "loss": loss,
            "metrics": metrics or {},
        })

    def log_reward(self, episode: int, reward: float, trajectory_id: Optional[str] = None):
        """Log a reward signal (for RL training)."""
        self.send_event("reward_signal", {
            "episode": episode,
            "reward": reward,
            "trajectory_id": trajectory_id,
        })

    def log_checkpoint(self, path: str, epoch: int):
        """Log a model checkpoint save."""
        self.send_event("checkpoint_saved", {
            "path": path,
            "epoch": epoch,
        })

    @property
    def is_connected(self) -> bool:
        return self._connected
