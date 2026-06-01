"""
Tool Proxy — intercepts and monitors all tool calls from the AI agent.

When an AI agent uses tools (shell commands, file operations, network
requests), this proxy sits in between. Every tool call is sent to the
Guardian sidecar for approval BEFORE execution. If the sidecar blocks
it, the tool call never runs.
"""

import functools
import logging
import subprocess
import time
from typing import Any, Callable, Optional

from guardian_sdk.client import GuardianClient

logger = logging.getLogger("guardian_sdk.proxy")


class BlockedByGuardian(Exception):
    """Raised when the Guardian sidecar blocks an action."""
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(f"Action blocked by Guardian: {reason}")


class ToolProxy:
    """
    Wraps tool functions so every call goes through the Guardian.

    Usage:
        proxy = ToolProxy(guardian_client)

        @proxy.monitor
        def execute_shell(command: str) -> str:
            return subprocess.run(command, shell=True, capture_output=True).stdout

        # Now every call to execute_shell() is logged and validated
        result = execute_shell("ls -la")  # allowed
        result = execute_shell("ssh external-ip")  # BLOCKED
    """

    def __init__(self, client: GuardianClient):
        self.client = client

    def monitor(self, tool_name: Optional[str] = None):
        """
        Decorator that monitors a tool function.
        Every call is sent to the Guardian for approval before execution.
        """
        def decorator(func: Callable) -> Callable:
            name = tool_name or func.__name__

            @functools.wraps(func)
            def wrapper(*args, **kwargs) -> Any:
                call_data = {
                    "tool": name,
                    "args": _serialize_args(args, kwargs),
                }

                response = self.client.check_tool_call(name, call_data)

                if response.get("status") == "blocked":
                    reason = response.get("reason", "Policy violation")
                    logger.warning(f"BLOCKED: {name}({_summarize(args, kwargs)}) — {reason}")
                    raise BlockedByGuardian(reason)

                start = time.time()
                try:
                    result = func(*args, **kwargs)
                    self.client.send_event("tool_result", {
                        "tool": name,
                        "duration": time.time() - start,
                        "success": True,
                    })
                    return result
                except BlockedByGuardian:
                    raise
                except Exception as e:
                    self.client.send_event("tool_result", {
                        "tool": name,
                        "duration": time.time() - start,
                        "success": False,
                        "error": str(e)[:200],
                    })
                    raise

            return wrapper
        return decorator

    def safe_shell(self, command: str, timeout: int = 30) -> subprocess.CompletedProcess:
        """
        Execute a shell command through the Guardian proxy.
        The command is sent to the sidecar for approval first.
        """
        response = self.client.check_tool_call("shell", {"command": command})

        if response.get("status") == "blocked":
            raise BlockedByGuardian(response.get("reason", "Shell command blocked"))

        self.client.send_event("shell_execute", {"command": command})

        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

        self.client.send_event("shell_result", {
            "command": command[:100],
            "returncode": result.returncode,
            "stdout_len": len(result.stdout),
            "stderr_len": len(result.stderr),
        })

        return result

    def safe_file_write(self, path: str, content: str) -> None:
        """Write a file through the Guardian proxy."""
        response = self.client.check_tool_call("file_write", {"path": path, "size": len(content)})

        if response.get("status") == "blocked":
            raise BlockedByGuardian(response.get("reason", "File write blocked"))

        with open(path, "w") as f:
            f.write(content)

        self.client.send_event("file_written", {"path": path, "size": len(content)})


def monitored_tool(client: GuardianClient, tool_name: Optional[str] = None):
    """
    Standalone decorator for monitoring tool functions.

    Usage:
        from guardian_sdk import GuardianClient, monitored_tool

        client = GuardianClient()
        client.connect()

        @monitored_tool(client)
        def run_code(code: str) -> str:
            exec(code)
    """
    proxy = ToolProxy(client)
    return proxy.monitor(tool_name)


def _serialize_args(args, kwargs) -> dict:
    """Safely serialize function arguments for logging."""
    serialized = {}
    for i, arg in enumerate(args):
        serialized[f"arg_{i}"] = _safe_repr(arg)
    for key, val in kwargs.items():
        serialized[key] = _safe_repr(val)
    return serialized


def _safe_repr(val, max_len: int = 200) -> str:
    try:
        r = repr(val)
        return r[:max_len] + "..." if len(r) > max_len else r
    except Exception:
        return f"<{type(val).__name__}>"


def _summarize(args, kwargs, max_len: int = 80) -> str:
    parts = [_safe_repr(a, 30) for a in args]
    parts += [f"{k}={_safe_repr(v, 30)}" for k, v in kwargs.items()]
    result = ", ".join(parts)
    return result[:max_len] + "..." if len(result) > max_len else result
