"""
AI Training Guardian SDK — lightweight client for the training container.

Usage:
    from guardian_sdk import TrainingGuardian

    guardian = TrainingGuardian()

    with guardian.monitor():
        model.train(...)
"""

from guardian_sdk.client import GuardianClient
from guardian_sdk.tool_proxy import ToolProxy, monitored_tool
from guardian_sdk.training_hooks import TrainingGuardian

__all__ = ["TrainingGuardian", "GuardianClient", "ToolProxy", "monitored_tool"]
__version__ = "0.1.0"
