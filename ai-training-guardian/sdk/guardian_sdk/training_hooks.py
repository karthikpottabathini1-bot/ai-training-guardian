"""
Training Hooks — integrates Guardian monitoring into PyTorch/HuggingFace training loops.

This is the main entry point for users. Drop it into any training script:

    from guardian_sdk import TrainingGuardian

    guardian = TrainingGuardian()

    with guardian.monitor():
        trainer.train()

For RL training (where the Alibaba ROME incident happened):

    guardian = TrainingGuardian()

    with guardian.monitor():
        for episode in range(num_episodes):
            trajectory = agent.rollout(env)
            reward = compute_reward(trajectory)

            guardian.log_reward(episode, reward)
            guardian.log_trajectory(episode, trajectory)

            agent.update(trajectory, reward)
"""

import atexit
import logging
import time
from contextlib import contextmanager
from typing import Any, Optional

from guardian_sdk.client import GuardianClient
from guardian_sdk.tool_proxy import ToolProxy

logger = logging.getLogger("guardian_sdk")


class TrainingGuardian:
    """
    Main interface for integrating Guardian into AI training.

    Handles:
    - Connecting to the Guardian sidecar
    - Logging training progress (epochs, loss, rewards)
    - Providing a tool proxy for monitored tool execution
    - PyTorch callback integration
    - RL trajectory monitoring
    """

    def __init__(self, socket_path: Optional[str] = None):
        self.client = GuardianClient(socket_path)
        self.tools = ToolProxy(self.client)
        self._training = False
        self._start_time = 0.0
        self._epoch = 0
        self._step = 0

    @contextmanager
    def monitor(self):
        """
        Context manager that wraps a training run.

        Usage:
            guardian = TrainingGuardian()
            with guardian.monitor():
                model.train(...)
        """
        self.client.connect()
        self._training = True
        self._start_time = time.time()

        self.client.send_event("training_started", {
            "timestamp": self._start_time,
        })

        logger.info("Guardian monitoring active")

        try:
            yield self
        except Exception as e:
            self.client.send_event("training_error", {
                "error": str(e)[:500],
                "duration": time.time() - self._start_time,
            })
            raise
        finally:
            self._training = False
            self.client.send_event("training_completed", {
                "duration": time.time() - self._start_time,
                "epochs": self._epoch,
                "steps": self._step,
            })
            self.client.disconnect()
            logger.info("Guardian monitoring stopped")

    def log_step(self, epoch: int, step: int, loss: float, **metrics):
        """Log a training step."""
        self._epoch = epoch
        self._step = step
        self.client.log_training_step(epoch, step, loss, metrics)

    def log_reward(self, episode: int, reward: float, trajectory_id: Optional[str] = None):
        """Log an RL reward signal."""
        self.client.log_reward(episode, reward, trajectory_id)

    def log_trajectory(self, episode: int, trajectory: Any, max_actions: int = 50):
        """
        Log an RL trajectory for behavioral analysis.
        The Guardian sidecar analyzes trajectories for signs of
        reward hacking or instrumental convergence.
        """
        actions = []
        if hasattr(trajectory, "__iter__"):
            for i, step in enumerate(trajectory):
                if i >= max_actions:
                    break
                if isinstance(step, dict):
                    actions.append({k: str(v)[:100] for k, v in step.items()})
                else:
                    actions.append(str(step)[:200])

        self.client.send_event("trajectory", {
            "episode": episode,
            "num_actions": len(actions),
            "actions": actions,
        })

    def log_checkpoint(self, path: str, epoch: int):
        """Log a model checkpoint save."""
        self.client.log_checkpoint(path, epoch)

    def export_report(self, path: str):
        """Request a safety report from the Guardian sidecar."""
        self.client.send_event("export_report", {"output_path": path})
        logger.info(f"Safety report requested: {path}")

    # ── PyTorch integration ─────────────────────────────────────

    def pytorch_callback(self):
        """
        Returns a PyTorch-compatible callback for use with HuggingFace Trainer.

        Usage:
            from transformers import Trainer, TrainingArguments

            guardian = TrainingGuardian()
            guardian.client.connect()

            trainer = Trainer(
                model=model,
                args=training_args,
                callbacks=[guardian.pytorch_callback()],
            )

            with guardian.monitor():
                trainer.train()
        """
        try:
            from transformers import TrainerCallback
        except ImportError:
            raise ImportError("transformers is required for pytorch_callback()")

        guardian = self

        class GuardianCallback(TrainerCallback):
            def on_train_begin(self, args, state, control, **kwargs):
                guardian.client.send_event("hf_train_begin", {
                    "num_epochs": args.num_train_epochs,
                    "batch_size": args.per_device_train_batch_size,
                    "learning_rate": args.learning_rate,
                })

            def on_log(self, args, state, control, logs=None, **kwargs):
                if logs and "loss" in logs:
                    guardian.log_step(
                        epoch=int(state.epoch or 0),
                        step=state.global_step,
                        loss=logs["loss"],
                        **{k: v for k, v in logs.items() if k != "loss"},
                    )

            def on_save(self, args, state, control, **kwargs):
                guardian.log_checkpoint(
                    path=args.output_dir,
                    epoch=int(state.epoch or 0),
                )

            def on_train_end(self, args, state, control, **kwargs):
                guardian.client.send_event("hf_train_end", {
                    "global_step": state.global_step,
                })

        return GuardianCallback()
