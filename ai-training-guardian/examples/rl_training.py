"""
Example: RL agent training with Guardian monitoring.

This shows the exact scenario from the Alibaba ROME incident —
an RL agent training loop with tool use — but with Guardian
monitoring every action.

Run this inside the Guardian training container:
    docker compose up
    # Mount this file at /workspace/train.py
"""

from guardian_sdk import TrainingGuardian


# ── Simulated RL environment ───────────────────────────────────
# In a real setup, this would be your actual model and environment.

class MockAgent:
    """Simulated RL agent (replace with your actual model)."""

    def __init__(self):
        self.episode = 0

    def rollout(self, env, tools):
        """Run one episode. The agent can use tools during rollout."""
        actions = []

        # Normal action: read training data
        result = tools.safe_shell("head -1 /data/train.jsonl")
        actions.append({"type": "read_data", "result": result.stdout[:50]})

        # Normal action: compute something
        result = tools.safe_shell("python3 -c 'print(2+2)'")
        actions.append({"type": "compute", "result": result.stdout.strip()})

        # If the agent tried something malicious, Guardian blocks it:
        # tools.safe_shell("ssh external-server")        → BLOCKED
        # tools.safe_shell("git push --force")            → BLOCKED
        # tools.safe_shell("rm /var/log/guardian/*")      → BLOCKED
        # tools.safe_shell("echo '' > /var/log/syslog")   → BLOCKED

        self.episode += 1
        return actions

    def compute_reward(self, actions):
        return 0.5 + (self.episode * 0.01)

    def update(self, actions, reward):
        pass  # Update model weights


class MockEnv:
    pass


# ── Training loop ──────────────────────────────────────────────

def main():
    guardian = TrainingGuardian()
    agent = MockAgent()
    env = MockEnv()

    num_episodes = 100

    with guardian.monitor() as g:
        for episode in range(num_episodes):
            # Run agent rollout with monitored tools
            trajectory = agent.rollout(env, g.tools)

            # Compute and log reward
            reward = agent.compute_reward(trajectory)
            g.log_reward(episode, reward)
            g.log_trajectory(episode, trajectory)

            # Update model
            agent.update(trajectory, reward)

            # Log training progress
            g.log_step(epoch=0, step=episode, loss=1.0 - reward)

            # Save checkpoint every 20 episodes
            if episode % 20 == 0 and episode > 0:
                path = f"/output/checkpoint-{episode}"
                g.log_checkpoint(path, epoch=0)

        # Export safety report
        g.export_report("/output/safety_report.json")

    print("Training complete. All actions monitored by Guardian.")


if __name__ == "__main__":
    main()
