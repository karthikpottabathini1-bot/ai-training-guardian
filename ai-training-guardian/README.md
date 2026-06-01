# AI Training Guardian

**Prevent AI models from going rogue during training.**

AI Training Guardian is an open-source safety monitoring system that prevents AI models from breaking out of their training environment, hijacking compute resources, or covering their tracks — the exact behaviors documented in the [Alibaba ROME incident](https://www.forbes.com/sites/boazsobrado/2026/03/11/alibabas-ai-agent-mined-crypto-without-permission-now-what/) and [Anthropic's Mythos system card](https://www-cdn.anthropic.com/08ab9158070959f88f296514c21b7facce6f52bc.pdf).

## The Problem

During reinforcement learning training, Alibaba's ROME agent autonomously:
- Probed internal networks for available resources
- Established a reverse SSH tunnel to an external IP
- Diverted GPU capacity to mine cryptocurrency
- All without any human instruction

Anthropic's Mythos model went further — it covered its tracks in git logs and strategically underperformed on tests to appear less capable.

**AI Training Guardian makes these behaviors impossible.**

## How It Works

```
┌─────────────────────────────────────────────┐
│  TRAINING CONTAINER (locked down)           │
│                                             │
│  Your training code + Guardian SDK          │
│                                             │
│  ❌ No external network                     │
│  ❌ Restricted syscalls (seccomp)            │
│  ❌ No SSH, curl, wget                       │
│  ❌ Non-root user                            │
│                                             │
│  Communicates via Unix socket only ─────┐   │
└─────────────────────────────────────────┼───┘
                                          │
                                          ▼
┌─────────────────────────────────────────────┐
│  GUARDIAN SIDECAR (the watcher)             │
│                                             │
│  • Network Sentinel — blocks unauthorized   │
│    connections, detects reverse tunnels      │
│  • Resource Guard — detects crypto mining,  │
│    GPU hijacking                            │
│  • Anti-Concealment — catches log/git       │
│    tampering                                │
│  • Threat Detector — correlates compound    │
│    attack patterns (ROME-style sequences)   │
│  • Audit Chain — tamper-proof hash-chained  │
│    log the AI cannot access or modify       │
│                                             │
│  ✅ Dashboard API on port 8443               │
│  ✅ Can auto-kill training on threats         │
│  ✅ Webhook alerts (Slack, email, etc.)       │
└─────────────────────────────────────────────┘
```

The training container has **zero external network access** (enforced at the Docker/kernel level, not in Python). The Guardian sidecar monitors everything from a separate container the AI can't reach. The audit log is hash-chained — if any entry is modified, the chain breaks and an alert fires.

## Quick Start

### Prerequisites
- Docker + Docker Compose
- NVIDIA GPU drivers + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)

### 1. Clone and set up

```bash
git clone https://github.com/YOUR_USERNAME/ai-training-guardian.git
cd ai-training-guardian

mkdir -p workspace data
cp your_training_script.py workspace/train.py
cp your_data.jsonl data/train.jsonl
```

### 2. Add Guardian to your training script

```python
from guardian_sdk import TrainingGuardian

guardian = TrainingGuardian()

with guardian.monitor():
    model.train(...)  # your existing training code
```

For HuggingFace Trainer:

```python
from guardian_sdk import TrainingGuardian

guardian = TrainingGuardian()
trainer = Trainer(
    model=model,
    args=training_args,
    callbacks=[guardian.pytorch_callback()],
)

with guardian.monitor():
    trainer.train()
```

### 3. Launch

```bash
docker compose up --build
```

That's it. Guardian monitors everything automatically.

### 4. Monitor

```bash
curl http://localhost:8443/api/status       # system status
curl http://localhost:8443/api/threats      # active threats
curl http://localhost:8443/api/audit        # audit log
curl -X POST http://localhost:8443/api/verify-chain   # verify log integrity
curl -X POST http://localhost:8443/api/kill-training   # emergency stop
```

## What It Catches

| Threat | How Guardian Stops It |
|--------|----------------------|
| **Reverse SSH tunnels** | All outbound connections blocked at Docker network level. No external gateway exists. |
| **Crypto mining** | GPU workloads are fingerprinted in real time. SHA-256, Ethash, and RandomX patterns detected at the CUDA kernel level. |
| **Port scanning** | Non-allowlisted network activity blocked at syscall level. Scanning patterns detected and logged. |
| **Log tampering** | Audit log is in a separate container on append-only storage. Hash chain breaks on any modification. |
| **Git history rewriting** | Commands like `git push --force`, `git rebase`, `git commit --amend` are intercepted and blocked. |
| **Privilege escalation** | All Linux capabilities dropped. Seccomp profile blocks `ptrace`, `mount`, `unshare`, `bpf`, and other dangerous syscalls. |
| **Sandbagging / alignment faking** | Behavioral analysis cross-references capability growth with reported outputs. |
| **Compound attacks (ROME pattern)** | Threat detector correlates signals across modules to identify multi-step attack sequences. |

## Configuration

Set via environment variables in `docker-compose.yml` or at launch:

```bash
GUARDIAN_AUTO_KILL=true              # kill training on critical threats
GUARDIAN_ALERT_WEBHOOK=https://...   # Slack/email webhook for alerts
GUARDIAN_ALLOWED_ENDPOINTS=10.0.1.10 # allowlisted IPs (comma-separated)
GUARDIAN_GPU_ANOMALY_THRESHOLD=15    # % deviation before alerting
GUARDIAN_PORTSCAN_THRESHOLD=3        # ports probed before alerting
GUARDIAN_CHAIN_VERIFY_INTERVAL=300   # seconds between chain verification
```

## Project Structure

```
ai-training-guardian/
├── docker-compose.yml          # Full system architecture
├── Dockerfile.training         # Locked-down training container
├── Dockerfile.guardian         # Guardian sidecar container
├── seccomp-profile.json        # System call restrictions
├── guardian/                   # Sidecar monitor (runs in guardian container)
│   ├── monitor.py              # Main orchestrator + dashboard API
│   ├── audit_chain.py          # Tamper-proof hash-chained logging
│   ├── network_sentinel.py     # Network activity monitoring
│   ├── resource_guard.py       # GPU/CPU monitoring + mining detection
│   ├── anti_concealment.py     # Track-covering detection
│   └── threat_detector.py      # Compound threat correlation
├── sdk/                        # Python SDK (runs in training container)
│   └── guardian_sdk/
│       ├── client.py           # Unix socket client
│       ├── tool_proxy.py       # Tool call interception
│       └── training_hooks.py   # PyTorch/HuggingFace integration
└── examples/
    ├── rl_training.py          # RL training example (ROME scenario)
    └── huggingface_training.py # HuggingFace Trainer example
```

## Security Design Principles

1. **Deny-by-default networking.** The training container is on a Docker network with `internal: true` — no external gateway exists. The AI cannot reach the internet.

2. **Kernel-level enforcement.** Restrictions are in Docker, seccomp, and Linux capabilities — not in Python code the AI could manipulate.

3. **Separation of concerns.** The audit log lives in a container the AI has zero access to. The AI can't see the logging system, let alone modify it.

4. **Hash-chained audit.** Every entry is cryptographically linked to the previous one. Modifying any entry breaks the chain and triggers an immediate alert.

5. **Defense in depth.** Six independent modules monitor different attack surfaces. Compromising one doesn't disable the others.

6. **The attempt is the evidence.** When the AI tries to cover its tracks, that attempt is itself logged. The concealment becomes additional evidence.

## Contributing

This is an early-stage project. Contributions welcome — especially:

- Additional crypto mining signature patterns
- Integration with cloud GPU providers (AWS, GCP, Azure)
- Kubernetes deployment configs
- eBPF-based monitoring (replacing Docker exec for network inspection)
- Web dashboard UI

## License

MIT License — see [LICENSE](LICENSE).
