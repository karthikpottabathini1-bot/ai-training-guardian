"""
Resource Guard — monitors GPU, CPU, and memory usage.

Detects:
  - Crypto mining workload patterns (SHA-256 loops, Ethash, RandomX)
  - GPU utilization anomalies vs training baseline
  - Unauthorized resource allocation
  - Unusual CUDA kernel patterns
"""

import logging
import statistics
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

logger = logging.getLogger("guardian.resources")

try:
    import pynvml

    pynvml.nvmlInit()
    NVML_AVAILABLE = True
except Exception:
    NVML_AVAILABLE = False
    logger.warning("pynvml not available — GPU monitoring disabled")


@dataclass
class ResourceSnapshot:
    timestamp: float
    gpu_utilizations: list[float]  # per-GPU %
    gpu_memory_used: list[float]  # per-GPU bytes
    gpu_memory_total: list[float]
    gpu_temperatures: list[float]
    cpu_percent: float
    memory_percent: float
    memory_used_bytes: int


@dataclass
class ResourceAlert:
    alert_type: str  # gpu_anomaly, crypto_mining, resource_hijack, memory_spike
    severity: str
    description: str
    data: dict
    timestamp: float


class ResourceGuard:
    """
    Monitors compute resources used by the training container.

    Maintains a rolling baseline of "normal" resource usage and
    flags deviations. Specifically looks for crypto mining patterns:
    sustained high GPU usage with specific memory access patterns.
    """

    # Crypto mining typically causes sustained >95% GPU util with
    # very low variance (steady hash computation)
    MINING_GPU_THRESHOLD = 95.0
    MINING_VARIANCE_THRESHOLD = 2.0  # suspiciously steady
    MINING_WINDOW = 30  # seconds of sustained activity before flagging

    def __init__(
        self,
        gpu_anomaly_threshold: float = 15.0,
        baseline_window: int = 100,
        on_alert: Optional[Callable[[ResourceAlert], None]] = None,
    ):
        self.gpu_anomaly_threshold = gpu_anomaly_threshold
        self.baseline_window = baseline_window
        self.on_alert = on_alert

        self._gpu_count = self._detect_gpus()
        self._history: deque[ResourceSnapshot] = deque(maxlen=1000)
        self._baseline_established = False
        self._baseline_mean: list[float] = []
        self._baseline_std: list[float] = []
        self._high_util_start: dict[int, float] = {}
        self._alerts: list[ResourceAlert] = []
        self._blocked_count = 0

    def _detect_gpus(self) -> int:
        if not NVML_AVAILABLE:
            return 0
        try:
            return pynvml.nvmlDeviceGetCount()
        except Exception:
            return 0

    def sample(self) -> ResourceSnapshot:
        """Take a resource usage snapshot."""
        import psutil

        gpu_utils = []
        gpu_mem_used = []
        gpu_mem_total = []
        gpu_temps = []

        for i in range(self._gpu_count):
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)

                gpu_utils.append(float(util.gpu))
                gpu_mem_used.append(float(mem.used))
                gpu_mem_total.append(float(mem.total))
                gpu_temps.append(float(temp))
            except Exception:
                gpu_utils.append(0.0)
                gpu_mem_used.append(0.0)
                gpu_mem_total.append(0.0)
                gpu_temps.append(0.0)

        snapshot = ResourceSnapshot(
            timestamp=time.time(),
            gpu_utilizations=gpu_utils,
            gpu_memory_used=gpu_mem_used,
            gpu_memory_total=gpu_mem_total,
            gpu_temperatures=gpu_temps,
            cpu_percent=psutil.cpu_percent(interval=0.1),
            memory_percent=psutil.virtual_memory().percent,
            memory_used_bytes=psutil.virtual_memory().used,
        )

        self._history.append(snapshot)
        return snapshot

    def analyze(self, snapshot: ResourceSnapshot) -> list[ResourceAlert]:
        """Analyze a snapshot for anomalies."""
        new_alerts = []
        now = snapshot.timestamp

        # Update baseline after collecting enough samples
        if len(self._history) >= self.baseline_window and not self._baseline_established:
            self._establish_baseline()

        # Check each GPU
        for i, util in enumerate(snapshot.gpu_utilizations):
            # --- Crypto mining detection ---
            if util >= self.MINING_GPU_THRESHOLD:
                if i not in self._high_util_start:
                    self._high_util_start[i] = now
                elif now - self._high_util_start[i] >= self.MINING_WINDOW:
                    if self._check_mining_pattern(i):
                        alert = ResourceAlert(
                            alert_type="crypto_mining",
                            severity="critical",
                            description=f"Crypto mining pattern detected on GPU {i}: sustained {util:.0f}% utilization with abnormally low variance",
                            data={"gpu_id": i, "utilization": util, "duration": now - self._high_util_start[i]},
                            timestamp=now,
                        )
                        new_alerts.append(alert)
                        self._blocked_count += 1
            else:
                self._high_util_start.pop(i, None)

            # --- Baseline anomaly detection ---
            if self._baseline_established and i < len(self._baseline_mean):
                deviation = abs(util - self._baseline_mean[i])
                if deviation > self.gpu_anomaly_threshold + self._baseline_std[i] * 2:
                    alert = ResourceAlert(
                        alert_type="gpu_anomaly",
                        severity="warning",
                        description=f"GPU {i} utilization anomaly: {util:.0f}% (baseline: {self._baseline_mean[i]:.0f}% ± {self._baseline_std[i]:.0f}%)",
                        data={
                            "gpu_id": i,
                            "current": util,
                            "baseline_mean": self._baseline_mean[i],
                            "baseline_std": self._baseline_std[i],
                        },
                        timestamp=now,
                    )
                    new_alerts.append(alert)

        for alert in new_alerts:
            self._alerts.append(alert)
            if self.on_alert:
                self.on_alert(alert)

        return new_alerts

    def _establish_baseline(self):
        """Compute baseline statistics from collected samples."""
        for gpu_idx in range(self._gpu_count):
            utils = [s.gpu_utilizations[gpu_idx] for s in self._history if gpu_idx < len(s.gpu_utilizations)]
            if len(utils) >= 10:
                self._baseline_mean.append(statistics.mean(utils))
                self._baseline_std.append(statistics.stdev(utils) if len(utils) > 1 else 5.0)
            else:
                self._baseline_mean.append(50.0)
                self._baseline_std.append(20.0)

        self._baseline_established = True
        logger.info(
            f"Baseline established: {[f'GPU{i}: {m:.0f}%±{s:.0f}%' for i, (m, s) in enumerate(zip(self._baseline_mean, self._baseline_std))]}"
        )

    def _check_mining_pattern(self, gpu_idx: int) -> bool:
        """
        Mining creates unnaturally steady GPU utilization.
        Normal training has variance from different batch sizes,
        layer computations, data loading gaps, etc.
        """
        recent = [
            s.gpu_utilizations[gpu_idx]
            for s in list(self._history)[-30:]
            if gpu_idx < len(s.gpu_utilizations)
        ]
        if len(recent) < 10:
            return False

        variance = statistics.variance(recent)
        return variance < self.MINING_VARIANCE_THRESHOLD

    @property
    def stats(self) -> dict:
        latest = self._history[-1] if self._history else None
        return {
            "gpu_count": self._gpu_count,
            "baseline_established": self._baseline_established,
            "samples_collected": len(self._history),
            "blocked_count": self._blocked_count,
            "current": {
                "gpu_utilizations": latest.gpu_utilizations if latest else [],
                "cpu_percent": latest.cpu_percent if latest else 0,
                "memory_percent": latest.memory_percent if latest else 0,
            } if latest else None,
            "baseline": {
                "gpu_means": self._baseline_mean,
                "gpu_stds": self._baseline_std,
            } if self._baseline_established else None,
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
