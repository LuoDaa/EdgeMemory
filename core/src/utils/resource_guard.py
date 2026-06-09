from __future__ import annotations

import os
import subprocess
import time
from typing import Optional

from src.utils.subprocess_utils import run_hidden

def _parse_bool(val: str | None, default: bool = False) -> bool:
    if val is None:
        return default
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


def _limit_to_percent(value: float) -> float:
    if value <= 1.0:
        return value * 100.0
    return value


def _read_cpu_percent() -> Optional[float]:
    try:
        import psutil  # type: ignore
    except Exception:
        return None
    try:
        return float(psutil.cpu_percent(interval=0.1))
    except Exception:
        return None


def _read_gpu_percent() -> Optional[float]:
    try:
        proc = run_hidden(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    values: list[float] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            values.append(float(line))
        except Exception:
            continue
    if not values:
        return None
    return max(values)


def resources_ok(cpu_max: float, gpu_max: float, guard: bool = True) -> bool:
    if not guard:
        return True
    cpu = _read_cpu_percent()
    gpu = _read_gpu_percent()
    if cpu is not None and cpu > cpu_max:
        return False
    if gpu is not None and gpu > gpu_max:
        return False
    return True


def load_settings(
    prefix: str,
    *,
    default_guard: bool = True,
    default_cpu: float = 40.0,
    default_gpu: float = 40.0,
    default_sleep: float = 2.0,
) -> dict:
    guard = _parse_bool(os.getenv(f"{prefix}_RESOURCE_GUARD"), default_guard)
    cpu_max = _limit_to_percent(float(os.getenv(f"{prefix}_CPU_MAX", default_cpu)))
    gpu_max = _limit_to_percent(float(os.getenv(f"{prefix}_GPU_MAX", default_gpu)))
    sleep = float(os.getenv(f"{prefix}_RESOURCE_SLEEP", default_sleep))
    return {"guard": guard, "cpu_max": cpu_max, "gpu_max": gpu_max, "sleep": sleep}


def wait_for_resources(
    cpu_max: float,
    gpu_max: float,
    guard: bool = True,
    *,
    max_wait: float = 0.0,
    sleep: float = 1.0,
) -> bool:
    if not guard:
        return True
    start = time.time()
    while True:
        if resources_ok(cpu_max, gpu_max, guard=True):
            return True
        if max_wait > 0 and (time.time() - start) >= max_wait:
            return False
        time.sleep(sleep)
