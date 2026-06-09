from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except Exception:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except Exception:
        return default


@dataclass(frozen=True)
class WatchdogConfig:
    window_s: float
    threshold: int


_LOCK = threading.Lock()
_FAILURES: Deque[float] = deque(maxlen=200)
_LAST_REASON: str = ""
_LAST_RESTART: float = 0.0


def config() -> WatchdogConfig:
    window_s = _env_float("EMB_WATCHDOG_WINDOW_S", _env_float("EDGE_AGENT_EMB_WATCHDOG_WINDOW_S", 10.0))
    threshold = _env_int("EMB_WATCHDOG_THRESHOLD", _env_int("EDGE_AGENT_EMB_WATCHDOG_THRESHOLD", 3))
    if window_s <= 0:
        window_s = 10.0
    if threshold <= 0:
        threshold = 3
    return WatchdogConfig(window_s=window_s, threshold=threshold)


def record_failure(reason: str = "") -> None:
    """
    Record an embedding failure (HTTP 5xx/timeout/etc) for a restart watchdog.
    """
    global _LAST_REASON
    now = time.time()
    with _LOCK:
        _FAILURES.append(now)
        _LAST_REASON = (reason or "").strip()[:200]


def should_restart(now: Optional[float] = None) -> bool:
    cfg = config()
    now = time.time() if now is None else float(now)
    cutoff = now - cfg.window_s
    with _LOCK:
        # prune old entries
        while _FAILURES and _FAILURES[0] < cutoff:
            _FAILURES.popleft()
        return len(_FAILURES) >= cfg.threshold


def last_reason() -> str:
    with _LOCK:
        return _LAST_REASON


def reset() -> None:
    global _LAST_REASON
    with _LOCK:
        _FAILURES.clear()
        _LAST_REASON = ""


def mark_restarted() -> None:
    global _LAST_RESTART
    with _LOCK:
        _LAST_RESTART = time.time()


def in_cooldown(now: Optional[float] = None) -> bool:
    cooldown_s = _env_float("EMB_WATCHDOG_COOLDOWN_S", _env_float("EDGE_AGENT_EMB_WATCHDOG_COOLDOWN_S", 15.0))
    if cooldown_s <= 0:
        return False
    now = time.time() if now is None else float(now)
    with _LOCK:
        if _LAST_RESTART <= 0:
            return False
        return (now - _LAST_RESTART) < cooldown_s
