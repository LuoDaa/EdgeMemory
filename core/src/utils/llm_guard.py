from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from typing import Iterator, Optional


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


LLM_MAX_CONCURRENCY = max(1, _env_int("LLM_MAX_CONCURRENCY", 1))
LLM_FG_SLOTS = max(1, _env_int("LLM_FG_SLOTS", 1))
LLM_BG_SLOTS = max(0, _env_int("LLM_BG_SLOTS", max(0, LLM_MAX_CONCURRENCY - LLM_FG_SLOTS)))
EMB_MAX_CONCURRENCY = max(1, _env_int("EDGE_AGENT_EMB_MAX_CONCURRENCY", _env_int("EMB_MAX_CONCURRENCY", 1)))

LLM_QUEUE_TIMEOUT = _env_float("LLM_QUEUE_TIMEOUT", 0.0)
LLM_BG_QUEUE_TIMEOUT = _env_float("LLM_BG_QUEUE_TIMEOUT", LLM_QUEUE_TIMEOUT)
EMB_QUEUE_TIMEOUT = _env_float("EDGE_AGENT_EMB_QUEUE_TIMEOUT", _env_float("EMB_QUEUE_TIMEOUT", 0.0))
EMB_BG_QUEUE_TIMEOUT = _env_float("EDGE_AGENT_EMB_BG_QUEUE_TIMEOUT", _env_float("EMB_BG_QUEUE_TIMEOUT", EMB_QUEUE_TIMEOUT))

_llm_fg_sem = threading.BoundedSemaphore(LLM_FG_SLOTS)
_llm_bg_sem = threading.BoundedSemaphore(max(1, LLM_BG_SLOTS))
_emb_sem = threading.BoundedSemaphore(EMB_MAX_CONCURRENCY)


def _acquire(sem: threading.Semaphore, timeout: Optional[float]) -> bool:
    if timeout is None or timeout <= 0:
        sem.acquire()
        return True
    return sem.acquire(timeout=timeout)


@contextmanager
def llm_guard(priority: str = "foreground", timeout: Optional[float] = None) -> Iterator[bool]:
    priority = str(priority or "foreground").lower()
    if priority == "background":
        if LLM_BG_SLOTS <= 0:
            yield False
            return
        sem = _llm_bg_sem
        if timeout is None:
            timeout = LLM_BG_QUEUE_TIMEOUT
    else:
        sem = _llm_fg_sem
        if timeout is None:
            timeout = LLM_QUEUE_TIMEOUT
    ok = _acquire(sem, timeout)
    try:
        yield ok
    finally:
        if ok:
            sem.release()


@contextmanager
def emb_guard(timeout: Optional[float] = None, *, priority: str = "foreground") -> Iterator[bool]:
    if timeout is None:
        timeout = EMB_BG_QUEUE_TIMEOUT if str(priority).lower() == "background" else EMB_QUEUE_TIMEOUT
    ok = _acquire(_emb_sem, timeout)
    try:
        yield ok
    finally:
        if ok:
            _emb_sem.release()
