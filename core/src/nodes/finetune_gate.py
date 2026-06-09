from __future__ import annotations

import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import yaml

from src.finetune.job_store import JobStore
from src.state import AgentState

from src.utils.app_paths import get_app_root, get_memory_proc_root

PROJECT_ROOT = get_app_root()
MEMORY_ROOT = get_memory_proc_root(PROJECT_ROOT)
CONFIG_PATH = MEMORY_ROOT / "configs" / "configs.yaml"
RABBIT_PATH = MEMORY_ROOT / "configs" / "Rabbitmq.yaml"

JOB_DB = os.getenv("FINETUNE_JOB_DB", str(PROJECT_ROOT / "data" / "finetune_jobs.sqlite"))
MIN_MB = float(os.getenv("FINETUNE_MIN_MB", "0.01"))
MIN_DAYS = float(os.getenv("FINETUNE_MIN_DAYS", "1"))
GATE_CACHE_TTL = int(os.getenv("FINETUNE_GATE_CACHE_TTL", "60"))

_CACHE: Dict[str, Any] = {"ts": 0.0, "payload": None}


def _load_yaml(path: Path) -> dict:
    """读取 YAML 配置，失败时返回空字典。"""
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def _dir_size_bytes(path: Path) -> int:
    """统计目录大小（字节）。"""
    total = 0
    if not path.exists():
        return 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except Exception:
                continue
    return total


def _parse_last_train(val: Any) -> datetime | None:
    """解析上次训练时间字符串。"""
    if not val:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        return datetime.fromisoformat(s)
    except Exception:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"):
            try:
                return datetime.strptime(s, fmt)
            except Exception:
                continue
    return None


def finetune_gate_node(state: AgentState) -> Dict[str, Any]:
    """判断是否满足触发微调任务的条件，并返回原因与载荷。"""
    if os.getenv("FINETUNE_ENABLE", "true").lower() in {"0", "false", "no", "off"}:
        return {"finetune_should_run": False, "finetune_reason": "disabled"}

    now = time.time()
    cached = _CACHE.get("payload")
    if cached and now - float(_CACHE.get("ts", 0)) < GATE_CACHE_TTL:
        if "finetune_payload" in cached:
            payload = dict(cached)
            finetune_payload = dict(payload.get("finetune_payload") or {})
            finetune_payload["user_id"] = state.get("user_id") or "小智"
            finetune_payload["thread_id"] = state.get("active_task_id") or ""
            payload["finetune_payload"] = finetune_payload
            return payload
        return cached

    cfg = _load_yaml(CONFIG_PATH)
    rb = _load_yaml(RABBIT_PATH)
    save_path = cfg.get("save_path")
    app_name = cfg.get("app_name")
    train_rel = cfg.get("train_data")
    if not (save_path and app_name and train_rel):
        payload = {"finetune_should_run": False, "finetune_reason": "missing_config"}
        _CACHE.update(ts=now, payload=payload)
        return payload

    train_dir = Path(save_path) / app_name / Path(train_rel)
    size_mb = _dir_size_bytes(train_dir) / (1024 * 1024)
    last_train = _parse_last_train(rb.get("last_train_time"))
    days_since = None
    if last_train:
        days_since = (datetime.now() - last_train).total_seconds() / 86400.0

    store = JobStore(JOB_DB)
    if store.has_active_job():
        payload = {
            "finetune_should_run": False,
            "finetune_reason": "job_active",
        }
        _CACHE.update(ts=now, payload=payload)
        return payload

    size_ok = size_mb >= MIN_MB
    time_ok = (days_since is None) or (days_since >= MIN_DAYS)
    should = bool(size_ok and time_ok)
    reason = "ok" if should else "size_or_time_not_met"

    payload = {
        "finetune_should_run": should,
        "finetune_reason": reason,
        "finetune_payload": {
            "user_id": state.get("user_id") or "小智",
            "thread_id": state.get("active_task_id") or "",
            "train_dir": str(train_dir),
            "train_size_mb": round(size_mb, 3),
            "last_train_time": str(last_train) if last_train else "",
        },
    }
    _CACHE.update(ts=now, payload=payload)
    return payload
