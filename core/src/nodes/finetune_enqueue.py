from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, Dict

from src.finetune.job_store import JobStore
from src.state import AgentState

from src.utils.app_paths import get_app_root

PROJECT_ROOT = get_app_root()
JOB_DB = os.getenv("FINETUNE_JOB_DB", str(PROJECT_ROOT / "data" / "finetune_jobs.sqlite"))
MAX_ATTEMPTS = int(os.getenv("FINETUNE_MAX_ATTEMPTS", "3"))


def finetune_enqueue_node(state: AgentState) -> Dict[str, Any]:
    """根据 gate 结果写入微调任务队列。"""
    if not state.get("finetune_should_run"):
        return {"finetune_job_id": "", "finetune_enqueued": False}
    payload = dict(state.get("finetune_payload") or {})
    if not payload.get("job_id"):
        payload["job_id"] = f"job-{uuid.uuid4().hex[:12]}"
    if "max_attempts" not in payload:
        payload["max_attempts"] = MAX_ATTEMPTS
    store = JobStore(JOB_DB)
    job_id = store.enqueue_job(payload)
    return {"finetune_job_id": job_id, "finetune_enqueued": True}
