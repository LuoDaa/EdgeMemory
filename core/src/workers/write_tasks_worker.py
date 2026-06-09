from __future__ import annotations

"""
写回 worker：从 chat.db 的 write_tasks 表中取任务，执行重计算/入库。

目标：
- 对话主链路不做 embedding / Kuzu 写入 / 向量写入等重任务
- 写回改为后台低优先级执行，避免卡 UI / 触发 8081/8080 抖动

用法：
  python src/workers/write_tasks_worker.py          # 循环处理
  python src/workers/write_tasks_worker.py --once   # 处理一轮后退出
"""

import argparse
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional

from src.utils.resource_guard import load_settings, wait_for_resources


try:
    from src.utils.app_paths import get_artifacts_root, get_app_root
except Exception:
    get_artifacts_root = None
    get_app_root = None


def _default_chat_db_path() -> Path:
    """
    打包 onedir 时，__file__ 往往位于 _internal\\src\\...，直接用 __file__ 推导会误指向 _internal\\artifacts。
    这里统一跟 server.py 一样用 get_app_root()/EDGE_AGENT_APP_ROOT 来确定真正的运行根目录。
    """
    env = os.getenv("CHAT_DB_PATH", "").strip()
    if env:
        return Path(env)
    if get_artifacts_root is not None and get_app_root is not None:
        root = get_app_root()
        return get_artifacts_root(root) / "SQLite" / "chat.db"
    # fallback：开发态
    project_root = Path(__file__).resolve().parent.parent.parent
    return project_root / "artifacts" / "SQLite" / "chat.db"


CHAT_DB_PATH = _default_chat_db_path()

TASK_BATCH = int(os.getenv("WRITE_TASK_BATCH", "8") or 8)
TASK_IDLE_SLEEP = float(os.getenv("WRITE_TASK_IDLE_SLEEP", "0.5") or 0.5)
TASK_MAX_ATTEMPTS = int(os.getenv("WRITE_TASK_MAX_ATTEMPTS", "6") or 6)
TASK_RETRY_BASE_S = float(os.getenv("WRITE_TASK_RETRY_BASE_S", "2.0") or 2.0)
TASK_RETRY_MAX_S = float(os.getenv("WRITE_TASK_RETRY_MAX_S", "60") or 60)


def _ensure_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _connect(db_path: Path) -> sqlite3.Connection:
    _ensure_dir(db_path)
    conn = sqlite3.connect(str(db_path), timeout=30, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def _claim_tasks(conn: sqlite3.Connection, now_ts: int, limit: int) -> list[dict[str, Any]]:
    """
    以较保守的方式 claim 任务：BEGIN IMMEDIATE + 逐条标记 running，避免并发抢占。
    """
    conn.execute("BEGIN IMMEDIATE;")
    rows = conn.execute(
        """
        SELECT id, task_type, payload, attempts
        FROM write_tasks
        WHERE status='pending' AND run_after_ts <= ?
        ORDER BY priority ASC, id ASC
        LIMIT ?;
        """,
        (now_ts, int(limit)),
    ).fetchall()
    ids = [int(r[0]) for r in rows]
    if ids:
        for task_id in ids:
            conn.execute(
                "UPDATE write_tasks SET status='running', attempts=attempts+1, updated_at=CURRENT_TIMESTAMP WHERE id=?;",
                (task_id,),
            )
    conn.execute("COMMIT;")
    tasks: list[dict[str, Any]] = []
    for task_id, task_type, payload, attempts in rows:
        tasks.append(
            {
                "id": int(task_id),
                "task_type": str(task_type),
                "payload": str(payload or "{}"),
                "attempts": int(attempts or 0) + 1,
            }
        )
    return tasks


def _mark_done(conn: sqlite3.Connection, task_id: int) -> None:
    conn.execute(
        "UPDATE write_tasks SET status='done', last_error=NULL, updated_at=CURRENT_TIMESTAMP WHERE id=?;",
        (int(task_id),),
    )
    conn.commit()


def _mark_retry(conn: sqlite3.Connection, task_id: int, attempts: int, err: str) -> None:
    delay = min(TASK_RETRY_MAX_S, TASK_RETRY_BASE_S * (2 ** max(0, attempts - 1)))
    run_after = int(time.time() + delay)
    conn.execute(
        """
        UPDATE write_tasks
        SET status='pending', run_after_ts=?, last_error=?, updated_at=CURRENT_TIMESTAMP
        WHERE id=?;
        """,
        (run_after, err[:4000], int(task_id)),
    )
    conn.commit()


def _mark_failed(conn: sqlite3.Connection, task_id: int, err: str) -> None:
    conn.execute(
        "UPDATE write_tasks SET status='failed', last_error=?, updated_at=CURRENT_TIMESTAMP WHERE id=?;",
        (err[:4000], int(task_id)),
    )
    conn.commit()


def _handle_memory_write(payload: dict[str, Any]) -> dict[str, Any]:
    from src.nodes.memory_write import memory_write_node

    state: dict[str, Any] = {
        "query": (payload.get("query") or "").strip(),
        "user_id": (payload.get("user_id") or "").strip() or "小智",
        "planner": payload.get("planner") or {},
        "subject_scope": payload.get("subject_scope"),
        "subject": payload.get("subject"),
        "subject_confidence": payload.get("subject_confidence"),
        "is_question": bool(payload.get("is_question") or False),
    }
    return memory_write_node(state) or {}


def _should_retry_memory_write(result: dict[str, Any]) -> bool:
    r = result.get("memory_write_result") if isinstance(result, dict) else None
    if not isinstance(r, dict):
        return False
    written = r.get("written") or []
    skipped = r.get("skipped") or []
    if written:
        return False
    if not isinstance(skipped, list):
        return False
    # 若全部是 persist_failed，很大概率是 embedding 服务抖动/资源忙，适合重试
    reasons = {str(item.get("reason") or "") for item in skipped if isinstance(item, dict)}
    return bool(reasons) and reasons.issubset({"persist_failed"})


def process_once(db_path: Path) -> bool:
    settings = load_settings("WRITE_TASK", default_guard=True, default_cpu=45.0, default_gpu=45.0, default_sleep=1.0)
    with _connect(db_path) as conn:
        # 恢复卡死的 running（例如进程崩溃后遗留）
        ttl_min = int(os.getenv("WRITE_TASK_RUNNING_TTL_MIN", "10") or 10)
        conn.execute(
            """
            UPDATE write_tasks
            SET status='pending', updated_at=CURRENT_TIMESTAMP
            WHERE status='running' AND updated_at < datetime('now', ?);
            """,
            (f"-{ttl_min} minutes",),
        )
        conn.commit()

        now_ts = int(time.time())
        tasks = _claim_tasks(conn, now_ts, TASK_BATCH)

    if not tasks:
        return False

    for task in tasks:
        task_id = int(task["id"])
        task_type = str(task["task_type"])
        attempts = int(task.get("attempts") or 1)
        raw_payload = str(task.get("payload") or "{}")
        did_memory_write = False
        try:
            payload = json.loads(raw_payload) if raw_payload else {}
            if not isinstance(payload, dict):
                payload = {}
        except Exception:
            payload = {}

        # 资源忙则让位（低优先级）
        wait_for_resources(**settings, max_wait=0.0)

        try:
            if task_type == "memory_write":
                result = _handle_memory_write(payload)
                if _should_retry_memory_write(result) and attempts < TASK_MAX_ATTEMPTS:
                    raise RuntimeError("memory_write persist_failed (likely embedding busy)")
                try:
                    r = result.get("memory_write_result") if isinstance(result, dict) else None
                    did_memory_write = bool((r.get("written") or []) if isinstance(r, dict) else False)
                    if isinstance(r, dict):
                        written_cnt = len(r.get("written") or [])
                        skipped_cnt = len(r.get("skipped") or [])
                        conflict_cnt = len(r.get("conflicts") or [])
                        if written_cnt or skipped_cnt or conflict_cnt:
                            print(
                                f"[write_tasks] memory_write written={written_cnt} skipped={skipped_cnt} conflicts={conflict_cnt}"
                            )
                except Exception:
                    did_memory_write = False
            else:
                raise RuntimeError(f"unknown task_type: {task_type}")

            with _connect(db_path) as conn2:
                _mark_done(conn2, task_id)
            if did_memory_write:
                try:
                    from src.db.chat_logger import bump_kv_int

                    bump_kv_int("memory_rev", db_path=db_path)
                except Exception:
                    pass
        except Exception as exc:
            err = str(exc)
            with _connect(db_path) as conn2:
                if attempts >= TASK_MAX_ATTEMPTS:
                    _mark_failed(conn2, task_id, err)
                else:
                    _mark_retry(conn2, task_id, attempts, err)

    return True


def run_loop(once: bool = False) -> None:
    db_path = CHAT_DB_PATH
    from src.db.chat_logger import init_chat_table

    init_chat_table(db_path)
    idle = 0
    while True:
        did = process_once(db_path)
        if did:
            idle = 0
            continue
        idle += 1
        if once:
            return
        time.sleep(TASK_IDLE_SLEEP)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    run_loop(once=bool(args.once))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
