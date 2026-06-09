from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional


def _now() -> float:
    return time.time()


class JobStore:
    def __init__(self, db_path: str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _ensure_columns(self, conn: sqlite3.Connection) -> None:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(finetune_jobs)").fetchall()}
        if "attempts" not in cols:
            conn.execute("ALTER TABLE finetune_jobs ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0")
        if "max_attempts" not in cols:
            conn.execute("ALTER TABLE finetune_jobs ADD COLUMN max_attempts INTEGER NOT NULL DEFAULT 3")
        if "next_run_at" not in cols:
            conn.execute("ALTER TABLE finetune_jobs ADD COLUMN next_run_at REAL")
        default_max = int(os.getenv("FINETUNE_MAX_ATTEMPTS", "3"))
        conn.execute("UPDATE finetune_jobs SET attempts=0 WHERE attempts IS NULL")
        conn.execute("UPDATE finetune_jobs SET max_attempts=? WHERE max_attempts IS NULL", (default_max,))

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS finetune_jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    error TEXT,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    next_run_at REAL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_finetune_status ON finetune_jobs(status, created_at)"
            )
            self._ensure_columns(conn)

    def has_active_job(self) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT job_id FROM finetune_jobs WHERE status IN ('pending','running') LIMIT 1"
            ).fetchone()
            return row is not None

    def enqueue_job(self, payload: Dict[str, Any]) -> str:
        payload = payload or {}
        default_max = int(os.getenv("FINETUNE_MAX_ATTEMPTS", "3"))
        if "job_id" not in payload:
            payload["job_id"] = f"job-{int(_now())}"
        if "max_attempts" not in payload:
            payload["max_attempts"] = default_max
        payload_json = json.dumps(payload, ensure_ascii=False)
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT job_id FROM finetune_jobs WHERE job_id = ? LIMIT 1",
                    (payload["job_id"],),
                ).fetchone()
                if row:
                    return row[0]
                row = conn.execute(
                    "SELECT job_id FROM finetune_jobs WHERE status IN ('pending','running') ORDER BY created_at DESC LIMIT 1"
                ).fetchone()
                if row:
                    return row[0]
                job_id = payload["job_id"]
                attempts = int(payload.get("attempts") or 0)
                max_attempts = int(payload.get("max_attempts") or default_max)
                next_run_at = payload.get("next_run_at")
                now = _now()
                conn.execute(
                    """
                    INSERT INTO finetune_jobs(
                        job_id, status, created_at, updated_at, payload_json, error,
                        attempts, max_attempts, next_run_at
                    )
                    VALUES(?, 'pending', ?, ?, ?, NULL, ?, ?, ?)
                    """,
                    (job_id, now, now, payload_json, attempts, max_attempts, next_run_at),
                )
                return job_id

    def recover_stale_running(self, stale_seconds: int) -> int:
        if stale_seconds <= 0:
            return 0
        cutoff = _now() - stale_seconds
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE finetune_jobs
                SET status='pending', updated_at=?, error='stale recovery', next_run_at=NULL
                WHERE status='running' AND updated_at < ?
                """,
                (_now(), cutoff),
            )
            return cur.rowcount or 0

    def claim_next_job(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                while True:
                    row = conn.execute(
                        """
                        SELECT job_id, payload_json, attempts, max_attempts
                        FROM finetune_jobs
                        WHERE status='pending' AND (next_run_at IS NULL OR next_run_at <= ?)
                        ORDER BY created_at ASC
                        LIMIT 1
                        """,
                        (_now(),),
                    ).fetchone()
                    if not row:
                        conn.execute("COMMIT")
                        return None
                    job_id, payload_json, attempts, max_attempts = row
                    attempts = int(attempts or 0)
                    max_attempts = int(max_attempts or 0)
                    if max_attempts and attempts >= max_attempts:
                        conn.execute(
                            "UPDATE finetune_jobs SET status='failed', updated_at=?, error=? WHERE job_id=?",
                            (_now(), "max attempts exceeded", job_id),
                        )
                        continue
                    now = _now()
                    conn.execute(
                        "UPDATE finetune_jobs SET status='running', updated_at=?, attempts=?, next_run_at=NULL WHERE job_id=?",
                        (now, attempts + 1, job_id),
                    )
                    conn.execute("COMMIT")
                    payload = json.loads(payload_json or "{}")
                    return {
                        "job_id": job_id,
                        "payload": payload,
                        "attempts": attempts + 1,
                        "max_attempts": max_attempts or int(os.getenv("FINETUNE_MAX_ATTEMPTS", "3")),
                    }
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def update_status(
        self,
        job_id: str,
        status: str,
        error: str | None = None,
        next_run_at: float | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE finetune_jobs SET status=?, updated_at=?, error=?, next_run_at=? WHERE job_id=?",
                (status, _now(), error, next_run_at, job_id),
            )

    def touch(self, job_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE finetune_jobs SET updated_at=? WHERE job_id=?",
                (_now(), job_id),
            )
