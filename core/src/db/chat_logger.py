from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import queue
from pathlib import Path
from typing import Any, Iterable, Optional


# 默认数据库路径（可通过环境变量覆盖）
DEFAULT_DB_PATH = Path(os.getenv("CHAT_DB_PATH", "artifacts/SQLite/chat.db"))


def _ensure_dir(path: Path) -> None:
    """确保数据库目录存在。"""
    path.parent.mkdir(parents=True, exist_ok=True)


def _connect(db_path: Path) -> sqlite3.Connection:
    """建立 SQLite 连接并设置常用参数。"""
    _ensure_dir(db_path)
    conn = sqlite3.connect(str(db_path), timeout=30, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def _json_dumps(value: Any) -> str | None:
    """序列化为 JSON 字符串，失败返回 None。"""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return None


def init_chat_table(db_path: Path | None = None) -> None:
    """
    创建 chat_messages 表及索引（若不存在）。
    """
    path = Path(db_path or DEFAULT_DB_PATH)
    with _connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user','assistant','system')),
                message_type TEXT DEFAULT 'text',
                content TEXT,
                attachment_doc_ids TEXT,
                ref_doc_ids TEXT,
                file_path TEXT,
                meta TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        # 常用查询：按会话/用户顺序拉取
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chat_session_id ON chat_messages(session_id, id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chat_user_id ON chat_messages(user_id, id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chat_session_time ON chat_messages(session_id, created_at);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chat_user_time ON chat_messages(user_id, created_at);")

        # 写回队列：用于将偏好/实体抽取/向量化等重任务彻底异步化
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS write_tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_type TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','running','done','failed')),
                priority INTEGER NOT NULL DEFAULT 10,
                attempts INTEGER NOT NULL DEFAULT 0,
                run_after_ts INTEGER NOT NULL DEFAULT 0,
                payload TEXT,
                last_error TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_write_tasks_status_pri ON write_tasks(status, priority, id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_write_tasks_run_after ON write_tasks(status, run_after_ts, id);")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS kv_store (
                key TEXT PRIMARY KEY,
                value TEXT,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        conn.commit()


def get_kv(key: str, *, db_path: Path | None = None) -> str | None:
    """读取 KV 字段。"""
    path = Path(db_path or DEFAULT_DB_PATH)
    _ensure_schema(path)
    try:
        with _connect(path) as conn:
            row = conn.execute("SELECT value FROM kv_store WHERE key=?;", (key,)).fetchone()
            return str(row[0]) if row and row[0] is not None else None
    except Exception:
        return None


def get_kv_int(key: str, *, default: int = 0, db_path: Path | None = None) -> int:
    """读取 KV 并转换为 int。"""
    raw = get_kv(key, db_path=db_path)
    if raw is None:
        return int(default)
    try:
        return int(str(raw).strip())
    except Exception:
        return int(default)


def set_kv(key: str, value: str, *, db_path: Path | None = None) -> bool:
    """写入 KV 字段。"""
    path = Path(db_path or DEFAULT_DB_PATH)
    _ensure_schema(path)
    try:
        with _connect(path) as conn:
            conn.execute(
                """
                INSERT INTO kv_store(key, value, updated_at)
                VALUES(?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=CURRENT_TIMESTAMP;
                """,
                (key, value),
            )
            conn.commit()
        return True
    except Exception:
        return False


def bump_kv_int(key: str, *, delta: int = 1, db_path: Path | None = None) -> int:
    """对 KV 做原子递增并返回新值。"""
    path = Path(db_path or DEFAULT_DB_PATH)
    _ensure_schema(path)
    try:
        with _connect(path) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute("SELECT value FROM kv_store WHERE key=?;", (key,)).fetchone()
            cur = 0
            if row and row[0] is not None:
                try:
                    cur = int(str(row[0]).strip())
                except Exception:
                    cur = 0
            nxt = cur + int(delta)
            conn.execute(
                """
                INSERT INTO kv_store(key, value, updated_at)
                VALUES(?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=CURRENT_TIMESTAMP;
                """,
                (key, str(nxt)),
            )
            conn.execute("COMMIT;")
            return nxt
    except Exception:
        return get_kv_int(key, default=0, db_path=path)


def _parse_bool(value: str | None, default: bool) -> bool:
    """解析布尔型配置。"""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _now_ts() -> int:
    """返回当前时间戳（秒）。"""
    return int(time.time())


_SCHEMA_LOCK = threading.Lock()
_SCHEMA_READY = False


def _ensure_schema(db_path: Path) -> None:
    """确保数据库 schema 已初始化。"""
    global _SCHEMA_READY
    if _SCHEMA_READY:
        return
    with _SCHEMA_LOCK:
        if _SCHEMA_READY:
            return
        init_chat_table(db_path)
        _SCHEMA_READY = True


class _DbWriteItem:
    """异步写入队列项。"""
    __slots__ = ("kind", "data")

    def __init__(self, kind: str, data: dict) -> None:
        self.kind = kind
        self.data = data


class _ChatDbWriter(threading.Thread):
    """异步写入线程，批量落库。"""
    def __init__(self, db_path: Path) -> None:
        super().__init__(daemon=True, name="chat_db_writer")
        self.db_path = db_path
        self.queue: "queue.Queue[_DbWriteItem]" = queue.Queue(
            maxsize=int(os.getenv("CHAT_DB_QUEUE_MAX", "2000") or 2000)
        )
        self.flush_interval_s = float(os.getenv("CHAT_DB_FLUSH_INTERVAL_S", "1.0") or 1.0)
        self.max_batch = int(os.getenv("CHAT_DB_FLUSH_BATCH", "200") or 200)
        self._stop = threading.Event()

    def stop(self) -> None:
        """触发线程停止。"""
        self._stop.set()

    def put_nowait(self, item: _DbWriteItem) -> bool:
        """尝试非阻塞入队。"""
        try:
            self.queue.put_nowait(item)
            return True
        except Exception:
            return False

    def _drain(self) -> list[_DbWriteItem]:
        """批量拉取待写入项。"""
        items: list[_DbWriteItem] = []
        deadline = time.time() + self.flush_interval_s
        while len(items) < self.max_batch:
            timeout = max(0.0, deadline - time.time())
            if timeout == 0 and items:
                break
            try:
                item = self.queue.get(timeout=timeout if items else self.flush_interval_s)
            except Exception:
                break
            items.append(item)
        return items

    def run(self) -> None:  # pragma: no cover
        _ensure_schema(self.db_path)
        conn: Optional[sqlite3.Connection] = None
        while not self._stop.is_set():
            items = self._drain()
            if not items:
                continue
            try:
                if conn is None:
                    conn = _connect(self.db_path)
                msgs = [it.data for it in items if it.kind == "chat_message"]
                tasks = [it.data for it in items if it.kind == "write_task"]
                conn.execute("BEGIN;")
                if msgs:
                    conn.executemany(
                        """
                        INSERT INTO chat_messages (session_id, user_id, role, message_type, content, attachment_doc_ids, ref_doc_ids, file_path, meta)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        [
                            (
                                m.get("session_id") or "default",
                                m.get("user_id") or "anonymous",
                                m.get("role"),
                                m.get("message_type") or "text",
                                m.get("content"),
                                m.get("attachment_doc_ids"),
                                m.get("ref_doc_ids"),
                                m.get("file_path"),
                                m.get("meta"),
                            )
                            for m in msgs
                        ],
                    )
                if tasks:
                    conn.executemany(
                        """
                        INSERT INTO write_tasks (task_type, status, priority, attempts, run_after_ts, payload, last_error, updated_at)
                        VALUES (?, 'pending', ?, 0, ?, ?, NULL, CURRENT_TIMESTAMP);
                        """,
                        [
                            (
                                t.get("task_type"),
                                int(t.get("priority") or 10),
                                int(t.get("run_after_ts") or 0),
                                t.get("payload"),
                            )
                            for t in tasks
                        ],
                    )
                conn.execute("COMMIT;")
            except Exception:
                try:
                    if conn is not None:
                        conn.execute("ROLLBACK;")
                except Exception:
                    pass
                try:
                    if conn is not None:
                        conn.close()
                except Exception:
                    pass
                conn = None
                time.sleep(0.5)


_WRITER: Optional[_ChatDbWriter] = None


def _get_writer(db_path: Path) -> Optional[_ChatDbWriter]:
    """获取或创建异步写入线程。"""
    global _WRITER
    enabled = _parse_bool(os.getenv("CHAT_DB_ASYNC", "true"), True)
    if not enabled:
        return None
    if _WRITER is None:
        _ensure_schema(db_path)
        _WRITER = _ChatDbWriter(db_path)
        _WRITER.start()
    return _WRITER


def enqueue_write_task(
    task_type: str,
    payload: dict,
    *,
    priority: int = 10,
    run_after_ts: int = 0,
    db_path: Path | None = None,
) -> bool:
    """
    写回队列（用于重任务异步化）。队列满时会直接跳过，避免阻塞对话主链路。
    """
    path = Path(db_path or DEFAULT_DB_PATH)
    _ensure_schema(path)
    max_pending = int(os.getenv("WRITE_TASK_MAX_PENDING", "2000") or 2000)
    try:
        with _connect(path) as conn:
            row = conn.execute("SELECT COUNT(1) FROM write_tasks WHERE status='pending';").fetchone()
            pending = int(row[0] if row else 0)
            if max_pending > 0 and pending >= max_pending:
                return False
    except Exception:
        # 统计失败不阻塞
        pass

    writer = _get_writer(path)
    item = _DbWriteItem(
        "write_task",
        {
            "task_type": str(task_type),
            "priority": int(priority),
            "run_after_ts": int(run_after_ts),
            "payload": _json_dumps(payload) or "{}",
        },
    )
    if writer and writer.put_nowait(item):
        return True

    try:
        with _connect(path) as conn:
            conn.execute(
                """
                INSERT INTO write_tasks (task_type, status, priority, attempts, run_after_ts, payload, last_error, updated_at)
                VALUES (?, 'pending', ?, 0, ?, ?, NULL, CURRENT_TIMESTAMP);
                """,
                (str(task_type), int(priority), int(run_after_ts), _json_dumps(payload) or "{}"),
            )
            conn.commit()
        return True
    except Exception:
        return False


def log_message(
    session_id: str,
    user_id: str,
    role: str,
    content: str | None = None,
    *,
    message_type: str = "text",
    attachment_doc_ids: Iterable[str] | str | None = None,
    ref_doc_ids: Iterable[str] | str | None = None,
    file_path: str | None = None,
    meta: dict | str | None = None,
    db_path: Path | None = None,
) -> None:
    """
    写入一条聊天记录。所有可选字段均可为空。
    """
    path = Path(db_path or DEFAULT_DB_PATH)
    _ensure_schema(path)

    attachment_json = _json_dumps(list(attachment_doc_ids) if attachment_doc_ids and not isinstance(attachment_doc_ids, str) else attachment_doc_ids)
    ref_json = _json_dumps(list(ref_doc_ids) if ref_doc_ids and not isinstance(ref_doc_ids, str) else ref_doc_ids)
    meta_json = _json_dumps(meta)

    writer = _get_writer(path)
    item = _DbWriteItem(
        "chat_message",
        {
            "session_id": session_id,
            "user_id": user_id,
            "role": role,
            "message_type": message_type,
            "content": content,
            "attachment_doc_ids": attachment_json,
            "ref_doc_ids": ref_json,
            "file_path": file_path,
            "meta": meta_json,
        },
    )
    if writer and writer.put_nowait(item):
        return

    # 队列满/异步关闭：同步落库（兜底）
    with _connect(path) as conn:
        conn.execute(
            """
            INSERT INTO chat_messages (session_id, user_id, role, message_type, content, attachment_doc_ids, ref_doc_ids, file_path, meta)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                session_id or "default",
                user_id or "anonymous",
                role,
                message_type or "text",
                content,
                attachment_json,
                ref_json,
                file_path,
                meta_json,
            ),
        )
        conn.commit()


# 初始化一次（幂等）
init_chat_table()
