from __future__ import annotations

import base64
import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)


def _now_ts() -> float:
    return time.time()


def _parse_ts(ts: str | None) -> float:
    if not ts:
        return _now_ts()
    try:
        cleaned = ts.replace("Z", "+00:00")
        return datetime.fromisoformat(cleaned).timestamp()
    except Exception:
        return _now_ts()


class SqliteSaver(BaseCheckpointSaver[int]):
    def __init__(
        self,
        path: str,
        *,
        ttl_days: int = 30,
        max_threads: int = 0,
    ) -> None:
        super().__init__()
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = max(0, int(ttl_days)) * 86400
        self.max_threads = max(0, int(max_threads))
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_db()

    def _init_db(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    checkpoint BLOB NOT NULL,
                    metadata BLOB NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_checkpoints_thread_ts ON checkpoints(thread_id, checkpoint_ns, created_at)"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS writes (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    channel TEXT NOT NULL,
                    value BLOB NOT NULL,
                    task_path TEXT,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_writes_thread_ckpt ON writes(thread_id, checkpoint_ns, checkpoint_id)"
            )

    def _checkpoint_ns(self, config: RunnableConfig) -> str:
        return config.get("configurable", {}).get("checkpoint_ns", "") or ""

    def _pack_typed(self, value: tuple[str, bytes]) -> bytes:
        type_name, data = value
        payload = {
            "t": str(type_name),
            "v": base64.b64encode(data).decode("ascii"),
        }
        return json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")

    def _unpack_typed(self, blob: Any) -> tuple[str, bytes]:
        if isinstance(blob, tuple) and len(blob) == 2:
            type_name, data = blob
            if isinstance(type_name, str) and isinstance(data, (bytes, bytearray, memoryview)):
                return type_name, bytes(data)
        if isinstance(blob, memoryview):
            blob = blob.tobytes()
        if isinstance(blob, bytes):
            try:
                payload = json.loads(blob.decode("utf-8"))
                if isinstance(payload, dict) and "t" in payload and "v" in payload:
                    data = base64.b64decode(payload["v"])
                    return str(payload["t"]), data
            except Exception:
                pass
            for type_guess in ("msgpack", "pickle", "json"):
                try:
                    self.serde.loads_typed((type_guess, blob))
                except Exception:
                    continue
                return type_guess, blob
        raise ValueError("unsupported checkpoint blob format")

    def _prune_state(self, checkpoint: Checkpoint) -> Checkpoint:
        values = checkpoint.get("channel_values") or {}
        if not isinstance(values, dict):
            return checkpoint
        messages = values.get("messages")
        if isinstance(messages, list):
            try:
                import os

                window_size = int(os.getenv("MESSAGE_WINDOW_SIZE", "20"))
            except Exception:
                window_size = 20
            window = messages[-max(1, window_size) :] if messages else []
            values = dict(values)
            values["messages"] = window
            values["messages_window"] = window
            checkpoint = checkpoint.copy()
            checkpoint["channel_values"] = values
        return checkpoint

    def _cleanup(self) -> None:
        now = _now_ts()
        if self.ttl_seconds > 0:
            cutoff = now - self.ttl_seconds
            with self._conn:
                self._conn.execute(
                    "DELETE FROM writes WHERE created_at < ?",
                    (cutoff,),
                )
                self._conn.execute(
                    "DELETE FROM checkpoints WHERE created_at < ?",
                    (cutoff,),
                )
        if self.max_threads > 0:
            cur = self._conn.execute(
                """
                SELECT thread_id, MAX(created_at) AS last_ts
                FROM checkpoints
                GROUP BY thread_id
                ORDER BY last_ts DESC
                """
            )
            rows = cur.fetchall()
            keep = {r[0] for r in rows[: self.max_threads]}
            drop = [r[0] for r in rows if r[0] not in keep]
            for thread_id in drop:
                self.delete_thread(thread_id)

    def thread_exists(self, thread_id: str) -> bool:
        cur = self._conn.execute(
            "SELECT 1 FROM checkpoints WHERE thread_id = ? LIMIT 1",
            (thread_id,),
        )
        return cur.fetchone() is not None

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = self._checkpoint_ns(config)
        checkpoint_id = get_checkpoint_id(config)
        if checkpoint_id:
            row = self._conn.execute(
                """
                SELECT checkpoint_id, parent_checkpoint_id, checkpoint, metadata
                FROM checkpoints
                WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                """,
                (thread_id, checkpoint_ns, checkpoint_id),
            ).fetchone()
        else:
            row = self._conn.execute(
                """
                SELECT checkpoint_id, parent_checkpoint_id, checkpoint, metadata
                FROM checkpoints
                WHERE thread_id = ? AND checkpoint_ns = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (thread_id, checkpoint_ns),
            ).fetchone()
        if not row:
            return None
        ckpt_id, parent_id, ckpt_blob, meta_blob = row
        checkpoint = self.serde.loads_typed(self._unpack_typed(ckpt_blob))
        metadata = self.serde.loads_typed(self._unpack_typed(meta_blob))
        writes_rows = self._conn.execute(
            """
            SELECT task_id, idx, channel, value
            FROM writes
            WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
            ORDER BY idx ASC
            """,
            (thread_id, checkpoint_ns, ckpt_id),
        ).fetchall()
        pending_writes = [
            (task_id, channel, self.serde.loads_typed(self._unpack_typed(value)))
            for task_id, _idx, channel, value in writes_rows
        ]
        parent_config = (
            {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": parent_id,
                }
            }
            if parent_id
            else None
        )
        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": ckpt_id,
                }
            },
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent_config,
            pending_writes=pending_writes,
        )

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        if config is None:
            return iter(())
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = self._checkpoint_ns(config)
        before_id = get_checkpoint_id(before) if before else None
        rows = self._conn.execute(
            """
            SELECT checkpoint_id, parent_checkpoint_id, checkpoint, metadata
            FROM checkpoints
            WHERE thread_id = ? AND checkpoint_ns = ?
            ORDER BY created_at DESC
            """,
            (thread_id, checkpoint_ns),
        ).fetchall()
        remaining = limit if limit is not None else -1
        for ckpt_id, parent_id, ckpt_blob, meta_blob in rows:
            if before_id and ckpt_id >= before_id:
                continue
            metadata = self.serde.loads_typed(self._unpack_typed(meta_blob))
            if filter and not all(metadata.get(k) == v for k, v in filter.items()):
                continue
            checkpoint = self.serde.loads_typed(self._unpack_typed(ckpt_blob))
            yield CheckpointTuple(
                config={
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": ckpt_id,
                    }
                },
                checkpoint=checkpoint,
                metadata=metadata,
                parent_config=(
                    {
                        "configurable": {
                            "thread_id": thread_id,
                            "checkpoint_ns": checkpoint_ns,
                            "checkpoint_id": parent_id,
                        }
                    }
                    if parent_id
                    else None
                ),
                pending_writes=None,
            )
            if remaining > 0:
                remaining -= 1
                if remaining == 0:
                    break

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = self._checkpoint_ns(config)
        parent_id = config["configurable"].get("checkpoint_id")
        pruned = self._prune_state(checkpoint.copy())
        ckpt_blob = self._pack_typed(self.serde.dumps_typed(pruned))
        meta_blob = self._pack_typed(self.serde.dumps_typed(get_checkpoint_metadata(config, metadata)))
        created_at = _parse_ts(pruned.get("ts"))
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO checkpoints(
                        thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                        checkpoint, metadata, created_at
                    ) VALUES(?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        thread_id,
                        checkpoint_ns,
                        pruned["id"],
                        parent_id,
                        ckpt_blob,
                        meta_blob,
                        created_at,
                    ),
                )
                self._cleanup()
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": pruned["id"],
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: list[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = self._checkpoint_ns(config)
        checkpoint_id = config["configurable"]["checkpoint_id"]
        now = _now_ts()
        with self._lock:
            with self._conn:
                for idx, (channel, value) in enumerate(writes):
                    write_idx = WRITES_IDX_MAP.get(channel, idx)
                    blob = self._pack_typed(self.serde.dumps_typed(value))
                    self._conn.execute(
                        """
                        INSERT OR IGNORE INTO writes(
                            thread_id, checkpoint_ns, checkpoint_id,
                            task_id, idx, channel, value, task_path, created_at
                        ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            thread_id,
                            checkpoint_ns,
                            checkpoint_id,
                            task_id,
                            write_idx,
                            channel,
                            blob,
                            task_path,
                            now,
                        ),
                    )

    def delete_thread(self, thread_id: str) -> None:
        with self._lock:
            with self._conn:
                self._conn.execute("DELETE FROM writes WHERE thread_id = ?", (thread_id,))
                self._conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))

    def list_threads(self, *, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT thread_id, MAX(created_at) AS last_ts, COUNT(*) AS checkpoint_count
            FROM checkpoints
            GROUP BY thread_id
            ORDER BY last_ts DESC
            LIMIT ? OFFSET ?
            """,
            (max(1, int(limit)), max(0, int(offset))),
        ).fetchall()
        return [
            {"thread_id": thread_id, "last_ts": float(last_ts or 0), "checkpoint_count": int(count or 0)}
            for thread_id, last_ts, count in rows
        ]

    def list_checkpoints(
        self,
        thread_id: str,
        *,
        checkpoint_ns: str = "",
        limit: int = 20,
        before_id: str | None = None,
    ) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT checkpoint_id, parent_checkpoint_id, metadata, created_at
            FROM checkpoints
            WHERE thread_id = ? AND checkpoint_ns = ?
            ORDER BY created_at DESC
            """,
            (thread_id, checkpoint_ns or ""),
        ).fetchall()
        out: list[dict[str, Any]] = []
        remaining = max(1, int(limit)) if limit is not None else -1
        for ckpt_id, parent_id, meta_blob, created_at in rows:
            if before_id and ckpt_id >= before_id:
                continue
            try:
                metadata = self.serde.loads_typed(self._unpack_typed(meta_blob))
            except Exception:
                metadata = {}
            out.append(
                {
                    "checkpoint_id": ckpt_id,
                    "parent_checkpoint_id": parent_id,
                    "created_at": float(created_at or 0),
                    "metadata": metadata,
                }
            )
            if remaining > 0:
                remaining -= 1
                if remaining == 0:
                    break
        return out

    def get_checkpoint_state(
        self,
        thread_id: str,
        *,
        checkpoint_id: str | None = None,
        checkpoint_ns: str = "",
    ) -> dict[str, Any] | None:
        if checkpoint_id:
            row = self._conn.execute(
                """
                SELECT checkpoint_id, parent_checkpoint_id, checkpoint, metadata
                FROM checkpoints
                WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                """,
                (thread_id, checkpoint_ns or "", checkpoint_id),
            ).fetchone()
        else:
            row = self._conn.execute(
                """
                SELECT checkpoint_id, parent_checkpoint_id, checkpoint, metadata
                FROM checkpoints
                WHERE thread_id = ? AND checkpoint_ns = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (thread_id, checkpoint_ns or ""),
            ).fetchone()
        if not row:
            return None
        ckpt_id, parent_id, ckpt_blob, meta_blob = row
        checkpoint = self.serde.loads_typed(self._unpack_typed(ckpt_blob))
        metadata = self.serde.loads_typed(self._unpack_typed(meta_blob))
        return {
            "checkpoint_id": ckpt_id,
            "parent_checkpoint_id": parent_id,
            "checkpoint": checkpoint,
            "metadata": metadata,
        }
