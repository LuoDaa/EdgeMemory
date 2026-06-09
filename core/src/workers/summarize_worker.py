"""
对话总结 worker：
- 查询 artifacts/SQLite/chat.db，按 session_id/user_id 抽取最新未总结的多轮对话，生成用户画像/偏好等记忆块
- 将记忆块写入向量库（LanceDB），source_type=memory，供 RAG 检索
- 在 chat_summaries 表记录已处理的 last_message_id，避免重复摘要

用法：
    python src/workers/summarize_worker.py          # 循环运行
    python src/workers/summarize_worker.py --once   # 处理一轮后退出
"""

import argparse
import hashlib
import sqlite3
import sys
import time
import os
import re
from pathlib import Path
from typing import List, Tuple

try:
    from src.utils.app_paths import get_app_root, get_src_root
except Exception:
    def _find_repo_root(start: Path) -> Path:
        cursor = start.parent if start.is_file() else start
        for parent in [cursor, *cursor.parents]:
            if (parent / "edge_agent.yaml").exists():
                return parent
            if (parent / "core" / "src").exists():
                return parent
            if (parent / "apps").exists() and (parent / "src").exists():
                return parent
        return cursor

    def get_app_root() -> Path:
        return _find_repo_root(Path(__file__).resolve())

    def get_src_root(root: Path) -> Path:
        if (root / "core" / "src").exists():
            return root / "core"
        if (root / "src").exists():
            return root
        return root

PROJECT_ROOT = get_app_root()
SRC_ROOT = get_src_root(PROJECT_ROOT)
for p in (PROJECT_ROOT, SRC_ROOT):
    if str(p) not in sys.path:
        sys.path.append(str(p))

# 本 worker 默认使用 CPU，避免与主服务争抢 GPU；如需使用 GPU 可设置 LOCAL_LLM_DEVICE=cuda
os.environ.setdefault("LOCAL_LLM_DEVICE", "cpu")
# 默认使用模型 Qwen3-VL-4B-Instruct，若已下载其他模型可通过环境变量覆盖
os.environ.setdefault("LOCAL_LLM_MODEL", "Qwen3-VL-4B-Instruct")

from src.rag.retriever import Retriever
from src.llm.local_llm import get_base_llm
from src.utils.resource_guard import load_settings, resources_ok

CHAT_DB = PROJECT_ROOT / "artifacts" / "SQLite" / "chat.db"
MAX_MSG_PER_SESSION = 12  # 单个会话一次最多处理的消息数
PROFILE_DOC_PREFIX = "profile-"
PROFILE_TAG = "profile_current"


def ensure_tables(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_summaries (
            session_id TEXT PRIMARY KEY,
            user_id TEXT,
            last_message_id INTEGER,
            doc_id TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    conn.commit()


def fetch_sessions(conn: sqlite3.Connection) -> List[Tuple[str, str, int]]:
    """
    返回 (session_id, user_id, max_id) 列表。
    """
    rows = conn.execute(
        "SELECT session_id, user_id, MAX(id) as max_id FROM chat_messages GROUP BY session_id, user_id"
    ).fetchall()
    return [(r[0], r[1], r[2]) for r in rows]


def fetch_last_processed(conn: sqlite3.Connection, session_id: str) -> Tuple[int, str]:
    row = conn.execute(
        "SELECT last_message_id, doc_id FROM chat_summaries WHERE session_id = ?", (session_id,)
    ).fetchone()
    if not row:
        return 0, ""
    last_id = int(row[0] or 0)
    doc_id = row[1] or ""
    return last_id, doc_id


def fetch_messages(conn: sqlite3.Connection, session_id: str, after_id: int, limit: int) -> List[Tuple[int, str, str]]:
    rows = conn.execute(
        "SELECT id, role, content FROM chat_messages WHERE session_id = ? AND id > ? ORDER BY id ASC LIMIT ?",
        (session_id, after_id, limit),
    ).fetchall()
    return [(r[0], r[1], r[2]) for r in rows]


def _profile_doc_id(user_id: str) -> str:
    raw = (user_id or "").strip()
    safe = re.sub(r"\s+", "_", raw) if raw else "未知"
    return f"{PROFILE_DOC_PREFIX}{safe}"


def load_profile_text(retriever: Retriever, user_id: str) -> str:
    doc_id = _profile_doc_id(user_id)
    rows = retriever.store.list_rows(columns=["doc_id", "text", "pos"])
    if not rows:
        return ""
    filtered = [r for r in rows if r.get("doc_id") == doc_id]
    if not filtered:
        return ""
    filtered.sort(key=lambda r: int(r.get("pos") or 0))
    parts = [str(r.get("text") or "").strip() for r in filtered if str(r.get("text") or "").strip()]
    return "\n".join(parts).strip()


def summarize_messages(pairs: List[Tuple[int, str, str]], session_id: str, user_id: str, prev_profile: str) -> str:
    """
    用基础模型更新滚动画像：偏好/关系/长期要点。
    """
    if not pairs:
        return prev_profile.strip()
    convo = "\n".join([f"{r}: {c}" for _, r, c in pairs])
    profile_block = prev_profile.strip() or "（空）"
    prompt = (
        "你是对话记忆摘要助手，请基于【已有画像】和【新对话】生成【更新后的用户画像】。\n"
        "要求：\n"
        "1) 保留仍然有效的信息；新对话与旧信息冲突时以新对话为准。\n"
        "2) 输出条目化，不要闲聊；可包含：偏好/禁忌、重要人际关系、长期计划/习惯、关键信息。\n"
        "3) 如果新对话没有新增信息，原样返回已有画像。\n"
        f"【已有画像】\n{profile_block}\n\n"
        f"【新对话】\n{convo}\n\n"
        "请输出更新后的画像："
    )
    llm = get_base_llm()
    summary = llm.generate_from_text(
        prompt,
        task="summarize",
        priority="background",
        caller="summarize_worker",
    )
    if not (summary or "").strip():
        summary = llm.generate_from_text(
            f"请合并已有画像与新对话，输出更新后的用户画像：\n已有画像：{profile_block}\n新对话：{convo}",
            task="summarize",
            priority="background",
            caller="summarize_worker",
        )
    summary = (summary or "").strip()
    if not summary:
        return prev_profile.strip()
    # 简单质量过滤：过短或含无效提示时回落旧画像
    if len(summary) < 20:
        return prev_profile.strip()
    noisy = [
        "无法获取",
        "没有能力",
        "请提供",
        "查询结果",
        "未提供",
        "不确定",
        "无法确定",
        "无相关",
    ]
    if any(p in summary for p in noisy):
        return prev_profile.strip()
    return summary


def write_profile_to_vector(retriever: Retriever, text: str, user_id: str) -> str:
    """
    将滚动画像写入向量库（单一 doc_id 覆写），返回 doc_id。
    """
    if not text.strip():
        return ""
    doc_id = _profile_doc_id(user_id)
    title = f"profile:{user_id}"
    chunks = [text]
    embeddings = retriever._embed_texts(chunks)
    if embeddings.size == 0 or embeddings.shape[0] != len(chunks):
        print("[summarize_worker] Embedding failed, skip profile write.")
        return ""
    chunk_hash = hashlib.sha256((text or "").strip().encode("utf-8")).hexdigest()
    payloads = [
        {
            "text": text,
            "source": title,
            "doc_id": doc_id,
            "source_type": "memory",
            "tags": PROFILE_TAG,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "title": title,
            "pos": 0,
            "chunk_hash": chunk_hash,
        }
    ]
    retriever.store.delete_by_doc_id(doc_id)
    retriever.store.add_embeddings(embeddings.tolist(), payloads)
    retriever.save()
    return doc_id


def process_once(conn: sqlite3.Connection) -> bool:
    """
    处理一轮，返回是否有任务被处理。
    """
    sessions = fetch_sessions(conn)
    did_work = False
    retriever = Retriever(index_dir="artifacts/lance_db", emb_priority="background")
    for session_id, user_id, max_id in sessions:
        last_done, last_doc_id = fetch_last_processed(conn, session_id)
        if max_id is None or max_id <= last_done:
            continue
        pairs = fetch_messages(conn, session_id, after_id=last_done, limit=MAX_MSG_PER_SESSION)
        if not pairs:
            continue
        prev_profile = load_profile_text(retriever, user_id)
        summary = summarize_messages(pairs, session_id, user_id, prev_profile)
        if not summary:
            continue
        last_id = pairs[-1][0]
        profile_doc_id = _profile_doc_id(user_id)
        if last_doc_id and last_doc_id != profile_doc_id:
            retriever.store.delete_by_doc_id(last_doc_id)
        doc_id = write_profile_to_vector(retriever, summary, user_id)
        if not doc_id:
            print(f"[summarize_worker] session {session_id} skipped: embedding failed")
            continue
        conn.execute(
            """
            INSERT INTO chat_summaries (session_id, user_id, last_message_id, doc_id, created_at)
            VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(session_id) DO UPDATE SET last_message_id=excluded.last_message_id, doc_id=excluded.doc_id, created_at=CURRENT_TIMESTAMP;
            """,
            (session_id, user_id, last_id, doc_id),
        )
        conn.commit()
        print(f"[summarize_worker] session {session_id} updated to {last_id}, doc_id={doc_id}")
        did_work = True
    return did_work


def main():
    parser = argparse.ArgumentParser(description="对话总结 worker")
    parser.add_argument("--once", action="store_true", help="执行一轮后退出")
    parser.add_argument("--idle-exit", type=int, default=60, help="空闲多久后退出，0 表示永不退出")
    parser.add_argument("--sleep-interval", type=int, default=3, help="空闲时两轮之间的休眠秒数")
    args = parser.parse_args()

    conn = sqlite3.connect(CHAT_DB, check_same_thread=False)
    ensure_tables(conn)

    idle = 0
    resource_cfg = load_settings("SUMMARIZE", default_sleep=max(1, args.sleep_interval))
    last_resource_log = 0.0
    try:
        while True:
            if not resources_ok(resource_cfg["cpu_max"], resource_cfg["gpu_max"], resource_cfg["guard"]):
                now = time.time()
                if now - last_resource_log > 30:
                    print("[summarize_worker] resources busy, waiting...")
                    last_resource_log = now
                time.sleep(resource_cfg["sleep"])
                idle += resource_cfg["sleep"]
                if args.idle_exit and idle >= args.idle_exit:
                    print(f"[summarize_worker] idle {idle}s, exit.")
                    break
                continue
            worked = process_once(conn)
            if args.once:
                break
            if worked:
                idle = 0
            else:
                time.sleep(args.sleep_interval)
                idle += args.sleep_interval
                if args.idle_exit and idle >= args.idle_exit:
                    print(f"[summarize_worker] idle {idle}s, exit.")
                    break
    finally:
        conn.close()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    main()
