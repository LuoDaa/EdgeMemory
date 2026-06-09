from __future__ import annotations

"""
从本地 SQL 库（表 Clean_Documents）读取清洗后的文本，写入 LanceDB 向量库。
可作为后台独立进程运行，与在线服务隔离。

用法（默认 sqlite 路径 artifacts/clean.db）：
    python src/jobs/ingest_sql.py
    python src/jobs/ingest_sql.py --db path/to/clean.db --reset
环境变量：
    LANCE_URI      覆盖向量库存放目录（默认 artifacts/lance_db）
    LANCE_TABLE    覆盖向量表名（默认 rag_chunks）
"""

import argparse
import sqlite3
import datetime
from pathlib import Path
from typing import List, Tuple

from src.rag.retriever import Retriever, DEFAULT_VECTOR_URI


def chunk_texts(raw_texts: List[str], max_chars: int = 800) -> Tuple[List[str], List[dict]]:
    chunks: List[str] = []
    metas: List[dict] = []
    buf = ""
    for text in raw_texts:
        t = (text or "").strip()
        if not t:
            continue
        if len(buf) + len(t) + 1 <= max_chars:
            buf += t + "\n"
        else:
            if buf.strip():
                chunks.append(buf.strip())
                metas.append({"pos": len(metas)})
            buf = t + "\n"
    if buf.strip():
        chunks.append(buf.strip())
        metas.append({"pos": len(metas)})
    return chunks, metas


def load_row_text(raw_text: str | None, source_path: str | None) -> List[str]:
    if raw_text and raw_text.strip():
        return [raw_text]
    if source_path:
        p = Path(source_path)
        if p.exists() and p.is_file():
            try:
                return [p.read_text(encoding="utf-8", errors="ignore")]
            except Exception:
                return []
    return []


def ingest(db_path: Path, reset: bool = False, max_chars: int = 800):
    if not db_path.exists():
        raise FileNotFoundError(f"数据库不存在: {db_path}")

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT doc_id, title, source_type, storage_type, source_path,
               raw_text, created_at, updated_at, tags
        FROM Clean_Documents
        """
    )
    rows = cursor.fetchall()
    conn.close()

    all_chunks: List[str] = []
    all_metas: List[dict] = []
    for row in rows:
        (
            doc_id,
            title,
            source_type,
            storage_type,
            source_path,
            raw_text,
            created_at,
            updated_at,
            tags,
        ) = row
        texts = load_row_text(raw_text, source_path)
        if not texts:
            continue
        chunks, metas = chunk_texts(texts, max_chars=max_chars)
        for m in metas:
            m.update(
                {
                    "doc_id": doc_id,
                    "title": title or "",
                    "source_type": source_type or "",
                    "source": source_path or title or "",
                    "tags": tags or "",
                    "created_at": created_at or "",
                    "updated_at": updated_at or "",
                    "storage_type": storage_type or "",
                }
            )
        all_chunks.extend(chunks)
        all_metas.extend(metas)

    if not all_chunks:
        print("[ingest_sql] 没有可写入的文本，退出。")
        return

    print(f"[ingest_sql] 待写入 chunk 数: {len(all_chunks)} (rows: {len(rows)})")
    retriever = Retriever(index_dir=DEFAULT_VECTOR_URI, reset_index=reset, emb_priority="background")
    success = retriever.build_index(all_chunks, metadatas=all_metas)
    if not success:
        print("[ingest_sql] Embedding failed, index not updated.")
        return
    retriever.save()
    print("[ingest_sql] 完成写入向量库。")


def main():
    parser = argparse.ArgumentParser(description="从 Clean_Documents 表写入向量库（独立进程运行）")
    parser.add_argument("--db", default="artifacts/clean.db", help="清洗后数据库路径 (sqlite)")
    parser.add_argument("--reset", action="store_true", help="重建向量表（删除后重建）")
    parser.add_argument("--max-chars", type=int, default=800, help="分块字符上限")
    args = parser.parse_args()

    ingest(Path(args.db), reset=args.reset, max_chars=args.max_chars)


if __name__ == "__main__":
    main()
