from __future__ import annotations

"""
离线脚本：构建 LanceDB 向量索引。
支持：docx / pdf / txt / csv / xls / xlsx

用法（项目根目录）：
    .\\.venv\\Scripts\\activate
    python src/build_index.py data/          # 处理目录下所有支持的文件
    python src/build_index.py data/demo.docx # 处理单个文件
输出：LanceDB 位于 artifacts/lance_db（可通过 LANCE_URI 配置）
"""

import datetime
import sys
import uuid
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from docx import Document as DocxDocument
from pypdf import PdfReader

from src.rag.retriever import Retriever, DEFAULT_VECTOR_URI

# 向量库路径（LanceDB）
VECTOR_URI = DEFAULT_VECTOR_URI


# ------------------------- 解析与分块 ------------------------- #
def chunk_texts(raw_texts: List[str], source: str, title: str, max_chars: int = 500, overlap: int = 80) -> Tuple[List[str], List[dict]]:
    """
    将文本按长度切分并设置重叠，同时附带元数据（source/title/pos）。
    更小块 + 重叠可提升端侧检索精度。
    """
    chunks: List[str] = []
    metas: List[dict] = []
    for text in raw_texts:
        t = (text or "").strip()
        if not t:
            continue
        start = 0
        n = len(t)
        step = max_chars - overlap if max_chars > overlap else max_chars
        while start < n:
            end = min(n, start + max_chars)
            chunk = t[start:end].strip()
            if chunk:
                chunks.append(f"{title}\n{chunk}")
                metas.append({"source": source, "title": title, "pos": len(metas)})
            if end == n:
                break
            start += step
    return chunks, metas


def load_docx(path: Path) -> List[str]:
    """读取 docx 段落文本。"""
    doc = DocxDocument(path)
    return [p.text for p in doc.paragraphs if p.text and p.text.strip()]


def load_pdf(path: Path) -> List[str]:
    """读取 PDF 文本。"""
    reader = PdfReader(path)
    texts: List[str] = []
    for page in reader.pages:
        content = page.extract_text() or ""
        if content.strip():
            texts.append(content)
    return texts


def load_txt(path: Path) -> List[str]:
    """读取纯文本文件。"""
    return [path.read_text(encoding="utf-8", errors="ignore")]


def load_csv(path: Path) -> List[str]:
    """读取 CSV 并转换为文本。"""
    df = pd.read_csv(path)
    return [df.to_csv(index=False)]


def load_excel(path: Path) -> List[str]:
    """读取 Excel 全部 sheet 并转换为文本。"""
    frames = pd.read_excel(path, sheet_name=None)
    texts: List[str] = []
    for name, df in frames.items():
        texts.append(f"Sheet: {name}\n" + df.to_csv(index=False))
    return texts


def load_file(path: Path) -> List[str]:
    """根据扩展名选择解析器。"""
    ext = path.suffix.lower()
    if ext == ".docx":
        return load_docx(path)
    if ext == ".pdf":
        return load_pdf(path)
    if ext in {".txt", ""}:
        return load_txt(path)
    if ext == ".csv":
        return load_csv(path)
    if ext in {".xls", ".xlsx"}:
        return load_excel(path)
    raise ValueError(f"Unsupported file type: {ext or 'unknown'} -> {path}")


# ------------------------- 主入口 ------------------------- #
def main():
    """构建 LanceDB 向量索引的命令行入口。"""
    if len(sys.argv) < 2:
        print("Usage: python src/build_index.py <file-or-dir>")
        sys.exit(1)

    target = Path(sys.argv[1]).resolve()
    if not target.exists():
        print(f"[build_index] Path not found: {target}")
        sys.exit(1)

    allowed_exts = {".docx", ".pdf", ".txt", ".csv", ".xls", ".xlsx"}
    files: List[Path] = []
    if target.is_file():
        files = [target]
    else:
        for p in target.rglob("*"):
            if p.is_file() and p.suffix.lower() in allowed_exts:
                files.append(p)

    if not files:
        print("[build_index] No supported files found (docx/pdf/txt/csv/xls/xlsx)")
        sys.exit(1)

    all_chunks: List[str] = []
    all_metas: List[dict] = []
    for p in files:
        try:
            texts = load_file(p)
            doc_id = str(uuid.uuid4())
            created_at = datetime.datetime.fromtimestamp(
                p.stat().st_mtime, tz=datetime.timezone.utc
            ).isoformat()
            source_type = p.suffix.lower().lstrip(".") or "unknown"
            tags = p.stem

            chunks, metas = chunk_texts(texts, source=p.name, title=p.stem, max_chars=800)
            for m in metas:
                m.update(
                    {
                        "doc_id": doc_id,
                        "source": p.name,
                        "source_type": source_type,
                        "tags": tags,
                        "created_at": created_at,
                    }
                )
            all_chunks.extend(chunks)
            all_metas.extend(metas)
            print(f"[build_index] Parsed {p} ok, paragraphs {len(texts)} -> chunks {len(chunks)}")
        except Exception as e:
            print(f"[build_index] Skip {p}, reason: {e}")

    if not all_chunks:
        print("[build_index] No text parsed, exit.")
        sys.exit(1)

    print(f"[build_index] Total chunks: {len(all_chunks)}")

    retriever = Retriever(index_dir=VECTOR_URI, reset_index=True, emb_priority="background")
    success = retriever.build_index(all_chunks, metadatas=all_metas)
    if not success:
        print("[build_index] Embedding failed, index not updated.")
        sys.exit(1)
    retriever.save()

    print(f"[build_index] Index build done, saved to {VECTOR_URI}")


if __name__ == "__main__":
    main()
