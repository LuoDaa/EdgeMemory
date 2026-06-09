from __future__ import annotations

import os
import hashlib
import datetime
import time
import json
import uuid
from pathlib import Path
import shutil
import re
import threading
from collections import OrderedDict
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from langchain_core.messages import AIMessage
from langchain_core.documents import Document

from src.state import AgentState
from src.rag.retriever import get_retriever
from src.utils.memory_context_builder import build_rag_context

# Kuzu 旧查询接口已弃用（由 memory_read 提供结构化记忆）

RERANKER_ENABLED = os.getenv("RERANKER_ENABLED", "true").lower() not in {"0", "false", "no", "off", "none"}
RERANK_MAX_DOCS = int(os.getenv("RERANK_MAX_DOCS", "16"))
RERANK_DOC_CHARS = int(os.getenv("RERANK_DOC_CHARS", "300"))
RERANK_TIMEOUT = float(os.getenv("RERANK_TIMEOUT", "8.0"))
SCHEDULE_RECALL_MAX_DOCS = int(os.getenv("SCHEDULE_RECALL_MAX_DOCS", "8"))
TITLE_MATCH_MAX_DOCS = int(os.getenv("TITLE_MATCH_MAX_DOCS", "2"))
TITLE_MATCH_MAX_CHUNKS = int(os.getenv("TITLE_MATCH_MAX_CHUNKS", "60"))
TITLE_MATCH_MIN_RATIO = float(os.getenv("TITLE_MATCH_MIN_RATIO", "0.82"))
TITLE_MATCH_MIN_COVERAGE = float(os.getenv("TITLE_MATCH_MIN_COVERAGE", "0.7"))
TITLE_MATCH_MIN_QUERY_LEN = int(os.getenv("TITLE_MATCH_MIN_QUERY_LEN", "4"))
SESSION_DOC_MAX_CHUNKS = int(os.getenv("SESSION_DOC_MAX_CHUNKS", "60"))
KEYWORD_RECALL_ENABLED = os.getenv("KEYWORD_RECALL_ENABLED", "true").lower() not in {"0", "false", "no", "off", "none"}
KEYWORD_RECALL_MAX_ROWS = int(os.getenv("KEYWORD_RECALL_MAX_ROWS", "120"))
KEYWORD_RECALL_MAX_DOCS = int(os.getenv("KEYWORD_RECALL_MAX_DOCS", "4"))
KEYWORD_RECALL_MIN_HITS = int(os.getenv("KEYWORD_RECALL_MIN_HITS", "1"))
KEYWORD_RECALL_MIN_TOKEN_LEN = int(os.getenv("KEYWORD_RECALL_MIN_TOKEN_LEN", "2"))
KEYWORD_RECALL_MAX_TOKENS = int(os.getenv("KEYWORD_RECALL_MAX_TOKENS", "24"))
KEYWORD_RECALL_FUZZY_RATIO = float(os.getenv("KEYWORD_RECALL_FUZZY_RATIO", "0.88"))
KEYWORD_RECALL_FUZZY_MIN_LEN = int(os.getenv("KEYWORD_RECALL_FUZZY_MIN_LEN", "4"))
RAG_MAX_NEW_TOKENS = int(os.getenv("RAG_MAX_NEW_TOKENS", "1024"))
RAG_ADVISOR_MAX_NEW_TOKENS = int(os.getenv("RAG_ADVISOR_MAX_NEW_TOKENS", "640"))
RAG_CONTEXT_CHUNK_CHARS = int(os.getenv("RAG_CONTEXT_CHUNK_CHARS", "800"))
DONE_EVENT_STATUSES = {"done", "completed", "complete", "closed", "cancelled", "canceled", "finished", "resolved"}


class _TtlLruCache:
    """带 TTL 的 LRU 缓存，用于候选与向量结果复用。"""
    def __init__(self, *, maxsize: int, ttl_s: int) -> None:
        self.maxsize = int(maxsize)
        self.ttl_s = int(ttl_s)
        self._lock = threading.Lock()
        self._data: "OrderedDict[str, tuple[float, dict]]" = OrderedDict()

    def size(self) -> int:
        """返回缓存条目数量。"""
        with self._lock:
            return len(self._data)

    def get(self, key: str) -> Optional[dict]:
        """读取缓存条目，过期则返回 None。"""
        now = time.time()
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            exp, payload = item
            if exp <= now:
                self._data.pop(key, None)
                return None
            self._data.move_to_end(key)
            return payload

    def set(self, key: str, payload: dict) -> None:
        """写入缓存条目并维护 LRU。"""
        if self.maxsize <= 0 or self.ttl_s <= 0:
            return
        exp = time.time() + float(self.ttl_s)
        with self._lock:
            self._data[key] = (exp, payload)
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)


_RAG_CAND_CACHE: Optional[_TtlLruCache] = None
_RERANK_DOC_EMB_CACHE: Optional[_TtlLruCache] = None
_RAG_SCHEDULE_CAND_CACHE: Optional[_TtlLruCache] = None

_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_DEICTIC_MARKERS = [
    "\u8fd9\u4e2a\u6587\u4ef6",
    "\u8fd9\u4efd\u6587\u4ef6",
    "\u8fd9\u4e2a\u6587\u6863",
    "\u8fd9\u4efd\u6587\u6863",
    "\u8fd9\u5f20\u56fe",
    "\u8fd9\u5f20\u56fe\u7247",
    "\u8fd9\u4e2a\u56fe\u7247",
    "\u8fd9\u4e2a\u9644\u4ef6",
    "\u8fd9\u4e2a\u4e0a\u4f20",
    "\u8fd9\u4e2a\u94fe\u63a5",
    "\u8fd9\u4e9b\u6587\u4ef6",
    "\u8fd9\u4e9b\u56fe\u7247",
    "\u8fd9\u4e9b\u9644\u4ef6",
    "\u8fd9\u4e9b\u6587\u6863",
    "\u8fd9\u4e9b\u8d44\u6599",
    "\u8fd9\u4efd\u9644\u4ef6",
    "\u8fd9\u4efd\u6750\u6599",
    "\u8fd9\u4e9b\u6750\u6599",
    "\u8fd9\u4efd\u8d44\u6599",
    "\u8fd9\u4efd\u62a5\u544a",
    "\u8fd9\u4efdppt",
    "\u8fd9\u5f20\u8868",
    "\u8fd9\u5f20\u8868\u683c",
    "\u4e0a\u4f20\u7684\u6587\u4ef6",
    "\u4e0a\u4f20\u6587\u4ef6",
    "\u4e0a\u4f20\u7684\u56fe\u7247",
    "\u4e0a\u4f20\u56fe\u7247",
    "\u4e0a\u4f20\u5185\u5bb9",
    "\u672c\u6b21\u4e0a\u4f20",
    "\u8be5\u9644\u4ef6",
    "\u8be5\u6750\u6599",
    "\u4e0a\u8ff0\u6587\u6863",
    "\u4e0a\u8ff0\u9644\u4ef6",
    "\u9644\u4ef6\u5185\u5bb9",
    "\u6587\u4ef6\u5185\u5bb9",
    "\u6587\u6863\u5185\u5bb9",
    "\u56fe\u7247\u5185\u5bb9",
    "\u521a\u4e0a\u4f20\u7684\u6587\u4ef6",
    "\u521a\u624d\u4e0a\u4f20\u7684\u6587\u4ef6",
    "\u521a\u4e0a\u4f20\u7684\u56fe\u7247",
    "\u521a\u624d\u4e0a\u4f20\u7684\u56fe\u7247",
    "\u6211\u4e0a\u4f20\u7684\u6587\u4ef6",
    "\u6211\u4e0a\u4f20\u7684\u56fe\u7247",
    "this file",
    "these files",
    "this image",
    "these images",
    "this document",
    "these documents",
    "this attachment",
    "these attachments",
]


def _has_deictic_ref(q: str) -> bool:
    q = (q or "").lower().strip()
    if not q:
        return False
    return any(m in q for m in _DEICTIC_MARKERS)


def _parse_doc_ids(value: object) -> List[str]:
    if not value:
        return []
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        if raw.startswith("["):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    return [str(v).strip() for v in parsed if str(v).strip()]
            except Exception:
                pass
        parts = re.split(r"[,\n]+", raw)
        return [p.strip() for p in parts if p.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [str(value).strip()]


def _preference_intent(query: str) -> str:
    q = (query or "").strip()
    if not q:
        return ""
    neg_tokens = ("不喜欢", "不爱", "不吃", "不喝", "忌口", "过敏", "避免", "不能吃", "不能喝", "禁忌")
    q_pos = q
    negative = False
    for token in neg_tokens:
        if token in q:
            negative = True
            q_pos = q_pos.replace(token, "")
    pos_tokens = ("喜欢", "爱吃", "爱喝", "想吃", "想喝", "推荐", "口味", "偏好")
    positive = any(token in q_pos for token in pos_tokens)
    if negative and not positive:
        return "negative"
    if positive and not negative:
        return "positive"
    return ""


def _filter_profile_by_intent(profile: list, intent: str) -> list:
    if not profile or not intent:
        return profile
    if intent == "positive":
        blocked = {"food_dislike", "dislike", "avoid", "allergic_to", "allergy"}
    else:
        blocked = {"food_like", "like"}
    return [p for p in profile if str(p.get("kind", "")).lower() not in blocked]



def _log(msg: str, *args: object) -> None:
    if args:
        try:
            msg = msg % args
        except Exception:
            msg = f"{msg} " + " ".join(str(a) for a in args)
    print(f"[RAG] {msg}")


def _safe_meta_value(value: object) -> object:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (datetime.datetime, datetime.date)):
        try:
            return value.isoformat()
        except Exception:
            return str(value)
    if isinstance(value, (list, tuple)):
        return [_safe_meta_value(v) for v in value[:32]]
    if isinstance(value, dict):
        out: dict[str, object] = {}
        for k, v in list(value.items())[:32]:
            out[str(k)] = _safe_meta_value(v)
        return out
    return str(value)


def _serialize_doc(doc: Document, *, source: str, preview_chars: int) -> dict:
    meta = getattr(doc, "metadata", {}) or {}
    safe_meta: dict[str, object] = {}
    if isinstance(meta, dict):
        for k, v in meta.items():
            safe_meta[str(k)] = _safe_meta_value(v)
    text = (getattr(doc, "page_content", "") or "").strip()
    if preview_chars > 0 and len(text) > preview_chars:
        text = text[:preview_chars]
    # 将预览写入 metadata，便于下游 rerank 使用稳定输入。
    if text and "preview" not in safe_meta:
        safe_meta["preview"] = text
    return {"source": source, "page_content": text, "metadata": safe_meta}


def _deserialize_doc(item: dict) -> Document:
    return Document(page_content=item.get("page_content", "") or "", metadata=item.get("metadata") or {})


def _normalize_match_text(text: str) -> str:
    t = (text or "").lower()
    t = re.sub(r"[\s\W_]+", "", t, flags=re.UNICODE)
    return t


def _fuzzy_title_match(norm_q: str, norm_title: str) -> bool:
    if len(norm_q) < TITLE_MATCH_MIN_QUERY_LEN or len(norm_title) < TITLE_MATCH_MIN_QUERY_LEN:
        return False
    matcher = SequenceMatcher(None, norm_q, norm_title)
    if matcher.ratio() >= TITLE_MATCH_MIN_RATIO:
        return True
    longest = matcher.find_longest_match(0, len(norm_q), 0, len(norm_title))
    min_len = min(len(norm_q), len(norm_title))
    coverage = longest.size / max(1, min_len)
    return coverage >= TITLE_MATCH_MIN_COVERAGE


_IMAGE_EXTS = {"jpg", "jpeg", "png", "gif", "bmp", "webp", "tiff", "svg"}
_IMAGE_QUERY_MARKERS = (
    "图片",
    "照片",
    "图像",
    "相片",
    "截图",
    "图里",
    "图中",
)


def _is_image_query(query: str) -> bool:
    q = (query or "").strip()
    if not q:
        return False
    return any(m in q for m in _IMAGE_QUERY_MARKERS)


def _doc_is_image(doc: Document) -> bool:
    meta = doc.metadata or {}
    tags = str(meta.get("tags") or "")
    source_type = str(meta.get("source_type") or "").strip().lower()
    title = str(meta.get("title") or "")
    text = (doc.page_content or "")
    if "file_kind:image" in tags or "file_kind_cn:图片" in tags:
        return True
    if any(f"file_type:{ext}" in tags for ext in _IMAGE_EXTS):
        return True
    if source_type in _IMAGE_EXTS:
        return True
    if "[图片/image]" in text or "[图片/image]" in title:
        return True
    return False


def _filter_image_docs(docs: List[Document]) -> List[Document]:
    return [d for d in docs if _doc_is_image(d)]


def _dedupe_keep_order(items: List[str]) -> List[str]:
    seen = set()
    result: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def _extract_file_label(meta: dict) -> str:
    """Return a user-facing file label (prefer filename) for non-memory docs.

    We intentionally avoid mentioning storage backends (e.g. LanceDB). The goal is
    to surface *which file* a chunk likely comes from.
    """
    if not isinstance(meta, dict):
        return ""
    source_type = str(meta.get("source_type") or "").strip().lower()
    if source_type in {"memory", "event"}:
        return ""
    source = str(meta.get("source") or "").strip()
    if source:
        try:
            return Path(source).name
        except Exception:
            return source
    title = str(meta.get("title") or "").strip()
    if title:
        return title
    doc_id = str(meta.get("doc_id") or meta.get("id") or "").strip()
    return doc_id


def _collect_source_files(docs: List[Document], max_files: int = 6) -> List[str]:
    """Collect unique file labels from retrieved docs (skip memory/event)."""
    names: List[str] = []
    for d in docs or []:
        meta = getattr(d, "metadata", {}) or {}
        label = _extract_file_label(meta if isinstance(meta, dict) else {})
        if label:
            names.append(label)
    names = _dedupe_keep_order([n for n in names if n])
    if max_files and max_files > 0:
        names = names[: max(1, int(max_files))]
    return names


def _append_sources_footer(answer: str, docs: List[Document]) -> str:
    """Currently no file-source footer is appended."""
    return answer


def _extract_keywords(query: str) -> List[str]:
    q = (query or "").strip()
    if not q:
        return []
    tokens: List[str] = []
    for w in _WORD_RE.findall(q.lower()):
        if len(w) >= KEYWORD_RECALL_MIN_TOKEN_LEN:
            tokens.append(w)
    for seg in _CJK_RE.findall(q):
        seg = seg.strip()
        if len(seg) < 2:
            continue
        if len(seg) <= 3:
            tokens.append(seg)
        else:
            for n in (2, 3):
                for i in range(0, len(seg) - n + 1):
                    tokens.append(seg[i:i + n])
    tokens = _dedupe_keep_order(tokens)
    if KEYWORD_RECALL_MAX_TOKENS > 0:
        tokens = tokens[:KEYWORD_RECALL_MAX_TOKENS]
    return tokens


def _keyword_hit_count(keywords: List[str], title: str, tags: str, source: str, text: str) -> int:
    if not keywords:
        return 0
    title_l = (title or "").lower()
    tags_l = (tags or "").lower()
    source_l = (source or "").lower()
    text_l = (text or "").lower()
    score = 0
    for kw in keywords:
        if not kw:
            continue
        if kw.isascii():
            if kw in title_l or kw in tags_l or kw in source_l or kw in text_l:
                score += 1
                continue
            if len(kw) >= KEYWORD_RECALL_FUZZY_MIN_LEN and title_l:
                ratio = SequenceMatcher(None, kw, title_l).ratio()
                if ratio >= KEYWORD_RECALL_FUZZY_RATIO:
                    score += 1
        else:
            if kw in title or kw in tags or kw in source or kw in text:
                score += 1
    return score



def _keyword_recall_docs(
    query: str,
    table,
    max_rows: int,
    max_docs: int,
    min_hits: int,
    *,
    time_range: Optional[Tuple[datetime.datetime, datetime.datetime]] = None,
) -> List[Document]:
    keywords = _extract_keywords(query)
    if not keywords:
        return []
    rows = _iter_table_rows(table, ["doc_id", "text", "source", "source_type", "tags", "created_at", "title", "pos", "chunk_hash"])
    if not rows:
        return []
    matched = []
    doc_scores: Dict[str, int] = {}
    for row in rows:
        doc_id = row.get("doc_id") or ""
        if not doc_id:
            continue
        created_at = str(row.get("created_at") or "")
        if not _in_time_range(created_at, time_range):
            continue
        title = str(row.get("title") or "")
        tags = str(row.get("tags") or "")
        source = str(row.get("source") or "")
        text = str(row.get("text") or "")
        score = _keyword_hit_count(keywords, title, tags, source, text)
        if score < min_hits:
            continue
        row["_kw_score"] = score
        matched.append(row)
        if score > doc_scores.get(doc_id, 0):
            doc_scores[doc_id] = score
    if not matched:
        return []

    ranked_doc_ids = sorted(doc_scores.items(), key=lambda x: (x[1], x[0]), reverse=True)
    if max_docs and max_docs > 0:
        ranked_doc_ids = ranked_doc_ids[:max_docs]

    doc_order = {doc_id: idx for idx, (doc_id, _) in enumerate(ranked_doc_ids)}
    filtered = [r for r in matched if r.get("doc_id") in doc_order]
    filtered.sort(key=lambda r: (doc_order.get(r.get("doc_id"), 10_000), int(r.get("pos") or 0)))
    if max_rows and max_rows > 0:
        filtered = filtered[:max_rows]

    docs: List[Document] = []
    for r in filtered:
        docs.append(
            Document(
                page_content=r.get("text", "") or "",
                metadata={
                    "source": r.get("source", ""),
                    "doc_id": r.get("doc_id", ""),
                    "source_type": r.get("source_type", ""),
                    "tags": r.get("tags", ""),
                    "created_at": r.get("created_at", ""),
                    "title": r.get("title", ""),
                    "pos": int(r.get("pos") or 0),
                    "chunk_hash": r.get("chunk_hash", ""),
                    "score": float(r.get("_kw_score") or 0),
                    "match_source": "keyword",
                },
            )
        )
    return docs

def _iter_table_rows(table, columns: List[str]) -> List[Dict[str, str]]:
    try:
        df = table.to_pandas()
        if columns:
            keep = [c for c in columns if c in df.columns]
            df = df[keep]
        return df.to_dict(orient="records")
    except Exception:
        try:
            arr = table.to_arrow()
            if columns:
                arr = arr.select([c for c in columns if c in arr.column_names])
            return arr.to_pylist()
        except Exception:
            return []



def _find_title_doc_ids(
    query: str,
    table,
    max_docs: int,
    *,
    time_range: Optional[Tuple[datetime.datetime, datetime.datetime]] = None,
) -> List[str]:
    norm_q = _normalize_match_text(query)
    if len(norm_q) < 2:
        return []
    rows = _iter_table_rows(table, ["doc_id", "title", "created_at"])
    seen: Dict[str, str] = {}
    for row in rows:
        doc_id = row.get("doc_id")
        title = row.get("title") or ""
        if not doc_id or not title:
            continue
        created_at = str(row.get("created_at") or "")
        if not _in_time_range(created_at, time_range):
            continue
        norm_title = _normalize_match_text(str(title))
        if not norm_title:
            continue
        if norm_q in norm_title or norm_title in norm_q or _fuzzy_title_match(norm_q, norm_title):
            if doc_id not in seen or created_at > seen[doc_id]:
                seen[doc_id] = created_at
    if not seen:
        return []
    ranked = sorted(seen.items(), key=lambda x: x[1], reverse=True)
    return [doc_id for doc_id, _ in ranked[: max(1, int(max_docs))]]


def _load_doc_chunks(
    doc_id: str,
    table,
    max_chunks: int,
    *,
    match_source: str | None = None,
    time_range: Optional[Tuple[datetime.datetime, datetime.datetime]] = None,
) -> List[Document]:
    rows = _iter_table_rows(table, ["doc_id", "text", "source", "source_type", "tags", "created_at", "title", "pos", "chunk_hash"])
    filtered = [
        r
        for r in rows
        if r.get("doc_id") == doc_id and _in_time_range(str(r.get("created_at") or ""), time_range)
    ]
    filtered.sort(key=lambda r: int(r.get("pos") or 0))
    if max_chunks and max_chunks > 0:
        filtered = filtered[:max_chunks]
    docs: List[Document] = []
    for r in filtered:
        meta = {
            "source": r.get("source", ""),
            "doc_id": r.get("doc_id", ""),
            "source_type": r.get("source_type", ""),
            "tags": r.get("tags", ""),
            "created_at": r.get("created_at", ""),
            "title": r.get("title", ""),
            "pos": int(r.get("pos") or 0),
            "chunk_hash": r.get("chunk_hash", ""),
            "score": 1.0,
        }
        if match_source:
            meta["match_source"] = match_source
        docs.append(Document(page_content=r.get("text", "") or "", metadata=meta))
    return docs

def _dedupe_docs(docs: List[Document]) -> List[Document]:
    seen = set()
    result: List[Document] = []
    for d in docs:
        meta = d.metadata or {}
        key = (
            meta.get("doc_id"),
            meta.get("pos"),
            meta.get("chunk_hash"),
            d.page_content[:80],
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(d)
    return result



def rerank(
    query: str,
    docs: List,
    top_k: int = 8,
    *,
    return_stats: bool = False,
    force: bool = False,
    title_min_score: Optional[float] = None,
    max_docs: Optional[int] = None,
) -> List | tuple[List, dict]:
    """使用本地向量模型做余弦重排。

    - force=True：即使 query 很短也强制 rerank（用于 title 匹配避免误命中污染）
    - title_min_score：仅对 match_source in {title, doc_id_hint} 的 chunks 施加门槛过滤
    """
    if not docs:
        stats = {
            "enabled": bool(RERANKER_ENABLED),
            "input_mode": "none",
            "preview_used": 0,
            "total": 0,
        }
        return ([], stats) if return_stats else []

    if title_min_score is not None and title_min_score < 0:
        title_min_score = None

    # rerank 关闭：仅返回截断结果
    if not RERANKER_ENABLED:
        stats = {"enabled": False, "input_mode": "none", "preview_used": 0, "total": len(docs)}
        return (docs[:top_k], stats) if return_stats else docs[:top_k]

    effective_max_docs = max_docs if isinstance(max_docs, int) else RERANK_MAX_DOCS
    if effective_max_docs and effective_max_docs > 0 and len(docs) > effective_max_docs:
        docs = docs[:effective_max_docs]

    # query 太短时默认跳过；但 title 场景可 force
    if (not force) and len((query or "").strip()) <= 8:
        stats = {"enabled": True, "input_mode": "short_query_skip", "preview_used": 0, "total": len(docs)}
        return (docs[:top_k], stats) if return_stats else docs[:top_k]

    start = time.perf_counter()
    retriever = get_retriever()
    try:
        q_arr = retriever._embed_texts([query])
        if q_arr.size == 0:
            stats = {"enabled": True, "input_mode": "q_emb_empty", "preview_used": 0, "total": len(docs)}
            return (docs[:top_k], stats) if return_stats else docs[:top_k]
        q_emb = q_arr[0]

        preview_used = 0
        doc_texts: List[str] = []
        for d in docs:
            meta = getattr(d, "metadata", {}) or {}
            preview = meta.get("preview") if isinstance(meta, dict) else None
            if isinstance(preview, str) and preview.strip():
                text = preview
                preview_used += 1
            else:
                text = getattr(d, "page_content", "") or ""
                if isinstance(meta, dict) and text:
                    meta["preview"] = text[:RERANK_DOC_CHARS]
            doc_texts.append((text or "")[:RERANK_DOC_CHARS])

        # ---- 文档向量缓存（TTL+LRU）----
        cache_enabled = os.getenv("EDGE_AGENT_RERANK_DOC_EMB_CACHE_ENABLE", "true").lower() in {"1", "true", "yes", "on"}
        cache_ttl = int(os.getenv("EDGE_AGENT_RERANK_DOC_EMB_CACHE_TTL_SEC", "1800") or 1800)
        cache_max = int(os.getenv("EDGE_AGENT_RERANK_DOC_EMB_CACHE_MAX", "2048") or 2048)
        cache_log = os.getenv("EDGE_AGENT_RERANK_DOC_EMB_CACHE_LOG", "false").lower() in {"1", "true", "yes", "on"}

        global _RERANK_DOC_EMB_CACHE
        if cache_enabled and _RERANK_DOC_EMB_CACHE is None and cache_ttl > 0 and cache_max > 0:
            _RERANK_DOC_EMB_CACHE = _TtlLruCache(maxsize=max(64, cache_max), ttl_s=max(30, cache_ttl))

        doc_emb_cache_hit = 0
        doc_emb_cache_miss = 0
        doc_emb_cache_size = _RERANK_DOC_EMB_CACHE.size() if _RERANK_DOC_EMB_CACHE is not None else 0

        emb_model = getattr(retriever, "llama_emb_model", "") or ""
        emb_endpoint = getattr(retriever, "llama_emb_endpoint", "") or ""
        out_vecs: List[Optional[np.ndarray]] = [None] * len(docs)
        miss_texts: List[str] = []
        miss_indices: List[int] = []
        miss_keys: List[str] = []

        for idx, d in enumerate(docs):
            meta = getattr(d, "metadata", {}) or {}
            doc_text = doc_texts[idx]
            doc_hash = hashlib.sha1(doc_text.encode("utf-8", errors="ignore")).hexdigest()
            doc_ref = ""
            if isinstance(meta, dict):
                doc_ref = str(meta.get("chunk_hash") or "").strip()
                if not doc_ref:
                    doc_id = meta.get("doc_id") or meta.get("id") or meta.get("source") or ""
                    pos = meta.get("pos")
                    if doc_id and pos is not None:
                        doc_ref = f"{doc_id}:{pos}"
                    elif doc_id:
                        doc_ref = str(doc_id)
            if not doc_ref:
                doc_ref = doc_hash[:16]
            key_raw = f"{emb_model}|{emb_endpoint}|chars={RERANK_DOC_CHARS}|ref={doc_ref}|h={doc_hash}"
            key = hashlib.sha1(key_raw.encode("utf-8", errors="ignore")).hexdigest()

            cached = _RERANK_DOC_EMB_CACHE.get(key) if _RERANK_DOC_EMB_CACHE is not None else None
            vec = cached.get("vec") if isinstance(cached, dict) else None
            if isinstance(vec, np.ndarray) and vec.ndim == 1 and vec.size > 0:
                out_vecs[idx] = vec
                doc_emb_cache_hit += 1
            else:
                miss_texts.append(doc_text)
                miss_indices.append(idx)
                miss_keys.append(key)
                doc_emb_cache_miss += 1

        if miss_texts:
            miss_emb = retriever._embed_texts(miss_texts)
            if miss_emb.size != 0 and miss_emb.shape[0] == len(miss_texts):
                for j, idx in enumerate(miss_indices):
                    vec = miss_emb[j]
                    out_vecs[idx] = vec
                    if _RERANK_DOC_EMB_CACHE is not None and cache_enabled:
                        try:
                            _RERANK_DOC_EMB_CACHE.set(miss_keys[j], {"vec": vec})
                        except Exception:
                            pass
            else:
                out_vecs = [None] * len(docs)

        if any(v is None for v in out_vecs):
            stats = {
                "enabled": True,
                "input_mode": "mismatch",
                "preview_used": preview_used,
                "total": len(docs),
                "doc_emb_cache_enabled": bool(cache_enabled),
                "doc_emb_cache_hit": doc_emb_cache_hit,
                "doc_emb_cache_miss": doc_emb_cache_miss,
                "doc_emb_cache_size": doc_emb_cache_size,
            }
            return (docs[:top_k], stats) if return_stats else docs[:top_k]

        doc_emb = np.vstack([v for v in out_vecs if v is not None])
        if cache_log and cache_enabled:
            _log(
                "[rerank_cache] hit=%s miss=%s size=%s",
                doc_emb_cache_hit,
                doc_emb_cache_miss,
                (_RERANK_DOC_EMB_CACHE.size() if _RERANK_DOC_EMB_CACHE is not None else 0),
            )
    except Exception as e:
        _log(f"rerank embedding error: {e}")
        stats = {"enabled": True, "input_mode": "error", "preview_used": 0, "total": len(docs), "error": str(e)}
        return (docs[:top_k], stats) if return_stats else docs[:top_k]

    elapsed = time.perf_counter() - start
    if elapsed > RERANK_TIMEOUT:
        _log(f"rerank embedding timeout {elapsed:.2f}s, skip rerank")
        stats = {"enabled": True, "input_mode": "timeout", "preview_used": 0, "total": len(docs), "elapsed_s": elapsed}
        return (docs[:top_k], stats) if return_stats else docs[:top_k]

    q = q_emb / (np.linalg.norm(q_emb) + 1e-12)
    d_norm = np.linalg.norm(doc_emb, axis=1, keepdims=True)
    d_norm[d_norm == 0] = 1e-12
    d = doc_emb / d_norm
    scores = np.dot(d, q)

    scored = list(zip(docs, scores.tolist()))
    scored.sort(key=lambda x: x[1], reverse=True)

    # 写回 rerank_score，供下游调试/可视化
    for d, s in scored:
        meta = getattr(d, "metadata", None)
        if isinstance(meta, dict):
            meta["rerank_score"] = float(s)

    # title/doc_id_hint 门槛过滤（只对 title 召回施加）
    title_filtered = 0
    if title_min_score is not None:
        kept = []
        for d, s in scored:
            meta = getattr(d, "metadata", {}) or {}
            ms = str(meta.get("match_source") or "").strip().lower()
            if ms in {"title", "doc_id_hint"} and float(s) < float(title_min_score):
                title_filtered += 1
                continue
            kept.append((d, s))
        if kept:
            scored = kept

    result = [d for d, _ in scored[:top_k]]

    mode = "preview" if preview_used >= len(docs) else ("page_content" if preview_used <= 0 else "mixed")
    stats = {
        "enabled": True,
        "input_mode": mode,
        "preview_used": preview_used,
        "total": len(docs),
        "elapsed_s": elapsed,
        "top_k": int(top_k),
        "title_min_score": title_min_score,
        "title_filtered": int(title_filtered),
    }
    _log(
        "rerank: took %.2fs, input %s -> top %s, input_mode=%s, preview_used=%s/%s, title_filtered=%s",
        elapsed,
        len(docs),
        len(result),
        mode,
        preview_used,
        len(docs),
        title_filtered,
    )
    return (result, stats) if return_stats else result


def _get_tz():
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo("Asia/Shanghai")
    except Exception:
        return datetime.timezone(datetime.timedelta(hours=8))


SCHEDULE_KEYWORDS = ["安排", "日程", "行程", "会议", "约会", "提醒", "计划", "行程表", "日历", "活动"]
SCHEDULE_TIME_HINTS = ["今天", "明天", "后天", "上午", "下午", "晚上", "周", "星期", "礼拜", "点", "号", "日"]
SCHEDULE_TIME_REGEX = re.compile(r"(20\\d{2}[-/年]\\d{1,2}[-/月]\\d{1,2}|\\d{1,2}[:：]\\d{2})")


def _is_schedule_query(q: str) -> bool:
    q = (q or "").strip()
    if not q:
        return False
    return any(k in q for k in SCHEDULE_KEYWORDS)


def _is_schedule_doc(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if any(k in t for k in SCHEDULE_KEYWORDS):
        return True
    if any(k in t for k in SCHEDULE_TIME_HINTS):
        return True
    return bool(SCHEDULE_TIME_REGEX.search(t))


def _normalize_score(score: float | int | None) -> float:
    try:
        s = float(score or 0.0)
    except Exception:
        return 0.0
    if s < 0:
        return 1.0 / (1.0 + abs(s))
    return s


def _rewrite_for_schedule(query: str) -> str | None:
    """
    将“安排/日程/行程/会议”类问句改写为更像事件描述的检索短语，提升与记忆文本的相似度。
    """
    if not _is_schedule_query(query):
        return None
    q = (query or "").strip()
    time_hint = "，包含时间和地点信息" if any(t in q for t in SCHEDULE_TIME_HINTS) else ""
    return f"用户在查询自己的日程/会议/行程{time_hint}：{q}"



def _parse_created_at(value: str | None) -> Optional[datetime.datetime]:
    raw = (value or "").strip()
    if not raw:
        return None
    raw = raw.replace("Z", "+00:00")
    if " " in raw and "T" not in raw:
        raw = raw.replace(" ", "T", 1)
    try:
        dt = datetime.datetime.fromisoformat(raw)
    except Exception:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.astimezone(datetime.timezone.utc)


def _parse_cn_int(text: str) -> int:
    s = (text or "").strip()
    if not s:
        return 0
    if s.isdigit():
        return int(s)
    digits = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    total = 0
    num = 0
    unit = 1
    for ch in reversed(s):
        if ch == "十":
            if num == 0:
                num = 1
            total += num * 10
            num = 0
            unit = 1
            continue
        d = digits.get(ch)
        if d is None:
            continue
        num += d * unit
        unit *= 10
    total += num
    return total


def _in_time_range(
    ts: str | None,
    time_range: Optional[Tuple[datetime.datetime, datetime.datetime]],
) -> bool:
    if not time_range:
        return True
    dt = _parse_created_at(ts)
    if dt is None:
        return False
    start, end = time_range
    return start <= dt < end


def parse_time_range(query: str) -> Optional[Tuple[datetime.datetime, datetime.datetime]]:
    """解析查询中的相对时间词，返回 UTC 时间窗。

    支持：
    - 今天/昨天/明天/前天
    - 去年/前年/今年
    - 5年前/五年前/5年以前/5年之前
    - 近X年/最近X年/过去X年（X 省略默认 3）
    - 显式年份：2021年、2021（在“xx年/xx年度”语境下）
    """
    q = (query or "").lower()
    if not q:
        return None
    tz = _get_tz()
    now = datetime.datetime.now(tz)

    def day_range(days_ago: int) -> Tuple[datetime.datetime, datetime.datetime]:
        d = (now - datetime.timedelta(days=days_ago)).date()
        start = datetime.datetime.combine(d, datetime.time.min, tz)
        end = start + datetime.timedelta(days=1)
        return start, end

    # ---- 显式年份（优先级最高）----
    # 例：2021年 / 2021年度
    m = re.search(r"(?P<year>20\d{2})\s*(年|年度)", q)
    if m:
        y = int(m.group("year"))
        start = datetime.datetime(y, 1, 1, tzinfo=tz)
        end = datetime.datetime(y + 1, 1, 1, tzinfo=tz)
        return start.astimezone(datetime.timezone.utc), end.astimezone(datetime.timezone.utc)

    # ---- 年份相对表达 ----
    # X年前 / X年以前 / X年之前
    m = re.search(r"(?P<num>\d+|[一二三四五六七八九十两]+)\s*年\s*(前|以前|之前)", q)
    if m:
        years = _parse_cn_int(m.group("num") or "")
        if years:
            target_year = now.year - years
            start = datetime.datetime(target_year, 1, 1, tzinfo=tz)
            end = datetime.datetime(target_year + 1, 1, 1, tzinfo=tz)
            return start.astimezone(datetime.timezone.utc), end.astimezone(datetime.timezone.utc)

    # 近X年 / 最近X年 / 过去X年（X 省略默认 3）
    m = re.search(r"(近|最近|过去)\s*(?P<num>\d+|[一二三四五六七八九十两]+)?\s*年", q)
    if m:
        years = _parse_cn_int(m.group("num") or "") or 3
        start = now - datetime.timedelta(days=365 * years)
        end = now
        return start.astimezone(datetime.timezone.utc), end.astimezone(datetime.timezone.utc)

    if "前年" in q:
        target_year = now.year - 2
        start = datetime.datetime(target_year, 1, 1, tzinfo=tz)
        end = datetime.datetime(target_year + 1, 1, 1, tzinfo=tz)
        return start.astimezone(datetime.timezone.utc), end.astimezone(datetime.timezone.utc)
    if "去年" in q:
        target_year = now.year - 1
        start = datetime.datetime(target_year, 1, 1, tzinfo=tz)
        end = datetime.datetime(target_year + 1, 1, 1, tzinfo=tz)
        return start.astimezone(datetime.timezone.utc), end.astimezone(datetime.timezone.utc)
    if "今年" in q or "本年" in q:
        target_year = now.year
        start = datetime.datetime(target_year, 1, 1, tzinfo=tz)
        end = datetime.datetime(target_year + 1, 1, 1, tzinfo=tz)
        return start.astimezone(datetime.timezone.utc), end.astimezone(datetime.timezone.utc)

    # ---- 月份相对表达 ----
    def month_range(offset: int) -> Tuple[datetime.datetime, datetime.datetime]:
        y = now.year
        m = now.month + offset
        while m <= 0:
            y -= 1
            m += 12
        while m > 12:
            y += 1
            m -= 12
        start = datetime.datetime(y, m, 1, tzinfo=tz)
        if m == 12:
            end = datetime.datetime(y + 1, 1, 1, tzinfo=tz)
        else:
            end = datetime.datetime(y, m + 1, 1, tzinfo=tz)
        return start, end

    if "上个月" in q:
        start, end = month_range(-1)
        return start.astimezone(datetime.timezone.utc), end.astimezone(datetime.timezone.utc)
    if "这个月" in q or "本月" in q:
        start, end = month_range(0)
        return start.astimezone(datetime.timezone.utc), end.astimezone(datetime.timezone.utc)
    if "下个月" in q:
        start, end = month_range(1)
        return start.astimezone(datetime.timezone.utc), end.astimezone(datetime.timezone.utc)

    # ---- 周相对表达 ----
    def week_range(offset_weeks: int) -> Tuple[datetime.datetime, datetime.datetime]:
        start = (now - datetime.timedelta(days=now.weekday())) + datetime.timedelta(weeks=offset_weeks)
        start = datetime.datetime.combine(start.date(), datetime.time.min, tz)
        end = start + datetime.timedelta(days=7)
        return start, end

    if "上周" in q:
        start, end = week_range(-1)
        return start.astimezone(datetime.timezone.utc), end.astimezone(datetime.timezone.utc)
    if "这周" in q or "本周" in q:
        start, end = week_range(0)
        return start.astimezone(datetime.timezone.utc), end.astimezone(datetime.timezone.utc)
    if "下周" in q:
        start, end = week_range(1)
        return start.astimezone(datetime.timezone.utc), end.astimezone(datetime.timezone.utc)

    # ---- 天级相对表达 ----
    if "今天" in q or "today" in q:
        start, end = day_range(0)
        return start.astimezone(datetime.timezone.utc), end.astimezone(datetime.timezone.utc)
    if "昨天" in q or "yesterday" in q:
        start, end = day_range(1)
        return start.astimezone(datetime.timezone.utc), end.astimezone(datetime.timezone.utc)
    if "明天" in q or "tomorrow" in q:
        start, end = day_range(-1)
        return start.astimezone(datetime.timezone.utc), end.astimezone(datetime.timezone.utc)
    if "前天" in q:
        start, end = day_range(2)
        return start.astimezone(datetime.timezone.utc), end.astimezone(datetime.timezone.utc)

    return None


def _need_wide_recall(query: str, intent_tag: str = "") -> bool:
    q = (query or "").strip()
    if not q:
        return False
    markers = (
        "全部",
        "所有",
        "对比",
        "比较",
        "筛选",
        "筛一筛",
        "匹配",
        "最合适",
        "最符合",
        "找出",
        "名单",
        "清单",
        "列表",
        "嫌疑人",
        "凶手",
        "候选",
    )
    if any(m in q for m in markers):
        return True
    if intent_tag and intent_tag.lower() in {"compare", "filter", "search", "list"}:
        return True
    return False


def _need_structured_output(query: str) -> bool:
    q = (query or "").strip()
    if not q:
        return False
    markers = (
        "全部",
        "所有",
        "对比",
        "比较",
        "筛选",
        "匹配",
        "最合适",
        "最符合",
        "名单",
        "清单",
        "列表",
        "嫌疑人",
        "凶手",
        "候选",
    )
    return any(m in q for m in markers)

def rag_retrieve_node(state: AgentState) -> Dict:
    """检索节点：结构化画像 + 向量检索（可选）。"""
    raw_query = (state.get("raw_query") or state.get("query") or "").strip()
    _log(f"start retrieve: query={raw_query}")
    retriever = get_retriever()
    time_range = parse_time_range(raw_query)
    task_type = (state.get("task_type") or "").lower()
    domain = (state.get("domain") or "").lower()
    session_context = (state.get("ephemeral_context") or "").strip()
    attachment_doc_ids = _parse_doc_ids(state.get("attachment_doc_ids"))
    session_docs: List[Document] = []
    image_query = _is_image_query(raw_query)
    user_id = (state.get("user_id") if isinstance(state, dict) else None) or "小智"
    router_decision = (state.get("router_decision") or "").strip()
    intent_tag = (state.get("intent_tag") or state.get("intent") or state.get("task_intent") or "").strip()
    wide_recall = _need_wide_recall(raw_query, intent_tag)

    if not (state.get("memory_context_text") or "").strip():
        try:
            from src.nodes.memory_read import memory_read_node

            mem_payload = memory_read_node(state)
            if isinstance(mem_payload, dict) and mem_payload:
                state.update(mem_payload)
        except Exception:
            pass

    mem_ctx_ready = int(bool((state.get("memory_context_text") or "").strip()))
    mem_events_count = len(state.get("memory_events") or [])

    deictic_skip = bool(session_context and _has_deictic_ref(raw_query))
    if deictic_skip:
        _log("Ephemeral context present for deictic query; skipping vector retrieval.")
    skip_vector = deictic_skip

    schedule_query = _is_schedule_query(raw_query)
    schedule_recent = schedule_query and ("最近" in (raw_query or ""))
    tz = _get_tz()
    if schedule_recent:
        now = datetime.datetime.now(tz).astimezone(datetime.timezone.utc)
        start_recent = now - datetime.timedelta(days=60)
        end_recent = now + datetime.timedelta(days=60)
        time_range = (start_recent, end_recent)

    # ---- 召回候选缓存（内存，TTL+LRU）----
    cand_cache_enabled = os.getenv("EDGE_AGENT_RAG_CAND_CACHE_ENABLE", os.getenv("EDGE_AGENT_RAG_CACHE_ENABLE", "true")).lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    cand_cache_ttl = int(os.getenv("EDGE_AGENT_RAG_CAND_CACHE_TTL_SEC", os.getenv("EDGE_AGENT_RAG_CACHE_TTL_SEC", "300")) or 300)
    cand_cache_max = int(os.getenv("EDGE_AGENT_RAG_CAND_CACHE_MAX", os.getenv("EDGE_AGENT_RAG_CACHE_MAX", "256")) or 256)
    cand_cache_log = os.getenv("EDGE_AGENT_RAG_CAND_CACHE_LOG", os.getenv("EDGE_AGENT_RAG_CACHE_LOG", "false")).lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    cand_cache_ver = int(os.getenv("EDGE_AGENT_RAG_CAND_CACHE_VERSION", "1") or 1)
    cand_preview_chars = int(os.getenv("EDGE_AGENT_RAG_CAND_PREVIEW_CHARS", str(max(800, RAG_CONTEXT_CHUNK_CHARS))) or 800)

    # schedule cand cache：单独短 TTL，避免日程变化/短期偏差（同时保持命中收益）
    schedule_cache_enabled = os.getenv("EDGE_AGENT_RAG_SCHEDULE_CAND_CACHE_ENABLE", "true").lower() in {"1", "true", "yes", "on"}
    schedule_cache_ttl = int(os.getenv("EDGE_AGENT_RAG_SCHEDULE_CAND_CACHE_TTL_SEC", "120") or 120)
    schedule_cache_max = int(os.getenv("EDGE_AGENT_RAG_SCHEDULE_CAND_CACHE_MAX", str(max(64, cand_cache_max // 2))) or 128)

    is_schedule_cache = bool(schedule_query and schedule_cache_enabled and schedule_cache_ttl > 0)

    # synthesis 不启用候选缓存（推荐模式已走画像直出）
    use_cand_cache = bool(cand_cache_enabled and task_type != "synthesis")
    global _RAG_CAND_CACHE
    global _RAG_SCHEDULE_CAND_CACHE
    if use_cand_cache and (not is_schedule_cache) and _RAG_CAND_CACHE is None and cand_cache_max > 0 and cand_cache_ttl > 0:
        _RAG_CAND_CACHE = _TtlLruCache(maxsize=max(16, cand_cache_max), ttl_s=max(10, cand_cache_ttl))
    if use_cand_cache and is_schedule_cache and _RAG_SCHEDULE_CAND_CACHE is None and schedule_cache_max > 0 and schedule_cache_ttl > 0:
        _RAG_SCHEDULE_CAND_CACHE = _TtlLruCache(maxsize=max(16, schedule_cache_max), ttl_s=max(10, schedule_cache_ttl))

    def _norm_query(q: str) -> str:
        return re.sub(r"\s+", " ", (q or "")).strip().lower()

    def _time_key(rng: Optional[Tuple[datetime.datetime, datetime.datetime]]) -> str:
        if not rng:
            return ""
        try:
            s, e = rng
            return f"{s.isoformat()}..{e.isoformat()}"
        except Exception:
            return "invalid"

    hot_enabled = os.getenv("EDGE_AGENT_RAG_HOT_FIRST_ENABLE", "true").lower() in {"1", "true", "yes", "on"}
    hot_days = int(os.getenv("EDGE_AGENT_RAG_HOT_DAYS", "30") or 30)
    topk_hot = int(os.getenv("EDGE_AGENT_RAG_TOPK_HOT", "12") or 12)
    topk_total = int(os.getenv("EDGE_AGENT_RAG_TOPK_TOTAL", "24") or 24)
    hot_min_hits = int(os.getenv("EDGE_AGENT_RAG_HOT_MIN_HITS", "4") or 4)
    keyword_max_docs = KEYWORD_RECALL_MAX_DOCS
    title_max_docs = TITLE_MATCH_MAX_DOCS
    title_max_chunks = TITLE_MATCH_MAX_CHUNKS
    rerank_top_k = 6
    rerank_max_docs = RERANK_MAX_DOCS

    if wide_recall:
        topk_hot = max(topk_hot, 24)
        topk_total = max(topk_total, 80)
        keyword_max_docs = max(keyword_max_docs, 12)
        title_max_docs = max(title_max_docs, 6)
        title_max_chunks = max(title_max_chunks, 120)
        rerank_top_k = max(rerank_top_k, 24)
        if rerank_max_docs > 0:
            rerank_max_docs = max(rerank_max_docs, 120)
        state["rag_budget_override"] = {
            "EDGE_AGENT_RAG_MAX_ITEMS": "24",
            "EDGE_AGENT_RAG_MAX_TOKENS": "3600",
            "EDGE_AGENT_RAG_ITEM_MAX_TOKENS": "400",
            "EDGE_AGENT_RAG_MIN_ITEMS": "20",
        }

    sim_threshold = float(os.getenv("RAG_DOC_THRESHOLD", "0.65"))
    mem_rev = 0
    if use_cand_cache:
        try:
            from src.db.chat_logger import get_kv_int

            chat_db_path = Path(os.getenv("CHAT_DB_PATH", "artifacts/SQLite/chat.db"))
            mem_rev = int(get_kv_int("memory_rev", default=0, db_path=chat_db_path) or 0)
        except Exception:
            mem_rev = 0

    recall_version = "|".join(
        [
            f"emb={getattr(retriever, 'llama_emb_model', '')}:{getattr(retriever, 'llama_emb_endpoint', '')}:{getattr(retriever, 'emb_dim', '')}",
            f"time={_time_key(time_range)}",
            f"schedule={int(schedule_query)}:{int(schedule_recent)}:{SCHEDULE_RECALL_MAX_DOCS}",
            f"memory={mem_ctx_ready}:{mem_events_count}",
            f"kw={int(KEYWORD_RECALL_ENABLED)}:{KEYWORD_RECALL_MAX_ROWS}:{keyword_max_docs}:{KEYWORD_RECALL_MIN_HITS}",
            f"title={title_max_docs}:{title_max_chunks}",
            f"hot={int(hot_enabled)}:{hot_days}:{topk_hot}:{topk_total}:{hot_min_hits}",
        ]
    )

    cand_cache_key = ""
    cand_cache_hit = False
    rag_cand_cache: dict = {"enabled": bool(use_cand_cache), "hit": False, "decision": router_decision, "intent": intent_tag}
    rag_cand_stats: dict = {}
    rag_schedule_cache: dict = {"enabled": bool(is_schedule_cache), "hit": False, "ttl_sec": schedule_cache_ttl if is_schedule_cache else None}

    kuzu_docs: List[Document] = []
    user_profile: list = list(state.get("user_profile") or [])
    structured_profile = bool(state.get("structured_profile", False)) or bool(user_profile)
    docs: List[Document] = []
    keyword_docs: List[Document] = []
    title_docs: List[Document] = []
    rag_hot: dict = {"enabled": bool(hot_enabled), "cold_used": False}

    cand_cache_obj = _RAG_SCHEDULE_CAND_CACHE if is_schedule_cache else _RAG_CAND_CACHE
    cand_ttl_used = schedule_cache_ttl if is_schedule_cache else cand_cache_ttl

    if use_cand_cache and cand_cache_obj is not None:
        cand_cache_key_raw = (
            f"{user_id}|{task_type}|{domain}|{_norm_query(raw_query)}"
            f"|decision={router_decision}|intent={intent_tag}"
            f"|{recall_version}|rev={mem_rev}|v={cand_cache_ver}"
        )
        cand_cache_key = hashlib.sha1(cand_cache_key_raw.encode("utf-8", errors="ignore")).hexdigest()
        cached = cand_cache_obj.get(cand_cache_key)
        if cached is not None:
            cand_cache_hit = True
            age_ms = int((time.time() - float(cached.get("_ts", time.time()))) * 1000)
            if cand_cache_log:
                _log(f"[rag_cand_cache] hit=1 age_ms={age_ms} mem_rev={mem_rev} key={cand_cache_key[:12]}")
            kuzu_docs = [_deserialize_doc(d) for d in (cached.get("kuzu_docs") or []) if isinstance(d, dict)]
            docs = [_deserialize_doc(d) for d in (cached.get("vector_docs") or []) if isinstance(d, dict)]
            keyword_docs = [_deserialize_doc(d) for d in (cached.get("keyword_docs") or []) if isinstance(d, dict)]
            title_docs = [_deserialize_doc(d) for d in (cached.get("title_docs") or []) if isinstance(d, dict)]
            user_profile = cached.get("user_profile") or []
            structured_profile = bool(cached.get("structured_profile")) or bool(user_profile)
            rag_hot = cached.get("rag_hot") or rag_hot
            rag_cand_stats = cached.get("rag_cand_stats") or {}
            rag_cand_cache = {
                "enabled": True,
                "hit": True,
                "age_ms": age_ms,
                "ttl_sec": int(cand_ttl_used),
                "key": cand_cache_key[:12],
                "mem_rev": mem_rev,
                "size": int(rag_cand_stats.get("candidates_in") or 0),
                "decision": router_decision,
                "intent": intent_tag,
            }
            if is_schedule_cache:
                rag_schedule_cache = {"enabled": True, "hit": True, "age_ms": age_ms, "ttl_sec": int(schedule_cache_ttl)}
        else:
            if cand_cache_log:
                _log(f"[rag_cand_cache] hit=0 mem_rev={mem_rev} key={cand_cache_key[:12]}")
            rag_cand_cache = {
                "enabled": True,
                "hit": False,
                "ttl_sec": int(cand_ttl_used),
                "key": cand_cache_key[:12],
                "mem_rev": mem_rev,
                "decision": router_decision,
                "intent": intent_tag,
            }
            if is_schedule_cache:
                rag_schedule_cache = {"enabled": True, "hit": False, "ttl_sec": int(schedule_cache_ttl)}

    if not cand_cache_hit:
        memory_events = state.get("memory_events") or []
        memory_citations = state.get("memory_citations") or []

        def _to_text(value: object) -> str:
            if value is None:
                return ""
            if isinstance(value, str):
                return value.strip()
            try:
                return str(value).strip()
            except Exception:
                return ""

        for ev in memory_events:
            title = _to_text(ev.get("summary"))
            start_at = _to_text(ev.get("start_ts"))
            text = f"{start_at} {title}".strip()
            if not text:
                continue
            kuzu_docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "doc_id": ev.get("id"),
                        "source_type": "event",
                        "score": ev.get("score", 0),
                        "start_at": start_at,
                        "event_type": ev.get("event_type") or "",
                    },
                )
            )

        for cite in memory_citations:
            evidence = (cite.get("evidence") or "").strip()
            if not evidence:
                continue
            kuzu_docs.append(
                Document(
                    page_content=evidence,
                    metadata={
                        "doc_id": cite.get("id"),
                        "source_type": "memory",
                        "score": cite.get("score", 0),
                        "predicate": cite.get("predicate") or "",
                    },
                )
            )


    if task_type == "synthesis" and user_profile:
        _log("Advisor mode: Profile found, skipping vector search to prevent pollution.")
        rag_hot_out = {"enabled": bool(hot_enabled), "cold_used": False, "hot_skipped": True}
        return {
            "retrieved_docs": [],
            "user_profile": user_profile,
            "rag_cand_cache": rag_cand_cache,
            "rag_cand_stats": rag_cand_stats,
            "rag_cache": rag_cand_cache,
            "rag_hot": rag_hot_out,
        }

    # 向量检索（召回阶段：可缓存）
    if not cand_cache_hit:
        rag_hot = {"enabled": bool(hot_enabled), "cold_used": False}
        docs = []
        if skip_vector:
            rag_hot["hot_skipped"] = True
        else:
            # 热优先：仅在无显式时间窗且非日程查询时启用（避免破坏用户的时间意图）
            if hot_enabled and (time_range is None) and (not schedule_query):
                try:
                    now_utc = datetime.datetime.now(datetime.timezone.utc)
                    hot_start = now_utc - datetime.timedelta(days=max(1, int(hot_days)))
                    hot_end = now_utc + datetime.timedelta(days=3650)
                    docs_hot = retriever.retrieve(
                        raw_query,
                        top_k=max(1, int(topk_hot)),
                        time_range=(hot_start, hot_end),
                    )
                    rag_hot["hot_docs"] = len(docs_hot)

                    hot_hits = 0
                    for d in docs_hot:
                        score = d.metadata.get("score", 0)
                        if score < 0:
                            score = 1.0 / (1.0 + abs(score))
                        if score >= sim_threshold:
                            hot_hits += 1
                    rag_hot["hot_hits"] = hot_hits

                    if hot_hits >= max(0, int(hot_min_hits)):
                        docs = docs_hot
                    else:
                        docs_cold = retriever.retrieve(raw_query, top_k=max(1, int(topk_total)), time_range=None)
                        rag_hot["cold_used"] = True
                        rag_hot["cold_docs"] = len(docs_cold)
                        docs = _dedupe_docs(docs_hot + docs_cold)[: max(1, int(topk_total))]
                except Exception as e:
                    rag_hot["error"] = str(e)
                    docs = retriever.retrieve(raw_query, top_k=30, time_range=time_range)
            else:
                docs = retriever.retrieve(raw_query, top_k=30, time_range=time_range)
    filtered_docs = []
    scored_docs: list[tuple[float, Document]] = []
    for d in docs:
        score = _normalize_score(d.metadata.get("score", 0))
        scored_docs.append((score, d))
        if score >= sim_threshold:
            filtered_docs.append(d)
    if not filtered_docs and scored_docs:
        fallback_k = int(os.getenv("RAG_FALLBACK_TOPK", "3"))
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        filtered_docs = [d for _, d in scored_docs[: max(1, fallback_k)]]
        _log(
            "vector threshold removed all docs; fallback keep top %s (threshold=%s)",
            len(filtered_docs),
            sim_threshold,
        )
    if schedule_query and filtered_docs:
        filtered_docs = [
            d
            for d in filtered_docs
            if _is_schedule_doc(d.page_content)
            or d.metadata.get("source_type") not in {"memory"}
        ]
        if SCHEDULE_RECALL_MAX_DOCS > 0:
            filtered_docs = filtered_docs[:SCHEDULE_RECALL_MAX_DOCS]

    if not cand_cache_hit:
        table = None
        try:
            table = retriever.store.table
        except Exception as e:
            _log(f"lancedb table error: {e}")

        if table is not None and KEYWORD_RECALL_ENABLED:
            try:
                keyword_docs = _keyword_recall_docs(
                    raw_query,
                    table,
                    KEYWORD_RECALL_MAX_ROWS,
                    keyword_max_docs,
                    KEYWORD_RECALL_MIN_HITS,
                    time_range=time_range,
                )
                if keyword_docs:
                    _log(f"keyword recall hits: {len(keyword_docs)} chunks")
            except Exception as e:
                _log(f"keyword recall error: {e}")
        if schedule_query and keyword_docs:
            keyword_docs = [d for d in keyword_docs if _is_schedule_doc(d.page_content)]

        if table is not None:
            try:
                title_doc_ids = _find_title_doc_ids(raw_query, table, title_max_docs, time_range=time_range)
                for doc_id in title_doc_ids:
                    title_docs.extend(
                        _load_doc_chunks(
                            doc_id,
                            table,
                            title_max_chunks,
                            match_source="title",
                            time_range=time_range,
                        )
                    )
                if title_docs:
                    _log(f"title match hits: {len(title_docs)} chunks from {len(title_doc_ids)} doc(s)")
            except Exception as e:
                _log(f"title match error: {e}")

    if attachment_doc_ids:
        try:
            table_for_session = getattr(retriever, "store", None)
            table_for_session = table_for_session.table if table_for_session is not None else None
            if table_for_session is not None:
                for doc_id in attachment_doc_ids:
                    if not doc_id:
                        continue
                    session_docs.extend(
                        _load_doc_chunks(
                            doc_id,
                            table_for_session,
                            SESSION_DOC_MAX_CHUNKS,
                            match_source="session_uploads",
                            time_range=None,
                        )
                    )
                if session_docs:
                    _log(f"session upload hits: {len(session_docs)} chunks from {len(attachment_doc_ids)} doc(s)")
        except Exception as e:
            _log(f"session upload load error: {e}")

    if not rag_cand_stats:
        by_source = {
            "kuzu": len(kuzu_docs),
            "vector": len(docs),
            "keyword": len(keyword_docs),
            "title": len(title_docs),
            "session": len(session_docs),
        }
        rag_cand_stats = {
            "candidates_in": int(sum(by_source.values())),
            "by_source": by_source,
            "vector_after_threshold": len(filtered_docs),
        }

    if use_cand_cache and (not cand_cache_hit) and cand_cache_obj is not None and cand_cache_key:
        try:
            cand_cache_obj.set(
                cand_cache_key,
                {
                    "_ts": time.time(),
                    "kuzu_docs": [_serialize_doc(d, source="kuzu", preview_chars=cand_preview_chars) for d in kuzu_docs],
                    "vector_docs": [_serialize_doc(d, source="lance", preview_chars=cand_preview_chars) for d in docs],
                    "keyword_docs": [_serialize_doc(d, source="keyword", preview_chars=cand_preview_chars) for d in keyword_docs],
                    "title_docs": [_serialize_doc(d, source="title", preview_chars=cand_preview_chars) for d in title_docs],
                    "user_profile": user_profile,
                    "structured_profile": structured_profile,
                    "rag_hot": rag_hot,
                    "rag_cand_stats": rag_cand_stats,
                },
            )
            if isinstance(rag_cand_cache, dict) and rag_cand_cache.get("enabled") and "size" not in rag_cand_cache:
                rag_cand_cache["size"] = int(rag_cand_stats.get("candidates_in") or 0)
        except Exception:
            pass

    candidate_docs = keyword_docs if keyword_docs else filtered_docs
    if schedule_query:
        # schedule 场景：仍然做过滤/去重/截断，避免缓存里混入非日程文本
        def _keep_schedule_doc(d: Document) -> bool:
            meta = d.metadata or {}
            st = (meta.get("source_type") or "").strip().lower()
            if st and st not in {"memory"}:
                return True
            return _is_schedule_doc(d.page_content)

        session_docs = [d for d in session_docs if _keep_schedule_doc(d)]
        kuzu_docs = [d for d in kuzu_docs if _keep_schedule_doc(d)]
        title_docs = [d for d in title_docs if _keep_schedule_doc(d)]
        candidate_docs = [d for d in candidate_docs if _keep_schedule_doc(d)]

        merged = _dedupe_docs(session_docs + kuzu_docs + title_docs + candidate_docs)
        if SCHEDULE_RECALL_MAX_DOCS > 0:
            merged = merged[:SCHEDULE_RECALL_MAX_DOCS]
        result = {
            "retrieved_docs": merged,
            "user_profile": user_profile,
            "rag_cand_cache": rag_cand_cache,
            "rag_cand_stats": rag_cand_stats,
            "rag_schedule_cache": rag_schedule_cache,
            "rag_cache": rag_cand_cache,
            "rag_hot": rag_hot,
            "rerank_stats": None,
        }
        return result
    title_min_score_env = os.getenv("EDGE_AGENT_RERANK_TITLE_MIN_SCORE", "0.15")
    try:
        title_min_score = float(title_min_score_env)
    except Exception:
        title_min_score = 0.15
    if title_min_score < 0:
        title_min_score = None

    combined_docs = session_docs + kuzu_docs + title_docs + candidate_docs
    merged, rerank_stats = rerank(
        raw_query,
        combined_docs,
        top_k=rerank_top_k,
        return_stats=True,
        force=bool(title_docs),
        title_min_score=title_min_score,
        max_docs=rerank_max_docs,
    )
    merged = _dedupe_docs(merged)
    result = {
        "retrieved_docs": merged,
        "user_profile": user_profile,
        "rag_cand_cache": rag_cand_cache,
        "rag_cand_stats": rag_cand_stats,
        "rag_schedule_cache": rag_schedule_cache,
        "rag_cache": rag_cand_cache,
        "rag_hot": rag_hot,
        "rerank_stats": rerank_stats,
    }
    return result


def rag_generate_node(state: AgentState) -> Dict:
    """生成节点：根据画像或检索结果生成回答。"""
    _log("generate: start")
    from src.llm.local_llm import get_base_llm

    llm = get_base_llm()
    hits = state.get("retrieved_docs", [])
    user_profile = state.get("user_profile", [])
    structured_profile = bool(state.get("structured_profile", False))
    task_type = (state.get("task_type") or "").lower()
    domain = (state.get("domain") or "").lower()
    session_context = (state.get("ephemeral_context") or "").strip()
    if session_context and _has_deictic_ref(state["query"]):
        kept = [d for d in hits if (d.metadata or {}).get("match_source") == "session_uploads"]
        if kept:
            hits = kept
        else:
            _log("Ephemeral context present for deictic query; keeping retrieved docs.")

    # 推荐模式且有画像：只用画像，跳过检索上下文
    if task_type == "synthesis" and structured_profile:
        if not user_profile:
            cleaned = "目前没有记录到与你当前问题匹配的偏好。你可以补充告诉我你喜欢或不喜欢什么。"
            messages = (state.get("messages") or []) + [AIMessage(content=cleaned)]
            return {"rag_answer": cleaned, "messages": messages}
        _log(f"Generating recommendation using ONLY profile ({len(user_profile)} items).")
        profile_names = [p.get("name") or "" for p in user_profile[:20]]
        profile_str = ", ".join(profile_names)

        if domain == "food":
            system_prompt = f"""
你现在是一位**米其林主厨**。你的任务是基于用户的【库存/偏好】设计晚餐。

【库存清单】：{profile_str}

【逻辑判断法则（核心）】：
1. 分类处理：
   - 原材料（牛肉、芹菜、五花肉等）：必须进行烹饪组合（如“芹菜炒牛肉”）。
   - 成品菜（披萨、寿司、汉堡等）：可以直接推荐或搭配饮品，严禁把原材料强行塞进成品菜（不要做“五花肉披萨”等黑暗料理）。
2. 组合禁忌：
   - 单次只选一种肉类，避免“鸡肉+牛肉”同锅（火锅除外）。
   - 合理搭配：肉类+蔬菜优先；肉类+肉类谨慎，除非是拼盘。
   - 过滤噪音：清单里如果有非食物（地名、人名、编程语言、店名），直接忽略，不要做进菜里。
3. 分量与区分度：
   - 推荐 3 个方案，每个方案风格有区分度（炒/炖/主食等）。

【强制输出格式（Markdown）】：
请严格按以下格式输出，每个方案之间空一行：

### 方案 1：[菜名]
- **核心组合**：[食材A] + [食材B]
- **主厨点评**：[20字以内的简短点评]

### 方案 2：[菜名]
- **核心组合**：...
- **主厨点评**：...

### 方案 3：[菜名]
- **核心组合**：...
- **主厨点评**：...
"""
            user_prompt = f"【用户偏好/库存】\n{profile_str}\n\n【用户需求】\n{state['query']}\n\n请设计 3 道不同的晚餐方案，务必按格式输出。"

        elif domain == "place":
            system_prompt = f"""
你是一名专业的城市规划师。
【用户偏好】：{profile_str}

任务：
1) 只基于偏好子集推荐 2~3 个地点/场景。
2) 不要合并冲突属性；忽略无关词。
3) 每个方案解释与偏好的对应关系，保持格式清晰。
"""
            user_prompt = f"用户需求：{state['query']}\n请给出地点/场景建议。"

        else:
            system_prompt = f"你是智能顾问。基于以下用户标签：{profile_str}。挑选相关标签回答用户问题：{state['query']}。保持简洁，有理由。"
            user_prompt = "请给出 2~3 条建议。"

        system_prompt += "\n输出格式：请使用要点或分行，避免整段长文。"
        rag_temperature = float(os.getenv("RAG_TEMPERATURE", "0.2") or 0.2)
        answer = llm.generate_from_text(
            user_prompt,
            system_prompt=system_prompt,
            task="chat",
            max_new_tokens=RAG_ADVISOR_MAX_NEW_TOKENS,
            temperature=rag_temperature,
            caller="rag_retrieve",
        )
        cleaned = _clean_answer(answer)
        if "###" in cleaned:
            cleaned = re.sub(r"(?<!\n)(###)", r"\n\1", cleaned).strip()
        messages = (state.get("messages") or []) + [AIMessage(content=cleaned)]
        return {"rag_answer": cleaned, "messages": messages}

    # --- 标准 RAG 模式 ---
    mem_ctx = (state.get("memory_context_text") or "").strip()
    if mem_ctx and not _is_schedule_query(state.get("query") or ""):
        keywords = _extract_keywords(state.get("query") or "")
        if keywords:
            filtered_lines: List[str] = []
            for line in mem_ctx.splitlines():
                line_l = line.lower()
                hit = False
                for kw in keywords:
                    if not kw:
                        continue
                    if kw.isascii():
                        if kw in line_l:
                            hit = True
                            break
                    else:
                        if kw in line:
                            hit = True
                            break
                if hit:
                    filtered_lines.append(line)
            mem_ctx = "\n".join(filtered_lines)
    memory_block = ""
    if mem_ctx:
        mem_ctx_bullets = mem_ctx.replace("\n", "\n- ")
        memory_block = f"[Memory]\n- {mem_ctx_bullets}"

    session_block = f"[Session]\n{session_context}" if session_context else ""

    doc_items = []
    doc_groups: Dict[str, Dict[str, Any]] = {}
    max_agg_chunks = int(os.getenv("EDGE_AGENT_DOC_AGG_MAX_CHUNKS", "4") or 4)
    max_agg_chars = int(os.getenv("EDGE_AGENT_DOC_AGG_MAX_CHARS", "1200") or 1200)
    for d in hits:
        meta = getattr(d, "metadata", {}) or {}
        meta = meta if isinstance(meta, dict) else {}
        doc_id = str(meta.get("doc_id") or meta.get("id") or meta.get("source") or "").strip()
        if not doc_id:
            doc_id = str(uuid.uuid4())
        group = doc_groups.setdefault(
            doc_id,
            {
                "label": _extract_file_label(meta) or "",
                "chunks": [],
                "score": meta.get("score"),
            },
        )
        content = d.page_content.replace("\n", " ").strip()
        pos = meta.get("pos")
        group["chunks"].append((pos, content, meta.get("score")))
        if isinstance(meta.get("score"), (int, float)):
            score_val = float(meta.get("score") or 0.0)
            if group.get("score") is None or score_val > float(group.get("score") or 0.0):
                group["score"] = score_val
    for i, (doc_id, group) in enumerate(doc_groups.items()):
        chunks = group["chunks"]
        chunks.sort(key=lambda x: (x[0] if x[0] is not None else 10**9))
        merged_parts = []
        total_len = 0
        for _, content, _score in chunks[: max(1, max_agg_chunks)]:
            if not content:
                continue
            if RAG_CONTEXT_CHUNK_CHARS > 0 and len(content) > RAG_CONTEXT_CHUNK_CHARS:
                content = content[:RAG_CONTEXT_CHUNK_CHARS]
            if total_len + len(content) > max_agg_chars:
                remain = max_agg_chars - total_len
                if remain <= 0:
                    break
                content = content[:remain]
            merged_parts.append(content)
            total_len += len(content)
            if total_len >= max_agg_chars:
                break
        merged_text = " ".join(p for p in merged_parts if p).strip()
        label = group.get("label") or ""
        label_part = f"[{label}] " if label else ""
        doc_items.append(
            {
                "text": f"[{i+1}] {label_part}{merged_text}",
                "score": group.get("score"),
                "source_id": doc_id,
            }
        )

    budget_env = None
    if isinstance(state.get("rag_budget_override"), dict):
        try:
            budget_env = {**os.environ, **state.get("rag_budget_override")}
        except Exception:
            budget_env = state.get("rag_budget_override")
    context_str, budget_stats = build_rag_context(
        memory_text=memory_block,
        session_text=session_block,
        doc_items=doc_items,
        env=budget_env,
    )
    try:
        if budget_stats.get("enabled"):
            _log(
                "rag_budget docs_in=%s uniq=%s out=%s items=%s tok≈%s truncated=%s dropped=%s",
                budget_stats.get("docs_in"),
                budget_stats.get("docs_uniq"),
                budget_stats.get("docs_out"),
                budget_stats.get("items_out"),
                budget_stats.get("tokens_est"),
                budget_stats.get("truncated_items"),
                budget_stats.get("dropped_by_budget"),
            )
    except Exception:
        pass

    system_prompt = (
        "你是智能助手。请基于参考资料回答问题。\n"
        "Memory 段是结构化事实/事件与证据片段；若与用户当前输入冲突，以用户输入为准，并提示冲突。\n"
        "若与检索证据冲突，以检索证据为准。\n"
        "下面的参考资料可能被截断；只提取与问题直接相关的要点。\n"
        "如果资料不足以回答，请明确说明缺失信息，不要编造。\n"
        "如果资料不足，请根据常识简短回答，并标注“基于常识”。\n"
        "回答要自然、简洁。"
    )
    if hits and _need_structured_output(state.get("query", "")):
        system_prompt += (
            "\n当问题涉及筛选/对比/名单/嫌疑人时，请用表格或分行结构输出。"
            "\n输出字段建议：序号、来源文件、关键信息、与条件的匹配理由。"
            "\n如果无法判定唯一结果，也要列出候选并说明缺失条件。"
        )
    if session_context:
        system_prompt = (
            "\u4f60\u662f\u667a\u80fd\u52a9\u624b\u3002\u8bf7\u4f18\u5148\u4f7f\u7528\u672c\u6b21\u4f1a\u8bdd\u4e0a\u4f20\u6587\u4ef6/\u56fe\u7247\u7684\u89e3\u6790\u7ed3\u679c\u56de\u7b54\u3002\n"
            "\u5982\u679c\u6ca1\u6709\u76f8\u5173\u5185\u5bb9\uff0c\u518d\u4f7f\u7528\u53c2\u8003\u8d44\u6599\u3002\n"
        ) + system_prompt

    user_prompt = f"【参考资料】\n{context_str}\n\n【用户问题】\n{state['query']}"

    system_prompt += "\nAnswer completely. If the question asks for a list or count, include all items."
    system_prompt += "\n输出格式：请使用要点或分行，避免整段长文。"
    rag_temperature = float(os.getenv("RAG_TEMPERATURE", "0.2") or 0.2)
    answer = llm.generate_from_text(
        user_prompt,
        system_prompt=system_prompt,
        task="chat",
        max_new_tokens=RAG_MAX_NEW_TOKENS,
        temperature=rag_temperature,
        caller="rag_retrieve",
    )
    cleaned = _clean_answer(answer)
    if _is_schedule_query(state["query"]):
        cleaned = _strip_schedule_notes(cleaned)
    conflict_note = (state.get("memory_conflict_note") or "").strip()
    if conflict_note:
        cleaned = f"{cleaned}\n\n澄清：{conflict_note}"

    # --- 面向用户的来源脚注（优先文件名，避免后端名）---
    cleaned = _append_sources_footer(cleaned, hits)

    messages = (state.get("messages") or []) + [AIMessage(content=cleaned)]
    return {"rag_answer": cleaned, "messages": messages, "rag_budget": budget_stats}


def _clean_answer(text: str) -> str:
    """清洗 LLM 可能输出的前缀。"""
    t = (text or "").strip()
    for prefix in ["Assistant:", "System:", "User:", "AI:"]:
        if t.lower().startswith(prefix.lower()):
            t = t[len(prefix):].strip()
    return t


def _strip_schedule_notes(text: str) -> str:
    lines = (text or "").splitlines()
    kept: List[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            kept.append(line)
            continue
        if stripped.startswith(("（注", "(注", "注：", "注:")):
            continue
        if "偏好" in stripped and ("无关" in stripped or "安排" in stripped):
            continue
        kept.append(line)
    return "\n".join(kept).strip()
