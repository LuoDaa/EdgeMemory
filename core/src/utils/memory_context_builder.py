from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Tuple


def _parse_bool(value: str | None, default: bool = False) -> bool:
    """解析布尔值配置。"""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    """解析整型配置。"""
    if value is None:
        return default
    try:
        return int(value)
    except Exception:
        return default


def _sha1_12(text: str) -> str:
    """计算短哈希用于去重。"""
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:12]


def _tok_estimate_approx(text: str) -> int:
    """近似估算 token 数。"""
    # 近似：中文/英文混合场景通常 1 token ~ 3-4 chars（粗估足够用于预算裁剪）
    return max(1, len(text) // 4)


def _tok_estimate_tiktoken(text: str) -> Optional[int]:
    """使用 tiktoken 精确估算 token 数。"""
    try:
        import tiktoken  # type: ignore
    except Exception:
        return None
    try:
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return None


def estimate_tokens(text: str, mode: str = "approx") -> int:
    """根据指定策略估算 token 数。"""
    mode = (mode or "approx").strip().lower()
    if mode == "tiktoken":
        n = _tok_estimate_tiktoken(text)
        if n is not None:
            return max(1, int(n))
    return _tok_estimate_approx(text)


def clip_to_tokens(text: str, max_tokens: int, *, estimator: str = "approx") -> str:
    """按 token 预算裁剪文本。"""
    max_tokens = int(max_tokens)
    if max_tokens <= 0:
        return ""
    if estimate_tokens(text, mode=estimator) <= max_tokens:
        return text
    # 近似裁剪：按字符裁
    max_chars = max_tokens * 4
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "…(truncated)"


@dataclass(frozen=True)
class RagBudgetConfig:
    """RAG 预算配置。"""
    enabled: bool
    max_items: int
    max_tokens: int
    item_max_tokens: int
    min_items: int
    estimator: str


def load_rag_budget(env: os._Environ[str] | dict[str, str] | None = None) -> RagBudgetConfig:
    """从环境变量加载 RAG 预算配置。"""
    env2 = env or os.environ
    enabled = _parse_bool(env2.get("EDGE_AGENT_RAG_BUDGET_ENABLE", "true"), True)
    return RagBudgetConfig(
        enabled=enabled,
        max_items=max(1, _parse_int(env2.get("EDGE_AGENT_RAG_MAX_ITEMS"), 8)),
        max_tokens=max(64, _parse_int(env2.get("EDGE_AGENT_RAG_MAX_TOKENS"), 1200)),
        item_max_tokens=max(32, _parse_int(env2.get("EDGE_AGENT_RAG_ITEM_MAX_TOKENS"), 220)),
        min_items=max(0, _parse_int(env2.get("EDGE_AGENT_RAG_MIN_ITEMS"), 3)),
        estimator=(env2.get("EDGE_AGENT_RAG_TOKEN_ESTIMATOR", "approx") or "approx").strip(),
    )


def build_rag_context(
    *,
    memory_text: str = "",
    session_text: str = "",
    doc_items: Iterable[dict[str, Any]] = (),
    env: os._Environ[str] | dict[str, str] | None = None,
) -> Tuple[str, dict[str, Any]]:
    """
    将 RAG 参考资料拼装成“可控预算”的 prompt context。

    doc_items 结构（最少字段）：
      - text: str
      - score: float|None
      - source_id: str|None (用于去重)
    """
    cfg = load_rag_budget(env)
    estimator = cfg.estimator

    # 旧逻辑：直接拼
    if not cfg.enabled:
        parts = []
        if memory_text.strip():
            parts.append(memory_text.strip())
        if session_text.strip():
            parts.append(session_text.strip())
        for d in doc_items:
            t = str(d.get("text") or "").strip()
            if t:
                parts.append(t)
        joined = "\n".join(parts) if parts else "暂无参考资料"
        return joined, {"enabled": False, "tokens": estimate_tokens(joined, mode=estimator)}

    pinned: list[dict[str, Any]] = []
    if memory_text.strip():
        pinned.append({"type": "memory", "text": memory_text.strip(), "pin": True, "source_id": "memory"})
    if session_text.strip():
        pinned.append({"type": "session", "text": session_text.strip(), "pin": True, "source_id": "session"})

    # 1) docs 去重
    seen: set[str] = set()
    uniq_docs: list[dict[str, Any]] = []
    in_docs = 0
    for it in doc_items:
        in_docs += 1
        text = str(it.get("text") or "").strip()
        if not text:
            continue
        source_id = str(it.get("source_id") or "").strip()
        key = source_id or _sha1_12(text[:600])
        if key in seen:
            continue
        seen.add(key)
        score_val = it.get("score")
        try:
            score = float(score_val) if score_val is not None else 0.0
        except Exception:
            score = 0.0
        uniq_docs.append({"type": "doc", "text": text, "score": score, "source_id": source_id or key})

    uniq_docs.sort(key=lambda x: float(x.get("score") or 0.0), reverse=True)

    # 2) 预算裁剪：pinned 先放，doc 再放
    max_items = cfg.max_items
    max_tokens = cfg.max_tokens
    item_max_tokens = cfg.item_max_tokens
    min_docs = max(0, cfg.min_items)
    pinned_count = len(pinned)
    doc_max = max(0, max_items - pinned_count)
    if doc_max < min_docs:
        doc_max = min_docs

    out_chunks: list[str] = []
    used_tokens = 0
    truncated_items = 0
    dropped_by_budget = 0
    out_docs = 0

    def add_chunk(raw: str, *, force: bool = False) -> bool:
        nonlocal used_tokens, truncated_items
        chunk = clip_to_tokens(raw, item_max_tokens, estimator=estimator)
        tok = estimate_tokens(chunk, mode=estimator)
        if used_tokens + tok <= max_tokens:
            out_chunks.append(chunk)
            used_tokens += tok
            return True
        if not force:
            return False
        remain = max(32, max_tokens - used_tokens)
        chunk2 = clip_to_tokens(chunk, remain, estimator=estimator)
        tok2 = estimate_tokens(chunk2, mode=estimator)
        if used_tokens + tok2 > max_tokens:
            return False
        if chunk2 != chunk:
            truncated_items += 1
        out_chunks.append(chunk2)
        used_tokens += tok2
        return True

    for p in pinned:
        if not add_chunk(str(p["text"]), force=True):
            # 极端情况下：预算太小，至少保留一个“提示”行
            if not out_chunks:
                out_chunks.append("[Context truncated due to budget]")
            break

    for d in uniq_docs:
        if out_docs >= doc_max:
            break
        force = out_docs < min_docs
        if add_chunk(str(d["text"]), force=force):
            out_docs += 1
        else:
            dropped_by_budget += 1

    context = "\n".join(out_chunks) if out_chunks else "暂无参考资料"
    stats = {
        "enabled": True,
        "max_items": max_items,
        "max_tokens": max_tokens,
        "item_max_tokens": item_max_tokens,
        "min_items": min_docs,
        "estimator": estimator,
        "docs_in": in_docs,
        "docs_uniq": len(uniq_docs),
        "docs_out": out_docs,
        "items_out": len(out_chunks),
        "tokens_est": used_tokens,
        "truncated_items": truncated_items,
        "dropped_by_budget": dropped_by_budget,
    }
    return context, stats
