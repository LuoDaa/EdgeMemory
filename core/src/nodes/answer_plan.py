from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List

from langchain_core.documents import Document

from src.llm.local_llm import get_base_llm
from src.state import AgentState


def _extract_json(text: str) -> dict:
    """尽量从模型输出中提取 JSON。"""
    if not text:
        return {}
    raw = text.strip()
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.S | re.I)
    if match:
        try:
            return json.loads(match.group(1))
        except Exception:
            return {}
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    frag = raw[start : end + 1]
    try:
        return json.loads(frag)
    except Exception:
        return {}


def _build_doc_items(docs: List[Document], max_preview: int = 600) -> List[Dict[str, str]]:
    """将检索到的文档整理为 LLM 可读的候选列表（按 doc_id 聚合）。"""
    grouped: Dict[str, Dict[str, Any]] = {}
    for idx, doc in enumerate(docs):
        meta = getattr(doc, "metadata", {}) or {}
        doc_id = str(meta.get("doc_id") or meta.get("id") or f"idx_{idx}")
        entry = grouped.setdefault(
            doc_id,
            {
                "doc_id": doc_id,
                "source_type": str(meta.get("source_type") or meta.get("source") or ""),
                "score": None,
                "preview_parts": [],
            },
        )
        score = meta.get("score")
        if isinstance(score, (int, float)):
            if entry["score"] is None or score > float(entry["score"]):
                entry["score"] = score
        preview = str(meta.get("preview") or getattr(doc, "page_content", "") or "").strip()
        if preview:
            if len(preview) > max_preview:
                preview = preview[:max_preview]
            if len(entry["preview_parts"]) < 2:
                entry["preview_parts"].append(preview)
    items: List[Dict[str, str]] = []
    for entry in grouped.values():
        preview = " ".join(entry["preview_parts"]).strip()
        if len(preview) > max_preview:
            preview = preview[:max_preview]
        items.append(
            {
                "doc_id": entry["doc_id"],
                "source_type": entry["source_type"],
                "score": entry["score"] if isinstance(entry["score"], (int, float)) else None,
                "preview": preview,
            }
        )
    return items


def _plan_with_llm(query: str, *, items: List[Dict[str, str]], keyphrases: List[str], has_ephemeral: bool, max_selected: int, memory_ctx: str) -> dict:
    """调用 LLM 选择证据与澄清策略。"""
    q = (query or "").strip()
    if not q:
        return {}
    llm = get_base_llm()
    prompt = f"""你是 RAG 证据选择器，只输出一个 JSON 对象（不要 markdown）。
输出字段定义：
- selected_doc_ids: 选择的 doc_id 列表（建议来自候选）
- need_clarify: 是否需要澄清
- clarify_question: 仅当 need_clarify=true 时给出中文澄清问题
- confidence: 0-1
- reason: 简短理由
提示：
- selected_doc_ids 尽量不超过 {max_selected}。
- 如果记忆上下文已足够回答，可以不选择任何文档。
- 如果用户指向上传文档但未命中，可考虑 need_clarify=true，并询问文件名或关键字。

keyphrases: {keyphrases}
mem_context: {memory_ctx}
ephemeral_context={str(bool(has_ephemeral)).lower()}
Docs: {items}
用户问题：{q}"""
    raw = llm.generate_from_text(prompt, task="route", caller="answer_plan_llm")
    return _extract_json(raw or "")


def answer_plan_node(state: AgentState) -> Dict:
    """
    AnswerPlan：用 LLM 决定证据选择与澄清问题。
    """
    decision = (state.get("router_decision") or "").strip().lower()
    if decision not in {"rag", "advisor"}:
        return {}

    query = (state.get("raw_query") or state.get("query") or "").strip()
    docs: List[Document] = list(state.get("retrieved_docs") or [])
    plan = state.get("query_plan") or {}
    spec = plan.get("query_spec") if isinstance(plan, dict) else {}
    keyphrases = spec.get("keyphrases") if isinstance(spec, dict) else []
    if not isinstance(keyphrases, list):
        keyphrases = []

    max_selected = int(os.getenv("EDGE_AGENT_ANSWERPLAN_MAX_SELECTED", "6") or 6)
    wide_recall_markers = ("全部", "所有", "对比", "比较", "筛选", "匹配", "嫌疑人", "凶手", "名单", "清单", "列表")
    if any(m in query for m in wide_recall_markers):
        max_selected = max(max_selected, 20)
    has_ephemeral = bool((state.get("ephemeral_context") or "").strip())
    memory_ctx = str(state.get("memory_context_text") or "").strip()

    items = _build_doc_items(docs)
    llm_out = {}
    try:
        llm_out = _plan_with_llm(
            query,
            items=items,
            keyphrases=keyphrases,
            has_ephemeral=has_ephemeral,
            max_selected=max_selected,
            memory_ctx=memory_ctx,
        )
    except Exception:
        llm_out = {}

    selected_ids = []
    for doc_id in _coerce_list(llm_out.get("selected_doc_ids") if isinstance(llm_out, dict) else []):
        did = str(doc_id).strip()
        if did:
            selected_ids.append(did)
    selected_ids = selected_ids[:max_selected]

    doc_map: Dict[str, List[Document]] = {}
    for doc in docs:
        meta = getattr(doc, "metadata", {}) or {}
        doc_id = str(meta.get("doc_id") or meta.get("id") or "")
        if not doc_id:
            continue
        doc_map.setdefault(doc_id, []).append(doc)
    selected_docs: List[Document] = []
    for did in selected_ids:
        group = doc_map.get(did)
        if group:
            selected_docs.extend(group)

    need_clarify = bool(llm_out.get("need_clarify")) if isinstance(llm_out, dict) else False
    clarify_q = str(llm_out.get("clarify_question") or "").strip() if isinstance(llm_out, dict) else ""
    if need_clarify and not clarify_q:
        clarify_q = "请说明你要引用的文件名或关键字。"

    answer_plan = {
        "question_intent": plan.get("task_type") if isinstance(plan, dict) else "",
        "keyphrases": keyphrases,
        "selected": len(selected_docs),
        "need_clarify": bool(need_clarify),
        "clarify_question": clarify_q,
        "confidence": float(llm_out.get("confidence") or 0.0) if isinstance(llm_out, dict) else 0.0,
        "reason": str(llm_out.get("reason") or "").strip() if isinstance(llm_out, dict) else "",
    }

    out: Dict = {"answer_plan": answer_plan, "retrieved_docs": selected_docs}
    if need_clarify and clarify_q:
        out["router_decision"] = "clarify"
        out["clarify_answer"] = clarify_q
    return out


def _coerce_list(value):
    """把单值或空值规整为列表。"""
    if isinstance(value, list):
        return value
    if value is None:
        return []
    return [value]
