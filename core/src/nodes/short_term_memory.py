from __future__ import annotations

import os
from typing import Any, Dict, List

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from src.llm.local_llm import get_base_llm, is_fg_llm_strict
from src.state import AgentState

WINDOW_SIZE = int(os.getenv("MESSAGE_WINDOW_SIZE", "20"))
SUMMARY_ENABLED = os.getenv("SUMMARY_ENABLED", "false").lower() in {"1", "true", "yes", "on"}
SUMMARY_MIN_NEW = int(os.getenv("SUMMARY_MIN_NEW", "20"))
SUMMARY_MAX_CHARS = int(os.getenv("SUMMARY_MAX_CHARS", "1200"))


def _role_name(msg: BaseMessage) -> str:
    """将消息类型映射为角色名称。"""
    if isinstance(msg, HumanMessage):
        return "user"
    if isinstance(msg, AIMessage):
        return "assistant"
    if isinstance(msg, SystemMessage):
        return "system"
    return "user"


def _messages_to_text(messages: List[BaseMessage]) -> str:
    """将消息窗口整理为可摘要的纯文本。"""
    lines = []
    for m in messages:
        role = _role_name(m)
        content = str(getattr(m, "content", "") or "").strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _summarize(summary: str, new_messages: List[BaseMessage]) -> str:
    """用新消息更新摘要文本。"""
    llm = get_base_llm()
    new_text = _messages_to_text(new_messages)
    priority = "background" if is_fg_llm_strict() else "foreground"
    prompt = (
        "Update the running summary using the new dialogue.\n"
        "Keep only durable facts, preferences, tasks, and decisions.\n"
        "Be concise and neutral.\n\n"
        f"Existing summary:\n{summary}\n\n"
        f"New dialogue:\n{new_text}\n\n"
        "Updated summary:"
    )
    result = llm.generate_from_text(
        prompt,
        priority=priority,
        task="summarize",
        caller="short_term_memory",
    )
    return (result or summary).strip()[:SUMMARY_MAX_CHARS]


def short_term_memory_node(state: AgentState) -> Dict[str, Any]:
    """维护短期消息窗口与可选摘要。"""
    messages = state.get("messages") or []
    if not isinstance(messages, list):
        return {}
    window = messages[-max(1, WINDOW_SIZE) :] if messages else []
    payload: Dict[str, Any] = {"messages_window": window}

    if not SUMMARY_ENABLED or len(messages) <= WINDOW_SIZE:
        return payload

    summary = (state.get("summary") or "").strip()
    summarized_count = int(state.get("summary_message_count") or 0)
    cutoff = max(0, len(messages) - WINDOW_SIZE)
    if cutoff - summarized_count < SUMMARY_MIN_NEW:
        return payload

    new_messages = messages[summarized_count:cutoff]
    if new_messages:
        updated = _summarize(summary, new_messages)
        payload["summary"] = updated
        payload["summary_message_count"] = cutoff
    return payload
