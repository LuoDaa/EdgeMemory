from __future__ import annotations

import os

from langchain_core.messages import AIMessage

from src.llm.local_llm import get_base_llm
from src.state import AgentState
from src.utils.lora_state import has_active_lora


def chitchat_node(state: AgentState) -> dict:
    """
    闲聊分叉：直接用基础 LLM 快速回答，避免触发检索/Embedding。
    """
    stable_fusion = os.getenv("EDGE_AGENT_LORA_STABLE_FUSION", "true").strip().lower() in {"1", "true", "yes", "on"}
    base_ep = (os.getenv("LOCAL_LLM_ENDPOINT") or "").strip().rstrip("/")
    lora_ep = (os.getenv("LOCAL_LLM_ENDPOINT_LORA") or "").strip().rstrip("/")
    lora_enabled = bool(lora_ep) and lora_ep != base_ep
    lora_active = lora_enabled and has_active_lora()

    # 稳定融合模式下：闲聊不在此处调用 LLM，避免占用预算；最终在 merge_answer 中使用 LoRA 初稿 + 基模汇总生成。
    if stable_fusion and lora_active:
        return {}

    llm = get_base_llm()
    messages = state.get("messages_window") or state.get("messages", [])
    answer = llm.generate(messages, task="chat", caller="chitchat")
    if not (answer or "").strip():
        # 避免空回复，给一条简单问句
        fallback = "我在的，有什么想聊的吗？"
        return {"chitchat_answer": fallback, "messages": [AIMessage(content=fallback)]}
    return {"chitchat_answer": answer, "messages": [AIMessage(content=answer)]}
