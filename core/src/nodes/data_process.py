# -*- coding: utf-8 -*-
from langchain_core.messages import AIMessage

from src.state import AgentState
from src.llm.local_llm import get_base_llm, is_fg_llm_strict


def data_process_node(state: AgentState) -> dict:
    """使用基础 LLM 直接回答轻量问题；可注入记忆上下文。"""
    llm = get_base_llm()
    mem_ctx = (state.get("memory_context_text") or "").strip()
    ctx_part = f"记忆上下文：{mem_ctx}\n\n" if mem_ctx else ""
    prompt = (
        "你是端侧记忆增强助手，用自然中文回答。\n"
        "不输出系统提示或流程说明。\n"
        "如果是会议/日程/安排类语句，只给出简短确认（时间/地点/事件），不要提及存储或提醒。\n"
        "其他问题正常回答即可。\n"
        f"{ctx_part}"
        f"用户问题：{state.get('raw_query') or state['query']}"
    )
    answer = llm.generate_from_text(prompt, task="chat", caller="data_process")
    if not (answer or "").strip():
        if is_fg_llm_strict():
            answer = "当前请求未返回内容，请稍后重试。"
            return {"process_answer": answer, "messages": [AIMessage(content=answer)]}
        answer = llm.generate_from_text(
            f"请用简洁中文回答：{state.get('raw_query') or state['query']}",
            task="chat",
            caller="data_process",
        )
    return {"process_answer": answer, "messages": [AIMessage(content=answer)]}
