from __future__ import annotations

from langchain_core.messages import AIMessage

from src.llm.local_llm import get_base_llm, is_fg_llm_strict
from src.state import AgentState


def clarify_node(state: AgentState) -> dict:
    """
    澄清分叉：根据当前 query 生成一句简短的澄清问题，避免空值。
    """
    llm = get_base_llm()
    prompt = (
        "你是澄清助手，只输出一句中文问题（不要附加解释）。\n"
        "输出要求：简短、直问关键信息、避免重复。\n"
        f"用户输入：{state.get('raw_query') or state['query']}"
    )
    answer = llm.generate_from_text(prompt, task="chat", caller="clarify")
    if not (answer or "").strip():
        if is_fg_llm_strict():
            answer = "能再补充一下你的关键信息吗？"
        else:
            answer = llm.generate_from_text(
                f"用户输入：{state.get('raw_query') or state['query']}\n请只输出一句中文澄清问题，直接问清关键信息。",
                task="chat",
                caller="clarify",
            )
    return {"clarify_answer": answer, "messages": [AIMessage(content=answer)]}
