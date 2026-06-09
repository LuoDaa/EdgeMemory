from __future__ import annotations

from langchain_core.messages import AIMessage

from src.llm.local_llm import get_base_llm
from src.state import AgentState


def preference_ack_node(state: AgentState) -> dict:
    """
    对用户的偏好/忌口做简单确认，不进入RAG检索。
    """
    llm = get_base_llm()
    q = (state.get("raw_query") or state.get("query") or "")
    prompt = (
        "用户在描述自己的偏好或忌口，请用不超过40字的中文做自然确认，突出要点。\n"
        "不要提及“已记录/存储/记忆/写入”等字样。\n"
        "示例：\n"
        "用户：我喜欢喝拿铁和看电影\n"
        "助手：好的，你喜欢拿铁，也爱看电影。\n"
        "用户：我不吃辣\n"
        "助手：明白了，你不吃辣。\n\n"
        f"现在用户说：{q}\n"
        "请直接回复："
    )
    ans = llm.generate_from_text(prompt, task="chat", caller="preference_ack")
    ans = (ans or "").strip() or "好的，我了解了。"
    return {"preference_answer": ans, "messages": [AIMessage(content=ans)]}
