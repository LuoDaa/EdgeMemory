from __future__ import annotations

from langchain_core.messages import AIMessage

from src.llm.local_llm import get_base_llm
from src.state import AgentState


def ephemeral_answer_node(state: AgentState) -> dict:
    """仅使用当前会话上传的文件/图片上下文回答。"""
    query = (state.get("raw_query") or state.get("query") or "").strip()
    context = (state.get("ephemeral_context") or "").strip()
    if not context:
        msg = "本次会话未检测到上传文件/图片的解析内容，请先上传并等待解析完成。"
        return {"ephemeral_answer": msg, "messages": [AIMessage(content=msg)]}

    prompt = (
        "你是智能助手，只能使用以下【会话上传解析内容】回答问题。\n"
        "提示：\n"
        "1) 如果上传了多个文件，建议按文件分别回答，使用文件名作为小标题。\n"
        "2) 如果问题不明确指向某个文件，可先给出每个文件的简要概述；如仍不清楚，提出一个澄清问题。\n"
        "3) 找不到信息时，请明确说明“未在上传内容中找到”。\n"
        "4) 可以引用块编号 [D#] 以便用户定位来源。\n\n"
        f"【会话上传解析内容】\n{context}\n\n"
        f"【用户问题】\n{query}\n"
    )
    llm = get_base_llm()
    answer = llm.generate_from_text(prompt, task="chat", caller="ephemeral_answer")
    if not (answer or "").strip():
        answer = "未在上传内容中找到相关信息。"
    return {"ephemeral_answer": answer, "messages": [AIMessage(content=answer)]}
