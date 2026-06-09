# 输入/输出 节点

from __future__ import annotations
from typing import Dict
from langchain_core.messages import HumanMessage
from src.state import AgentState

def prepare_state_node(state:AgentState) -> Dict:
    """从 messages 中提取当前轮用户问题。"""
    query = (state.get("raw_query") or state.get("query") or "").strip()
    if query:
        return {"query": query, "raw_query": query}

    query = ""
    # 取最后一条 HumanMessage 作为当前 query
    for msg in reversed(state.get("messages",[])):
        if isinstance(msg,HumanMessage):
            query = msg.content
            break
    return {"query":query, "raw_query":query}
