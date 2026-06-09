from __future__ import annotations

import os
import uuid
from langchain_core.messages import HumanMessage

from src.db.chat_logger import log_message
from src.graph import compile_graph
from src.llm.local_llm import clear_llm_call_budget, init_llm_call_budget, set_llm_call_context

def _env_int(name: str, default: int) -> int:
    """读取整型环境变量。"""
    try:
        return int(os.getenv(name, str(default)))
    except Exception:
        return default


graph = compile_graph()
CLI_SESSION_ID = "cli"
CLI_USER_ID = "cli_user"
LLM_FG_CALL_LIMIT = _env_int("LLM_FG_CALL_LIMIT", 8)


def chat_once(user_input: str) -> str:
    """执行一次 CLI 对话并返回回复。"""
    initial_state = {
        "messages": [HumanMessage(content=user_input)],
        "user_id": CLI_USER_ID,
    }
    budget_key = None
    if LLM_FG_CALL_LIMIT > 0:
        budget_key = f"{CLI_SESSION_ID}-{uuid.uuid4().hex}"
        init_llm_call_budget(budget_key, LLM_FG_CALL_LIMIT)
    if budget_key:
        set_llm_call_context(budget_key)
    try:
        result = graph.invoke(initial_state, config={"configurable": {"thread_id": CLI_SESSION_ID}})
    finally:
        if budget_key:
            set_llm_call_context(None)
            clear_llm_call_budget(budget_key)
    answer = result.get("final_answer", " ")
    try:
        log_message(
            session_id=CLI_SESSION_ID,
            user_id=CLI_USER_ID,
            role="user",
            content=user_input,
            message_type="text",
        )
        log_message(
            session_id=CLI_SESSION_ID,
            user_id=CLI_USER_ID,
            role="assistant",
            content=answer,
            message_type="text",
            ref_doc_ids=None,
            meta={"router": result.get("router_decision")},
        )
    except Exception:
        pass
    return answer


if __name__ == "__main__":
    print("端侧Agent demo，输入 q 退出")
    while True:
        text = input("你：").strip()
        if text.lower() in {"q", "quit", "exit"}:
            break
        answer = chat_once(text)
        print("AI:", answer)
