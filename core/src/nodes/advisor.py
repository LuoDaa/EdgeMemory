from __future__ import annotations

from typing import Dict

from src.llm.local_llm import get_base_llm
from src.state import AgentState


def advisor_node(state: AgentState) -> Dict:
    """标记推荐/顾问场景的任务类型与领域，后续节点据此做合成式回答。"""
    domain = state.get("domain") or ""
    if not domain:
        domain = "general"
    ctx = (state.get("memory_context_text") or "").strip()
    if ctx:
        mem = "- " + ctx.replace("\n", "\n- ")
        prompt = (
            "以下是用户的偏好/背景（Memory），用于推荐时参考；Memory 不是事实证据，与用户当前输入冲突时以用户输入为准。\n"
            "若 Memory 与检索证据冲突，以检索证据为准。\n"
            f"{mem[:600]}"
        )
        # 旁路记录，不改变执行流
        try:
            llm = get_base_llm()
            _ = llm  # 占位，可扩展为预处理
        except Exception:
            pass
    return {"task_type": "synthesis", "domain": domain}
