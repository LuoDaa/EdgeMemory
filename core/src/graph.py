from __future__ import annotations

"""对话流程图构建与编译入口。"""

from langgraph.graph import StateGraph, END

from src.state import AgentState
from src.checkpoint.sqlite_saver import SqliteSaver
from src.nodes.io_nodes import prepare_state_node
from src.nodes.router import router_node
from src.nodes.rag_retrieve import rag_retrieve_node, rag_generate_node
from src.nodes.merge_answer import merge_answer_node
from src.nodes.answer_plan import answer_plan_node
from src.nodes.data_process import data_process_node
from src.nodes.intent import intent_node
from src.nodes.clarify import clarify_node
from src.nodes.chitchat import chitchat_node
from src.nodes.preference_ack import preference_ack_node
from src.nodes.review_gate import review_gate_node
from src.nodes.advisor import advisor_node
from src.nodes.ephemeral_answer import ephemeral_answer_node
from src.nodes.planner import planner_node
from src.nodes.memory_write import memory_write_node
from src.nodes.memory_delete import memory_delete_node
from src.nodes.memory_read import memory_read_node
from src.nodes.finetune_gate import finetune_gate_node
from src.nodes.finetune_enqueue import finetune_enqueue_node
from src.nodes.short_term_memory import short_term_memory_node
from src.nodes.query_plan import query_plan_node

import os
from pathlib import Path

from src.utils.app_paths import get_app_root

PROJECT_ROOT = get_app_root()
CHECKPOINT_PATH = os.getenv("LANGGRAPH_CHECKPOINT_PATH", str(PROJECT_ROOT / "data" / "langgraph" / "checkpoints.sqlite"))
CHECKPOINT_TTL_DAYS = int(os.getenv("LANGGRAPH_CHECKPOINT_TTL_DAYS", "30"))
CHECKPOINT_MAX_THREADS = int(os.getenv("LANGGRAPH_CHECKPOINT_MAX_THREADS", "0"))

_CHECKPOINTER: SqliteSaver | None = None


def _get_checkpointer() -> SqliteSaver:
    """获取或初始化 LangGraph 检查点存储。"""
    global _CHECKPOINTER
    if _CHECKPOINTER is None:
        _CHECKPOINTER = SqliteSaver(
            CHECKPOINT_PATH,
            ttl_days=CHECKPOINT_TTL_DAYS,
            max_threads=CHECKPOINT_MAX_THREADS,
        )
    return _CHECKPOINTER


def has_thread(thread_id: str) -> bool:
    """判断会话线程是否存在于检查点库中。"""
    if not thread_id:
        return False
    return _get_checkpointer().thread_exists(thread_id)


def delete_thread(thread_id: str) -> None:
    """删除指定会话线程的检查点数据。"""
    if not thread_id:
        return
    _get_checkpointer().delete_thread(thread_id)


def list_threads(limit: int = 50, offset: int = 0) -> list[dict]:
    """List checkpoint threads for inspection."""
    return _get_checkpointer().list_threads(limit=limit, offset=offset)

def list_checkpoints(
    thread_id: str, *, checkpoint_ns: str = "", limit: int = 20, before_id: str | None = None
) -> list[dict]:
    """List checkpoints for a thread."""
    if not thread_id:
        return []
    return _get_checkpointer().list_checkpoints(
        thread_id, checkpoint_ns=checkpoint_ns, limit=limit, before_id=before_id
    )

def get_checkpoint_state(
    thread_id: str, *, checkpoint_id: str | None = None, checkpoint_ns: str = ""
) -> dict | None:
    """Get checkpoint payload for a thread."""
    if not thread_id:
        return None
    return _get_checkpointer().get_checkpoint_state(
        thread_id, checkpoint_id=checkpoint_id, checkpoint_ns=checkpoint_ns
    )


def build_memory_subgraph() -> StateGraph:
    """Build memory subgraph (memory_read -> query_plan)."""
    sg = StateGraph(AgentState)
    sg.add_node("memory_read", memory_read_node)
    sg.add_node("query_plan", query_plan_node)
    sg.set_entry_point("memory_read")
    sg.add_edge("memory_read", "query_plan")
    sg.add_edge("query_plan", END)
    return sg

def build_rag_subgraph() -> StateGraph:
    """Build rag subgraph (rag_retrieve -> answer_plan)."""
    sg = StateGraph(AgentState)
    sg.add_node("rag_retrieve", rag_retrieve_node)
    sg.add_node("answer_plan", answer_plan_node)
    sg.set_entry_point("rag_retrieve")
    sg.add_edge("rag_retrieve", "answer_plan")
    sg.add_edge("answer_plan", END)
    return sg
def build_graph() -> StateGraph:
    """构建对话工作流（含路由、RAG、记忆等节点）。"""
    workflow = StateGraph(AgentState)
    async_write = os.getenv("EDGE_AGENT_ASYNC_WRITE", "true").strip().lower() in {"1", "true", "yes", "on"}

    # 注册节点
    workflow.add_node("prepare_state", prepare_state_node)
    workflow.add_node("intent", intent_node)
    workflow.add_node("planner", planner_node)
    workflow.add_node("review_gate", review_gate_node)
    memory_subgraph = build_memory_subgraph().compile()
    rag_plan = build_rag_subgraph().compile()
    workflow.add_node("memory_subgraph", memory_subgraph)
    workflow.add_node("rag_plan", rag_plan)
    if not async_write:
        workflow.add_node("memory_write", memory_write_node)
    workflow.add_node("memory_read", memory_read_node)
    workflow.add_node("query_plan", query_plan_node)
    workflow.add_node("finetune_gate", finetune_gate_node)
    workflow.add_node("finetune_enqueue", finetune_enqueue_node)
    workflow.add_node("router", router_node)
    workflow.add_node("rag_retrieve", rag_retrieve_node)
    workflow.add_node("answer_plan", answer_plan_node)
    workflow.add_node("rag_generate", rag_generate_node)
    workflow.add_node("data_process", data_process_node)
    workflow.add_node("clarify", clarify_node)
    workflow.add_node("chitchat", chitchat_node)
    workflow.add_node("preference_ack", preference_ack_node)
    workflow.add_node("memory_delete", memory_delete_node)
    workflow.add_node("merge_answer", merge_answer_node)
    workflow.add_node("advisor", advisor_node)
    workflow.add_node("ephemeral_answer", ephemeral_answer_node)
    workflow.add_node("short_term_memory", short_term_memory_node)

    # 入口
    workflow.set_entry_point("prepare_state")

    # 流程：
    # - 同步写回（旧）：prepare_state -> intent -> planner -> memory_write -> finetune_gate -> memory_read -> router
    # - 异步写回（默认）：prepare_state -> intent -> planner -> finetune_gate -> memory_read -> router
    workflow.add_edge("prepare_state", "intent")
    workflow.add_edge("intent", "planner")
    workflow.add_edge("planner", "review_gate")
    next_after_review = "finetune_gate" if async_write else "memory_write"
    workflow.add_conditional_edges(
        "review_gate",
        lambda state: "pending" if state.get("review_pending") else "continue",
        {"pending": "merge_answer", "continue": next_after_review},
    )
    if not async_write:
        workflow.add_edge("memory_write", "finetune_gate")
    workflow.add_conditional_edges(
        "finetune_gate",
        lambda state: "enqueue" if state.get("finetune_should_run") else "skip",
        {"enqueue": "finetune_enqueue", "skip": "memory_subgraph"},
    )
    workflow.add_edge("finetune_enqueue", "memory_subgraph")
    
    workflow.add_edge("memory_subgraph", "router")

    # 路由分支
    workflow.add_conditional_edges(
        "router",
        lambda state: state["router_decision"],
        {
            "rag": "rag_plan",
            "process": "data_process",
            "clarify": "clarify",
            "chitchat": "chitchat",
            "preference": "preference_ack",
            "advisor": "advisor",
            "ephemeral": "ephemeral_answer",
            "memory_delete": "memory_delete",
        },
    )

    # RAG 分支
    
    workflow.add_conditional_edges(
        "rag_plan",
        lambda state: "clarify" if state.get("router_decision") == "clarify" else "generate",
        {"clarify": "merge_answer", "generate": "rag_generate"},
    )
    workflow.add_edge("rag_generate", "merge_answer")

    # 顾问分支（标记后复用 RAG 流程）
    workflow.add_edge("advisor", "rag_plan")

    # 数据处理分支
    workflow.add_edge("data_process", "merge_answer")

    # 闲聊分支
    workflow.add_edge("chitchat", "merge_answer")

    # 偏好分支
    workflow.add_edge("preference_ack", "merge_answer")

    # 记忆删除分支
    workflow.add_edge("memory_delete", "merge_answer")

    # 临时上下文分支
    workflow.add_edge("ephemeral_answer", "merge_answer")

    # 澄清分支
    workflow.add_edge("clarify", "merge_answer")

    workflow.add_edge("merge_answer", "short_term_memory")
    workflow.add_edge("short_term_memory", END)
    return workflow


def compile_graph():
    """编译工作流并挂载检查点存储。"""
    workflow = build_graph()
    return workflow.compile(checkpointer=_get_checkpointer())
