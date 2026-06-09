from __future__ import annotations

from operator import add
from typing import Annotated, List, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    """LangGraph 全局状态。"""

    # 聊天历史；LangGraph 通过 operator.add 合并。
    messages: Annotated[List[BaseMessage], add]
    messages_window: List[BaseMessage]
    summary: str
    summary_message_count: int

    # 当前轮元数据。
    query: str
    raw_query: str
    active_task_id: str
    user_id: str

    # 路由决策（旧版）。
    router_decision: Literal[
        "rag",
        "process",
        "clarify",
        "chitchat",
        "preference",
        "advisor",
        "both",
        "ephemeral",
        "memory_delete",
        "none",
    ]

    # 两阶段意图/检索计划（新增）。
    query_plan: dict
    answer_plan: dict

    # 意图分类。
    intent: Literal["chitchat", "fact_qa", "task", "clarify", "recommendation", "unknown"]

    # 任务元数据（可选）。
    task_type: str
    domain: str

    # RAG 检索结果。
    retrieved_docs: List[Document]
    # 来自图记忆的用户画像。
    user_profile: list
    # 注入到提示词的记忆上下文。
    memory_context_text: str
    memory_citations: list
    # 记忆写入结果。
    memory_write_result: dict

    # 微调队列状态。
    finetune_should_run: bool
    finetune_reason: str
    finetune_payload: dict
    finetune_job_id: str
    finetune_enqueued: bool

    # 分支回答。
    rag_answer: str
    process_answer: str
    clarify_answer: str
    chitchat_answer: str
    preference_answer: str
    ephemeral_answer: str
    memory_delete_answer: str
    memory_delete_result: dict

    # 上传文件/图片的临时会话上下文。
    ephemeral_context: str

    final_answer: str

    # Planner 输出（sidecar）。
    planner: dict

    # 主题检测（可选）。
    subject_scope: str
    subject: str
    subject_confidence: float
    is_question: bool
    # review gate
    review_required: bool
    review_approved: bool
    review_pending: bool
    review_message: str
    review_note: str
