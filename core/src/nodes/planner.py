# -*- coding: utf-8 -*-
from __future__ import annotations

import textwrap
from typing import Dict, List, Literal, TypedDict, Any, Optional, Tuple
import uuid
import re
import json

from src.llm.local_llm import get_base_llm, is_fg_llm_strict
from src.memory.kuzu_contract import EVENT_TYPES, PREDICATES, PRIVACY_LEVELS
from src.state import AgentState
from src.utils.kinship import KINSHIP_TERMS, relation_type_for_label


class PlannerPlanItem(TypedDict, total=False):
    """规划器输出的单条动作与参数。"""
    action: str
    args: Dict[str, Any]


class PlannerOutput(TypedDict, total=False):
    """规划器输出结果，供后续节点决策使用。"""
    trace_id: str
    labels: List[str]
    source_priority: List[str]
    plan: List[PlannerPlanItem]
    need_clarify: bool
    clarify_mode: Literal["append", "blocking"]
    can_partial_answer: bool
    missing_slots: List[str]
    dialog_act: Literal["continue", "confirm", "deny", "stop", "new_request", "none"]
    active_task_id: str
    confidence: float
    legacy_router_decision: str
    error: Optional[str]

    # 额外调试/辅助字段（total=False 表示可选）
    memory_write_allowed: bool
    llm_raw: str
    llm_parsed: Dict[str, Any]
    relation: Dict[str, Any]


GREETING = {"你好", "您好", "哈喽", "嗨", "hello", "hi", "hey"}
RECOMMEND = {"推荐", "建议", "去哪", "吃什么", "喝什么", "玩什么", "安排", "适合"}
PROCESS = {"提取", "转换", "清洗", "表格", "结构化", "格式化", "csv", "json"}
FACT = {"是什么", "介绍", "原理", "定义", "根据", "依据"}

# ✅ 收紧：仅“偏好/忌口/语言偏好/过敏”等明确陈述触发（不再用“以后/总是”）
PREFERENCE_PAT = re.compile(
    r"(不吃|不能吃|忌口|过敏|不过敏|喜欢吃|爱吃|喜欢喝|爱喝|不喜欢吃|不爱吃|不喜欢喝|不爱喝|用中文|说中文|中文回答|不要英文|不用英文)",
    re.I,
)

QUESTION_TOKENS = {"?", "？", "什么", "吗", "哪", "怎么", "几", "谁", "多少", "是否", "能不能", "可不可以"}
SUBJECT_CONF_MIN = 0.6
PERSIST_HINTS = {"记住", "帮我记", "以后", "下次", "长期", "总是", "请记得"}
PROFILE_PAT = re.compile(
    r"(?:\u59d3\u540d|\u5e74\u9f84|\u6027\u522b|\u56fd\u7c4d|\u661f\u5ea7|\u6027\u683c|\u804c\u4e1a|\u6559\u80b2\u80cc\u666f|\u6559\u80b2|\u5c45\u4f4f\u5730|\u5a5a\u59fb|\u672a\u5a5a\u59bb|\u5bb6\u5ead\u6210\u5458|\u7236\u6bcd|\u59d0\u59b9|\u8868\u59b9|\u7ecf\u6d4e\u89c2|\u4e16\u754c\u89c2|\u751f\u6d3b\u4eea\u5f0f\u611f|\u56fa\u5b9a\u4e60\u60ef|\u8fd0\u52a8\u7231\u597d)",
    re.I,
)
SCHEDULE_PAT = re.compile(
    r"(?:\u660e\u5929|\u540e\u5929|\u4e0b\u5468|\u4e0b\u4e2a\u6708|\u672c\u5468|\u5468[\u4e00-\u65e5\u5929]|\u4eca\u5929|\u4eca\u665a|\u4e0a\u5348|\u4e0b\u5348|\u665a\u4e0a|\d{1,2}:\d{2}).*(?:\u4f1a\u8bae|\u5b89\u6392|\u884c\u7a0b|\u63d0\u9192|\u7ea6\u4f1a|\u51fa\u884c|\u822a\u73ed|\u706b\u8f66|\u65c5\u884c)",
    re.I,
)

OTHER_SUBJECT_PAT = re.compile(
    r"(我爸|我妈|妈妈|父亲|母亲|哥哥|姐姐|妹妹|弟弟|朋友|同事|客户|孩子|女儿|儿子|他|她|对方|别人|小[\u4e00-\u9fff]{1,3}|老[\u4e00-\u9fff]{1,3})"
)
USER_SUBJECT_PAT = re.compile(r"(我|本人|我自己|我们|咱们)")

# 偏好“问句”：我喜欢吃什么 / 我对什么过敏
PREFERENCE_QUERY_PAT = re.compile(r"(喜欢什么|爱吃什么|爱喝什么|偏好|口味|喜欢哪|爱吃哪|爱喝哪|对什么过敏)", re.I)


def _is_question(q: str) -> bool:
    """判断输入是否包含疑问句特征。"""
    q = (q or "").strip()
    if not q:
        return False
    return any(tok in q for tok in QUESTION_TOKENS)


def _extract_json(text: str) -> dict:
    """
    更稳的 JSON 提取：
    - 支持 ```json ... ``` 代码块
    - 支持前后夹杂说明文字
    """
    if not text:
        return {}
    raw = text.strip()

    # 代码块格式
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.S | re.I)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            return {}

    # 回退：取首个 { 与末尾 } 之间的片段
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    frag = raw[start : end + 1]
    try:
        return json.loads(frag)
    except Exception:
        pass
    try:
        from json_repair import repair_json
    except Exception:
        return {}
    try:
        repaired = repair_json(frag)
        parsed = json.loads(repaired)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _detect_subject_llm(query: str) -> Tuple[str, str, float]:
    """
    LLM 辅助识别 subject（只在非 strict 时启用）
    """
    q = (query or "").strip()
    if not q or is_fg_llm_strict():
        return "", "", 0.0

    llm = get_base_llm()
    prompt = (
        "你是一个分类器，只能输出一个 JSON 对象，不要输出解释文字。\n"
        "字段：\n"
        '  - subject_scope: "USER" | "OTHER_PERSON" | "UNKNOWN"\n'
        '  - subject: 如果是 USER 则为 "self"，如果是 OTHER_PERSON 则为对方在问题里的称呼/实体；UNKNOWN 为空串\n'
        "  - confidence: 0~1 的小数\n"
        "提示：\n"
        "- 问题关于用户自己 -> USER/self\n"
        "- 问题关于他人（爸妈/朋友/他/她/对方/小王等）-> OTHER_PERSON/对应实体\n"
        "- 不确定 -> UNKNOWN\n"
        f"问题：{q}\n"
        "JSON："
    )

    raw = llm.generate_from_text(prompt, task="route", caller="planner_subject")
    data = _extract_json(raw or "")

    scope = str(data.get("subject_scope", "")).upper()
    subject = str(data.get("subject", "")).strip()
    try:
        conf = float(data.get("confidence", 0.0))
    except Exception:
        conf = 0.0

    if scope not in {"USER", "OTHER_PERSON"}:
        return "", "", conf
    if scope == "USER":
        return "USER", "self", conf
    if scope == "OTHER_PERSON" and not subject:
        return "", "", conf
    return scope, subject, conf


def _detect_subject_rule(query: str) -> Tuple[str, str, float]:
    """基于规则判断主体范围与指代对象。"""
    q = (query or "").strip()
    if not q:
        return "", "", 0.0

    if (PROFILE_PAT.search(q) or SCHEDULE_PAT.search(q)) and not _is_question(q):
        return "USER", "self", 0.75

    other = OTHER_SUBJECT_PAT.search(q)
    if other:
        return "OTHER_PERSON", other.group(0), 0.7

    if USER_SUBJECT_PAT.search(q):
        return "USER", "self", 0.7

    # 没主语但有明确偏好陈述：默认视为用户
    if PREFERENCE_PAT.search(q):
        return "USER", "self", 0.6

    return "", "", 0.0


def _dialog_act_from_query(q: str) -> str:
    """解析短句的对话控制意图。"""
    short = (q or "").strip()
    if not short:
        return "none"
    lower = short.lower()

    if short in {"继续", "接着", "好", "好的", "ok", "行"} or lower in {"continue", "next"}:
        return "continue"
    if short in {"是", "好啊", "可以", "好的呢", "确认"} or lower in {"yes", "y"}:
        return "confirm"
    if short in {"不", "不是", "不要", "停", "取消"} or lower in {"no", "stop"}:
        return "deny"
    if short in {"重来", "重新开始", "新对话"} or lower in {"restart", "reset"}:
        return "stop"
    return "none"


def _plan_labels_llm(query: str, *, is_question: bool) -> tuple[dict, str]:
    """调用 LLM 规划标签、澄清策略与写入建议。"""
    q = (query or "").strip()
    if not q:
        return {}, ""
    llm = get_base_llm()

    relation_example = '{"label":"爸爸","type":"parent","entity":"爸爸"}'
    relation_empty = "{}"
    kuzu_entity_example = '{"entity_type":"person","name":"user","aliases":["我","本人"],"privacy_level":"normal"}'
    kuzu_assertion_example = '{"predicate":"PREFERENCE","object_literal":"喜欢吃牛肉","importance":0.6,"confidence":0.85}'
    example_pref = '{"labels":["memory_write"],"memory_write":true,"subject_scope":"USER","subject":"self","reason":"稳定偏好陈述"}'
    example_father = '{"labels":["memory_write"],"memory_write":true,"subject_scope":"OTHER_PERSON","subject":"张明","relation":{"label":"爸爸","type":"parent","entity":"张明"},"reason":"第三人称事实"}'
    example_friend_query = '{"labels":["qa"],"memory_write":false,"subject_scope":"OTHER_PERSON","subject":"小王","relation":{"label":"朋友","type":"friend","entity":"小王"},"reason":"查询他人偏好"}'
    example_colleague_project = '{"labels":["memory_write"],"memory_write":true,"subject_scope":"OTHER_PERSON","subject":"王明","relation":{"label":"同事","type":"colleague","entity":"王明"},"reason":"协作事件陈述"}'
    example_classmate = '{"labels":["memory_write"],"memory_write":true,"subject_scope":"OTHER_PERSON","subject":"李雷","relation":{"label":"同学","type":"classmate","entity":"李雷"},"reason":"第三人称事实"}'
    example_leader_meeting = '{"labels":["memory_write"],"memory_write":true,"subject_scope":"OTHER_PERSON","subject":"王总","relation":{"label":"领导","type":"manager","entity":"王总"},"reason":"领导日程陈述"}'
    example_teacher = '{"labels":["memory_write"],"memory_write":true,"subject_scope":"OTHER_PERSON","subject":"刘老师","relation":{"label":"老师","type":"teacher","entity":"刘老师"},"reason":"第三人称偏好陈述"}'
    example_friend_only = '{"labels":["qa"],"memory_write":false,"subject_scope":"OTHER_PERSON","subject":"小张","relation":{"label":"朋友","type":"friend","entity":"小张"},"need_clarify":true,"clarify_mode":"blocking","reason":"缺少事实信息"}'
    template = """
你是规划器，只输出一个 JSON 对象（不要 markdown / 不要多余解释）。
输出字段定义：
- labels: ["recommend"|"transform"|"qa"] 组合
- memory_write: true/false，是否将信息写入 Kuzu 长期记忆
- subject_scope: USER | OTHER_PERSON | UNKNOWN
- subject: subject_scope=USER 时填 "self"；OTHER_PERSON 时为对方称呼；UNKNOWN 为空
- 代词：我/本人/自己/我的 => subject_scope=USER, subject="self"；不要输出用户名称
- need_clarify: 是否需要澄清
- clarify_mode: append | blocking
- dialog_act: continue | confirm | deny | stop | new_request | none
- is_question: true/false
- confidence: 0-1
- reason: 简短原因

  - 任何明确问句（如以“什么/谁/多少/何时”结尾）都应标记为 QA，memory_write=false；不要把这类问题直接写入记忆。
  - 如果问句指向他人（比如“我的爸爸”“小王”），请额外补充 relation hints 或 subject_scope=OTHER_PERSON。
  - relation: 可选的关系信息，形如 {relation_example}，用于指出 OTHER_PERSON 的亲属/朋友/同事角色；若无关系直接写 {relation_empty} 或忽略。本字段优先捕捉“爸爸/妈妈/朋友/同事/同学/领导/老师”等关键词，并在 relation 中同时列出 Kuzu 写入时可能用到的 predicate/identity。
- 稳定事实/偏好/计划/事件通常写入（memory_write=true）；纯问题/闲聊/一次性请求通常不写入。
- 问句一般标记 is_question=true，并倾向 memory_write=false。
- 明显的陈述句（无疑问语气）且包含偏好/事实时，倾向 memory_write=true。
- 生日/身高/体重/联系方式等稳定事实陈述，标记 memory_write=true。
- 问“我喜欢什么/我叫什么/我住哪”等属于查询记忆，应为 labels=qa，memory_write=false，subject_scope=USER。
- recommend 仅用于请求“推荐/建议/帮我挑/帮我安排/怎么选”，不用于“查记忆”。
- dialog_act 表示当前对话控制意图（继续/确认/否定/停止等）。

Kuzu 记忆结构（可写入对象）：
- Entity(entity_type,name,aliases,canonical_key,description,privacy_level)
- Event(summary,start_ts,end_ts,event_type,importance,privacy_level)
- Assertion(predicate,object_kind,object_literal|object_entity,confidence,importance,privacy_level)

重点字段：
- entity_type: person/place/org/project/concept/item/other
- predicate: {predicates}
- privacy_level: {privacy_levels}
- relation/type/label 可与 Kuzu_assertion 中的 predicate、OBJECT 直接映射；relation.entity 也可作为 entity.name/aliases

示例1（输入：我喜欢吃牛肉）
输出：{example_pref}
示例2（输入：我的爸爸张明是一位医生，平常喜欢打麻将）
输出：{example_father}
示例3（输入：我的朋友小王喜欢吃什么）
输出：{example_friend_query}
示例4（输入：我和同事王明要一起做XX项目）
输出：{example_colleague_project}
示例5（输入：我的同学李雷在华为工作）
输出：{example_classmate}
示例6（输入：我的领导王总明天下午有会议）
输出：{example_leader_meeting}
示例7（输入：我的老师刘老师喜欢喝茶）
输出：{example_teacher}
示例8（输入：我的朋友小张）
输出：{example_friend_only}

Kuzu 实体示例：{kuzu_entity_example}
Kuzu 断言示例：{kuzu_assertion_example}

当前句子是否疑问：{is_question}
用户输入：{query}
    """
    prompt = template.format(
        relation_example=relation_example,
        relation_empty=relation_empty,
        predicates=", ".join(PREDICATES),
        privacy_levels=", ".join(PRIVACY_LEVELS),
        kuzu_entity_example=kuzu_entity_example,
        kuzu_assertion_example=kuzu_assertion_example,
        example_pref=example_pref,
        example_father=example_father,
        example_friend_query=example_friend_query,
        example_colleague_project=example_colleague_project,
        example_classmate=example_classmate,
        example_leader_meeting=example_leader_meeting,
        example_teacher=example_teacher,
        example_friend_only=example_friend_only,
        is_question=str(bool(is_question)).lower(),
        query=q.replace("\n", " ")
    )
    raw = llm.generate_from_text(prompt, task="route", caller="planner_labels", queue_timeout=8, priority="foreground")
    data = _extract_json(raw or "")
    return (data if isinstance(data, dict) else {}), (raw or "")


def planner_node(state: AgentState) -> Dict[str, Any]:
    """
    Planner：生成结构化 plan（旁路运行，不改变执行流）。
    输出：labels/plan/clarify 策略/subject 等，用于后续节点参考与降级。
    """
    query = (state.get("raw_query") or state.get("query") or "").strip()
    trace_id = str(uuid.uuid4())

    dialog_act = _dialog_act_from_query(query)
    is_question = _is_question(query)

    # -------- 主体识别（规则）--------
    subject_scope, subject, subject_conf = _detect_subject_rule(query)


    # -------- LLM 规划（标签/澄清）--------
    llm_plan: Dict[str, Any] = {}
    llm_plan_conf = 0.0
    llm_raw = ""
    llm_error = ""
    relation_info: Dict[str, str] = {}

    try:
        llm_plan, llm_raw = _plan_labels_llm(query, is_question=is_question)
    except Exception as e:
        llm_plan = {}
        llm_error = f"llm_planner_error: {e}"

    if isinstance(llm_plan, dict) and llm_plan:
        try:
            llm_plan_conf = float(llm_plan.get("confidence", 0.0))
        except Exception:
            llm_plan_conf = 0.0

        llm_scope = str(llm_plan.get("subject_scope", "")).upper()
        llm_subject = str(llm_plan.get("subject", "")).strip()
        llm_subject_ok = llm_scope == "USER" or (llm_scope == "OTHER_PERSON" and llm_subject)
        if llm_subject_ok and (llm_plan_conf >= SUBJECT_CONF_MIN or subject_conf == 0.0):
            if llm_scope == "USER":
                subject_scope, subject = "USER", "self"
            else:
                subject_scope, subject = "OTHER_PERSON", llm_subject
            subject_conf = llm_plan_conf
        llm_dialog_act = str(llm_plan.get("dialog_act", "")).strip().lower()
        if llm_dialog_act in {"continue", "confirm", "deny", "stop", "new_request", "none"}:
            dialog_act = llm_dialog_act
        if isinstance(llm_plan.get("is_question"), bool):
            is_question = bool(llm_plan.get("is_question"))
        raw_relation = llm_plan.get("relation")
        if isinstance(raw_relation, dict):
            for key in ("label", "type", "entity"):
                val = str(raw_relation.get(key) or "").strip()
                if val:
                    relation_info[key] = val
        elif isinstance(raw_relation, str):
            got = raw_relation.strip()
            if got:
                relation_info.setdefault("entity", got)
                relation_info.setdefault("label", got)

    if subject_scope == "OTHER_PERSON":
        subject_term = str(subject or "").strip()
        if subject_term:
            for term in KINSHIP_TERMS:
                if term and term in subject_term:
                    relation_info.setdefault("label", term)
                    relation_info.setdefault("entity", subject_term)
                    relation_info.setdefault("type", relation_type_for_label(term) or "related")
                    break
            if "entity" not in relation_info:
                relation_info.setdefault("entity", subject_term)
            if "label" not in relation_info:
                relation_info.setdefault("label", subject_term)
    elif relation_info:
        relation_info.setdefault("entity", str(subject or "").strip() or relation_info.get("entity", ""))
    # -------- 标签 + 写入权限 --------
    labels = []
    if isinstance(llm_plan, dict):
        raw_labels = llm_plan.get("labels") or []
        if isinstance(raw_labels, list):
            labels = [str(x) for x in raw_labels if str(x)]

    memory_write_allowed = bool(llm_plan.get("memory_write") is True) if isinstance(llm_plan, dict) else False
    if memory_write_allowed and "memory_write" not in labels:
        labels.append("memory_write")
    if (not memory_write_allowed) and "memory_write" in labels:
        labels = [l for l in labels if l != "memory_write"]

    fallback_memory_write = bool(llm_error) and not memory_write_allowed and not is_question
    if fallback_memory_write:
        memory_write_allowed = True
        if "memory_write" not in labels:
            labels.append("memory_write")
        if subject_scope == "OTHER_PERSON" and not relation_info:
            fallback_relation = str(subject or "").strip()
            if fallback_relation:
                relation_info.setdefault("label", fallback_relation)
                relation_info.setdefault("entity", fallback_relation)
                relation_info.setdefault("type", relation_type_for_label(fallback_relation) or "related")

    if not labels:
        labels = ["qa"]

    persist_intent = memory_write_allowed

    source_priority = ["session_uploads", "long_term_memory", "rag_kb"]

    # -------- 生成计划 --------
    plan: List[PlannerPlanItem] = []

    mr_args = {
        "keys": ["preference", "allergy", "language"],
        "scope": subject_scope or "UNKNOWN",
        "subject": subject,
        "min_conf": subject_conf,
    }

    if "memory_write" in labels:
        plan.append(
            {
                "action": "memory_write",
                "args": {
                    "policy": "append",
                    "ttl": "long",
                    "scope": subject_scope or "UNKNOWN",
                    "subject": subject,
                    "min_conf": subject_conf,
                    "persist_intent": persist_intent,
                },
            }
        )
        plan.append({"action": "memory_read", "args": mr_args})
    else:
        plan.append({"action": "memory_read", "args": mr_args})

    if "transform" in labels:
        plan.append({"action": "process"})
    else:
        plan.append({"action": "retrieve", "args": {"use": ["session_uploads", "rag_kb"], "k": 12, "rerank": True}})
        plan.append({"action": "generate", "args": {"style": "default"}})



    # -------- 澄清策略 --------
    need_clarify = False
    clarify_mode: Literal["append", "blocking"] = "append"
    can_partial_answer = True
    missing_slots: List[str] = []

    if isinstance(llm_plan, dict):
        if isinstance(llm_plan.get("need_clarify"), bool):
            need_clarify = bool(llm_plan.get("need_clarify"))
        if llm_plan.get("clarify_mode") in {"append", "blocking"}:
            clarify_mode = llm_plan.get("clarify_mode")
    # -------- 兼容旧路由决策 --------
    if "transform" in labels:
        legacy_router_decision = "process"
    elif "recommend" in labels:
        legacy_router_decision = "advisor"
    elif "memory_write" in labels and len(labels) == 1:
        legacy_router_decision = "preference"
    else:
        legacy_router_decision = "rag"

    output: PlannerOutput = {
        "trace_id": trace_id,
        "labels": labels,
        "source_priority": source_priority,
        "plan": plan,
        "need_clarify": need_clarify,
        "clarify_mode": clarify_mode,
        "can_partial_answer": can_partial_answer,
        "missing_slots": missing_slots,
        "dialog_act": dialog_act,
        "active_task_id": state.get("active_task_id", ""),
        "confidence": 0.65,
        "legacy_router_decision": legacy_router_decision,
        "memory_write_allowed": memory_write_allowed,
    }

    if llm_raw:
        output["llm_raw"] = llm_raw
    if llm_plan:
        output["llm_parsed"] = llm_plan
    if llm_error:
        output["error"] = llm_error
    if relation_info:
        output["relation"] = relation_info

    result: Dict[str, Any] = {"planner": output, "is_question": is_question, "subject_confidence": subject_conf}
    if subject_scope:
        result["subject_scope"] = subject_scope
        result["subject"] = subject
    return result
