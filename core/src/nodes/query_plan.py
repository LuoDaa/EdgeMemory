from __future__ import annotations

import json
import os
import re
from typing import Dict, List

from src.llm.local_llm import get_base_llm
from src.memory.kuzu_contract import PRIVACY_LEVELS
from src.state import AgentState
from src.utils.query_spec import build_keyphrase_query


_TASK_TYPES = {"qa", "advisor", "process", "clarify", "chitchat"}
_WRITE_INTENTS = {"none", "profile", "preference", "event", "quote", "forget"}
_TARGET_KINDS = {"assertion", "event", "entity", "preference", "goal", "procedure"}


def _extract_json(text: str) -> dict:
    """从模型输出中提取 JSON 对象。"""
    if not text:
        return {}
    raw = text.strip()
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.S | re.I)
    if match:
        try:
            return json.loads(match.group(1))
        except Exception:
            return {}
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    frag = raw[start : end + 1]
    try:
        return json.loads(frag)
    except Exception:
        return {}


def _coerce_list(value) -> List[str]:
    """将值规范为列表。"""
    if isinstance(value, list):
        return value
    if value is None:
        return []
    return [value]


_RELATION_HINT_TERMS = [
    "爸爸",
    "妈妈",
    "父亲",
    "母亲",
    "老爸",
    "老妈",
    "爸",
    "妈",
    "爷爷",
    "奶奶",
    "外公",
    "外婆",
    "姥爷",
    "姥姥",
    "哥哥",
    "姐姐",
    "弟弟",
    "妹妹",
    "兄弟",
    "姐妹",
    "儿子",
    "女儿",
    "孩子",
    "儿女",
    "丈夫",
    "妻子",
    "老公",
    "老婆",
    "男朋友",
    "女朋友",
    "朋友",
    "同事",
    "同学",
    "同僚",
    "领导",
    "上司",
    "老板",
    "下属",
    "助手",
    "叔叔",
    "阿姨",
    "伯伯",
    "舅舅",
    "姑姑",
    "姨妈",
    "姨父",
    "叔父",
    "姑父",
    "室友",
    "邻居",
    "老师",
    "学生",
    "小王",
    "小张",
    "小李",
    "小赵",
    "小刘",
    "小陈",
    "小杨",
    "小周",
    "小吴",
    "小徐",
    "小孙",
    "小胡",
    "小朱",
    "小高",
    "小林",
    "小冯",
    "小郑",
    "小沈",
    "小唐",
    "小马",
    "小何",
    "小郭",
    "小罗",
    "小梁",
    "小宋",
    "小韩",
]


def _extract_relation_hints(query: str) -> List[str]:
    """从 query 中提取关系提示词。"""
    q = (query or "").strip()
    if not q:
        return []
    hits = []
    for term in _RELATION_HINT_TERMS:
        idx = q.find(term)
        if idx >= 0:
            hits.append((idx, term))
    hits.sort(key=lambda x: x[0])
    out: List[str] = []
    seen = set()
    for _, term in hits:
        if term in seen:
            continue
        seen.add(term)
        out.append(term)
    return out


def _plan_with_llm(query: str, *, intent: str, has_ephemeral: bool, router_hint: str) -> dict:
    """调用 LLM 生成检索规划（query_spec）。"""
    q = (query or "").strip()
    if not q:
        return {}
    llm = get_base_llm()
    prompt = """
你是查询规划器，只输出一个 JSON 对象（不要 markdown / 不要多余解释）。
字段：
- task_type: qa | advisor | process | clarify | chitchat
- write_intent: none | profile | preference | event | quote | forget
- query_spec:
  - keyphrases: 关键词列表，尽量短，>=3 字
  - entities: 相关实体，使用 "self" 表示用户
  - relation_hints: 亲属/朋友/同事等关系提示
  - is_question: true/false
  - target_kinds: 目标类型 __TARGET_KINDS__
  - time_range: {"start":"", "end":"", "relative":""}（ISO 或 YYYY-MM-DD HH:MM:SS）
  - hop_limit: 1 | 2
  - filters: privacy_level/status
- retrieval_budget: {kuzu/lance/ephemeral topK}

Kuzu 结构：
- Entity(entity_type,name,aliases,canonical_key,description,privacy_level)
- Event(summary,start_ts,end_ts,event_type,importance,status,privacy_level)
- Assertion(predicate,object_kind,object_literal|object_entity,confidence,importance,valid_from,valid_to,status,privacy_level,dispute_status,assertion_key)

要求：
- 纯问句/澄清/闲聊 -> write_intent=none
- keyphrases 用于召回，尽量包含可检索的名词/地点/时间
- relation_hints 用于多跳关系（如 爸爸/妈妈/朋友/同事）

示例：
{
  "task_type":"qa",
  "write_intent":"none",
  "query_spec":{
    "keyphrases":["算法会议","EdgeMemory","明天下午"],
    "entities":["self"],
    "relation_hints":[],
    "is_question":true,
    "target_kinds":["event"],
    "time_range":{"start":"","end":"","relative":"tomorrow_pm"},
    "hop_limit":1,
    "filters":{"privacy_level":"normal","status":"active"}
  },
  "retrieval_budget":{"kuzu":20,"lance":20,"ephemeral":10}
}

附加上下文: intent=__INTENT__ router_hint=__ROUTER_HINT__ ephemeral_context=__EPHEMERAL__
用户输入：__QUERY__
""".strip()
    prompt = (
        prompt.replace("__TARGET_KINDS__", ", ".join(sorted(_TARGET_KINDS)))
        .replace("__INTENT__", intent)
        .replace("__ROUTER_HINT__", router_hint)
        .replace("__EPHEMERAL__", str(bool(has_ephemeral)).lower())
        .replace("__QUERY__", q)
    )
    raw = llm.generate_from_text(prompt, task="route", caller="query_plan_llm", queue_timeout=8, priority="foreground")
    return _extract_json(raw or "")


def query_plan_node(state: AgentState) -> Dict:
    """构建检索规划并写入 state。"""
    query = (state.get("raw_query") or state.get("query") or "").strip()
    if not query:
        return {}
    intent = (state.get("intent") or "unknown").strip().lower()
    has_ephemeral = bool((state.get("ephemeral_context") or "").strip())
    router_hint = (state.get("router_decision") or "").strip().lower()

    llm_out = {}
    try:
        llm_out = _plan_with_llm(query, intent=intent, has_ephemeral=has_ephemeral, router_hint=router_hint)
    except Exception:
        llm_out = {}

    task_type = str(llm_out.get("task_type") or "qa").strip().lower()
    if task_type not in _TASK_TYPES:
        task_type = "qa"

    write_intent = str(llm_out.get("write_intent") or "none").strip().lower()
    if write_intent not in _WRITE_INTENTS:
        write_intent = "none"

    spec = llm_out.get("query_spec") if isinstance(llm_out, dict) else None
    spec = spec if isinstance(spec, dict) else {}
    raw_keyphrases = _coerce_list(spec.get("keyphrases"))
    raw_entities = _coerce_list(spec.get("entities"))
    raw_rel_hints = _coerce_list(spec.get("relation_hints"))
    keyphrases = [str(k).strip() for k in raw_keyphrases if str(k).strip()]
    entities = [str(e).strip() for e in raw_entities if str(e).strip()]
    if not entities:
        entities = []
    relation_hints = [str(r).strip() for r in raw_rel_hints if str(r).strip()]
    if not relation_hints:
        relation_hints = _extract_relation_hints(query)

    max_phrases = int(os.getenv("EDGE_AGENT_QUERY_KEYPHRASES_MAX", "8") or 8)
    max_entities = int(os.getenv("EDGE_AGENT_QUERY_ENTITIES_MAX", "8") or 8)
    max_rel_hints = int(os.getenv("EDGE_AGENT_QUERY_RELATION_HINTS_MAX", "6") or 6)
    keyphrases = keyphrases[:max_phrases]
    entities = entities[:max_entities]

    planner = state.get("planner") or {}
    planner_relation = planner.get("relation") if isinstance(planner, dict) else {}
    extra_relation_candidates = []
    if isinstance(planner_relation, dict):
        for key in ("label", "entity", "type"):
            val = str(planner_relation.get(key) or "").strip()
            if val:
                extra_relation_candidates.append(val)
    subject_alias = str(state.get("subject") or "").strip()
    if subject_alias and subject_alias not in extra_relation_candidates:
        extra_relation_candidates.append(subject_alias)
    for extra in reversed(extra_relation_candidates):
        if extra and extra not in relation_hints:
            relation_hints.insert(0, extra)

    relation_hints = relation_hints[:max_rel_hints]

    if subject_alias and state.get("subject_scope") == "OTHER_PERSON" and subject_alias not in entities:
        entities.insert(0, subject_alias)

    if relation_hints:
        kinship_tokens = (
            "爸爸",
            "妈妈",
            "父亲",
            "母亲",
            "爷爷",
            "奶奶",
            "外公",
            "外婆",
            "哥哥",
            "姐姐",
            "弟弟",
            "妹妹",
            "儿子",
            "女儿",
            "朋友",
            "同事",
            "同学",
            "老师",
            "学生",
            "老板",
            "上司",
            "领导",
            "老公",
            "老婆",
            "丈夫",
            "妻子",
            "男朋友",
            "女朋友",
        )
        if any(token in query for token in kinship_tokens) and "self" not in entities:
            entities.insert(0, "self")

    keyphrase_query = build_keyphrase_query(
        keyphrases,
        max_join=int(os.getenv("EDGE_AGENT_QUERY_KEYPHRASE_JOIN_MAX", "8") or 8),
    )

    target_kinds = []
    for k in _coerce_list(spec.get("target_kinds")):
        k = str(k).strip().lower()
        if k in _TARGET_KINDS and k not in target_kinds:
            target_kinds.append(k)
    if not target_kinds:
        target_kinds = ["assertion", "event", "entity"]

    filters = spec.get("filters") if isinstance(spec.get("filters"), dict) else {}
    privacy_level = str(filters.get("privacy_level") or "").strip().lower()
    if privacy_level not in PRIVACY_LEVELS:
        privacy_level = os.getenv("MEMORY_PRIVACY_LEVEL", "normal").strip().lower() or "normal"
    status = str(filters.get("status") or "active").strip().lower() or "active"

    hop_limit = spec.get("hop_limit")
    try:
        hop_limit = int(hop_limit)
    except Exception:
        hop_limit = 2
    hop_limit = 1 if hop_limit <= 1 else 2

    time_range = spec.get("time_range") if isinstance(spec.get("time_range"), dict) else {}
    time_range = {
        "start": str(time_range.get("start") or "").strip(),
        "end": str(time_range.get("end") or "").strip(),
        "relative": str(time_range.get("relative") or "").strip(),
    }

    rb = llm_out.get("retrieval_budget") if isinstance(llm_out, dict) else {}
    rb = rb if isinstance(rb, dict) else {}

    def _int_or_default(value, default):
        try:
            return int(value)
        except Exception:
            return default

    plan = {
        "task_type": task_type,
        "query_spec": {
            "keyphrases": keyphrases,
            "entities": entities,
            "relation_hints": relation_hints,
            "keyphrase_query": keyphrase_query,
            "is_question": bool(spec.get("is_question")) if isinstance(spec.get("is_question"), bool) else False,
            "target_kinds": target_kinds,
            "time_range": time_range,
            "hop_limit": hop_limit,
            "filters": {"privacy_level": privacy_level, "status": status},
        },
        "write_intent": write_intent,
        "retrieval_budget": {
            "kuzu": _int_or_default(rb.get("kuzu"), int(os.getenv("EDGE_AGENT_QP_KUZU_TOPK", "20") or 20)),
            "lance": _int_or_default(rb.get("lance"), int(os.getenv("EDGE_AGENT_QP_LANCE_TOPK", "40") or 40)),
            "ephemeral": _int_or_default(rb.get("ephemeral"), int(os.getenv("EDGE_AGENT_QP_EPHEMERAL_TOPK", "10") or 10)),
        },
    }
    return {"query_plan": plan}
