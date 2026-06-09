# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import logging
import os
import re
import datetime
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from src.llm.local_llm import get_base_llm
from src.memory.kuzu_contract import (
    DEFAULT_PRIVACY_LEVEL,
    EVENT_TYPES,
    PRIVACY_LEVELS,
    PREDICATES,
    predicate_cardinality,
    predicate_object_kind,
)

_LOG = logging.getLogger("edge_agent.kuzu_ingest")
_FORCE_NORMAL_PRIVACY = os.getenv("EDGE_AGENT_PRIVACY_FORCE_NORMAL", "true").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

def _trim_log(text: str, limit: int = 400) -> str:
    raw = (text or "").strip()
    if len(raw) <= limit:
        return raw
    return raw[:limit] + "...(truncated)"


def _repair_json(raw: str) -> Dict[str, Any]:
    try:
        from json_repair import repair_json
    except Exception:
        return {}
    try:
        repaired = repair_json(raw)
        parsed = json.loads(repaired)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}

def _extract_json(text: str) -> Dict[str, Any]:
    raw = (text or "").strip()
    if not raw:
        return {}
    if raw.startswith("```"):
        parts = raw.split("```")
        if len(parts) >= 3:
            raw = "\n".join(parts[1:-1]).strip()
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        parsed = _repair_json(raw)
        if parsed:
            return parsed
    for start in range(len(raw)):
        head = raw[start]
        if head not in "{[":
            continue
        close = "}" if head == "{" else "]"
        depth = 0
        in_str = False
        escape = False
        for i in range(start, len(raw)):
            ch = raw[i]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
                continue
            if ch == head:
                depth += 1
            elif ch == close:
                depth -= 1
                if depth == 0:
                    candidate = raw[start : i + 1]
                    try:
                        parsed = json.loads(candidate)
                        return parsed if isinstance(parsed, dict) else {}
                    except Exception:
                        parsed = _repair_json(candidate)
                        if parsed:
                            return parsed
                        break
    return {}


def _coerce_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if value is None:
        return []
    return [value]


def _norm_privacy(value: str | None) -> str:
    val = (value or DEFAULT_PRIVACY_LEVEL).strip().lower()
    if val in PRIVACY_LEVELS:
        if _FORCE_NORMAL_PRIVACY and val in {"sensitive", "secret"}:
            return "normal"
        return val
    return DEFAULT_PRIVACY_LEVEL


def _norm_predicate(value: str | None) -> str:
    val = (value or "").strip().upper()
    if val in PREDICATES:
        return val
    return ""


def _norm_event_type(value: str | None) -> str:
    val = (value or "").strip().lower()
    if val in EVENT_TYPES:
        return val
    return "note"

_BIRTHDAY_HINTS = ("生日", "生日是", "出生", "出生日期", "生辰")
_DATE_PATTERNS = [
    re.compile(r"(?P<y>\d{4})[年/\\.-](?P<m>\d{1,2})[月/\\.-](?P<d>\d{1,2})日?"),
    re.compile(r"(?P<y>\d{4})[/-](?P<m>\d{1,2})[/-](?P<d>\d{1,2})"),
]

def _has_birthday_hint(text: str) -> bool:
    raw = (text or "").strip()
    return bool(raw) and any(h in raw for h in _BIRTHDAY_HINTS)


def _extract_date(text: str) -> str:
    raw = (text or "").strip()
    if not raw:
        return ""
    for pattern in _DATE_PATTERNS:
        match = pattern.search(raw)
        if not match:
            continue
        try:
            year = int(match.group("y"))
            month = int(match.group("m"))
            day = int(match.group("d"))
        except Exception:
            continue
        if not (1 <= month <= 12 and 1 <= day <= 31):
            continue
        return f"{year:04d}-{month:02d}-{day:02d}"
    return ""


def _normalize_birthday_assertions(assertions: List[Dict[str, Any]], text: str) -> List[Dict[str, Any]]:
    if not assertions and not text:
        return assertions
    date_value = _extract_date(text)
    has_hint = _has_birthday_hint(text)
    for a in assertions:
        if not isinstance(a, dict):
            continue
        obj = str(a.get("object_literal") or "")
        if obj:
            if _has_birthday_hint(obj):
                has_hint = True
            if not date_value:
                date_value = _extract_date(obj) or date_value
    if not (has_hint and date_value):
        return assertions

    updated = False
    for a in assertions:
        if not isinstance(a, dict):
            continue
        pred = str(a.get("predicate") or "").strip().upper()
        if pred not in {"IDENTITY_IS", "PERSONAL_INFO"}:
            continue
        obj = str(a.get("object_literal") or "")
        if _has_birthday_hint(obj) or _extract_date(obj):
            a["predicate"] = "PERSONAL_INFO"
            a["object_kind"] = "literal"
            a["object_literal"] = f"生日={date_value}"
            if not a.get("privacy_level") or a.get("privacy_level") == "sensitive":
                a["privacy_level"] = "normal"
            a["action_hint"] = "create"
            updated = True

    if not updated:
        temp_ids = {
            str(a.get("temp_id") or "").strip()
            for a in assertions
            if isinstance(a, dict) and str(a.get("temp_id") or "").strip()
        }
        idx = 1
        while f"a{idx}" in temp_ids:
            idx += 1
        assertions.append(
            {
                "temp_id": f"a{idx}",
                "subject_temp_entity_id": "self",
                "predicate": "PERSONAL_INFO",
                "object_kind": "literal",
                "object_literal": f"生日={date_value}",
                "confidence": 0.7,
                "importance": 0.6,
                "privacy_level": "normal",
                "action_hint": "create",
                "evidence_span_quotes": [text] if text else [],
            }
        )
    return assertions


def extract_candidates(
    text: str,
    *,
    user_id: str,
    session_id: str = "",
    subject_scope: str | None = None,
    subject: str | None = None,
) -> Dict[str, Any]:
    llm = get_base_llm()
    today = datetime.date.today().isoformat()
    allowed_predicates = ", ".join(PREDICATES)
    allowed_event_types = ", ".join(EVENT_TYPES)
    allowed_privacy_levels = ", ".join(PRIVACY_LEVELS)
    prompt_lines = [
        "你是信息抽取器，只输出 JSON 对象（不要 markdown，不要多余解释）。",
        "必须包含字段：entities / event / assertions / entity_rels / event_participants / event_about / forget_ops。",
        "所有字段必须合法：predicate / event_type / privacy_level。",
        f"当前日期：{today}（用于将相对日期换算为 YYYY-MM-DD）。",
        "会议/日程/安排类陈述（含明确时间/地点/主题）：写入事件 => event.needed=true，并填写 summary/start_ts/end_ts/event_type。",
        "遇到会议/日程/安排类陈述时，不要生成 WORKS_AT/OCCUPATION 等断言，只输出事件字段与相关实体。",
        "地点/会议室是事件地点，不是机构；不要把地点当成组织或工作单位。",
        "纯问题/询问/确认类内容：不写入记忆 => event.needed=false 且 assertions 为空。",
        "亲属/朋友/同事等关系优先体现在 entity_rels；assertions 的 subject_temp_entity_id 指向对应实体。",
        "生日/身高/体重/联系方式等稳定事实用 PERSONAL_INFO；生日格式 YYYY-MM-DD。",
        "编码/工作/学习习惯属于偏好/惯例，可用 HAS_ROUTINE 或 PREFERS，object_literal 保留简短描述。",
        "object_kind=literal 填 object_literal；object_kind=entity 填 object_entity_temp_id。",
        "subject_hint.scope=USER => subject_temp_entity_id=self；scope=OTHER_PERSON => 使用对应 temp_id。",
        "输出 evidence_span_quotes，保留原文片段。",
        "会议/日程类请抽取时间与地点为单独实体：",
        "- 时间实体：entity_type=concept，name=标准化时间（YYYY-MM-DD HH:MM:SS 或 YYYY-MM-DD）。",
        "- 地点实体：entity_type=place，name=地点短语（如“北京3号会议室”）。",
        "- 将时间与地点实体加入 event_about。",
        f"允许的 predicate: {allowed_predicates}",
        f"允许的 event_type: {allowed_event_types}",
        f"允许的 privacy_level: {allowed_privacy_levels}",
        "示例：我喜欢牛肉。",
        '=> {"entities": [], "event": {"needed": false}, "assertions": [{"temp_id": "a1", "subject_temp_entity_id": "self", "predicate": "LIKES", "object_kind": "literal", "object_literal": "牛肉", "confidence": 0.7, "importance": 0.6, "privacy_level": "normal", "action_hint": "create", "evidence_span_quotes": ["我喜欢牛肉"]}], "entity_rels": [], "event_participants": [], "event_about": [], "forget_ops": []}',
        "示例：我平常写代码的时候喜欢分段写，并且每一行都写注释。",
        '=> {"entities": [], "event": {"needed": false}, "assertions": [{"temp_id": "a1", "subject_temp_entity_id": "self", "predicate": "HAS_ROUTINE", "object_kind": "literal", "object_literal": "写代码时分段并逐行写注释", "confidence": 0.7, "importance": 0.6, "privacy_level": "normal", "action_hint": "create", "evidence_span_quotes": ["喜欢分段写", "每一行都要写注释"]}], "entity_rels": [], "event_participants": [], "event_about": [], "forget_ops": []}',
        "示例：我的身高175cm，体重75kg。",
        '=> {"entities": [], "event": {"needed": false}, "assertions": [{"temp_id": "a1", "subject_temp_entity_id": "self", "predicate": "PERSONAL_INFO", "object_kind": "literal", "object_literal": "身高=175cm;体重=75kg", "confidence": 0.7, "importance": 0.6, "privacy_level": "normal", "action_hint": "create", "evidence_span_quotes": ["身高175cm", "体重75kg"]}], "entity_rels": [], "event_participants": [], "event_about": [], "forget_ops": []}',
        "示例：明天下午15:00在大会议室有一场算法组汇报会议。",
        '=> {"entities": [{"temp_id":"e1","name":"2026-01-30 15:00:00","entity_type":"concept","aliases":[],"canonical_key":"","confidence":0.6,"privacy_level":"normal"},{"temp_id":"e2","name":"大会议室","entity_type":"place","aliases":[],"canonical_key":"","confidence":0.6,"privacy_level":"normal"}], "event": {"needed": true, "summary": "算法组汇报会议", "event_type": "meeting", "start_ts": "YYYY-MM-DD 15:00:00", "end_ts": "", "importance": 0.5, "privacy_level": "normal"}, "assertions": [], "entity_rels": [], "event_participants": [], "event_about": [{"temp_id":"e1"},{"temp_id":"e2"}], "forget_ops": []}',
        "示例：我的同事王明是程序员。",
        '=> {"entities": [{"temp_id": "e1", "name": "王明", "entity_type": "person", "aliases": [], "canonical_key": "", "confidence": 0.7, "privacy_level": "normal"}], "event": {"needed": false}, "assertions": [{"temp_id": "a1", "subject_temp_entity_id": "e1", "predicate": "OCCUPATION_IS", "object_kind": "literal", "object_literal": "程序员", "confidence": 0.7, "importance": 0.6, "privacy_level": "normal", "action_hint": "create", "evidence_span_quotes": ["王明是程序员"]}], "entity_rels": [{"src_temp_entity_id": "self", "dst_temp_entity_id": "e1", "rel": "同事"}], "event_participants": [], "event_about": [], "forget_ops": []}',
    ]

    system = SystemMessage(content="\\n".join(prompt_lines))
    subject_hint: Dict[str, str] = {}
    scope = (subject_scope or "").strip().upper()
    name = (subject or "").strip()
    if scope in {"USER", "OTHER_PERSON"}:
        hint_name = "" if scope == "USER" else name
        subject_hint = {"scope": scope}
        if hint_name:
            subject_hint["name"] = hint_name
    payload = {
        "allowed_predicates": PREDICATES,
        "allowed_event_types": EVENT_TYPES,
        "allowed_privacy_levels": PRIVACY_LEVELS,
        "subject_hint": subject_hint,
        "schema": {
            "entities": [
                {
                    "temp_id": "e1",
                    "name": "string",
                    "entity_type": "person|place|org|project|concept|item|other",
                    "aliases": [],
                    "canonical_key": "",
                    "confidence": 0.5,
                    "privacy_level": "normal",
                }
            ],
            "event": {
                "needed": True,
                "summary": "string",
                "event_type": "chat",
                "importance": 0.5,
                "privacy_level": "normal",
                "start_ts": "",
                "end_ts": "",
            },
            "event_participants": [
                {
                    "temp_id": "self",
                    "role": "participant",
                }
            ],
            "event_about": [
                {
                    "temp_id": "e1",
                }
            ],
            "assertions": [
                {
                    "temp_id": "a1",
                    "subject_temp_entity_id": "self",
                    "predicate": "LIKES",
                    "object_kind": "literal|entity",
                    "object_literal": "",
                    "object_entity_temp_id": "",
                    "confidence": 0.6,
                    "importance": 0.6,
                    "privacy_level": "normal",
                    "action_hint": "create|replace|conflict|skip",
                    "evidence_span_quotes": [],
                }
            ],
            "entity_rels": [
                {
                    "src_temp_entity_id": "self",
                    "dst_temp_entity_id": "e1",
                    "rel": "同事",
                }
            ],
            "forget_ops": [{"scope": "soft|hard|anonymize", "target_hint": "", "reason": ""}],
        },
        "input": {"session_id": session_id, "text": text, "speaker": "self"},
    }
    user = HumanMessage(content=json.dumps(payload, ensure_ascii=False))
    try:
        raw = llm.generate(
            [system, user],
            task="memory_extract",
            caller="memory_extract_v2",
            queue_timeout=10,
            priority="foreground",
        )
    except Exception:
        return {
            "entities": [],
            "event": {},
            "assertions": [],
            "entity_rels": [],
            "event_participants": [],
            "event_about": [],
            "forget_ops": [],
        }
    if not (raw or "").strip():
        _LOG.warning("extract_candidates empty output: text=%s", _trim_log(text))
        return {
            "entities": [],
            "event": {},
            "assertions": [],
            "entity_rels": [],
            "event_participants": [],
            "event_about": [],
            "forget_ops": [],
        }
    data = _extract_json(raw)
    if not data:
        _LOG.warning("extract_candidates parse failed: raw=%s", _trim_log(raw))
    entities = _coerce_list(data.get("entities"))
    assertions = _coerce_list(data.get("assertions"))
    entity_rels = _coerce_list(data.get("entity_rels"))
    event_participants = _coerce_list(data.get("event_participants"))
    event_about = _coerce_list(data.get("event_about"))
    forget_ops = _coerce_list(data.get("forget_ops"))
    event = data.get("event") or {}

    norm_entities = []
    for idx, ent in enumerate(entities):
        if not isinstance(ent, dict):
            continue
        temp_id = str(ent.get("temp_id") or f"e{idx+1}")
        name = str(ent.get("name") or "").strip()
        if not name:
            continue
        norm_entities.append(
            {
                "temp_id": temp_id,
                "name": name,
                "entity_type": str(ent.get("entity_type") or "concept").strip().lower(),
                "aliases": [a for a in _coerce_list(ent.get("aliases")) if isinstance(a, str) and a.strip()],
                "canonical_key": str(ent.get("canonical_key") or "").strip(),
                "confidence": float(ent.get("confidence") or 0.5),
                "privacy_level": _norm_privacy(ent.get("privacy_level")),
            }
        )

    norm_assertions = []
    for idx, a in enumerate(assertions):
        if not isinstance(a, dict):
            continue
        temp_id = str(a.get("temp_id") or f"a{idx+1}")
        pred = _norm_predicate(a.get("predicate"))
        if not pred:
            continue
        object_literal = str(a.get("object_literal") or "").strip()
        object_entity_temp_id = str(a.get("object_entity_temp_id") or "").strip()
        object_kind = str(a.get("object_kind") or "").strip().lower()
        if object_kind not in {"literal", "entity"}:
            if object_entity_temp_id:
                object_kind = "entity"
            elif object_literal:
                object_kind = "literal"
            else:
                object_kind = str(predicate_object_kind(pred) or "").strip().lower()
        if object_kind not in {"literal", "entity"}:
            continue
        norm_assertions.append(
            {
                "temp_id": temp_id,
                "subject_temp_entity_id": str(a.get("subject_temp_entity_id") or "self"),
                "predicate": pred,
                "object_kind": object_kind,
                "object_literal": object_literal,
                "object_entity_temp_id": object_entity_temp_id,
                "confidence": float(a.get("confidence") or 0.5),
                "importance": float(a.get("importance") or 0.5),
                "privacy_level": _norm_privacy(a.get("privacy_level")),
                "action_hint": str(a.get("action_hint") or "").strip().lower(),
                "evidence_span_quotes": [
                    q for q in _coerce_list(a.get("evidence_span_quotes")) if isinstance(q, str) and q.strip()
                ],
            }
        )

    norm_assertions = _normalize_birthday_assertions(norm_assertions, text)

    norm_entity_rels = []
    for idx, rel in enumerate(entity_rels):
        if not isinstance(rel, dict):
            continue
        src_temp = str(rel.get("src_temp_entity_id") or rel.get("src_temp_id") or rel.get("src") or "").strip()
        dst_temp = str(rel.get("dst_temp_entity_id") or rel.get("dst_temp_id") or rel.get("dst") or "").strip()
        rel_label = str(rel.get("rel") or rel.get("relation") or "").strip()
        if not dst_temp:
            continue
        if not src_temp:
            src_temp = "self"
        if not rel_label:
            rel_label = "related_to"
        norm_entity_rels.append(
            {
                "src_temp_entity_id": src_temp,
                "dst_temp_entity_id": dst_temp,
                "rel": rel_label,
            }
        )

    norm_event_participants = []
    for idx, part in enumerate(event_participants):
        role = "participant"
        temp_id = ""
        name = ""
        if isinstance(part, dict):
            temp_id = str(
                part.get("temp_id")
                or part.get("entity_temp_id")
                or part.get("entity")
                or part.get("id")
                or ""
            ).strip()
            name = str(part.get("name") or part.get("label") or "").strip()
            role = str(part.get("role") or role).strip() or role
        elif isinstance(part, str):
            temp_id = part.strip()
            name = temp_id
        if not temp_id and name:
            temp_id = name
        if not temp_id:
            continue
        norm_event_participants.append({"temp_id": temp_id, "name": name, "role": role})

    norm_event_about = []
    for idx, item in enumerate(event_about):
        temp_id = ""
        name = ""
        if isinstance(item, dict):
            temp_id = str(
                item.get("temp_id")
                or item.get("entity_temp_id")
                or item.get("entity")
                or item.get("id")
                or ""
            ).strip()
            name = str(item.get("name") or item.get("label") or "").strip()
        elif isinstance(item, str):
            temp_id = item.strip()
            name = temp_id
        if not temp_id and name:
            temp_id = name
        if not temp_id:
            continue
        norm_event_about.append({"temp_id": temp_id, "name": name})

    schedule_pat = r"(会议|汇报|报告|约会|日程|安排|活动|讲座|培训|宣讲|演示|讨论|复盘)"

    def _parse_schedule_time_place(raw_text: str) -> tuple[str, str, str]:
        date_value = _extract_date(raw_text)
        date_dt = None
        today_dt = datetime.date.today()
        if date_value:
            try:
                date_dt = datetime.date.fromisoformat(date_value)
            except Exception:
                date_dt = None
        if date_dt is None:
            if "明天" in raw_text:
                date_dt = today_dt + datetime.timedelta(days=1)
            elif "后天" in raw_text:
                date_dt = today_dt + datetime.timedelta(days=2)
            elif "今天" in raw_text:
                date_dt = today_dt

        def _cn_num_to_int(val: str) -> int:
            if val.isdigit():
                return int(val)
            mapping = {
                "零": 0,
                "一": 1,
                "二": 2,
                "两": 2,
                "三": 3,
                "四": 4,
                "五": 5,
                "六": 6,
                "七": 7,
                "八": 8,
                "九": 9,
            }
            if val == "十":
                return 10
            if "十" in val:
                parts = val.split("十", 1)
                tens = mapping.get(parts[0], 1) if parts[0] else 1
                ones = mapping.get(parts[1], 0) if len(parts) > 1 and parts[1] else 0
                return tens * 10 + ones
            return mapping.get(val, 0)

        tm = re.search(
            r"(上午|下午|晚上|中午|凌晨)?\\s*([0-9]{1,2}|[零一二两三四五六七八九十]{1,3})(?:[:：](\\d{2}))?(点半|点整|点|时)?",
            raw_text,
        )
        start_ts = ""
        time_name = ""
        if tm:
            hour = _cn_num_to_int(tm.group(2))
            minute = 0
            if tm.group(3):
                try:
                    minute = int(tm.group(3))
                except Exception:
                    minute = 0
            elif tm.group(4) == "点半":
                minute = 30
            if tm.group(1) in {"下午", "晚上"} and hour < 12:
                hour += 12
            if tm.group(1) == "中午" and hour < 12:
                hour = 12
            if date_dt:
                start_ts = f"{date_dt.isoformat()} {hour:02d}:{minute:02d}:00"
                time_name = start_ts
            else:
                time_name = f"{hour:02d}:{minute:02d}:00"
        elif date_dt:
            start_ts = f"{date_dt.isoformat()} 00:00:00"
            time_name = date_dt.isoformat()

        loc = ""
        loc_m = re.search(
            r"(?:在|于|地点[:：]?)(?P<loc>[^,，。；;\\n]{2,30}?)(?=(有|举行|举办|召开|进行|开始|一场|一次|一个|要|并|，|。|；|;|\\n|$))",
            raw_text,
        )
        if loc_m:
            loc = loc_m.group("loc").strip()

        return start_ts, time_name, loc

    norm_event = {}
    if isinstance(event, dict):
        needed = bool(event.get("needed"))
        if needed:
            summary = str(event.get("summary") or "").strip()
            if summary:
                norm_event = {
                    "needed": True,
                    "summary": summary,
                    "event_type": _norm_event_type(event.get("event_type")),
                    "importance": float(event.get("importance") or 0.5),
                    "privacy_level": _norm_privacy(event.get("privacy_level")),
                    "start_ts": str(event.get("start_ts") or "").strip(),
                    "end_ts": str(event.get("end_ts") or "").strip(),
                }
    if norm_event and re.search(schedule_pat, text):
        start_ts, time_name, loc = _parse_schedule_time_place(text)
        if start_ts and not norm_event.get("start_ts"):
            norm_event["start_ts"] = start_ts
        if loc or time_name:
            existing_ids = {e.get("temp_id") for e in norm_entities if isinstance(e, dict)}
            existing_names = {e.get("name") for e in norm_entities if isinstance(e, dict)}
            if loc and loc not in existing_names:
                idx = 1
                while f"e{idx}" in existing_ids:
                    idx += 1
                temp_id = f"e{idx}"
                norm_entities.append(
                    {
                        "temp_id": temp_id,
                        "name": loc,
                        "entity_type": "place",
                        "aliases": [],
                        "canonical_key": "",
                        "confidence": 0.6,
                        "privacy_level": _norm_privacy("normal"),
                        "action_hint": "create",
                    }
                )
                norm_event_about.append({"temp_id": temp_id, "name": loc})
                existing_ids.add(temp_id)
                existing_names.add(loc)
            if time_name and time_name not in existing_names:
                idx = 1
                while f"e{idx}" in existing_ids:
                    idx += 1
                temp_id = f"e{idx}"
                norm_entities.append(
                    {
                        "temp_id": temp_id,
                        "name": time_name,
                        "entity_type": "concept",
                        "aliases": [],
                        "canonical_key": "",
                        "confidence": 0.6,
                        "privacy_level": _norm_privacy("normal"),
                        "action_hint": "create",
                    }
                )
                norm_event_about.append({"temp_id": temp_id, "name": time_name})
        norm_entity_rels = []
        norm_assertions = []
    # Lightweight fallback: if schedule-like statement wasn't extracted as event, force event only.
    if not norm_event and re.search(schedule_pat, text):
        summary = ""
        m = re.search(
            r"([\\u4e00-\\u9fffA-Za-z0-9]{2,30}" + schedule_pat + ")",
            text,
        )
        if m:
            summary = m.group(1)
        if not summary:
            summary = "会议"

        start_ts, time_name, loc = _parse_schedule_time_place(text)

        norm_entity_rels = []
        norm_assertions = []
        norm_event = {
            "needed": True,
            "summary": summary,
            "event_type": "meeting",
            "importance": 0.5,
            "privacy_level": _norm_privacy("normal"),
            "start_ts": start_ts,
            "end_ts": "",
        }

        existing_ids = {e.get("temp_id") for e in norm_entities if isinstance(e, dict)}
        existing_names = {e.get("name") for e in norm_entities if isinstance(e, dict)}
        if loc and loc not in existing_names:
            idx = 1
            while f"e{idx}" in existing_ids:
                idx += 1
            temp_id = f"e{idx}"
            norm_entities.append(
                {
                    "temp_id": temp_id,
                    "name": loc,
                    "entity_type": "place",
                    "aliases": [],
                    "canonical_key": "",
                    "confidence": 0.6,
                    "privacy_level": _norm_privacy("normal"),
                    "action_hint": "create",
                }
            )
            norm_event_about.append({"temp_id": temp_id, "name": loc})
            existing_ids.add(temp_id)
            existing_names.add(loc)

        if time_name and time_name not in existing_names:
            idx = 1
            while f"e{idx}" in existing_ids:
                idx += 1
            temp_id = f"e{idx}"
            norm_entities.append(
                {
                    "temp_id": temp_id,
                    "name": time_name,
                    "entity_type": "concept",
                    "aliases": [],
                    "canonical_key": "",
                    "confidence": 0.6,
                    "privacy_level": _norm_privacy("normal"),
                    "action_hint": "create",
                }
            )
            norm_event_about.append({"temp_id": temp_id, "name": time_name})

    return {
        "entities": norm_entities,
        "event": norm_event,
        "assertions": norm_assertions,
        "entity_rels": norm_entity_rels,
        "event_participants": norm_event_participants,
        "event_about": norm_event_about,
        "forget_ops": forget_ops,
    }


def build_candidate_context(store, candidates: Dict[str, Any], user_entity_id: str) -> Dict[str, Any]:
    entities = candidates.get("entities") or []
    assertions = candidates.get("assertions") or []
    entity_matches: Dict[str, List[Dict[str, Any]]] = {}
    for ent in entities:
        if not isinstance(ent, dict):
            continue
        temp_id = str(ent.get("temp_id") or "")
        if not temp_id:
            continue
        name = str(ent.get("name") or "").strip()
        canon = str(ent.get("canonical_key") or "").strip()
        matches: List[Dict[str, Any]] = []
        if canon:
            rows = store._run(
                "MATCH (e:entities) WHERE e.canonical_key=$p0 RETURN e.entity_id, e.name, e.entity_type, e.description LIMIT 5",
                (canon,),
            ).get_all()
            for r in rows:
                matches.append(
                    {"entity_id": r[0], "name": r[1], "entity_type": r[2], "description": r[3] or ""}
                )
        if name:
            rows = store._run(
                "MATCH (e:entities) WHERE e.name=$p0 OR $p0 IN e.aliases RETURN e.entity_id, e.name, e.entity_type, e.description LIMIT 5",
                (name,),
            ).get_all()
            for r in rows:
                matches.append(
                    {"entity_id": r[0], "name": r[1], "entity_type": r[2], "description": r[3] or ""}
                )
        entity_matches[temp_id] = matches

    assertion_matches: Dict[str, Dict[str, Any]] = {}
    for a in assertions:
        if not isinstance(a, dict):
            continue
        temp_id = str(a.get("temp_id") or "")
        if not temp_id:
            continue
        subj_temp = str(a.get("subject_temp_entity_id") or "self")
        subj_ids: List[str] = []
        if subj_temp == "self":
            subj_ids.append(user_entity_id)
        else:
            for match in entity_matches.get(subj_temp, []):
                if match.get("entity_id"):
                    subj_ids.append(match["entity_id"])
        pred = str(a.get("predicate") or "")
        obj_kind = str(a.get("object_kind") or "literal")
        obj_val = str(a.get("object_literal") or "")
        if obj_kind == "entity":
            obj_temp = str(a.get("object_entity_temp_id") or "")
            obj_val = ""
            for match in entity_matches.get(obj_temp, []):
                if match.get("entity_id"):
                    obj_val = match["entity_id"]
                    break

        active_by_key: List[str] = []
        same_pred: List[Dict[str, Any]] = []
        for subj_id in subj_ids:
            if obj_val:
                key = store.build_assertion_key(subj_id, pred, obj_kind, obj_val)
                active_by_key.extend(store.get_active_assertion_ids_by_key(key))
            rows = store._run(
                "MATCH (a:assertions)-[:assertion_about]->(e:entities {entity_id:$p0}) "
                "WHERE a.predicate=$p1 AND (a.status IS NULL OR a.status='active') AND a.valid_to IS NULL "
                "RETURN a.assertion_id, a.object_kind, a.object_literal",
                (subj_id, pred),
            ).get_all()
            for r in rows:
                same_pred.append(
                    {"assertion_id": r[0], "object_kind": r[1], "object_literal": r[2] or ""}
                )
        assertion_matches[temp_id] = {
            "subject_entity_ids": subj_ids,
            "active_by_key": list(dict.fromkeys(active_by_key)),
            "same_predicate": same_pred,
        }
    return {"entity_matches": entity_matches, "assertion_matches": assertion_matches}


def resolve_candidates(candidates: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
    llm = get_base_llm()
    prompt_lines = [
        "你是记忆合并器，只输出 JSON 对象（不要 markdown）。",
        "必须输出 entity_resolutions / assertion_resolutions。",
        "entity_resolutions: [{temp_id, op(create/link/same_as), entity_id?}]",
        "assertion_resolutions: [{temp_id, op(create/replace/conflict/refresh/skip), replaces_target_id?, conflicts_target_id?, store_literal?}]",
        "对 candidates.entities / candidates.assertions 中的 temp_id 都要给出决策。",
        "如果不确定，优先 create；不要漏项。",
        "self 是固定用户实体，不创建别名。",
        "结合 context.entity_matches / context.assertion_matches 进行匹配。",
        "cardinality=single 且已有 active 时，倾向 replace；冲突时 conflict。",
        "predicate=PERSONAL_INFO 且已有同类断言时，replace 旧值。",
        "明显无效/噪声可 skip。",
        "privacy=secret 时 store_literal=false。",
    ]
    system = SystemMessage(content="\\n".join(prompt_lines))
    payload = {
        "candidates": candidates,
        "context": context,
        "allowed_predicates": PREDICATES,
        "cardinality": {p: predicate_cardinality(p) for p in PREDICATES},
    }
    user = HumanMessage(content=json.dumps(payload, ensure_ascii=False))
    try:
        raw = llm.generate(
            [system, user],
            task="memory_extract",
            caller="memory_resolve_v2",
            queue_timeout=10,
            priority="foreground",
        )
    except Exception:
        return {}
    if not (raw or "").strip():
        _LOG.warning("resolve_candidates empty output")
        return {}
    data = _extract_json(raw)
    if not isinstance(data, dict):
        _LOG.warning("resolve_candidates parse failed: raw=%s", _trim_log(raw))
        return {}
    ent_res = _coerce_list(data.get("entity_resolutions"))
    as_res = _coerce_list(data.get("assertion_resolutions"))

    # Fill missing entity resolutions for critical schedule entities (time/place)
    # or explicit create hints to avoid dropping event_about links.
    resolved_ids = {
        str(r.get("temp_id") or "").strip()
        for r in ent_res
        if isinstance(r, dict) and str(r.get("temp_id") or "").strip()
    }
    event_about = _coerce_list((candidates or {}).get("event_about"))
    event_about_ids = set()
    for item in event_about:
        if isinstance(item, dict):
            temp_id = str(item.get("temp_id") or item.get("entity_temp_id") or item.get("id") or "").strip()
            if temp_id:
                event_about_ids.add(temp_id)
        elif isinstance(item, str):
            temp_id = item.strip()
            if temp_id:
                event_about_ids.add(temp_id)
    for ent in _coerce_list((candidates or {}).get("entities")):
        if not isinstance(ent, dict):
            continue
        temp_id = str(ent.get("temp_id") or "").strip()
        if not temp_id or temp_id in resolved_ids:
            continue
        action_hint = str(ent.get("action_hint") or "").strip().lower()
        if action_hint == "create" or temp_id in event_about_ids:
            ent_res.append({"temp_id": temp_id, "op": "create"})
            resolved_ids.add(temp_id)

    return {"entity_resolutions": ent_res, "assertion_resolutions": as_res}
