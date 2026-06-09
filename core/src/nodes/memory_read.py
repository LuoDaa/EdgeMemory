from __future__ import annotations

import hashlib
import math
import os
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.state import AgentState
from src.utils.kinship import KINSHIP_TERMS, PRIORITY_RELATION_TERMS
from src.utils.style_policy import extract_style_hints_from_assertions

try:
    from src.rag.retriever import get_retriever
except Exception:
    get_retriever = None

try:
    from src.memory.kuzu_snapshot import get_kuzu_read_store
except Exception:
    get_kuzu_read_store = None

try:
    from src.memory.kuzu_memory import get_kuzu_store
except Exception:
    get_kuzu_store = None

_PRIVACY_ORDER = {"public": 0, "normal": 1, "sensitive": 2, "secret": 3}
_DEFAULT_PRIVACY = os.getenv("MEMORY_PRIVACY_LEVEL", "normal").strip().lower() or "normal"

_SELF_HINTS = {"self", "用户", "本人", "我", "我的"}
_ASSISTANT_HINTS = {"你", "你们", "您", "你的", "你们的", "您的"}
_SELF_HINT_SET = {x.lower() for x in _SELF_HINTS}
_ASSISTANT_HINT_SET = {x.lower() for x in _ASSISTANT_HINTS}
_KINSHIP_HINTS = {term for term in KINSHIP_TERMS if term}

_BIRTHDAY_HINTS = ("生日", "出生", "出生日期", "生辰")
_BIRTHDAY_DATE_PAT = re.compile(r"(?P<y>\d{4})[年/.-](?P<m>\d{1,2})[月/.-](?P<d>\d{1,2})日?")

_TIME_HINTS = [
    "上次",
    "最近",
    "刚才",
    "刚刚",
    "昨天",
    "前天",
    "上周",
    "上个月",
]
_SCHEDULE_HINTS = ("日程", "安排", "会议", "活动", "周末", "今天", "明天", "后天", "本周", "这周", "下周")

_CACHE: Dict[str, Dict[str, Any]] = {}
_CACHE_TTL = 120
_DEBUG = os.getenv("MEMORY_READ_DEBUG", "false").strip().lower() in {"1", "true", "yes", "on"}
_LOG_CTX = os.getenv("MEMORY_READ_LOG_CTX", "true").strip().lower() in {"1", "true", "yes", "on"}
_MIN_REL = float(os.getenv("MEMORY_READ_MIN_RELEVANCE", "0.12"))


def _trim_log_text(text: str, limit: int = 420) -> str:
    value = (text or "").strip()
    if limit > 0 and len(value) > limit:
        return value[:limit] + "...(truncated)"
    return value


def _mask_user_name(name: str | None, user_id: str | None) -> str:
    value = (name or "").strip()
    if not value:
        return "用户"
    uid = (user_id or "").strip()
    if uid and value.lower() == uid.lower():
        return "用户"
    return value


def _log_ctx(message: str) -> None:
    if not _LOG_CTX:
        return
    try:
        print(message)
    except Exception:
        pass


def _now_dt() -> datetime:
    return datetime.now(timezone.utc)


def _privacy_rank(value: str | None) -> int:
    return _PRIVACY_ORDER.get((value or "").strip().lower(), 1)


def _is_allowed_privacy(value: str | None, session_level: str) -> bool:
    return _privacy_rank(value) <= _privacy_rank(session_level)


def _parse_ts(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    raw = str(value).strip()
    if not raw:
        return None
    raw = raw.replace("Z", "+00:00")
    if " " in raw and "T" not in raw:
        raw = raw.replace(" ", "T", 1)
    try:
        dt = datetime.fromisoformat(raw)
    except Exception:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _freshness(dt: Optional[datetime], half_life_days: float = 180.0) -> float:
    if dt is None:
        return 1.0
    age_days = max(0.0, (_now_dt() - dt).total_seconds() / 86400.0)
    try:
        return math.exp(-age_days / half_life_days)
    except Exception:
        return 1.0


def _cosine_sim(q: np.ndarray, v: np.ndarray) -> float:
    denom = float(np.linalg.norm(q) * np.linalg.norm(v) + 1e-9)
    return float(np.dot(q, v) / denom) if denom > 0 else 0.0


def _embed_query(query: str) -> Optional[np.ndarray]:
    if get_retriever is None:
        return None
    try:
        retriever = get_retriever()
        if retriever is None:
            return None
        emb = retriever._embed_texts([query])
        if getattr(emb, "size", 0) == 0:
            return None
        vec = emb[0]
        if not isinstance(vec, np.ndarray) or vec.size == 0:
            return None
        return vec.astype("float64")
    except Exception:
        return None


def _extract_birthday_date(text: str) -> str:
    raw = (text or "").strip()
    if not raw:
        return ""
    match = _BIRTHDAY_DATE_PAT.search(raw)
    if not match:
        return ""
    try:
        year = int(match.group("y"))
        month = int(match.group("m"))
        day = int(match.group("d"))
    except Exception:
        return ""
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return ""
    return f"{year:04d}-{month:02d}-{day:02d}"


def _normalize_birthday_assertion(assertion: Dict[str, Any], query: str) -> None:
    if not assertion or assertion.get("predicate") != "IDENTITY_IS":
        return
    obj = str(assertion.get("object_literal") or "")
    if not obj:
        return
    if not (any(h in obj for h in _BIRTHDAY_HINTS) or any(h in (query or "") for h in _BIRTHDAY_HINTS)):
        return
    date_value = _extract_birthday_date(obj) or _extract_birthday_date(query)
    if not date_value:
        return
    assertion["predicate"] = "PERSONAL_INFO"
    assertion["object_literal"] = f"生日={date_value}"
    assertion["privacy"] = "normal"


def _query_keywords(text: str) -> List[str]:
    raw = re.sub(r"[\s\n\t]+", " ", text or "").strip()
    if not raw:
        return []
    parts = re.split(r"[^A-Za-z0-9\u4e00-\u9fff]+", raw)
    return [p for p in parts if len(p) >= 2]
def _relevance_score(text: str, terms: List[str]) -> float:
    if not terms:
        return 0.0
    hay = (text or "").lower()
    hits = 0
    for term in terms:
        t = str(term).lower().strip()
        if t and t in hay:
            hits += 1
    return hits / max(1, len(terms))



def _time_window(query: str) -> Optional[Tuple[datetime, datetime]]:
    q = (query or "")
    now = _now_dt()
    today = now.date()

    if "明天" in q or "后天" in q or "今天" in q:
        if "明天" in q:
            day = today + timedelta(days=1)
        elif "后天" in q:
            day = today + timedelta(days=2)
        else:
            day = today
        start = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc)
        end = start + timedelta(days=1)
        return start, end

    if "周末" in q:
        days_to_sat = (5 - today.weekday()) % 7
        sat = today + timedelta(days=days_to_sat)
        start = datetime.combine(sat, datetime.min.time(), tzinfo=timezone.utc)
        end = start + timedelta(days=2)
        return start, end

    if "本周" in q or "这周" in q:
        start_day = today - timedelta(days=today.weekday())
        start = datetime.combine(start_day, datetime.min.time(), tzinfo=timezone.utc)
        end = start + timedelta(days=7)
        return start, end

    if "下周" in q:
        start_day = today - timedelta(days=today.weekday()) + timedelta(days=7)
        start = datetime.combine(start_day, datetime.min.time(), tzinfo=timezone.utc)
        end = start + timedelta(days=7)
        return start, end

    if any(h in q for h in _TIME_HINTS):
        end = now
        start = end - timedelta(days=30)
        return start, end
    return None
def _coerce_list(value: Any) -> List[str]:
    if isinstance(value, list):
        return value
    if value is None:
        return []
    return [value]


def _extract_query_terms_for_memory(query: str, spec: Optional[Dict[str, Any]]) -> List[str]:
    terms: List[str] = []
    if isinstance(spec, dict):
        for key in ("keyphrases", "entities", "relation_hints"):
            for item in _coerce_list(spec.get(key)):
                val = str(item).strip()
                if val:
                    terms.append(val)

    q = (query or "").strip()
    if q:
        for m in re.findall(r"[A-Za-z0-9][A-Za-z0-9_\\-]{1,}", q):
            terms.append(m.lower())
        for m in re.findall(r"[\\u4e00-\\u9fff]{2,}", q):
            terms.append(m)

    stop = {
        "\u8bf7",
        "\u5e2e\u6211",
        "\u5e2e\u5fd9",
        "\u9ebb\u70e6",
        "\u53ef\u4ee5",
        "\u80fd\u5426",
        "\u5982\u4f55",
        "\u600e\u4e48",
        "\u4ec0\u4e48",
        "\u4e3a\u4ec0\u4e48",
        "\u662f\u5426",
        "\u4e00\u4e0b",
        "\u8fd9\u4e2a",
        "\u90a3\u4e2a",
        "\u8fd9\u7bc7",
        "\u90a3\u7bc7",
    }

    out: List[str] = []
    seen = set()
    for t in terms:
        if not t or t in stop:
            continue
        if t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out


def _plan_query_spec(state: AgentState) -> Dict[str, Any]:
    plan = state.get("query_plan")
    if not isinstance(plan, dict):
        return {}
    spec = plan.get("query_spec")
    return spec if isinstance(spec, dict) else {}


def _plan_entity_hints(state: AgentState) -> List[str]:
    spec = _plan_query_spec(state)
    raw = _coerce_list(spec.get("entities"))
    return [str(x).strip() for x in raw if str(x).strip()]


def _plan_relation_hints(state: AgentState) -> List[str]:
    spec = _plan_query_spec(state)
    raw = _coerce_list(spec.get("relation_hints"))
    hints: List[str] = [str(x).strip() for x in raw if str(x).strip()]
    planner = state.get("planner") or {}
    relation_info = planner.get("relation") if isinstance(planner, dict) else {}
    extra_candidates: List[str] = []
    if isinstance(relation_info, dict):
        for key in ("label", "entity", "type"):
            val = str(relation_info.get(key) or "").strip()
            if val:
                extra_candidates.append(val)
    subject_alias = str(state.get("subject") or "").strip()
    subject_scope = (state.get("subject_scope") or "").strip().upper()
    if subject_alias and subject_scope != "USER":
        extra_candidates.append(subject_alias)
    query = (state.get("raw_query") or state.get("query") or "").strip()
    for term in PRIORITY_RELATION_TERMS:
        if term and term in query:
            extra_candidates.append(term)
    for extra in reversed(extra_candidates):
        if extra and extra not in hints:
            hints.insert(0, extra)
    return hints

def _plan_hop_limit(state: AgentState) -> int:
    spec = _plan_query_spec(state)
    hop = spec.get("hop_limit")
    try:
        hop = int(hop)
    except Exception:
        hop = 1
    return 1 if hop <= 1 else 2


def _plan_target_kinds(state: AgentState) -> List[str]:
    spec = _plan_query_spec(state)
    raw = _coerce_list(spec.get("target_kinds"))
    out: List[str] = []
    for item in raw:
        val = str(item).strip().lower()
        if not val:
            continue
        if val not in out:
            out.append(val)
    return out


def _plan_time_window(state: AgentState) -> Optional[Tuple[datetime, datetime]]:
    spec = _plan_query_spec(state)
    tr = spec.get("time_range") if isinstance(spec.get("time_range"), dict) else {}
    start_raw = str(tr.get("start") or "").strip()
    end_raw = str(tr.get("end") or "").strip()
    start_dt = _parse_ts(start_raw) if start_raw else None
    end_dt = _parse_ts(end_raw) if end_raw else None
    if start_dt or end_dt:
        if end_dt is None:
            end_dt = _now_dt()
        if start_dt is None:
            start_dt = end_dt - timedelta(days=30)
        return start_dt, end_dt
    return None


def _merge_entities(base: List[Dict[str, Any]], extra: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = {str(e.get("id") or "") for e in base if isinstance(e, dict)}
    merged = list(base)
    for ent in extra:
        eid = str(ent.get("id") or "")
        if not eid or eid in seen:
            continue
        seen.add(eid)
        merged.append(ent)
    return merged


def _select_relation_sources(entities: List[Dict[str, Any]], hint_entities: List[str]) -> List[Dict[str, Any]]:
    if not entities or not hint_entities:
        return []
    hint_set = {h for h in hint_entities if h}
    if not hint_set:
        return []
    sources: List[Dict[str, Any]] = []
    for ent in entities:
        if not isinstance(ent, dict):
            continue
        name = str(ent.get("name") or "").strip()
        if name and name in hint_set:
            sources.append(ent)
    return sources


def _expand_relation_hints(relation_hints: List[str]) -> List[str]:
    if not relation_hints:
        return []
    out: List[str] = []
    seen = set()
    has_kinship = False
    for hint in relation_hints:
        val = (hint or "").strip()
        if not val or val in seen:
            continue
        seen.add(val)
        out.append(val)
        if val in _KINSHIP_HINTS:
            has_kinship = True
    if has_kinship and "亲属" not in seen:
        out.append("亲属")
    return out


def _fetch_entities(store, query: str, q_emb: Optional[np.ndarray], session_level: str, limit: int = 100) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    query = (query or "").strip()
    if query:
        rows = store._run(
            "MATCH (e:entities) WHERE e.name CONTAINS $p0 OR $p0 IN e.aliases "
            "RETURN e.entity_id, e.name, e.entity_type, e.description, e.privacy_level, e.canonical_key LIMIT $p1",
            (query, max(5, limit // 4)),
        ).get_all()
        for r in rows:
            if not _is_allowed_privacy(r[4], session_level):
                continue
            hits.append(
                {
                    "id": r[0],
                    "name": r[1],
                    "type": r[2],
                    "description": r[3] or "",
                    "privacy": r[4] or "",
                    "canonical_key": r[5] or "",
                    "score": 0.75,
                    "source": "string",
                }
            )
    if q_emb is not None:
        rows = store._run(
            "MATCH (e:entities) WHERE e.embedding IS NOT NULL "
            "RETURN e.entity_id, e.name, e.entity_type, e.description, e.privacy_level, e.embedding, e.canonical_key LIMIT $p0",
            (limit,),
        ).get_all()
        for r in rows:
            if not _is_allowed_privacy(r[4], session_level):
                continue
            emb = np.array(r[5] or [], dtype="float64")
            if emb.size == 0 or emb.shape != q_emb.shape:
                continue
            sim = _cosine_sim(q_emb, emb)
            if sim <= 0.1:
                continue
            hits.append(
                {
                    "id": r[0],
                    "name": r[1],
                    "type": r[2],
                    "description": r[3] or "",
                    "privacy": r[4] or "",
                    "canonical_key": r[6] or "",
                    "score": sim,
                    "source": "vector",
                }
            )
    hits.sort(key=lambda x: x.get("score", 0.0), reverse=True)
    return hits[:20]


def _fetch_entities_by_hints(store, hints: List[str], session_level: str, limit: int = 20) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for hint in hints:
        name = (hint or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        rows = store._run(
            "MATCH (e:entities) WHERE e.name=$p0 OR $p0 IN e.aliases "
            "RETURN e.entity_id, e.name, e.entity_type, e.description, e.privacy_level, e.canonical_key LIMIT $p1",
            (name, limit),
        ).get_all()
        for r in rows:
            if not _is_allowed_privacy(r[4], session_level):
                continue
            hits.append(
                {
                    "id": r[0],
                    "name": r[1],
                    "type": r[2],
                    "description": r[3] or "",
                    "privacy": r[4] or "",
                    "canonical_key": r[5] or "",
                    "score": 0.8,
                    "source": "hint",
                }
            )
    return hits


def _fetch_related_entities(
    store,
    user_entity_id: str,
    relation_hints: List[str],
    session_level: str,
    limit: int = 20,
) -> List[Dict[str, Any]]:
    if not user_entity_id or not relation_hints:
        return []
    hits: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for rel in relation_hints:
        rel = (rel or "").strip()
        if not rel:
            continue
        rows = store._run(
            "MATCH (a:entities {entity_id:$p0})-[r:entity_rels]->(b:entities) "
            "WHERE r.rel CONTAINS $p1 "
            "RETURN b.entity_id, b.name, b.entity_type, b.description, b.privacy_level, b.canonical_key LIMIT $p2",
            (user_entity_id, rel, limit),
        ).get_all()
        for r in rows:
            if not _is_allowed_privacy(r[4], session_level):
                continue
            eid = r[0]
            if not eid or eid in seen:
                continue
            seen.add(eid)
            hits.append(
                {
                    "id": r[0],
                    "name": r[1],
                    "type": r[2],
                    "description": r[3] or "",
                    "privacy": r[4] or "",
                    "canonical_key": r[5] or "",
                    "score": 0.68,
                    "source": f"rel:{rel}",
                }
            )
    return hits


def _fetch_related_entities_from_entities(
    store,
    source_entities: List[Dict[str, Any]],
    relation_hints: List[str],
    session_level: str,
    limit: int = 20,
) -> List[Dict[str, Any]]:
    if not source_entities or not relation_hints:
        return []
    source_ids = [str(e.get("id") or "").strip() for e in source_entities if str(e.get("id") or "").strip()]
    if not source_ids:
        return []
    hits: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for rel in relation_hints:
        rel = (rel or "").strip()
        if not rel:
            continue
        rows = store._run(
            "MATCH (a:entities)-[r:entity_rels]->(b:entities) "
            "WHERE a.entity_id IN $p0 AND r.rel CONTAINS $p1 "
            "RETURN b.entity_id, b.name, b.entity_type, b.description, b.privacy_level, b.canonical_key LIMIT $p2",
            (source_ids, rel, limit),
        ).get_all()
        for r in rows:
            if not _is_allowed_privacy(r[4], session_level):
                continue
            eid = r[0]
            if not eid or eid in seen:
                continue
            seen.add(eid)
            hits.append(
                {
                    "id": r[0],
                    "name": r[1],
                    "type": r[2],
                    "description": r[3] or "",
                    "privacy": r[4] or "",
                    "canonical_key": r[5] or "",
                    "score": 0.66,
                    "source": f"rel:{rel}",
                }
            )
    return hits


def _fetch_events(
    store, query: str, q_emb: Optional[np.ndarray], session_level: str, time_window: Optional[Tuple[datetime, datetime]]
) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    query = (query or "").strip()
    if query:
        rows = store._run(
            "MATCH (e:events) WHERE e.summary CONTAINS $p0 AND e.status='active' "
            "RETURN e.event_id, e.summary, e.start_ts, e.event_type, e.privacy_level LIMIT 10",
            (query,),
        ).get_all()
        for r in rows:
            if not _is_allowed_privacy(r[4], session_level):
                continue
            hits.append({"id": r[0], "summary": r[1], "start_ts": r[2], "type": r[3], "privacy": r[4], "score": 0.65, "source": "string"})
    if time_window:
        start, end = time_window
        rows = store._run(
            "MATCH (e:events) WHERE e.status='active' AND e.start_ts >= CAST($p0 AS TIMESTAMP) AND e.start_ts <= CAST($p1 AS TIMESTAMP) "
            "RETURN e.event_id, e.summary, e.start_ts, e.event_type, e.privacy_level ORDER BY e.start_ts DESC LIMIT 20",
            (start.strftime("%Y-%m-%d %H:%M:%S"), end.strftime("%Y-%m-%d %H:%M:%S")),
        ).get_all()
        for r in rows:
            if not _is_allowed_privacy(r[4], session_level):
                continue
            hits.append({"id": r[0], "summary": r[1], "start_ts": r[2], "type": r[3], "privacy": r[4], "score": 0.55, "source": "time"})
    if q_emb is not None:
        rows = store._run(
            "MATCH (e:events) WHERE e.embedding IS NOT NULL AND e.status='active' "
            "RETURN e.event_id, e.summary, e.start_ts, e.event_type, e.privacy_level, e.embedding LIMIT 120",
        ).get_all()
        for r in rows:
            if not _is_allowed_privacy(r[4], session_level):
                continue
            emb = np.array(r[5] or [], dtype="float64")
            if emb.size == 0 or emb.shape != q_emb.shape:
                continue
            sim = _cosine_sim(q_emb, emb)
            if sim <= 0.1:
                continue
            hits.append({"id": r[0], "summary": r[1], "start_ts": r[2], "type": r[3], "privacy": r[4], "score": sim, "source": "vector"})
    hits.sort(key=lambda x: x.get("score", 0.0), reverse=True)
    return hits[:15]


def _fetch_event_about_entities(
    store, event_ids: List[str], session_level: str
) -> Dict[str, List[Dict[str, Any]]]:
    if not event_ids:
        return {}
    rows = store._run(
        "MATCH (e:events)-[:event_about]->(n:entities) "
        "WHERE e.event_id IN $p0 "
        "RETURN e.event_id, n.entity_id, n.name, n.entity_type, n.description, n.privacy_level",
        (event_ids,),
    ).get_all()
    result: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        if not _is_allowed_privacy(r[5], session_level):
            continue
        event_id = r[0]
        if not event_id:
            continue
        result.setdefault(event_id, []).append(
            {
                "id": r[1],
                "name": r[2] or "",
                "type": r[3] or "",
                "description": r[4] or "",
                "privacy": r[5] or "",
            }
        )
    return result


def _format_event_ts(ts: Any) -> str:
    dt = _parse_ts(ts)
    if not dt:
        return ""
    if dt.time() == datetime.min.time():
        return dt.strftime("%Y-%m-%d")
    return dt.strftime("%Y-%m-%d %H:%M")


def _get_user_entity_entry(store, user_id: str, session_level: str) -> Optional[Dict[str, Any]]:
    uid = (user_id or "").strip()
    if not uid:
        return None
    rows = store._run(
        "MATCH (e:entities) WHERE e.canonical_key=$p0 RETURN e.entity_id, e.name, e.entity_type, e.description, e.privacy_level LIMIT 1",
        (f"user:{uid}",),
    ).get_all()
    if not rows:
        rows = store._run(
            "MATCH (e:entities) WHERE e.name=$p0 RETURN e.entity_id, e.name, e.entity_type, e.description, e.privacy_level LIMIT 1",
            (uid,),
        ).get_all()
    if not rows:
        return None
    eid, name, etype, desc, privacy = rows[0]
    if not _is_allowed_privacy(privacy, session_level):
        return None
    return {
        "id": eid,
        "name": name or uid,
        "type": etype or "person",
        "description": desc or "",
        "privacy": privacy or "",
        "score": 0.45,
        "source": "self",
    }


def _fetch_assertions_by_entities(store, entity_ids: List[str]) -> List[Dict[str, Any]]:
    if not entity_ids:
        return []
    rows = store._run(
        "MATCH (a:assertions)-[:assertion_about]->(e:entities) "
        "WHERE e.entity_id IN $p0 AND a.status='active' "
        "RETURN a.assertion_id, a.predicate, a.object_kind, a.object_literal, a.confidence, a.importance, "
        "a.valid_from, a.valid_to, a.privacy_level, a.last_confirmed_at, a.dispute_status, a.assertion_key",
        (entity_ids,),
    ).get_all()
    return [
        {
            "id": r[0],
            "predicate": r[1],
            "object_kind": r[2],
            "object_literal": r[3] or "",
            "confidence": float(r[4] or 0.0),
            "importance": float(r[5] or 0.0),
            "valid_from": r[6],
            "valid_to": r[7],
            "privacy": r[8] or "",
            "last_confirmed_at": r[9],
            "dispute_status": r[10] or "",
            "assertion_key": r[11] or "",
        }
        for r in rows
    ]


def _fetch_assertions_by_events(store, event_ids: List[str]) -> List[Dict[str, Any]]:
    if not event_ids:
        return []
    rows = store._run(
        "MATCH (a:assertions)-[:assertion_derived_event]->(e:events) "
        "WHERE e.event_id IN $p0 AND a.status='active' "
        "RETURN a.assertion_id, a.predicate, a.object_kind, a.object_literal, a.confidence, a.importance, "
        "a.valid_from, a.valid_to, a.privacy_level, a.last_confirmed_at, a.dispute_status, a.assertion_key",
        (event_ids,),
    ).get_all()
    return [
        {
            "id": r[0],
            "predicate": r[1],
            "object_kind": r[2],
            "object_literal": r[3] or "",
            "confidence": float(r[4] or 0.0),
            "importance": float(r[5] or 0.0),
            "valid_from": r[6],
            "valid_to": r[7],
            "privacy": r[8] or "",
            "last_confirmed_at": r[9],
            "dispute_status": r[10] or "",
            "assertion_key": r[11] or "",
        }
        for r in rows
    ]


def _fetch_subject_names(store, assertion_ids: List[str]) -> Dict[str, str]:
    if not assertion_ids:
        return {}
    rows = store._run(
        "MATCH (a:assertions)-[:assertion_about]->(e:entities) WHERE a.assertion_id IN $p0 "
        "RETURN a.assertion_id, e.name",
        (assertion_ids,),
    ).get_all()
    return {r[0]: r[1] for r in rows}


def _fetch_object_names(store, assertion_ids: List[str]) -> Dict[str, str]:
    if not assertion_ids:
        return {}
    rows = store._run(
        "MATCH (a:assertions)-[:assertion_object_entity]->(e:entities) WHERE a.assertion_id IN $p0 "
        "RETURN a.assertion_id, e.name",
        (assertion_ids,),
    ).get_all()
    return {r[0]: r[1] for r in rows}


def _fetch_evidence_snippets(store, assertion_ids: List[str], session_level: str) -> Dict[str, str]:
    if not assertion_ids:
        return {}
    rows = store._run(
        "MATCH (a:assertions)-[:assertion_supported_source]->(s:sources) "
        "WHERE a.assertion_id IN $p0 "
        "OPTIONAL MATCH (sp:evidence_spans)-[:span_of]->(s:sources) "
        "RETURN a.assertion_id, s.snippet, sp.quote_snippet, s.privacy_level",
        (assertion_ids,),
    ).get_all()
    result: Dict[str, str] = {}
    for r in rows:
        aid, snippet, quote, privacy = r
        if not _is_allowed_privacy(privacy, session_level):
            continue
        text = quote or snippet or ""
        if text and aid not in result:
            result[aid] = text
    return result


def _filter_valid(assertion: Dict[str, Any]) -> bool:
    if assertion.get("status") and assertion.get("status") != "active":
        return False
    if assertion.get("valid_to") not in (None, ""):
        return False
    valid_from = _parse_ts(assertion.get("valid_from"))
    if valid_from and valid_from > _now_dt():
        return False
    return True


def memory_read_node(state: AgentState) -> Dict[str, Any]:
    """从长期记忆中检索实体/事件/断言并构建上下文。"""
    if get_kuzu_read_store is None and get_kuzu_store is None:
        return {}
    query = (state.get("raw_query") or state.get("query") or "").strip()
    if not query:
        return {}
    schedule_query = any(h in query for h in _SCHEDULE_HINTS)
    decision = (state.get("router_decision") or "").strip().lower()
    if decision not in {"rag", "advisor", "process"}:
        planner = state.get("planner") or {}
        labels = planner.get("labels") or []
        if "recommend" in labels:
            decision = "advisor"
        elif "transform" in labels:
            decision = "process"
        elif labels:
            decision = "rag"
    if decision not in {"rag", "advisor", "process"}:
        if schedule_query:
            decision = "rag"
        else:
            return {}

    session_level = (state.get("privacy_level") or _DEFAULT_PRIVACY).strip().lower() or _DEFAULT_PRIVACY
    cache_key = None
    if not state.get("memory_cache_bust"):
        q_hash = hashlib.sha1(query.encode("utf-8")).hexdigest()[:12]
        cache_key = f"{session_level}:{q_hash}"
        try:
            from pathlib import Path
            from src.db.chat_logger import get_kv_int

            chat_db_path = Path(os.getenv("CHAT_DB_PATH", "artifacts/SQLite/chat.db"))
            mem_rev = int(get_kv_int("memory_rev", default=0, db_path=chat_db_path) or 0)
            cache_key = f"{cache_key}:rev{mem_rev}"
        except Exception:
            pass
        cached = _CACHE.get(cache_key)
        if cached and (time.time() - cached.get("ts", 0)) < _CACHE_TTL:
            return cached.get("payload", {})

    store = None
    try:
        store = get_kuzu_read_store() if get_kuzu_read_store is not None else get_kuzu_store()
    except Exception:
        store = None
    if store is None:
        return {}

    plan_spec = _plan_query_spec(state)
    plan_entities = _plan_entity_hints(state)
    plan_relations = _expand_relation_hints(_plan_relation_hints(state))
    plan_hop = _plan_hop_limit(state)
    plan_targets = _plan_target_kinds(state)
    plan_time = _plan_time_window(state)
    if schedule_query:
        plan_targets = ["event"]
    relevance_terms = _extract_query_terms_for_memory(query, plan_spec)
    schedule_hint = bool(schedule_query or plan_time)

    q_emb = _embed_query(query)
    time_window = plan_time or _time_window(query)

    entities = _fetch_entities(store, query, q_emb, session_level)
    hint_entities = [
        h
        for h in plan_entities
        if h and h.lower() not in _SELF_HINT_SET and h.lower() not in _ASSISTANT_HINT_SET
    ]
    if hint_entities:
        entities = _merge_entities(entities, _fetch_entities_by_hints(store, hint_entities, session_level))

    use_self_hint = any(h.lower() in _SELF_HINT_SET for h in plan_entities)
    subject_scope = str(state.get("subject_scope") or "").strip().upper()
    if not subject_scope:
        planner = state.get("planner") or {}
        llm_parsed = planner.get("llm_parsed") if isinstance(planner, dict) else None
        if isinstance(llm_parsed, dict):
            subject_scope = str(llm_parsed.get("subject_scope") or "").strip().upper()
    if not use_self_hint and subject_scope == "USER":
        use_self_hint = True
    if not use_self_hint and ("我" in query or "我的" in query):
        use_self_hint = True
    user_entry = None
    uid_value = (state.get("user_id") or "小智").strip() or "小智"
    if uid_value in {"未知", "?", "？"}:
        uid_value = "小智"
    if use_self_hint:
        user_entry = _get_user_entity_entry(store, uid_value, session_level)
    if use_self_hint and user_entry:
        entities = _merge_entities([user_entry], entities)
        uid_hint = uid_value
        if uid_hint:
            entities = _merge_entities(entities, _fetch_entities_by_hints(store, [uid_hint], session_level))
    if plan_relations:
        relation_sources = []
        if use_self_hint and user_entry:
            relation_sources = [user_entry]
        elif hint_entities:
            relation_sources = _select_relation_sources(entities, hint_entities)
        if relation_sources:
            first_relations = plan_relations[:1]
            remaining_relations = plan_relations[1:]
            if plan_relations and plan_relations[0] in _KINSHIP_HINTS and "亲属" in plan_relations:
                first_relations = [plan_relations[0], "亲属"]
                remaining_relations = [r for r in remaining_relations if r != "亲属"]
            first_hop = _fetch_related_entities_from_entities(store, relation_sources, first_relations, session_level)
            if first_hop:
                entities = _merge_entities(entities, first_hop)
            if plan_hop > 1 and remaining_relations and first_hop:
                second_hop = _fetch_related_entities_from_entities(store, first_hop, remaining_relations, session_level)
                if second_hop:
                    entities = _merge_entities(entities, second_hop)

    events = _fetch_events(store, query, q_emb, session_level, time_window)
    event_ids = [e["id"] for e in events if e.get("id")]
    event_about_map = _fetch_event_about_entities(store, event_ids, session_level)
    for ev in events:
        ev_id = ev.get("id")
        if ev_id:
            ev["about"] = event_about_map.get(ev_id, [])

    if not entities and not events:
        if decision == "advisor":
            user_entry = _get_user_entity_entry(store, state.get("user_id") or "小智", session_level)
            if user_entry:
                entities = [user_entry]
        if not entities and not events:
            payload = {"memory_read_filtered": ["no_entrypoints"]}
            if _DEBUG:
                print("[memory_read] no_entrypoints")
            _log_ctx("[memory_read_ctx] no_entrypoints")
            if cache_key:
                _CACHE[cache_key] = {"ts": time.time(), "payload": payload}
            return payload

    entity_ids = [e["id"] for e in entities]
    event_ids = [e["id"] for e in events]

    assertions: List[Dict[str, Any]] = []
    for a in _fetch_assertions_by_entities(store, entity_ids):
        a["entry_score"] = max((e["score"] for e in entities if e["id"] in entity_ids), default=0.5)
        a["entry_source"] = "entity"
        assertions.append(a)
    for a in _fetch_assertions_by_events(store, event_ids):
        a["entry_score"] = max((e["score"] for e in events if e["id"] in event_ids), default=0.5)
        a["entry_source"] = "event"
        assertions.append(a)

    # 按 assertion_key 去重
    unique: Dict[str, Dict[str, Any]] = {}
    for a in assertions:
        _normalize_birthday_assertion(a, query)
        if not _filter_valid(a):
            continue
        if not _is_allowed_privacy(a.get("privacy"), session_level):
            continue
        key = a.get("assertion_key") or a["id"]
        prev = unique.get(key)
        if prev is None or a.get("entry_score", 0) > prev.get("entry_score", 0):
            unique[key] = a

    assertion_list = list(unique.values())
    assertion_ids = [a["id"] for a in assertion_list]

    subject_names = _fetch_subject_names(store, assertion_ids)
    object_names = _fetch_object_names(store, assertion_ids)
    evidence = _fetch_evidence_snippets(store, assertion_ids, session_level)

    scored: List[Dict[str, Any]] = []
    for a in assertion_list:
        last = _parse_ts(a.get("last_confirmed_at")) or _parse_ts(a.get("valid_from"))
        freshness = _freshness(last)
        dispute = (a.get("dispute_status") or "").strip().lower()
        dispute_penalty = 0.3 if dispute == "unresolved" else 1.0
        score = (
            float(a.get("entry_score") or 0.4)
            * (1.0 + float(a.get("importance") or 0.0))
            * (0.5 + float(a.get("confidence") or 0.0))
            * freshness
            * dispute_penalty
        )
        a["subject_name"] = subject_names.get(a["id"], "")
        a["object_name"] = object_names.get(a["id"], "")
        a["evidence"] = evidence.get(a["id"], "")
        if relevance_terms:
            rel_text = f"{a.get('subject_name','')} {a.get('predicate','')} {a.get('object_name','')} {a.get('object_literal','')} {a.get('evidence','')}"
            rel_score = _relevance_score(rel_text, relevance_terms)
            a["rel_score"] = rel_score
            score = score * (0.5 + 0.5 * rel_score)
        a["score"] = score
        scored.append(a)

    scored.sort(key=lambda x: x.get("score", 0.0), reverse=True)
    if relevance_terms:
        relevant = [a for a in scored if a.get("rel_score", 0.0) >= _MIN_REL]
        top_assertions = relevant[:8]
    else:
        top_assertions = scored[:8]
    style_hints = extract_style_hints_from_assertions(top_assertions)

    # 为高分断言补充派生事件
    event_map: Dict[str, Dict[str, Any]] = {e["id"]: e for e in events}
    if top_assertions:
        rows = store._run(
            "MATCH (a:assertions)-[:assertion_derived_event]->(e:events) "
            "WHERE a.assertion_id IN $p0 RETURN e.event_id, e.summary, e.start_ts, e.event_type, e.privacy_level",
            (assertion_ids,),
        ).get_all()
        for r in rows:
            if not _is_allowed_privacy(r[4], session_level):
                continue
            event_map.setdefault(
                r[0],
                {
                    "id": r[0],
                    "summary": r[1],
                    "start_ts": r[2],
                    "type": r[3],
                    "privacy": r[4],
                    "score": 0.4,
                    "source": "derived",
                },
            )

    target_kinds = plan_targets or ["assertion", "event", "entity"]
    include_assertions = any(k in target_kinds for k in ("assertion", "preference", "goal", "procedure"))
    include_events = "event" in target_kinds
    include_entities = "entity" in target_kinds

    # 构建记忆文本
    lines: List[str] = []
    if include_assertions:
        if top_assertions:
            lines.append("注意：以下为用户记忆，证据中的“我/我的”均指用户。回答时请用“你”。")
        for a in top_assertions:
            subject = _mask_user_name(a.get("subject_name"), uid_value)
            obj = a.get("object_name") if a.get("object_kind") == "entity" else a.get("object_literal")
            obj = obj or ""
            evidence_snippet = a.get("evidence") or ""
            if evidence_snippet:
                line = f"断言：{subject} {a.get('predicate')} {obj}。证据(用户原话)：{evidence_snippet}"
            else:
                line = f"断言：{subject} {a.get('predicate')} {obj}。"
            lines.append(line)

    if include_events and event_map:
        for ev in list(event_map.values())[:5]:
            tstr = _format_event_ts(ev.get("start_ts"))
            time_part = f"（{tstr}）" if tstr else ""
            about_names = [
                a.get("name")
                for a in (ev.get("about") or [])
                if isinstance(a, dict) and a.get("name")
            ]
            about_part = f"；相关：{', '.join(about_names)}" if about_names else ""
            lines.append(f"事件：{ev.get('summary')}{time_part}{about_part}")

    if include_entities and entities:
        for ent in entities[:5]:
            name = _mask_user_name(ent.get("name"), uid_value)
            desc = ent.get("description") or ""
            if desc:
                lines.append(f"实体：{name} [{ent.get('type')}], {desc}")
            else:
                lines.append(f"实体：{name} [{ent.get('type')}]")

    memory_context_text = "\n".join(lines[:20])

    citations = []
    if include_assertions:
        for a in top_assertions:
            citations.append(
                {
                    "id": a.get("id"),
                    "score": a.get("score"),
                    "predicate": a.get("predicate"),
                    "evidence": a.get("evidence"),
                }
            )

    event_items = []
    if include_events:
        for ev in events[:10]:
            about_items = [
                {"name": a.get("name") or "", "type": a.get("type") or ""}
                for a in (ev.get("about") or [])
                if isinstance(a, dict) and (a.get("name") or a.get("type"))
            ]
            event_items.append(
                {
                    "id": ev.get("id"),
                    "summary": ev.get("summary"),
                    "start_ts": ev.get("start_ts"),
                    "event_type": ev.get("type") or ev.get("event_type"),
                    "score": ev.get("score"),
                    "privacy": ev.get("privacy"),
                    "about": about_items,
                }
            )

    unresolved = []
    if include_assertions:
        unresolved = [a for a in top_assertions if (a.get("dispute_status") or "").strip().lower() == "unresolved"]
    payload = {
        "memory_context_text": memory_context_text,
        "memory_citations": citations,
        "memory_events": event_items,
        "memory_read_filtered": [],
        "style_hints": style_hints,
    }
    if unresolved:
        payload["memory_conflict_note"] = "存在未确认的冲突事实，请确认后再作为结论使用。"

    if _DEBUG:
        print(
            "[memory_read] ctx_len=%d entities=%d events=%d assertions=%d citations=%d decision=%s"
            % (
                len(memory_context_text),
                len(entities),
                len(event_items),
                len(assertion_list),
                len(citations),
                decision,
            )
        )
    if _LOG_CTX:
        try:
            top_lines = []
            for a in top_assertions[:4]:
                subj = _mask_user_name(a.get("subject_name"), uid_value)
                obj = a.get("object_name") if a.get("object_kind") == "entity" else a.get("object_literal")
                obj = obj or ""
                pred = a.get("predicate") or ""
                if pred or obj:
                    top_lines.append(f"{subj} {pred} {obj}".strip())
            top_summary = "; ".join(top_lines)
            ctx_preview = _trim_log_text(memory_context_text)
            _log_ctx(
                "[memory_read_ctx] entities=%d events=%d assertions=%d top=%s ctx=%s"
                % (
                    len(entities),
                    len(event_items),
                    len(assertion_list),
                    top_summary,
                    ctx_preview,
                )
            )
        except Exception:
            pass

    if cache_key:
        _CACHE[cache_key] = {"ts": time.time(), "payload": payload}
    return payload
