# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import uuid
from typing import Any, Dict, List

from src.utils.kinship import KINSHIP_TERMS, relation_type_for_label

from src.db.chat_logger import bump_kv_int
from src.memory.kuzu_contract import (
    DEFAULT_PRIVACY_LEVEL,
    PRIVACY_LEVELS,
)
from src.memory.kuzu_ingest import build_candidate_context, extract_candidates, resolve_candidates
from src.memory.kuzu_memory import get_kuzu_store
from src.state import AgentState

try:
    from src.memory.kuzu_snapshot import mark_kuzu_dirty
except Exception:
    mark_kuzu_dirty = None


def _log(msg: str, *args: object) -> None:
    """输出记忆写入日志。"""
    try:
        if args:
            msg = msg % args
        print(f"[memory_write_v2] {msg}")
    except Exception:
        pass


def _hash_text(text: str) -> str:
    """计算文本哈希，用于源去重。"""
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()


def _truncate(text: str, limit: int = 200) -> str:
    """截断文本以控制长度。"""
    if not text:
        return ""
    return text[:limit]


def _now_ts() -> str:
    """返回当前 UTC 时间字符串。"""
    from datetime import datetime

    return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")


def _normalize_privacy(value: str | None) -> str:
    """规范化隐私级别并按策略降级。"""
    val = (value or DEFAULT_PRIVACY_LEVEL).strip().lower()
    if val in PRIVACY_LEVELS:
        if os.getenv("EDGE_AGENT_PRIVACY_FORCE_NORMAL", "true").strip().lower() in {"1", "true", "yes", "on"}:
            if val in {"sensitive", "secret"}:
                return "normal"
        return val
    return DEFAULT_PRIVACY_LEVEL


def _collect_entity_alias_map(entities: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    alias_map: Dict[str, List[str]] = {}
    for ent in entities or []:
        temp_id = str(ent.get("temp_id") or "").strip()
        if not temp_id:
            continue
        names: List[str] = []
        primary = str(ent.get("name") or "").strip()
        if primary:
            names.append(primary)
        for alias in ent.get("aliases") or []:
            a = str(alias or "").strip()
            if a and a not in names:
                names.append(a)
        alias_map[temp_id] = names
    return alias_map


def _find_entity_temp_for_label(label: str, alias_map: Dict[str, List[str]]) -> str:
    target = (label or "").strip()
    if not target:
        return ""
    for temp_id, names in alias_map.items():
        for candidate in names:
            if not candidate:
                continue
            if target == candidate or target in candidate or candidate in target:
                return temp_id
    return ""


def _merge_personal_info_literals(*literals: str) -> str:
    """合并多段键值对格式的个人信息文本。"""
    merged: Dict[str, str] = {}
    order: List[str] = []
    for literal in literals:
        if not literal:
            continue
        normalized = literal.replace("；", ";").replace("：", ":")
        for chunk in normalized.split(";"):
            chunk = chunk.strip()
            if not chunk:
                continue
            if "=" in chunk:
                key, value = chunk.split("=", 1)
            elif ":" in chunk:
                key, value = chunk.split(":", 1)
            else:
                continue
            key = key.strip()
            value = value.strip()
            if not key or not value:
                continue
            if key not in merged:
                order.append(key)
            merged[key] = value
    if not merged:
        return ""
    return ";".join(f"{key}={merged[key]}" for key in order if key in merged)


def _deprecate_assertion(store, assertion_id: str, ts: str) -> None:
    """将旧断言标记为已废弃。"""
    store._run(
        "MATCH (a:assertions {assertion_id:$p0}) SET a.valid_to=CAST($p1 AS TIMESTAMP), a.status='deprecated'",
        (assertion_id, ts),
    )


def _touch_assertion(store, assertion_id: str, ts: str) -> None:
    """更新断言的确认时间。"""
    store._run(
        "MATCH (a:assertions {assertion_id:$p0}) SET a.last_confirmed_at=CAST($p1 AS TIMESTAMP)",
        (assertion_id, ts),
    )


def memory_write_node(state: AgentState) -> Dict[str, Any]:
    """抽取用户陈述并写入长期记忆存储。"""
    query = (state.get("query") or "").strip()
    if not query:
        return {}
    planner = state.get("planner") or {}
    labels = planner.get("labels") or []
    memory_write_allowed = bool(planner.get("memory_write_allowed", True))
    if not labels:
        try:
            from src.nodes.planner import planner_node

            plan_state = planner_node({"query": query, "raw_query": query})
            planner = plan_state.get("planner") or {}
            labels = planner.get("labels") or []
            memory_write_allowed = bool(planner.get("memory_write_allowed", True))
        except Exception as exc:
            _log(f"planner_fallback_failed: {exc}")
    if "memory_write" not in labels:
        return {
            "memory_write_result": {"written": [], "skipped": [{"reason": "planner_no_label"}], "conflicts": []},
            "memory_cache_bust": False,
        }
    if not memory_write_allowed:
        return {
            "memory_write_result": {"written": [], "skipped": [{"reason": "planner_denied"}], "conflicts": []},
            "memory_cache_bust": False,
        }
    try:
        store = get_kuzu_store()
    except Exception:
        return {
            "memory_write_result": {"written": [], "skipped": [{"reason": "store_unavailable"}], "conflicts": []},
            "memory_cache_bust": False,
        }

    user_id = (state.get("user_id") or "小智").strip() or "小智"
    if user_id in {"未知", "?", "？"}:
        user_id = "小智"
    store.upsert_user(user_id)
    user_entity_id = store.upsert_entity(
        name=user_id,
        entity_type="person",
        canonical_key=f"user:{user_id}",
        description="user_self",
        privacy_level=DEFAULT_PRIVACY_LEVEL,
    )
    store.link_owns_entity(user_id, user_entity_id)

    ts = _now_ts()
    snippet = _truncate(query, 200)
    source_id = f"src-{uuid.uuid4().hex[:12]}"
    store.upsert_source(
        source_id,
        ts=ts,
        source_type="user_utterance",
        snippet=snippet,
        session_id=str(state.get("active_task_id") or ""),
        hash_value=_hash_text(query),
        privacy_level=DEFAULT_PRIVACY_LEVEL,
    )

    span_id = f"sp-{uuid.uuid4().hex[:12]}"
    store.upsert_evidence_span(span_id, start_offset=0, end_offset=len(snippet), quote_snippet=snippet, strength=1.0)
    store.link_span_source(span_id, source_id)

    subject_scope = str(state.get("subject_scope") or "").strip().upper()
    subject = str(state.get("subject") or "").strip()
    if not subject_scope:
        try:
            llm_parsed = (planner.get("llm_parsed") or {}) if isinstance(planner, dict) else {}
            if isinstance(llm_parsed, dict):
                subject_scope = str(llm_parsed.get("subject_scope") or "").strip().upper()
                subject = str(llm_parsed.get("subject") or "").strip()
        except Exception:
            pass
    candidates = extract_candidates(
        query,
        user_id=user_id,
        session_id=str(state.get("active_task_id") or ""),
        subject_scope=subject_scope or None,
        subject=subject or None,
    )
    if subject_scope == "OTHER_PERSON":
        def _is_kinship_name(name: str) -> bool:
            return any(term and term in name for term in KINSHIP_TERMS)

        planner_relation = (planner.get("relation") or {}) if isinstance(planner, dict) else {}
        relation_label = str(planner_relation.get("label") or "").strip()
        subject_term = str(subject or "").strip()
        relation_term = subject_term or relation_label
        if relation_term:
            entities = candidates.get("entities") or []
            target_temp = ""
            target_name = ""
            if relation_label and relation_label in KINSHIP_TERMS:
                for ent in entities:
                    if not isinstance(ent, dict):
                        continue
                    name = str(ent.get("name") or "").strip()
                    if not name or _is_kinship_name(name):
                        continue
                    if subject_term and subject_term == name and not _is_kinship_name(subject_term):
                        target_temp = str(ent.get("temp_id") or "").strip()
                        target_name = name
                        if target_temp:
                            break
                if not target_temp:
                    for ent in entities:
                        if not isinstance(ent, dict):
                            continue
                        name = str(ent.get("name") or "").strip()
                        if not name or _is_kinship_name(name):
                            continue
                        if str(ent.get("entity_type") or "").strip().lower() == "person":
                            target_temp = str(ent.get("temp_id") or "").strip()
                            target_name = name
                            if target_temp:
                                break
            if not target_temp:
                for ent in entities:
                    if not isinstance(ent, dict):
                        continue
                    name = str(ent.get("name") or "").strip()
                    if name and (name == relation_term or relation_term in name or name in relation_term):
                        target_temp = str(ent.get("temp_id") or "").strip()
                        target_name = name
                        if target_temp:
                            break
            if not target_temp:
                idx = 1
                existing = {str(e.get("temp_id") or "").strip() for e in entities if isinstance(e, dict)}
                while f"e{idx}" in existing:
                    idx += 1
                target_temp = f"e{idx}"
                target_name = relation_term
                entities.append(
                    {
                        "temp_id": target_temp,
                        "name": relation_term,
                        "entity_type": "person",
                        "aliases": [],
                        "canonical_key": "",
                        "confidence": 0.65,
                        "privacy_level": DEFAULT_PRIVACY_LEVEL,
                    }
                )
            if relation_label and relation_label != target_name:
                for ent in entities:
                    if not isinstance(ent, dict):
                        continue
                    if str(ent.get("temp_id") or "").strip() != target_temp:
                        continue
                    aliases = list(ent.get("aliases") or [])
                    if relation_label not in aliases:
                        aliases.append(relation_label)
                    ent["aliases"] = aliases
                    break
            candidates["entities"] = entities
            # rewrite assertions subject to OTHER_PERSON
            assertions = candidates.get("assertions") or []
            for cand in assertions:
                if not isinstance(cand, dict):
                    continue
                subj = str(cand.get("subject_temp_entity_id") or "").strip()
                if not subj or subj == "self":
                    cand["subject_temp_entity_id"] = target_temp
            candidates["assertions"] = assertions
            # ensure relation link exists
            rels = candidates.get("entity_rels") or []
            has_rel = any(
                isinstance(r, dict)
                and str(r.get("dst_temp_entity_id") or "").strip() == target_temp
                for r in rels
            )
            if not has_rel:
                rel_label = relation_type_for_label(relation_label or relation_term) or "亲属"
                rels.append({"src_temp_entity_id": "self", "dst_temp_entity_id": target_temp, "rel": rel_label})
            candidates["entity_rels"] = rels
    entity_alias_map = _collect_entity_alias_map(candidates.get("entities") or [])
    _log(
        "candidates entities=%s assertions=%s event=%s",
        len(candidates.get("entities") or []),
        len(candidates.get("assertions") or []),
        bool(candidates.get("event")),
    )
    if not candidates.get("entities") and not candidates.get("assertions") and not candidates.get("event"):
        _log("no_candidates")
        return {
            "memory_write_result": {"written": [], "skipped": [{"reason": "no_candidates"}], "conflicts": []},
            "memory_cache_bust": False,
        }

    context = build_candidate_context(store, candidates, user_entity_id)
    llm_resolutions = resolve_candidates(candidates, context)
    if not llm_resolutions:
        _log("resolve_candidates empty")
    resolutions = {
        "entity_resolutions": llm_resolutions.get("entity_resolutions") if isinstance(llm_resolutions, dict) else [],
        "assertion_resolutions": llm_resolutions.get("assertion_resolutions") if isinstance(llm_resolutions, dict) else [],
    }
    entity_res_map = {
        str(r.get("temp_id") or "").strip(): r
        for r in resolutions.get("entity_resolutions") or []
        if isinstance(r, dict) and str(r.get("temp_id") or "").strip()
    }
    assertion_res_map = {
        str(r.get("temp_id") or "").strip(): r
        for r in resolutions.get("assertion_resolutions") or []
        if isinstance(r, dict) and str(r.get("temp_id") or "").strip()
    }

    written: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    conflicts: List[Dict[str, Any]] = []

    entity_map: Dict[str, str] = {}
    for ent in candidates.get("entities") or []:
        temp_id = str(ent.get("temp_id") or "").strip()
        if not temp_id:
            continue
        name = str(ent.get("name") or "").strip()
        if name and name == user_id:
            entity_map[temp_id] = user_entity_id
            continue
        force_create = str(ent.get("action_hint") or "").strip().lower() == "create" or bool(
            ent.get("auto_create")
        )
        if force_create and name:
            entity_id = store.upsert_entity(
                name,
                entity_type=str(ent.get("entity_type") or "concept").strip().lower(),
                aliases=[a for a in (ent.get("aliases") or []) if isinstance(a, str) and a.strip()],
                canonical_key=str(ent.get("canonical_key") or "").strip(),
                description=str(ent.get("description") or "").strip(),
                salience=float(ent.get("confidence") or 0.5),
                privacy_level=_normalize_privacy(ent.get("privacy_level")),
            )
            entity_map[temp_id] = entity_id
            written.append({"entity": entity_id, "action": "entity_create"})
            continue
        res = entity_res_map.get(temp_id)
        if not res:
            skipped.append({"temp_id": temp_id, "reason": "missing_entity_resolution"})
            continue
        op = str(res.get("op") or "").strip().lower()
        if op not in {"create", "link", "same_as"}:
            skipped.append({"temp_id": temp_id, "reason": "invalid_entity_op"})
            continue
        ent_id = str(res.get("entity_id") or "").strip()
        if op in {"link", "same_as"}:
            if ent_id:
                entity_map[temp_id] = ent_id
                continue
            skipped.append({"temp_id": temp_id, "reason": "missing_entity_id"})
            continue
        ent_id = store.upsert_entity(
            name=str(ent.get("name") or ""),
            entity_type=str(ent.get("entity_type") or "concept"),
            aliases=ent.get("aliases") or [],
            canonical_key=str(ent.get("canonical_key") or ""),
            description="",
            privacy_level=_normalize_privacy(ent.get("privacy_level")),
        )
        store.link_owns_entity(user_id, ent_id)
        entity_map[temp_id] = ent_id

    for rel in candidates.get("entity_rels") or []:
        if not isinstance(rel, dict):
            continue
        src_temp = str(rel.get("src_temp_entity_id") or "").strip() or "self"
        dst_temp = str(rel.get("dst_temp_entity_id") or "").strip()
        rel_label = str(rel.get("rel") or "").strip() or "related_to"
        if src_temp in {"self", ""}:
            src_id = user_entity_id
        else:
            src_id = entity_map.get(src_temp, "")
        if not dst_temp:
            skipped.append({"relation": rel_label, "reason": "missing_relation_target"})
            continue
        dst_id = entity_map.get(dst_temp, "")
        if not src_id or not dst_id:
            skipped.append({"relation": rel_label, "reason": "missing_relation_entity"})
            continue
        store.link_entity_rel(src_id, dst_id, rel_label)
        written.append({"relation": rel_label, "src": src_id, "dst": dst_id, "action": "entity_rel"})

    event_id = ""
    event = candidates.get("event") or {}
    if event.get("needed"):
        event_id = store.upsert_event(
            summary=str(event.get("summary") or ""),
            start_ts=str(event.get("start_ts") or "") or None,
            end_ts=str(event.get("end_ts") or "") or None,
            event_type=str(event.get("event_type") or "note"),
            importance=float(event.get("importance") or 0.5),
            status="active",
            privacy_level=_normalize_privacy(event.get("privacy_level")),
        )
        store.link_owns_event(user_id, event_id)
        store.link_event_evidence(event_id, source_id)
        store.link_event_involves(event_id, user_entity_id, role="speaker")
        linked_participants = {user_entity_id}
        for part in candidates.get("event_participants") or []:
            if not isinstance(part, dict):
                continue
            temp_id = str(part.get("temp_id") or "").strip()
            name = str(part.get("name") or "").strip()
            role = str(part.get("role") or "participant").strip() or "participant"
            if temp_id in {"self", ""}:
                entity_id = user_entity_id
            else:
                entity_id = entity_map.get(temp_id, "")
                if not entity_id and name:
                    alias_temp = _find_entity_temp_for_label(name, entity_alias_map)
                    entity_id = entity_map.get(alias_temp, "")
                if not entity_id and temp_id:
                    alias_temp = _find_entity_temp_for_label(temp_id, entity_alias_map)
                    entity_id = entity_map.get(alias_temp, "")
            if not entity_id or entity_id in linked_participants:
                continue
            store.link_event_involves(event_id, entity_id, role=role)
            linked_participants.add(entity_id)
            written.append({"event": event_id, "entity": entity_id, "role": role, "action": "event_involves"})
        linked_about = set()
        for item in candidates.get("event_about") or []:
            if not isinstance(item, dict):
                continue
            temp_id = str(item.get("temp_id") or "").strip()
            name = str(item.get("name") or "").strip()
            entity_id = ""
            if temp_id:
                entity_id = entity_map.get(temp_id, "")
            if not entity_id and name:
                alias_temp = _find_entity_temp_for_label(name, entity_alias_map)
                entity_id = entity_map.get(alias_temp, "")
            if not entity_id and temp_id:
                alias_temp = _find_entity_temp_for_label(temp_id, entity_alias_map)
                entity_id = entity_map.get(alias_temp, "")
            if not entity_id or entity_id in linked_about:
                continue
            store.link_event_about(event_id, entity_id)
            linked_about.add(entity_id)
            written.append({"event": event_id, "entity": entity_id, "action": "event_about"})

    planner_relation = (planner.get("relation") or {}) if isinstance(planner, dict) else {}
    relation_label = str(planner_relation.get("label") or "").strip()
    relation_type = str(planner_relation.get("type") or "").strip()
    subject_term = str(state.get("subject") or "").strip()
    if subject_scope == "OTHER_PERSON":
        if not relation_label and subject_term:
            for term in KINSHIP_TERMS:
                if term and term in subject_term:
                    relation_label = term
                    break
        if not relation_label and subject_term:
            relation_label = subject_term
        if relation_label and not relation_type:
            relation_type = relation_type_for_label(relation_label) or "related"
        target_temp = _find_entity_temp_for_label(relation_label or subject_term, entity_alias_map)
        relation_entity_id = entity_map.get(target_temp, "")
        if relation_entity_id and relation_entity_id != user_entity_id:
            relation_kind = relation_type or "related"
            privacy = _normalize_privacy(planner_relation.get("privacy_level"))
            rel_assertion_id = store.upsert_assertion(
                user_entity_id,
                "HAS_RELATION",
                object_kind="entity",
                object_literal="",
                confidence=0.75,
                importance=0.6,
                privacy_level=privacy,
            )
            store.link_assertion_object_entity(rel_assertion_id, relation_entity_id)
            store.link_assertion_derived_source(rel_assertion_id, source_id)
            store.link_assertion_supported_source(rel_assertion_id, source_id)
            if event_id:
                store.link_assertion_derived_event(rel_assertion_id, event_id)
            store.link_entity_rel(user_entity_id, relation_entity_id, relation_kind)
            written.append({"relation": relation_kind, "src": user_entity_id, "dst": relation_entity_id, "action": "entity_rel"})
            identity_literal = f"relation={relation_kind}"
            if relation_label:
                identity_literal += f";label={relation_label}"
            identity_assertion_id = store.upsert_assertion(
                relation_entity_id,
                "IDENTITY_IS",
                object_kind="literal",
                object_literal=identity_literal,
                confidence=0.7,
                importance=0.5,
                privacy_level=privacy,
            )
            store.link_assertion_derived_source(identity_assertion_id, source_id)
            store.link_assertion_supported_source(identity_assertion_id, source_id)
            if event_id:
                store.link_assertion_derived_event(identity_assertion_id, event_id)
            written.append({"relation": relation_kind, "subject": relation_entity_id, "predicate": "IDENTITY_IS", "action": "assertion"})

    assertion_by_id = {a.get("temp_id"): a for a in candidates.get("assertions") or [] if isinstance(a, dict)}
    matches = context.get("assertion_matches") or {}

    for temp_id, cand in assertion_by_id.items():
        if not temp_id or not isinstance(cand, dict):
            continue
        res = assertion_res_map.get(str(temp_id).strip())
        op = str((res or {}).get("op") or "").strip().lower()
        if not op:
            op = str(cand.get("action_hint") or "").strip().lower()
        if op not in {"create", "replace", "conflict", "refresh", "skip"}:
            skipped.append({"temp_id": temp_id, "reason": "invalid_assertion_op"})
            continue
        if op == "skip":
            skipped.append({"temp_id": temp_id, "reason": "llm_skip"})
            continue

        pred = str(cand.get("predicate") or "").strip().upper()
        subj_temp = str(cand.get("subject_temp_entity_id") or "self").strip()
        if subj_temp in {"self", ""}:
            subject_id = user_entity_id
        else:
            subject_id = entity_map.get(subj_temp, "")
            if not subject_id:
                skipped.append({"temp_id": temp_id, "reason": "missing_subject_entity"})
                continue

        object_kind = str(cand.get("object_kind") or "").strip().lower()
        if object_kind not in {"literal", "entity"}:
            skipped.append({"temp_id": temp_id, "reason": "invalid_object_kind"})
            continue
        object_literal = str(cand.get("object_literal") or "").strip()
        object_entity_id = ""
        if object_kind == "entity":
            obj_temp = str(cand.get("object_entity_temp_id") or "").strip()
            object_entity_id = entity_map.get(obj_temp, "")
            if not object_entity_id:
                skipped.append({"temp_id": temp_id, "reason": "missing_object_entity"})
                continue
        if object_kind == "literal" and not object_literal:
            skipped.append({"temp_id": temp_id, "reason": "empty_object_literal"})
            continue

        replace_target = str((res or {}).get("replaces_target_id") or "").strip() if op == "replace" else ""
        conflict_target = ""
        extra_deprecate_ids: List[str] = []

        if op == "conflict":
            conflict_target = str((res or {}).get("conflicts_target_id") or "").strip()
            if not conflict_target:
                skipped.append({"temp_id": temp_id, "reason": "conflict_missing_target"})
                continue

        if op == "refresh":
            active_ids = (matches.get(temp_id) or {}).get("active_by_key") or []
            if active_ids:
                for aid in active_ids:
                    _touch_assertion(store, aid, ts)
                written.append({"temp_id": temp_id, "action": "refresh", "ids": active_ids})
            else:
                skipped.append({"temp_id": temp_id, "reason": "refresh_target_missing"})
            continue

        if pred == "PERSONAL_INFO" and object_kind == "literal":
            same_pred = (matches.get(temp_id) or {}).get("same_predicate") or []
            existing_literals = []
            existing_ids = []
            for item in same_pred:
                if not isinstance(item, dict):
                    continue
                if str(item.get("object_kind") or "").strip().lower() != "literal":
                    continue
                literal = str(item.get("object_literal") or "").strip()
                assertion_id = str(item.get("assertion_id") or "").strip()
                if literal:
                    existing_literals.append(literal)
                if assertion_id:
                    existing_ids.append(assertion_id)
            if op == "replace" and existing_literals:
                merged_literal = _merge_personal_info_literals(*existing_literals, object_literal)
                if merged_literal:
                    object_literal = merged_literal
            if op == "replace" and existing_ids:
                if not replace_target:
                    replace_target = existing_ids[0]
                extra_deprecate_ids = existing_ids[1:]

        if op == "replace" and not replace_target:
            skipped.append({"temp_id": temp_id, "reason": "replace_missing_target"})
            continue

        privacy = _normalize_privacy(cand.get("privacy_level"))
        store_literal = bool((res or {}).get("store_literal", privacy != "secret"))
        if privacy == "secret" and object_kind == "literal" and object_literal and not store_literal:
            object_literal = f"hash:{_hash_text(object_literal)}"

        object_value_for_key = object_entity_id if object_kind == "entity" else object_literal
        assertion_key = store.build_assertion_key(subject_id, pred, object_kind, object_value_for_key)

        assertion_id = store.upsert_assertion(
            subject_id,
            pred,
            object_kind=object_kind,
            object_literal=object_literal if object_kind == "literal" else "",
            assertion_key=assertion_key,
            confidence=float(cand.get("confidence") or 0.5),
            importance=float(cand.get("importance") or 0.5),
            status="active",
            privacy_level=privacy,
            dispute_status="unresolved" if op == "conflict" else "resolved_keep_new",
        )
        store.link_owns_assertion(user_id, assertion_id)
        if object_kind == "entity" and object_entity_id:
            store.link_assertion_object_entity(assertion_id, object_entity_id)

        store.link_assertion_derived_source(assertion_id, source_id)
        store.link_assertion_supported_source(assertion_id, source_id)
        if event_id:
            store.link_assertion_derived_event(assertion_id, event_id)
            store.link_assertion_supported_event(assertion_id, event_id)

        if op == "replace":
            store.link_assertion_replaces(assertion_id, replace_target)
            _deprecate_assertion(store, replace_target, ts)
            for old_id in extra_deprecate_ids:
                if old_id and old_id != replace_target:
                    _deprecate_assertion(store, old_id, ts)
        elif op == "conflict":
            store.link_assertion_conflicts(assertion_id, conflict_target)
            conflicts.append({"new": assertion_id, "old": conflict_target})

        written.append({"temp_id": temp_id, "id": assertion_id, "predicate": pred, "action": op})

    if written and mark_kuzu_dirty is not None:
        try:
            mark_kuzu_dirty(write_count=len(written), reason="memory_write_v2")
        except Exception:
            pass
    try:
        bump_kv_int("memory_rev")
    except Exception:
        pass

    if skipped:
        try:
            _log("skipped=%s", json.dumps(skipped, ensure_ascii=False)[:800])
        except Exception:
            pass

    return {
        "memory_write_result": {"written": written, "skipped": skipped, "conflicts": conflicts},
        "memory_cache_bust": bool(written),
    }
