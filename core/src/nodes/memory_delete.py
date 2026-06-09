from __future__ import annotations

import re
import uuid
from typing import Any, Dict, List

from langchain_core.messages import AIMessage

from src.state import AgentState
from src.db.chat_logger import bump_kv_int
from src.memory.kuzu_contract import DEFAULT_PRIVACY_LEVEL

try:
    from src.memory.kuzu_memory import get_kuzu_store
except Exception:
    get_kuzu_store = None

try:
    from src.memory.kuzu_snapshot import mark_kuzu_dirty
except Exception:
    mark_kuzu_dirty = None


_DELETE_PAT = re.compile(r"(删除|删掉|清除|清空|移除|忘掉|别记|不要记住|不再记|取消记住|抹掉|去掉|forget|delete|remove)", re.I)
_CLEAR_ALL_PAT = re.compile(r"(全部|所有|清空|清除|删光|都删)", re.I)
_ANON_PAT = re.compile(r"(脱敏|匿名|不保存明文|去标识|去标识化)", re.I)
_HARD_PAT = re.compile(r"(彻底|永久|硬删除|完全删除)", re.I)


def _now_ts() -> str:
    """返回当前 UTC 时间字符串。"""
    from datetime import datetime

    return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")


def _log(msg: str) -> None:
    """输出删除相关日志。"""
    try:
        print(f"[memory_delete_v2] {msg}")
    except Exception:
        pass


def _create_forget_request(store, *, target_type: str, target_ref: str, scope: str, reason: str) -> str:
    """写入遗忘请求记录。"""
    forget_id = f"fr-{uuid.uuid4().hex[:12]}"
    store._run(
        "MERGE (f:forget_requests {forget_id:$p0}) "
        "SET f.target_type=$p1, f.target_ref=$p2, f.scope=$p3, f.reason=$p4, f.ts=CAST($p5 AS TIMESTAMP)",
        (forget_id, target_type, target_ref, scope, reason, _now_ts()),
    )
    return forget_id


def _resolve_predicates(query: str) -> List[str]:
    """从用户请求中解析需要清除的谓词类型。"""
    q = query or ""
    preds: List[str] = []
    if any(k in q for k in ("电话", "手机号", "手机")):
        preds.append("CONTACT_PHONE")
    if any(k in q for k in ("邮箱", "电子邮箱", "邮件")):
        preds.append("CONTACT_EMAIL")
    if any(k in q for k in ("住址", "地址", "住哪里", "住在")):
        preds.extend(["LIVES_IN", "LOCATED_AT"])
    if any(k in q for k in ("职业", "工作", "岗位")):
        preds.extend(["OCCUPATION_IS", "WORKS_AT"])
    if any(k in q for k in ("偏好", "喜好", "口味", "喜欢", "讨厌", "不喜欢")):
        preds.extend(["LIKES", "DISLIKES", "PREFERS", "AVOIDS"])
    return list(dict.fromkeys(preds))


def _count_assertions(store, predicates: List[str] | None = None) -> int:
    """统计断言数量，支持按谓词过滤。"""
    if predicates:
        rows = store._run(
            "MATCH (a:assertions) WHERE a.predicate IN $p0 RETURN COUNT(*)",
            (predicates,),
        ).get_all()
    else:
        rows = store._run("MATCH (a:assertions) RETURN COUNT(*)").get_all()
    return int(rows[0][0]) if rows and rows[0] else 0


def memory_delete_node(state: AgentState) -> Dict[str, Any]:
    """处理用户的记忆删除/脱敏请求。"""
    query = (state.get("raw_query") or state.get("query") or "").strip()
    if not query or not _DELETE_PAT.search(query):
        return {}
    if get_kuzu_store is None:
        return {"memory_delete_answer": "当前记忆存储不可用，稍后再试。", "messages": [AIMessage(content="当前记忆存储不可用，稍后再试。")], "memory_cache_bust": False}

    try:
        store = get_kuzu_store()
    except Exception:
        return {"memory_delete_answer": "当前记忆存储不可用，稍后再试。", "messages": [AIMessage(content="当前记忆存储不可用，稍后再试。")], "memory_cache_bust": False}

    scope = "soft"
    if _ANON_PAT.search(query):
        scope = "anonymize"
    if _HARD_PAT.search(query):
        scope = "hard"

    deleted_total = 0
    deleted_items: List[Dict[str, Any]] = []

    if _CLEAR_ALL_PAT.search(query):
        _create_forget_request(store, target_type="all", target_ref="*", scope=scope, reason=query)
        if scope == "hard":
            deleted_total = _count_assertions(store)
            store._run("MATCH (a:assertions) DETACH DELETE a")
            store._run("MATCH (e:events) DETACH DELETE e")
        elif scope == "anonymize":
            store._run(
                "MATCH (a:assertions) WHERE a.privacy_level IN ['sensitive','secret'] "
                "SET a.object_literal='<REDACTED>'",
            )
        else:
            deleted_total = _count_assertions(store)
            store._run(
                "MATCH (a:assertions) SET a.status='forgotten', a.valid_to=CAST($p0 AS TIMESTAMP)",
                (_now_ts(),),
            )
            store._run("MATCH (e:events) SET e.status='forgotten'")
        answer = "已按要求处理全部记忆。"
        if mark_kuzu_dirty is not None:
            mark_kuzu_dirty(write_count=max(1, deleted_total), reason="memory_delete_all")
        try:
            bump_kv_int("memory_rev")
        except Exception:
            pass
        return {
            "memory_delete_answer": answer,
            "memory_delete_result": {"deleted": deleted_items, "total": deleted_total},
            "memory_cache_bust": True,
            "messages": [AIMessage(content=answer)],
        }

    predicates = _resolve_predicates(query)
    if predicates:
        _create_forget_request(store, target_type="assertion", target_ref=",".join(predicates), scope=scope, reason=query)
        if scope == "hard":
            deleted_total = _count_assertions(store, predicates)
            store._run("MATCH (a:assertions) WHERE a.predicate IN $p0 DETACH DELETE a", (predicates,))
        elif scope == "anonymize":
            store._run(
                "MATCH (a:assertions) WHERE a.predicate IN $p0 "
                "SET a.object_literal='<REDACTED>'",
                (predicates,),
            )
        else:
            deleted_total = _count_assertions(store, predicates)
            store._run(
                "MATCH (a:assertions) WHERE a.predicate IN $p0 "
                "SET a.status='forgotten', a.valid_to=CAST($p1 AS TIMESTAMP)",
                (predicates, _now_ts()),
            )
        answer = "已按要求处理相关记忆。"
    else:
        _create_forget_request(store, target_type="freeform", target_ref=query, scope=scope, reason=query)
        answer = "已记录遗忘请求，我会尽量在后续对话中避免使用相关信息。"

    if mark_kuzu_dirty is not None:
        mark_kuzu_dirty(write_count=max(1, deleted_total), reason="memory_delete")
    try:
        bump_kv_int("memory_rev")
    except Exception:
        pass

    return {
        "memory_delete_answer": answer,
        "memory_delete_result": {"deleted": deleted_items, "total": deleted_total},
        "memory_cache_bust": True,
        "messages": [AIMessage(content=answer)],
    }
