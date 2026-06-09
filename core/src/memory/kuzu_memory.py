from __future__ import annotations

"""
Kuzu graph store (v2): entities, events, assertions, evidence, and governance.
This module replaces the legacy memory schema.
"""

import atexit
import hashlib
import os
import re
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import kuzu

from src.memory.kuzu_contract import (
    DEFAULT_PRIVACY_LEVEL,
    EMB_DIM,
    EMB_DTYPE,
    EVENT_TYPES,
    PREDICATE_SPECS,
    build_assertion_key,
)

DEFAULT_KUZU_PATH = os.getenv("KUZU_PATH", "artifacts/kuzu_memory.db")
_STORE_CACHE: Dict[tuple[str, bool], "KuzuMemoryStore"] = {}
_STORE_LOCK = threading.Lock()
_KUZU_LOCKS: Dict[str, tuple[int, str]] = {}
_RESET_DONE = False
_RESET_DISABLED = False

_WRITE_LOCK = threading.RLock()
_WRITE_QUERY_RE = re.compile(r"\b(MERGE|CREATE|DELETE|SET|ALTER|DROP|COPY|LOAD|ATTACH|DETACH)\b", re.I)


def _now_ts() -> str:
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")


def disable_reset_on_start() -> None:
    global _RESET_DISABLED
    _RESET_DISABLED = True


def _reset_on_start_enabled() -> bool:
    if _RESET_DISABLED:
        return False
    return os.getenv("KUZU_RESET_ON_START", "true").lower() in {"1", "true", "yes", "on"}


def _normalize_embedding(values: Iterable[float] | None) -> List[float] | None:
    if values is None:
        return None
    emb_list = [float(x) for x in values]
    if len(emb_list) != EMB_DIM:
        return None
    return emb_list


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except Exception:
        return False
    return True


def _acquire_kuzu_lock(db_path: str, timeout_s: float = 4.0) -> tuple[int, str]:
    lock_path = os.path.abspath(db_path) + ".lock"
    deadline = datetime.utcnow().timestamp() + max(0.1, float(timeout_s))
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR)
            os.write(fd, str(os.getpid()).encode("utf-8"))
            return fd, lock_path
        except FileExistsError:
            try:
                raw = Path(lock_path).read_text(encoding="utf-8").strip()
                pid = int(raw) if raw.isdigit() else 0
            except Exception:
                pid = 0
            if pid and _pid_alive(pid):
                if datetime.utcnow().timestamp() >= deadline:
                    raise RuntimeError(f"kuzu lock busy: {lock_path} (pid={pid})")
                time.sleep(0.2)
                continue
            try:
                Path(lock_path).unlink()
                continue
            except Exception:
                if datetime.utcnow().timestamp() >= deadline:
                    raise RuntimeError(f"kuzu lock busy: {lock_path}")
                time.sleep(0.2)
                continue
        except Exception as exc:
            raise RuntimeError(f"kuzu lock error: {lock_path} ({exc})") from exc


def _release_kuzu_locks() -> None:
    for _path, (fd, lock_path) in list(_KUZU_LOCKS.items()):
        try:
            os.close(fd)
        except Exception:
            pass
        try:
            Path(lock_path).unlink()
        except Exception:
            pass
    _KUZU_LOCKS.clear()


atexit.register(_release_kuzu_locks)


def _maybe_reset_db(path: str) -> None:
    global _RESET_DONE
    if not _reset_on_start_enabled() or _RESET_DONE:
        return
    try:
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        elif os.path.isfile(path):
            os.remove(path)
        lock_path = path + ".lock"
        if os.path.exists(lock_path):
            os.remove(lock_path)
    except Exception:
        pass
    _RESET_DONE = True


def get_kuzu_store(db_path: str = DEFAULT_KUZU_PATH, *, read_only: bool = False) -> "KuzuMemoryStore":
    path = os.path.abspath(db_path)
    cache_key = (path, bool(read_only))
    with _STORE_LOCK:
        store = _STORE_CACHE.get(cache_key)
        if store is None:
            store = KuzuMemoryStore(path, read_only=bool(read_only))
            _STORE_CACHE[cache_key] = store
        return store


def drop_kuzu_store(db_path: str, *, read_only: bool | None = None) -> None:
    path = os.path.abspath(db_path)
    with _STORE_LOCK:
        keys = []
        if read_only is None:
            keys = [k for k in _STORE_CACHE if k[0] == path]
        else:
            keys = [k for k in _STORE_CACHE if k[0] == path and k[1] == bool(read_only)]
        for key in keys:
            _STORE_CACHE.pop(key, None)


class KuzuMemoryStore:
    def __init__(self, db_path: str = DEFAULT_KUZU_PATH, *, read_only: bool = False):
        db_path = os.path.abspath(db_path)
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.read_only = bool(read_only)
        if not self.read_only:
            _maybe_reset_db(db_path)
            if db_path not in _KUZU_LOCKS:
                _KUZU_LOCKS[db_path] = _acquire_kuzu_lock(db_path)
        self.db = kuzu.Database(db_path)
        if not self.read_only:
            self._init_schema()

    def _run(self, query: str, params: Tuple | Dict | None = None) -> Any:
        qtext = (query or "").strip()
        is_write = bool(_WRITE_QUERY_RE.search(qtext))
        if self.read_only and is_write:
            raise RuntimeError("read_only store cannot execute write query")

        def _exec() -> Any:
            conn = kuzu.Connection(self.db)
            if params:
                if isinstance(params, dict):
                    q = query
                    p = params
                else:
                    p = {f"p{i}": v for i, v in enumerate(params)}
                    q = query
                    for i in range(len(params)):
                        q = q.replace("?", f"$p{i}", 1)
                return conn.execute(q, p)
            return conn.execute(query)

        if self.read_only:
            return _exec()

        with _WRITE_LOCK:
            return _exec()

    def _create_rel_table(self, name: str, from_label: str, to_label: str, props: str = "", constraint: str | None = None) -> None:
        stmt = ""
        if constraint:
            stmt = f"CREATE REL TABLE IF NOT EXISTS {name}(FROM {from_label} TO {to_label}, {constraint}{props});"
            try:
                self._run(stmt)
                return
            except Exception:
                pass
        stmt = f"CREATE REL TABLE IF NOT EXISTS {name}(FROM {from_label} TO {to_label}{props});"
        self._run(stmt)

    def _try_add_column(self, table: str, column: str, col_type: str) -> None:
        try:
            self._run(f"ALTER TABLE {table} ADD COLUMN {column} {col_type};")
        except Exception:
            return

    def _init_schema(self) -> None:
        emb_type = f"{EMB_DTYPE}[{EMB_DIM}]"
        nodes = [
            "CREATE NODE TABLE IF NOT EXISTS users(user_id STRING, created_at TIMESTAMP, default_privacy_level STRING, policy_id STRING, PRIMARY KEY (user_id));",
            "CREATE NODE TABLE IF NOT EXISTS entities(entity_id STRING, entity_type STRING, name STRING, aliases STRING[], canonical_key STRING, description STRING, salience DOUBLE, embedding "
            + emb_type
            + ", privacy_level STRING, created_at TIMESTAMP, updated_at TIMESTAMP, PRIMARY KEY (entity_id));",
            "CREATE NODE TABLE IF NOT EXISTS events(event_id STRING, start_ts TIMESTAMP, end_ts TIMESTAMP, time_text STRING, summary STRING, event_type STRING, importance DOUBLE, embedding "
            + emb_type
            + ", status STRING, privacy_level STRING, PRIMARY KEY (event_id));",
            "CREATE NODE TABLE IF NOT EXISTS assertions(assertion_id STRING, predicate STRING, object_kind STRING, object_literal STRING, confidence DOUBLE, importance DOUBLE, valid_from TIMESTAMP, valid_to TIMESTAMP, status STRING, privacy_level STRING, last_confirmed_at TIMESTAMP, assertion_key STRING, dispute_status STRING, PRIMARY KEY (assertion_id));",
            "CREATE NODE TABLE IF NOT EXISTS sources(source_id STRING, ts TIMESTAMP, source_type STRING, snippet STRING, session_id STRING, hash STRING, privacy_level STRING, PRIMARY KEY (source_id));",
            "CREATE NODE TABLE IF NOT EXISTS evidence_spans(span_id STRING, start_offset INT64, end_offset INT64, quote_snippet STRING, strength DOUBLE, PRIMARY KEY (span_id));",
            "CREATE NODE TABLE IF NOT EXISTS preferences(preference_id STRING, preference_type STRING, value STRING, strength DOUBLE, condition STRING, valid_from TIMESTAMP, valid_to TIMESTAMP, status STRING, privacy_level STRING, confidence DOUBLE, PRIMARY KEY (preference_id));",
            "CREATE NODE TABLE IF NOT EXISTS goals(goal_id STRING, goal_text STRING, horizon STRING, priority INT64, status STRING, deadline TIMESTAMP, embedding "
            + emb_type
            + ", PRIMARY KEY (goal_id));",
            "CREATE NODE TABLE IF NOT EXISTS procedures(proc_id STRING, name STRING, goal STRING, trigger STRING, version STRING, status STRING, updated_at TIMESTAMP, PRIMARY KEY (proc_id));",
            "CREATE NODE TABLE IF NOT EXISTS steps(step_id STRING, step_no INT64, instruction STRING, params_schema STRING, PRIMARY KEY (step_id));",
            "CREATE NODE TABLE IF NOT EXISTS memory_policies(policy_id STRING, retention_days INT64, decay_half_life INT64, rewrite_threshold DOUBLE, keep_rules STRING, version STRING, PRIMARY KEY (policy_id));",
            "CREATE NODE TABLE IF NOT EXISTS memory_buckets(bucket_id STRING, user_id STRING, category STRING, capacity_tokens INT64, used_tokens INT64, capacity_bytes INT64, used_bytes INT64, last_rewrite_ts TIMESTAMP, policy_id STRING, PRIMARY KEY (bucket_id));",
            "CREATE NODE TABLE IF NOT EXISTS forget_requests(forget_id STRING, target_type STRING, target_ref STRING, scope STRING, reason STRING, ts TIMESTAMP, PRIMARY KEY (forget_id));",
            "CREATE NODE TABLE IF NOT EXISTS rewrite_jobs(job_id STRING, bucket_scope STRING, strategy STRING, before_size INT64, after_size INT64, summary STRING, ts TIMESTAMP, PRIMARY KEY (job_id));",
            "CREATE NODE TABLE IF NOT EXISTS predicate_specs(predicate STRING, cardinality STRING, object_kind STRING, default_retention INT64, default_decay INT64, privacy_hint STRING, PRIMARY KEY (predicate));",
        ]
        for stmt in nodes:
            self._run(stmt)

        # Backward compatibility for older queries expecting events.time_text
        self._try_add_column("events", "time_text", "STRING")

        # Ownership
        self._create_rel_table("owns_entity", "users", "entities")
        self._create_rel_table("owns_event", "users", "events")
        self._create_rel_table("owns_assertion", "users", "assertions")
        self._create_rel_table("owns_preference", "users", "preferences")
        self._create_rel_table("owns_goal", "users", "goals")
        self._create_rel_table("owns_procedure", "users", "procedures")

        # Evidence
        self._create_rel_table("event_evidenced_by", "events", "sources")
        self._create_rel_table("span_of", "evidence_spans", "sources", constraint="MANY_ONE")

        # Event -> Entity
        self._create_rel_table("event_involves", "events", "entities", ", role STRING")
        self._create_rel_table("event_about", "events", "entities")

        # Assertion
        self._create_rel_table("assertion_about", "assertions", "entities", constraint="MANY_ONE")
        self._create_rel_table("assertion_object_entity", "assertions", "entities", constraint="MANY_ONE")
        self._create_rel_table("assertion_supported_event", "assertions", "events")
        self._create_rel_table("assertion_supported_source", "assertions", "sources")
        self._create_rel_table("assertion_derived_event", "assertions", "events")
        self._create_rel_table("assertion_derived_source", "assertions", "sources")
        self._create_rel_table("assertion_replaces", "assertions", "assertions")
        self._create_rel_table("assertion_conflicts", "assertions", "assertions")

        # Entity graph
        self._create_rel_table("entity_rels", "entities", "entities", ", rel STRING")

        # Procedure
        self._create_rel_table("procedure_has_step", "procedures", "steps")
        self._create_rel_table("step_next", "steps", "steps")

        # Governance
        self._create_rel_table("rewrite_affects", "rewrite_jobs", "memory_buckets")

        # Seed predicate specs
        for pred, spec in PREDICATE_SPECS.items():
            self._run(
                "MERGE (p:predicate_specs {predicate:$p0}) "
                "SET p.cardinality=$p1, p.object_kind=$p2, p.default_retention=$p3, p.default_decay=$p4, p.privacy_hint=$p5",
                (
                    pred,
                    spec.get("cardinality", "multi"),
                    spec.get("object_kind", "literal"),
                    int(spec.get("default_retention", 0) or 0),
                    int(spec.get("default_decay", 0) or 0),
                    spec.get("privacy_hint", ""),
                ),
            )

    # ----------------- Upserts -----------------
    def upsert_user(self, user_id: str, *, privacy_level: str | None = None, policy_id: str | None = None) -> None:
        self._run(
            "MERGE (u:users {user_id:$p0}) "
            "ON CREATE SET u.created_at=CAST($p1 AS TIMESTAMP) "
            "SET u.default_privacy_level=$p2, u.policy_id=$p3",
            (user_id, _now_ts(), privacy_level or DEFAULT_PRIVACY_LEVEL, policy_id or ""),
        )

    def upsert_source(
        self,
        source_id: str,
        *,
        ts: str | None = None,
        source_type: str = "user_utterance",
        snippet: str = "",
        session_id: str = "",
        hash_value: str = "",
        privacy_level: str | None = None,
    ) -> None:
        self._run(
            "MERGE (s:sources {source_id:$p0}) "
            "SET s.ts=CAST($p1 AS TIMESTAMP), s.source_type=$p2, s.snippet=$p3, s.session_id=$p4, s.hash=$p5, s.privacy_level=$p6",
            (
                source_id,
                ts or _now_ts(),
                source_type,
                snippet,
                session_id,
                hash_value,
                privacy_level or DEFAULT_PRIVACY_LEVEL,
            ),
        )

    def upsert_evidence_span(
        self,
        span_id: str,
        *,
        start_offset: int,
        end_offset: int,
        quote_snippet: str,
        strength: float = 0.6,
    ) -> None:
        self._run(
            "MERGE (e:evidence_spans {span_id:$p0}) "
            "SET e.start_offset=$p1, e.end_offset=$p2, e.quote_snippet=$p3, e.strength=$p4",
            (span_id, int(start_offset), int(end_offset), quote_snippet, float(strength)),
        )

    def upsert_entity(
        self,
        name: str,
        *,
        entity_id: str | None = None,
        entity_type: str = "concept",
        aliases: Iterable[str] | None = None,
        canonical_key: str = "",
        description: str = "",
        salience: float = 0.5,
        embedding: Iterable[float] | None = None,
        privacy_level: str | None = None,
    ) -> str:
        key = canonical_key.strip() or f"{entity_type}:{name}".strip().lower()
        if not entity_id:
            entity_id = f"e-{hashlib.sha1(key.encode('utf-8')).hexdigest()[:12]}"
        emb_list = _normalize_embedding(embedding)
        self._run(
            "MERGE (e:entities {entity_id:$p0}) "
            "SET e.entity_type=$p1, e.name=$p2, e.aliases=$p3, e.canonical_key=$p4, e.description=$p5, "
            "e.salience=$p6, e.embedding=$p7, e.privacy_level=$p8, "
            "e.created_at=COALESCE(e.created_at, CAST($p9 AS TIMESTAMP)), e.updated_at=CAST($p10 AS TIMESTAMP)",
            (
                entity_id,
                entity_type,
                name,
                list(aliases or []),
                canonical_key,
                description,
                float(salience),
                emb_list,
                privacy_level or DEFAULT_PRIVACY_LEVEL,
                _now_ts(),
                _now_ts(),
            ),
        )
        return entity_id

    def upsert_event(
        self,
        summary: str,
        *,
        event_id: str | None = None,
        start_ts: str | None = None,
        end_ts: str | None = None,
        event_type: str = "chat",
        importance: float = 0.5,
        embedding: Iterable[float] | None = None,
        status: str = "active",
        privacy_level: str | None = None,
    ) -> str:
        if not event_id:
            base = f"{summary}|{start_ts or _now_ts()}|{event_type}".strip()
            event_id = f"ev-{hashlib.sha1(base.encode('utf-8')).hexdigest()[:12]}"
        emb_list = _normalize_embedding(embedding)
        self._run(
            "MERGE (e:events {event_id:$p0}) "
            "SET e.start_ts=CAST($p1 AS TIMESTAMP), e.end_ts=CAST($p2 AS TIMESTAMP), "
            "e.summary=$p3, e.event_type=$p4, e.importance=$p5, e.embedding=$p6, e.status=$p7, e.privacy_level=$p8",
            (
                event_id,
                start_ts or _now_ts(),
                end_ts if end_ts else None,
                summary,
                event_type if event_type in EVENT_TYPES else "note",
                float(importance),
                emb_list,
                status,
                privacy_level or DEFAULT_PRIVACY_LEVEL,
            ),
        )
        return event_id

    def upsert_assertion(
        self,
        subject_entity_id: str,
        predicate: str,
        *,
        object_kind: str,
        object_literal: str = "",
        assertion_id: str | None = None,
        assertion_key: str | None = None,
        confidence: float = 0.6,
        importance: float = 0.6,
        valid_from: str | None = None,
        valid_to: str | None = None,
        status: str = "active",
        privacy_level: str | None = None,
        last_confirmed_at: str | None = None,
        dispute_status: str = "unresolved",
    ) -> str:
        pred = (predicate or "").strip().upper()
        if not assertion_key:
            assertion_key = build_assertion_key(subject_entity_id, pred, object_kind, object_literal)
        if not assertion_id:
            base = f"{assertion_key}|{_now_ts()}"
            assertion_id = f"as-{hashlib.sha1(base.encode('utf-8')).hexdigest()[:12]}"
        self._run(
            "MERGE (a:assertions {assertion_id:$p0}) "
            "SET a.predicate=$p1, a.object_kind=$p2, a.object_literal=$p3, a.confidence=$p4, a.importance=$p5, "
            "a.valid_from=CAST($p6 AS TIMESTAMP), a.valid_to=CAST($p7 AS TIMESTAMP), a.status=$p8, "
            "a.privacy_level=$p9, a.last_confirmed_at=CAST($p10 AS TIMESTAMP), a.assertion_key=$p11, a.dispute_status=$p12",
            (
                assertion_id,
                pred,
                object_kind,
                object_literal,
                float(confidence),
                float(importance),
                valid_from or _now_ts(),
                valid_to if valid_to else None,
                status,
                privacy_level or DEFAULT_PRIVACY_LEVEL,
                last_confirmed_at if last_confirmed_at else None,
                assertion_key,
                dispute_status,
            ),
        )
        # enforce subject link
        self.link_assertion_about(assertion_id, subject_entity_id)
        return assertion_id

    def upsert_preference(
        self,
        preference_id: str,
        *,
        preference_type: str,
        value: str,
        strength: float = 0.6,
        condition: str = "",
        valid_from: str | None = None,
        valid_to: str | None = None,
        status: str = "active",
        privacy_level: str | None = None,
        confidence: float = 0.6,
    ) -> None:
        self._run(
            "MERGE (p:preferences {preference_id:$p0}) "
            "SET p.preference_type=$p1, p.value=$p2, p.strength=$p3, p.condition=$p4, "
            "p.valid_from=CAST($p5 AS TIMESTAMP), p.valid_to=CAST($p6 AS TIMESTAMP), p.status=$p7, "
            "p.privacy_level=$p8, p.confidence=$p9",
            (
                preference_id,
                preference_type,
                value,
                float(strength),
                condition,
                valid_from or _now_ts(),
                valid_to if valid_to else None,
                status,
                privacy_level or DEFAULT_PRIVACY_LEVEL,
                float(confidence),
            ),
        )

    def upsert_goal(
        self,
        goal_id: str,
        *,
        goal_text: str,
        horizon: str = "mid",
        priority: int = 0,
        status: str = "active",
        deadline: str | None = None,
        embedding: Iterable[float] | None = None,
    ) -> None:
        emb_list = _normalize_embedding(embedding)
        self._run(
            "MERGE (g:goals {goal_id:$p0}) "
            "SET g.goal_text=$p1, g.horizon=$p2, g.priority=$p3, g.status=$p4, g.deadline=CAST($p5 AS TIMESTAMP), g.embedding=$p6",
            (goal_id, goal_text, horizon, int(priority), status, deadline if deadline else None, emb_list),
        )

    def upsert_procedure(
        self,
        proc_id: str,
        *,
        name: str,
        goal: str = "",
        trigger: str = "",
        version: str = "v1",
        status: str = "active",
    ) -> None:
        self._run(
            "MERGE (p:procedures {proc_id:$p0}) "
            "SET p.name=$p1, p.goal=$p2, p.trigger=$p3, p.version=$p4, p.status=$p5, p.updated_at=CAST($p6 AS TIMESTAMP)",
            (proc_id, name, goal, trigger, version, status, _now_ts()),
        )

    def upsert_step(self, step_id: str, *, step_no: int, instruction: str, params_schema: str = "") -> None:
        self._run(
            "MERGE (s:steps {step_id:$p0}) SET s.step_no=$p1, s.instruction=$p2, s.params_schema=$p3",
            (step_id, int(step_no), instruction, params_schema),
        )

    # ----------------- Links -----------------
    def link_event_evidence(self, event_id: str, source_id: str) -> None:
        self._run(
            "MATCH (e:events {event_id:$p0}), (s:sources {source_id:$p1}) MERGE (e)-[:event_evidenced_by]->(s)",
            (event_id, source_id),
        )

    def link_span_source(self, span_id: str, source_id: str) -> None:
        self._run(
            "MATCH (e:evidence_spans {span_id:$p0}), (s:sources {source_id:$p1}) MERGE (e)-[:span_of]->(s)",
            (span_id, source_id),
        )

    def link_event_involves(self, event_id: str, entity_id: str, role: str = "participant") -> None:
        self._run(
            "MATCH (e:events {event_id:$p0}), (n:entities {entity_id:$p1}) MERGE (e)-[r:event_involves]->(n) SET r.role=$p2",
            (event_id, entity_id, role),
        )

    def link_event_about(self, event_id: str, entity_id: str) -> None:
        self._run(
            "MATCH (e:events {event_id:$p0}), (n:entities {entity_id:$p1}) MERGE (e)-[:event_about]->(n)",
            (event_id, entity_id),
        )

    def link_assertion_about(self, assertion_id: str, entity_id: str) -> None:
        self._run(
            "MATCH (a:assertions {assertion_id:$p0}), (e:entities {entity_id:$p1}) MERGE (a)-[:assertion_about]->(e)",
            (assertion_id, entity_id),
        )

    def link_assertion_object_entity(self, assertion_id: str, entity_id: str) -> None:
        self._run(
            "MATCH (a:assertions {assertion_id:$p0}), (e:entities {entity_id:$p1}) MERGE (a)-[:assertion_object_entity]->(e)",
            (assertion_id, entity_id),
        )

    def link_assertion_supported_event(self, assertion_id: str, event_id: str) -> None:
        self._run(
            "MATCH (a:assertions {assertion_id:$p0}), (e:events {event_id:$p1}) MERGE (a)-[:assertion_supported_event]->(e)",
            (assertion_id, event_id),
        )

    def link_assertion_supported_source(self, assertion_id: str, source_id: str) -> None:
        self._run(
            "MATCH (a:assertions {assertion_id:$p0}), (s:sources {source_id:$p1}) MERGE (a)-[:assertion_supported_source]->(s)",
            (assertion_id, source_id),
        )

    def link_assertion_derived_event(self, assertion_id: str, event_id: str) -> None:
        self._run(
            "MATCH (a:assertions {assertion_id:$p0}), (e:events {event_id:$p1}) MERGE (a)-[:assertion_derived_event]->(e)",
            (assertion_id, event_id),
        )

    def link_assertion_derived_source(self, assertion_id: str, source_id: str) -> None:
        self._run(
            "MATCH (a:assertions {assertion_id:$p0}), (s:sources {source_id:$p1}) MERGE (a)-[:assertion_derived_source]->(s)",
            (assertion_id, source_id),
        )

    def link_assertion_replaces(self, new_id: str, old_id: str) -> None:
        self._run(
            "MATCH (a:assertions {assertion_id:$p0}), (b:assertions {assertion_id:$p1}) MERGE (a)-[:assertion_replaces]->(b)",
            (new_id, old_id),
        )

    def link_assertion_conflicts(self, a_id: str, b_id: str) -> None:
        self._run(
            "MATCH (a:assertions {assertion_id:$p0}), (b:assertions {assertion_id:$p1}) MERGE (a)-[:assertion_conflicts]->(b)",
            (a_id, b_id),
        )

    def link_entity_rel(self, src_id: str, dst_id: str, rel: str = "related_to") -> None:
        self._run(
            "MATCH (a:entities {entity_id:$p0}), (b:entities {entity_id:$p1}) MERGE (a)-[r:entity_rels]->(b) SET r.rel=$p2",
            (src_id, dst_id, rel),
        )

    def link_procedure_step(self, proc_id: str, step_id: str) -> None:
        self._run(
            "MATCH (p:procedures {proc_id:$p0}), (s:steps {step_id:$p1}) MERGE (p)-[:procedure_has_step]->(s)",
            (proc_id, step_id),
        )

    def link_step_next(self, step_id: str, next_step_id: str) -> None:
        self._run(
            "MATCH (a:steps {step_id:$p0}), (b:steps {step_id:$p1}) MERGE (a)-[:step_next]->(b)",
            (step_id, next_step_id),
        )

    def link_owns_entity(self, user_id: str, entity_id: str) -> None:
        self._run(
            "MATCH (u:users {user_id:$p0}), (e:entities {entity_id:$p1}) MERGE (u)-[:owns_entity]->(e)",
            (user_id, entity_id),
        )

    def link_owns_event(self, user_id: str, event_id: str) -> None:
        self._run(
            "MATCH (u:users {user_id:$p0}), (e:events {event_id:$p1}) MERGE (u)-[:owns_event]->(e)",
            (user_id, event_id),
        )

    def link_owns_assertion(self, user_id: str, assertion_id: str) -> None:
        self._run(
            "MATCH (u:users {user_id:$p0}), (a:assertions {assertion_id:$p1}) MERGE (u)-[:owns_assertion]->(a)",
            (user_id, assertion_id),
        )

    def link_owns_preference(self, user_id: str, preference_id: str) -> None:
        self._run(
            "MATCH (u:users {user_id:$p0}), (p:preferences {preference_id:$p1}) MERGE (u)-[:owns_preference]->(p)",
            (user_id, preference_id),
        )

    def link_owns_goal(self, user_id: str, goal_id: str) -> None:
        self._run(
            "MATCH (u:users {user_id:$p0}), (g:goals {goal_id:$p1}) MERGE (u)-[:owns_goal]->(g)",
            (user_id, goal_id),
        )

    def link_owns_procedure(self, user_id: str, proc_id: str) -> None:
        self._run(
            "MATCH (u:users {user_id:$p0}), (p:procedures {proc_id:$p1}) MERGE (u)-[:owns_procedure]->(p)",
            (user_id, proc_id),
        )

    # ----------------- Queries -----------------
    def get_active_assertion_ids_by_key(self, assertion_key: str) -> List[str]:
        rows = self._run(
            "MATCH (a:assertions) WHERE a.assertion_key=$p0 AND (a.status IS NULL OR a.status='active') AND a.valid_to IS NULL "
            "RETURN a.assertion_id",
            (assertion_key,),
        ).get_all()
        return [r[0] for r in rows if r]

    def build_assertion_key(self, subject_entity_id: str, predicate: str, object_kind: str, object_value: str) -> str:
        return build_assertion_key(subject_entity_id, predicate, object_kind, object_value)

    def get_entity_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        rows = self._run(
            "MATCH (e:entities) WHERE e.name=$p0 OR $p0 IN e.aliases RETURN e.entity_id, e.name, e.entity_type, e.description",
            (name,),
        ).get_all()
        if not rows:
            return None
        eid, nm, etype, desc = rows[0]
        return {"entity_id": eid, "name": nm, "entity_type": etype, "description": desc}
