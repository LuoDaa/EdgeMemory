from __future__ import annotations

import os
import re
from typing import Dict, List

EMB_DIM = int(os.getenv("KUZU_EMB_DIM", os.getenv("EMB_DIM", "512")))
_RAW_DTYPE = os.getenv("KUZU_EMB_DTYPE", "FLOAT").upper()
EMB_DTYPE = "DOUBLE" if _RAW_DTYPE == "DOUBLE" else "FLOAT"

PRIVACY_LEVELS: List[str] = ["public", "normal", "sensitive", "secret"]
DEFAULT_PRIVACY_LEVEL = "normal"

EVENT_TYPES: List[str] = [
    "chat",
    "meeting",
    "decision",
    "correction",
    "plan",
    "task",
    "travel",
    "purchase",
    "health",
    "emotion",
    "routine",
    "note",
]

# Cardinality: single or multi
# Object kind: literal or entity
PREDICATE_SPECS: Dict[str, Dict[str, str]] = {
    "IDENTITY_IS": {"cardinality": "single", "object_kind": "literal"},
    "OCCUPATION_IS": {"cardinality": "single", "object_kind": "literal"},
    "WORKS_AT": {"cardinality": "single", "object_kind": "entity"},
    "STUDIES_AT": {"cardinality": "single", "object_kind": "entity"},
    "LIVES_IN": {"cardinality": "single", "object_kind": "entity"},
    "LOCATED_AT": {"cardinality": "single", "object_kind": "entity"},
    "OWNS_PRIMARY": {"cardinality": "single", "object_kind": "entity"},
    "GOAL_CURRENT": {"cardinality": "single", "object_kind": "literal"},
    "COMM_STYLE": {"cardinality": "single", "object_kind": "literal"},
    "CONTACT_EMAIL": {"cardinality": "single", "object_kind": "literal"},
    "CONTACT_PHONE": {"cardinality": "single", "object_kind": "literal"},
    "TIMEZONE_IS": {"cardinality": "single", "object_kind": "literal"},
    "PERSONAL_INFO": {"cardinality": "multi", "object_kind": "literal"},
    "LIKES": {"cardinality": "multi", "object_kind": "literal"},
    "DISLIKES": {"cardinality": "multi", "object_kind": "literal"},
    "PREFERS": {"cardinality": "multi", "object_kind": "literal"},
    "AVOIDS": {"cardinality": "multi", "object_kind": "literal"},
    "FREQUENTS": {"cardinality": "multi", "object_kind": "entity"},
    "USES_TOOL": {"cardinality": "multi", "object_kind": "entity"},
    "HAS_SKILL": {"cardinality": "multi", "object_kind": "entity"},
    "INTERESTED_IN": {"cardinality": "multi", "object_kind": "entity"},
    "WORKS_ON": {"cardinality": "multi", "object_kind": "entity"},
    "KNOWS": {"cardinality": "multi", "object_kind": "entity"},
    "RELATED_TO": {"cardinality": "multi", "object_kind": "entity"},
    "HAS_RELATION": {"cardinality": "multi", "object_kind": "entity"},
    "HAS_CONSTRAINT": {"cardinality": "multi", "object_kind": "literal"},
    "HAS_ROUTINE": {"cardinality": "multi", "object_kind": "literal"},
    "HAS_PROCEDURE": {"cardinality": "multi", "object_kind": "entity"},
    "DECISION_SUMMARY": {"cardinality": "multi", "object_kind": "literal"},
    "RATIONALE": {"cardinality": "multi", "object_kind": "literal"},
    "NEXT_ACTION": {"cardinality": "multi", "object_kind": "literal"},
    "RISK_OR_ISSUE": {"cardinality": "multi", "object_kind": "literal"},
}

PREDICATES: List[str] = list(PREDICATE_SPECS.keys())


def predicate_cardinality(predicate: str) -> str:
    spec = PREDICATE_SPECS.get((predicate or "").strip().upper(), {})
    return spec.get("cardinality", "multi")


def predicate_object_kind(predicate: str) -> str:
    spec = PREDICATE_SPECS.get((predicate or "").strip().upper(), {})
    return spec.get("object_kind", "literal")


_WS_RE = re.compile(r"\s+")


def normalize_literal(value: str) -> str:
    text = (value or "").strip().lower()
    text = _WS_RE.sub(" ", text)
    return text


def build_assertion_key(
    subject_entity_id: str,
    predicate: str,
    object_kind: str,
    object_value: str,
    condition: str = "",
) -> str:
    parts = [
        (subject_entity_id or "").strip(),
        (predicate or "").strip().upper(),
        (object_kind or "").strip().lower(),
        normalize_literal(object_value),
        normalize_literal(condition),
    ]
    return "|".join(parts)
