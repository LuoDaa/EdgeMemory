from __future__ import annotations

"""
Kuzu extraction worker v2.
Stage 1: LLM candidate extraction only. No direct DB writes.
"""

import json
from typing import Any, Dict

from src.memory.kuzu_ingest import build_candidate_context, extract_candidates, resolve_candidates


def extract_candidates_v2(
    text: str,
    *,
    user_id: str,
    session_id: str = "",
    subject_scope: str | None = None,
    subject: str | None = None,
) -> Dict[str, Any]:
    return extract_candidates(
        text,
        user_id=user_id,
        session_id=session_id,
        subject_scope=subject_scope,
        subject=subject,
    )


def resolve_candidates_v2(candidates: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
    return resolve_candidates(candidates, context)


def run_extract(*args, **kwargs) -> int:
    # Deprecated in v2: extraction is now driven by memory_write node.
    print("[kuzu_extract_v2] run_extract disabled (memory_write handles ingestion)")
    return 0


def main() -> None:
    payload = {
        "note": "kuzu_extract_worker v2 provides extract/resolve helpers only",
    }
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
