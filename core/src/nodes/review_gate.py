from __future__ import annotations

import os
from typing import Dict

from src.state import AgentState

REVIEW_ENABLED = os.getenv("EDGE_AGENT_REVIEW_ENABLED", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
REVIEW_PENDING_MESSAGE = os.getenv(
    "EDGE_AGENT_REVIEW_PENDING_MESSAGE",
    "Pending review. Please approve to continue.",
)


def review_gate_node(state: AgentState) -> Dict:
    """Gate execution when review is required."""
    if not REVIEW_ENABLED:
        return {}
    if not state.get("review_required"):
        return {}
    if state.get("review_approved"):
        return {"review_pending": False, "review_required": False}
    message = (state.get("review_message") or REVIEW_PENDING_MESSAGE).strip()
    return {
        "review_pending": True,
        "router_decision": "ephemeral",
        "ephemeral_answer": message,
    }
