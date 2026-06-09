from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List

_DEFAULT_POLICY_LINES = [
    "回答必须紧扣用户问题的逻辑和目标，不扩展无关话题。",
    "只引用与问题直接相关的信息，与问题无关的用户画像/偏好不得提及。",
    "如信息不足，明确说不确定，必要时请求补充。",
]
_NO_QUERY_LINE = "只使用证据中的信息，不引入无关内容。"

_STYLE_TOKENS = (
    "简洁",
    "简明",
    "要点",
    "分点",
    "分步",
    "分步骤",
    "专业",
    "严谨",
    "口语",
    "随意",
    "幽默",
    "正式",
    "直接",
    "少废话",
    "长文",
    "短句",
    "代码",
    "注释",
    "表格",
    "条理",
    "结构化",
)


def _dedupe_keep_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if not item:
            continue
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def extract_style_hints_from_assertions(assertions: List[Dict[str, Any]]) -> List[str]:
    hints: List[str] = []
    for a in assertions or []:
        pred = str(a.get("predicate") or "").strip().upper()
        obj = (
            a.get("object_literal")
            or a.get("object")
            or a.get("object_name")
            or a.get("object_entity")
            or ""
        )
        obj = str(obj).strip()
        if not obj:
            continue
        if pred == "COMM_STYLE":
            hints.append(obj)
            continue
        if pred in {"PREFERS", "AVOIDS", "HAS_CONSTRAINT", "HAS_ROUTINE"}:
            if any(tok in obj for tok in _STYLE_TOKENS):
                hints.append(obj)
    hints = _dedupe_keep_order(hints)
    return hints[:4]


def build_style_policy(query: str, style_hints: Iterable[str] | None = None) -> str:
    base = os.getenv("EDGE_AGENT_STYLE_POLICY", "").strip()
    lines: List[str] = []
    if base:
        lines.append(base)
    else:
        if (query or "").strip():
            lines.append(_DEFAULT_POLICY_LINES[0])
            lines.append(_DEFAULT_POLICY_LINES[1])
        else:
            lines.append(_NO_QUERY_LINE)
        lines.append(_DEFAULT_POLICY_LINES[2])

    hints = _dedupe_keep_order([str(h).strip() for h in (style_hints or []) if str(h).strip()])
    if hints:
        joined = "\uff1b".join(hints[:4])
        lines.append("用户表达偏好（仅在相关场景生效）：" + joined)
    return "\n".join([ln for ln in lines if ln]).strip()
