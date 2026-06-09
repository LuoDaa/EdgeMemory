from __future__ import annotations

from typing import Dict

import json
import os

from src.llm.local_llm import (
    get_base_llm,
    get_llm_call_budget_snapshot,
    get_lora_llm,
    is_fg_llm_strict,
    reset_llm_fg_call_limit,
    set_llm_fg_call_limit,
)
from src.state import AgentState
from src.utils.memory_context_builder import clip_to_tokens, estimate_tokens
from src.utils.style_policy import build_style_policy
from src.utils.lora_state import has_active_lora

REVIEW_DIRECT_ANSWER = os.getenv("REVIEW_DIRECT_ANSWER", "true").lower() not in {"0", "false", "no", "off"}
REVIEW_MIN_CONFIDENCE = float(os.getenv("REVIEW_DIRECT_ANSWER_MIN_CONF", "0.6"))
MERGE_MAX_NEW_TOKENS = int(os.getenv("EDGE_AGENT_MERGE_MAX_NEW_TOKENS", "1024"))


def _parse_bool(value: str | None, default: bool) -> bool:
    """读取布尔型配置参数。"""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    """读取整数配置参数。"""
    if value is None:
        return default
    try:
        return int(value)
    except Exception:
        return default


def _merge_cfg() -> dict:
    """合并融合阶段的配置项。"""
    return {
        "enabled": _parse_bool(os.getenv("EDGE_AGENT_MERGE_BUDGET_ENABLE", "true"), True),
        "max_tokens": max(128, _parse_int(os.getenv("EDGE_AGENT_MERGE_MAX_TOKENS"), 1400)),
        "direct_max_tokens": max(0, _parse_int(os.getenv("EDGE_AGENT_MERGE_DIRECT_ANSWER_MAX_TOKENS"), 280)),
        "rag_max_tokens": max(0, _parse_int(os.getenv("EDGE_AGENT_MERGE_RAG_ANSWER_MAX_TOKENS"), 450)),
        "memory_max_tokens": max(0, _parse_int(os.getenv("EDGE_AGENT_MERGE_MEMORY_MAX_TOKENS"), 650)),
        "estimator": (os.getenv("EDGE_AGENT_MERGE_TOKEN_ESTIMATOR", "approx") or "approx").strip(),
        "rag_trunc_strategy": (
            os.getenv("EDGE_AGENT_MERGE_RAG_TRUNC_STRATEGY", "head_tail") or "head_tail"
        )
        .strip()
        .lower(),
    }


def _head_tail(text: str, max_tokens: int, *, head_ratio: float = 0.6) -> str:
    """按头尾策略截断文本。"""
    if not text:
        return ""
    if max_tokens <= 0:
        return ""
    max_chars = max_tokens * 4
    if len(text) <= max_chars:
        return text
    head_chars = max(0, int(max_chars * head_ratio))
    tail_chars = max(0, max_chars - head_chars)
    if tail_chars <= 0:
        return text[:head_chars]
    return text[:head_chars] + "\n…(truncated)…\n" + text[-tail_chars:]


def _clip_rag_answer(text: str, max_tokens: int, *, estimator: str, strategy: str) -> tuple[str, bool]:
    """裁剪 RAG 回答，返回裁剪后的文本与是否被截断。"""
    t = (text or "").strip()
    if not t or max_tokens <= 0:
        return "", False
    if estimate_tokens(t, mode=estimator) <= max_tokens:
        return t, False
    if strategy == "conclusion_tail":
        markers = ("结论", "最终", "建议", "答案", "Answer", "Final")
        for m in markers:
            idx = t.rfind(m)
            if idx > 0:
                tail = t[idx:].strip()
                if tail and estimate_tokens(tail, mode=estimator) <= max_tokens:
                    return tail, True
                out = _head_tail(t, max_tokens, head_ratio=0.4)
                return clip_to_tokens(out, max_tokens, estimator=estimator), True
    out = _head_tail(t, max_tokens, head_ratio=0.6)
    return clip_to_tokens(out, max_tokens, estimator=estimator), True


def _same_text(a: str, b: str) -> bool:
    """粗略判断两段文本是否等价。"""
    a = (a or "").strip()
    b = (b or "").strip()
    if not a or not b:
        return False
    if a == b:
        return True
    if len(a) < 10 or len(b) < 10:
        return False
    return a[:120] == b[:120] and a[-120:] == b[-120:]


def _review_direct_answer(llm, query: str, answer: str) -> bool:
    """判断直接回答是否相关，作为兜底审核。"""
    if not answer.strip():
        return False
    prompt = (
        "你是审核器。判断回答是否与问题相关且未明显跑题。\n"
        "只输出 JSON：{\"relevant\": true|false, \"confidence\": 0-1}。\n"
        f"问题：{query}\n"
        f"回答：{answer}\n"
    )
    try:
        raw = llm.generate_from_text(prompt, task="route", caller="merge_answer")
        data = json.loads((raw or "").strip())
        return bool(data.get("relevant")) and float(data.get("confidence", 0.0)) >= REVIEW_MIN_CONFIDENCE
    except Exception:
        return True


def merge_answer_node(state: AgentState) -> Dict:
    """根据 router 策略选择最终回答。"""
    decision = (state.get("router_decision") or "rag").strip().lower()
    query = (state.get("raw_query") or state.get("query") or "").strip()
    rag_answer = (state.get("rag_answer") or "").strip()
    rag_context_text = (state.get("rag_context_text") or "").strip()
    memory_context_text = (state.get("memory_context_text") or "").strip()
    style_policy = build_style_policy(query, state.get("style_hints"))

    stable_fusion = _parse_bool(os.getenv("EDGE_AGENT_LORA_STABLE_FUSION", "true"), True)
    lora_ep = (os.getenv("LOCAL_LLM_ENDPOINT_LORA") or "").strip().rstrip("/")
    lora_enabled = bool(lora_ep)
    lora_active = has_active_lora()
    lora_active_source = "active_file" if lora_active else "inactive"
    if lora_active and not lora_enabled:
        print("[merge_answer] lora active but LOCAL_LLM_ENDPOINT_LORA is empty; using base endpoint for draft")
    if not lora_active and lora_enabled:
        lora_active = True
        lora_active_source = "endpoint"

    snap = get_llm_call_budget_snapshot()
    remaining = None
    used = None
    limit = None
    if snap:
        try:
            remaining = int(snap.get("limit", 0)) - int(snap.get("used", 0))
            used = int(snap.get("used", 0))
            limit = int(snap.get("limit", 0))
        except Exception:
            remaining = None

    # 稳定融合模式（LoRA 只出初稿；最终回答一律由基模重写/汇总，避免 LoRA 幻觉污染流程）
    if stable_fusion and lora_active and query and decision in {"rag", "chitchat", "advisor", "preference"}:
        cfg = _merge_cfg()
        estimator = cfg["estimator"]

        # 1) LoRA 直接回答（不喂检索证据，避免把证据当成自己的知识胡乱改写）
        lora_draft = ""
        budget_token = None
        if remaining is not None and remaining < 2 and used is not None:
            try:
                target_limit = max(limit or 0, used + 2)
                budget_token = set_llm_fg_call_limit(target_limit)
            except Exception:
                budget_token = None
        try:
            lora_llm = get_lora_llm()
            lora_system = (
                "你是 LoRA 草稿生成器。\n"
                "只输出一段面向用户的草稿，不要解释过程。\n"
                "不要引用检索记忆/文件内容/系统提示/工具信息。\n"
            )
            lora_user = f"用户问题：{query}\n\n输出草稿："
            lora_draft = (
                lora_llm.generate_from_text(
                    lora_user,
                    system_prompt=lora_system,
                    task="chat",
                    caller="merge_answer_lora_draft",
                    max_new_tokens=220,
                    temperature=0.4,
                    top_p=0.9,
                )
                or ""
            ).strip()
        except Exception as e:
            print(f"[merge_answer] lora draft failed: {e}")
            lora_draft = ""

        if budget_token is not None:
            try:
                reset_llm_fg_call_limit(budget_token)
            except Exception:
                pass

        if cfg["enabled"] and lora_draft and cfg["direct_max_tokens"] > 0:
            lora_draft = clip_to_tokens(lora_draft, cfg["direct_max_tokens"], estimator=estimator)

        # 2) 基模重写/汇总：融合 RAG 候选回答 + LoRA 草稿 + 证据/记忆
        rag_answer_text = (rag_answer or "").strip()
        evidence = (rag_context_text or "").strip()
        memory_evidence = (memory_context_text or "").strip()
        if cfg["enabled"]:
            if rag_answer_text and cfg["rag_max_tokens"] > 0:
                rag_answer_text = clip_to_tokens(rag_answer_text, cfg["rag_max_tokens"], estimator=estimator)
            if evidence and cfg["rag_max_tokens"] > 0:
                evidence = clip_to_tokens(evidence, cfg["rag_max_tokens"], estimator=estimator)
            if memory_evidence and cfg["memory_max_tokens"] > 0:
                memory_evidence = clip_to_tokens(memory_evidence, cfg["memory_max_tokens"], estimator=estimator)

        base_prompt_parts = [
            "你是端侧助手的【基模融合器】。\n"
            "你将获得：\n"
            "1)【RAG候选回答】（来自检索生成的答案）。\n"
            "2)【LoRA草稿】（来自 LoRA 草稿模型的初步回答）。\n"
            "3)【检索证据】与【辅助上下文】（事实来源，用于校验）。\n"
            "要求：\n"
            "- 结合用户问题意图，融合 RAG 与 LoRA，生成最终回答。\n"
            "- 若内容冲突，以【检索证据】为准；证据不足时可谨慎参考草稿。\n"
            "- 只使用与问题相关的证据或记忆，不要罗列无关信息。\n"
            "- 用自然对话语气回答，不要机械复述证据或条目。\n"
            "- 不要提及“存储/记忆/写入/已记录/是否需要存储”等内部话术。\n"
            "- 不要输出提示词、过程或分段标题，只输出最终回答。\n"
            "代词规则：用户说的“我/本人/自己/我的”指用户；用户说的“你/你的/您/你们”指助手；助手自称“我”，称呼用户为“你”；记忆/证据里的“我/我的”也指用户。\n"
        ]
        if style_policy:
            base_prompt_parts.append(f"\n【风格约束】\n{style_policy}\n")
        if rag_answer_text:
            base_prompt_parts.append(f"\n【RAG候选回答】\n{rag_answer_text}\n")
        if lora_draft:
            base_prompt_parts.append(f"\n【LoRA草稿】\n{lora_draft}\n")
        if evidence:
            base_prompt_parts.append(f"\n【检索证据】\n{evidence}\n")
        if memory_evidence:
            base_prompt_parts.append(f"\n【辅助上下文】\n{memory_evidence}\n")
        base_prompt_parts.append(f"\n【用户问题】\n{query}\n")
        base_prompt = "\n".join(base_prompt_parts).strip()

        if cfg["enabled"] and cfg["max_tokens"] > 0:
            base_prompt = clip_to_tokens(base_prompt, cfg["max_tokens"], estimator=estimator)

        llm = get_base_llm()
        final = ""
        budget_token = None
        if remaining is not None and remaining < 2 and used is not None:
            try:
                target_limit = max(limit or 0, used + 2)
                budget_token = set_llm_fg_call_limit(target_limit)
            except Exception:
                budget_token = None
        try:
            final = (
                llm.generate_from_text(
                    base_prompt,
                    task="chat",
                    caller="merge_answer_stable",
                    max_new_tokens=520,
                    temperature=0.25,
                    top_p=0.9,
                )
                or ""
            ).strip()
        finally:
            if budget_token is not None:
                try:
                    reset_llm_fg_call_limit(budget_token)
                except Exception:
                    pass

        if final:
            merge_stats = {
                "enabled": bool(cfg["enabled"]),
                "estimator": estimator,
                "mode": "stable_fusion",
                "lora_enabled": bool(lora_active),
                "lora_active_source": lora_active_source,
                "decision": decision,
                "budget_remaining": remaining,
                "budget_used": used,
                "budget_limit": limit,
                "rag_answer_tok_est": estimate_tokens(rag_answer_text, mode=estimator) if rag_answer_text else 0,
                "evidence_tok_est": estimate_tokens(evidence, mode=estimator) if evidence else 0,
                "lora_tok_est": estimate_tokens(lora_draft, mode=estimator) if lora_draft else 0,
                "memory_tok_est": estimate_tokens(memory_evidence, mode=estimator) if memory_evidence else 0,
            }
            return {"final_answer": final, "merge_budget": merge_stats}

        # 兜底：基模返回空时，尽量回退到已有内容（不再额外调用）
        fallback = rag_answer_text or lora_draft
        if fallback:
            return {"final_answer": fallback}
        return {"final_answer": ""}

    strict_budget = is_fg_llm_strict()
    lora_draft = ""
    if (not strict_budget) and lora_active and decision in {"rag", "advisor", "preference"} and query:
        # 非稳定模式下：仅在最终回答阶段用 LoRA 出初稿，后续由基模融合
        try:
            lora_llm = get_lora_llm()
            lora_draft = (
                lora_llm.generate_from_text(
                    f"请直接回答用户问题：{query}",
                    task="chat",
                    caller="merge_answer_lora",
                )
                or ""
            ).strip()
        except Exception as e:
            print(f"[merge_answer] lora draft failed: {e}")
            lora_draft = ""
    if decision == "rag":
        final = rag_answer
    elif decision == "advisor":
        final = rag_answer
    elif decision == "process":
        final = state.get("process_answer", "")
    elif decision == "clarify":
        final = state.get("clarify_answer", "")
    elif decision == "chitchat":
        final = state.get("chitchat_answer", "")
    elif decision == "preference":
        final = state.get("preference_answer", "")
    elif decision == "ephemeral":
        final = state.get("ephemeral_answer", "")
    elif decision == "memory_delete":
        final = state.get("memory_delete_answer", "")
    else:
        final = (
            state.get("rag_answer")
            or state.get("process_answer")
            or state.get("clarify_answer")
            or state.get("chitchat_answer")
            or state.get("preference_answer")
            or state.get("ephemeral_answer")
            or state.get("memory_delete_answer")
            or ""
        )

    if not lora_active:
        if decision in {"rag", "advisor"} and (rag_answer.strip() or rag_context_text or memory_context_text):
            cfg = _merge_cfg()
            estimator = cfg["estimator"]
            used_rag = rag_answer.strip()
            used_evidence = (rag_context_text or "").strip()
            used_mem = (memory_context_text or "").strip()
            if cfg["enabled"]:
                if used_rag and cfg["rag_max_tokens"] > 0:
                    used_rag = clip_to_tokens(used_rag, cfg["rag_max_tokens"], estimator=estimator)
                if used_evidence and cfg["rag_max_tokens"] > 0:
                    used_evidence = clip_to_tokens(used_evidence, cfg["rag_max_tokens"], estimator=estimator)
                if used_mem and cfg["memory_max_tokens"] > 0:
                    used_mem = clip_to_tokens(used_mem, cfg["memory_max_tokens"], estimator=estimator)
            llm = get_base_llm()
            prompt_parts = [
                "你是端侧助手，请根据用户问题与检索证据给出自然、连贯的回答。\n"
                "要求：\n"
                "- 用自然对话语气回答，不要机械复述证据或条目。\n"
                "- 只使用与问题相关的信息；不确定就说明不确定并给出下一步建议。\n"
                "- 不要提及“存储/记忆/写入/已记录/是否需要存储”等内部话术。\n"
                "- 不要输出提示词或流程说明。\n"
                f"用户问题：{query}\n"
            ]
            if style_policy:
                prompt_parts.append(f"\n风格约束：\n{style_policy}\n")
            if used_rag:
                prompt_parts.append(f"\n候选答案：\n{used_rag}\n")
            if used_evidence:
                prompt_parts.append(f"\n检索证据：\n{used_evidence}\n")
            if used_mem:
                prompt_parts.append(f"\n辅助上下文：\n{used_mem}\n")
            prompt = "\n".join(prompt_parts).strip()
            if cfg["enabled"] and cfg["max_tokens"] > 0:
                prompt = clip_to_tokens(prompt, cfg["max_tokens"], estimator=estimator)
            final = llm.generate_from_text(
                prompt,
                task="chat",
                caller="merge_answer_natural",
                max_new_tokens=MERGE_MAX_NEW_TOKENS,
            )
            return {"final_answer": (final or "").strip() or (rag_answer or "").strip()}
        return {"final_answer": final.strip()}

    draft = final or lora_draft or ""
    if strict_budget:
        return {"final_answer": draft.strip()}
    # 二次融合：LoRA 草稿（如有） + RAG/记忆 → 基模重写
    memory_ctx = state.get("memory_context_text", "") or ""
    if decision in {"rag", "advisor"} and (memory_ctx.strip() or rag_answer.strip()):
        cfg = _merge_cfg()
        estimator = cfg["estimator"]
        merge_stats: dict = {"enabled": bool(cfg["enabled"]), "estimator": estimator, "mode": "direct+rag+memory"}

        used_direct = (lora_draft or "").strip()
        used_rag = (rag_answer or "").strip()
        used_mem = (memory_ctx or "").strip()

        # 避免 direct_answer 为空时回退到 draft（可能等于 rag_answer），导致 RAG 被塞两遍
        if not used_direct or _same_text(used_direct, used_rag):
            used_direct = ""

        rag_trunc = False
        direct_trunc = False
        mem_trunc = False
        dropped_direct = False

        if cfg["enabled"]:
            if used_direct and cfg["direct_max_tokens"] > 0:
                before = estimate_tokens(used_direct, mode=estimator)
                used_direct = clip_to_tokens(used_direct, cfg["direct_max_tokens"], estimator=estimator)
                direct_trunc = estimate_tokens(used_direct, mode=estimator) < before
            if used_rag and cfg["rag_max_tokens"] > 0:
                used_rag, rag_trunc = _clip_rag_answer(
                    used_rag,
                    cfg["rag_max_tokens"],
                    estimator=estimator,
                    strategy=cfg["rag_trunc_strategy"],
                )
            if used_mem and cfg["memory_max_tokens"] > 0:
                before = estimate_tokens(used_mem, mode=estimator)
                used_mem = clip_to_tokens(used_mem, cfg["memory_max_tokens"], estimator=estimator)
                mem_trunc = estimate_tokens(used_mem, mode=estimator) < before

        llm = get_base_llm()
        prompt_parts = [
            f"你是融合器，请基于用户问题意图融合【LoRA 草稿】、【检索证据】与【辅助上下文】给出最终回答。\n"
            f"要求：只使用与问题相关的证据/记忆，不要罗列无关信息；不编造；不展示草稿或证据原文。\n"
            f"用自然对话语气回答，不要机械复述证据或条目。\n"
            f"不要提及“存储/记忆/写入/已记录/是否需要存储”等内部话术。\n"
            f"代词规则：用户说的“我/本人/自己/我的”指用户；用户说的“你/你的/您/你们”指助手；助手自称“我”，称呼用户为“你”；记忆/证据里的“我/我的”也指用户。\n"
            f"用户问题：{query}\n"
        ]
        if style_policy:
            prompt_parts.append(f"\n风格约束：\n{style_policy}\n")
        if used_direct:
            prompt_parts.append(f"\nLoRA 草稿：\n{used_direct}\n")
        if used_rag:
            prompt_parts.append(f"\n检索证据：\n{used_rag}\n")
        if used_mem:
            prompt_parts.append(f"\n辅助上下文：\n{used_mem}\n")
        prompt = "\n".join(prompt_parts)

        if cfg["enabled"] and cfg["max_tokens"] > 0:
            tok_in = estimate_tokens(prompt, mode=estimator)
            prompt2 = prompt
            if tok_in > cfg["max_tokens"] and used_direct:
                dropped_direct = True
                used_direct = ""
                prompt2 = "\n".join(
                    [
                        prompt_parts[0],
                        f"\n检索证据：\n{used_rag}\n" if used_rag else "",
                        f"\n辅助上下文：\n{used_mem}\n" if used_mem else "",
                    ]
                ).strip()
            tok_mid = estimate_tokens(prompt2, mode=estimator)
            tok_out = tok_mid
            if tok_mid > cfg["max_tokens"]:
                reserve = 220
                remain = max(96, cfg["max_tokens"] - reserve)
                rag_budget = max(64, int(remain * 0.45))
                mem_budget = max(64, remain - rag_budget)
                used_rag2, rag_trunc2 = _clip_rag_answer(
                    used_rag,
                    rag_budget,
                    estimator=estimator,
                    strategy=cfg["rag_trunc_strategy"],
                ) if used_rag else ("", False)
                used_mem2 = clip_to_tokens(used_mem, mem_budget, estimator=estimator) if used_mem else ""
                used_rag = used_rag2
                used_mem = used_mem2
                rag_trunc = rag_trunc or rag_trunc2
                prompt2 = "\n".join(
                    [
                        prompt_parts[0],
                        f"\n检索证据：\n{used_rag}\n" if used_rag else "",
                        f"\n辅助上下文：\n{used_mem}\n" if used_mem else "",
                    ]
                ).strip()
                tok_out = estimate_tokens(prompt2, mode=estimator)
            prompt3 = clip_to_tokens(prompt2, cfg["max_tokens"], estimator=estimator)
            tok_final = estimate_tokens(prompt3, mode=estimator)
            prompt = prompt3
            merge_stats.update(
                {
                    "tok_in_est": tok_in,
                    "tok_out_est": tok_out,
                    "tok_final_est": tok_final,
                    "max_tokens": cfg["max_tokens"],
                    "direct_tok_est": estimate_tokens(used_direct, mode=estimator) if used_direct else 0,
                    "rag_tok_est": estimate_tokens(used_rag, mode=estimator) if used_rag else 0,
                    "memory_tok_est": estimate_tokens(used_mem, mode=estimator) if used_mem else 0,
                    "direct_truncated": bool(direct_trunc),
                    "rag_truncated": bool(rag_trunc),
                    "memory_truncated": bool(mem_trunc),
                    "dropped_direct": bool(dropped_direct),
                }
            )
            try:
                print(
                    f"[merge_budget] in≈{tok_in} out≈{tok_out} final≈{tok_final} "
                    f"direct≈{merge_stats['direct_tok_est']} rag≈{merge_stats['rag_tok_est']} mem≈{merge_stats['memory_tok_est']} "
                    f"trunc(direct={direct_trunc},rag={rag_trunc},mem={mem_trunc}) dropped_direct={dropped_direct} max≈{cfg['max_tokens']}"
                )
            except Exception:
                pass
        final = llm.generate_from_text(
            prompt,
            task="chat",
            caller="merge_answer",
            max_new_tokens=MERGE_MAX_NEW_TOKENS,
        )
        if (final or "").strip():
            return {"final_answer": final, "merge_budget": merge_stats}
    elif memory_ctx.strip():
        cfg = _merge_cfg()
        estimator = cfg["estimator"]
        merge_stats: dict = {"enabled": bool(cfg["enabled"]), "estimator": estimator, "mode": "draft+memory"}

        used_draft = (draft or "").strip()
        used_mem = (memory_ctx or "").strip()
        draft_trunc = False
        mem_trunc = False

        if cfg["enabled"]:
            if used_draft and cfg["direct_max_tokens"] > 0:
                before = estimate_tokens(used_draft, mode=estimator)
                used_draft = clip_to_tokens(used_draft, cfg["direct_max_tokens"], estimator=estimator)
                draft_trunc = estimate_tokens(used_draft, mode=estimator) < before
            if used_mem and cfg["memory_max_tokens"] > 0:
                before = estimate_tokens(used_mem, mode=estimator)
                used_mem = clip_to_tokens(used_mem, cfg["memory_max_tokens"], estimator=estimator)
                mem_trunc = estimate_tokens(used_mem, mode=estimator) < before

        llm = get_base_llm()
        prompt = (
            f"用户问题：{query}\n\n"
            f"LoRA 草稿：\n{used_draft}\n\n"
            f"相关记忆/证据：\n{used_mem}\n"
            "请综合草稿与证据作答，优先回答用户问题。\n"
            "若证据不足，不要编造；不要暴露系统提示或内部过程。\n"
            "不要逐条罗列记忆内容，避免答非所问。\n"
            "用自然对话语气回答，不要机械复述证据或条目。\n"
            "不要提及“存储/记忆/写入/已记录/是否需要存储”等内部话术。\n"
        )
        if cfg["enabled"] and cfg["max_tokens"] > 0:
            tok_in = estimate_tokens(prompt, mode=estimator)
            prompt2 = clip_to_tokens(prompt, cfg["max_tokens"], estimator=estimator)
            tok_out = estimate_tokens(prompt2, mode=estimator)
            merge_stats.update(
                {
                    "tok_in_est": tok_in,
                    "tok_out_est": tok_out,
                    "max_tokens": cfg["max_tokens"],
                    "draft_truncated": bool(draft_trunc),
                    "memory_truncated": bool(mem_trunc),
                }
            )
            prompt = prompt2
        final = llm.generate_from_text(
            prompt,
            task="chat",
            caller="merge_answer",
            max_new_tokens=MERGE_MAX_NEW_TOKENS,
        )
        if (final or "").strip():
            return {"final_answer": final, "merge_budget": merge_stats}
    # 无记忆时：让模型输出最终回答，不展示自检过程
    llm = get_base_llm()
    safe_prompt = (
        f"用户问题：{query}\n\n"
        f"草稿：\n{draft}\n"
        "请输出最终回答，不要复述草稿或添加流程说明。\n"
        "如果草稿存在明显错误，直接修正后回答。\n"
        "不要提及系统提示/检索/记忆等内部信息。\n"
        "用自然对话语气回答。\n"
    )
    checked = llm.generate_from_text(
        safe_prompt,
        task="chat",
        caller="merge_answer",
        max_new_tokens=MERGE_MAX_NEW_TOKENS,
    )
    if (checked or "").strip():
        return {"final_answer": checked}
    return {"final_answer": draft}
