from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import requests

_TOKENIZE_URL_CACHE: dict[str, list[str]] = {}
_TOKENIZE_URL_LOGGED: set[str] = set()


def _as_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    v = value.strip().lower()
    if v in {"1", "true", "yes", "on"}:
        return True
    if v in {"0", "false", "no", "off"}:
        return False
    return default


@dataclass(frozen=True)
class TokenizeResult:
    token_count: int
    tokens: Optional[list[int]] = None


def _candidate_tokenize_urls(endpoint: str) -> list[str]:
    ep = (endpoint or "").strip().rstrip("/")
    if not ep:
        return []

    base = ep
    if ep.endswith("/v1"):
        base = ep[: -len("/v1")]

    urls: list[str] = []
    # Prefer base /tokenize (llama-server default), /v1/tokenize may 404.
    if base:
        urls.append(f"{base}/tokenize")
        urls.append(f"{base}/v1/tokenize")
    urls.append(f"{ep}/tokenize")
    urls.append(f"{ep}/v1/tokenize")
    return list(dict.fromkeys([u.rstrip("/") for u in urls if u]))


def _candidate_slots_urls(endpoint: str) -> list[str]:
    ep = (endpoint or "").strip().rstrip("/")
    if not ep:
        return []
    urls: list[str] = []
    # common: /slots (not versioned)
    urls.append(f"{ep}/slots")
    urls.append(f"{ep}/v1/slots")
    if ep.endswith("/v1"):
        base = ep[: -len("/v1")]
        if base:
            urls.append(f"{base}/slots")
            urls.append(f"{base}/v1/slots")
    return list(dict.fromkeys([u.rstrip("/") for u in urls if u]))


def probe_slots(endpoint: str, *, timeout_s: float = 0.4) -> Optional[dict]:
    urls = _candidate_slots_urls(endpoint)
    if not urls:
        return None
    for url in urls:
        try:
            resp = requests.get(url, timeout=timeout_s)
            if resp.status_code == 404:
                continue
            if not resp.ok:
                continue
            data = resp.json()
            return data if isinstance(data, dict) else None
        except Exception:
            continue
    return None


def slots_free_total(slots_json: dict) -> Optional[Tuple[int, int]]:
    slots = slots_json.get("slots")
    if not isinstance(slots, list) or not slots:
        return None
    total = len(slots)
    free = 0
    for s in slots:
        if not isinstance(s, dict):
            continue
        state = str(s.get("state", s.get("status", ""))).lower()
        busy = s.get("busy", None)
        if isinstance(busy, bool):
            if not busy:
                free += 1
            continue
        if any(k in state for k in ("idle", "ready", "available", "free")):
            free += 1
    return free, total


def wait_for_free_slot(
    endpoint: str,
    *,
    priority: str,
    timeout_s: float,
    poll_s: float = 0.2,
) -> bool:
    """
    Best-effort /slots congestion gating.
    - If /slots not supported => returns True (do not block).
    - background: if slots == 0 => return False immediately.
    - foreground: wait up to timeout_s for free slot.
    """
    priority = (priority or "foreground").strip().lower()
    start = time.time()
    while True:
        data = probe_slots(endpoint, timeout_s=min(0.6, max(0.1, poll_s)))
        if not data:
            return True
        ft = slots_free_total(data)
        if not ft:
            return True
        free, _total = ft
        if free > 0:
            return True
        if priority == "background":
            return False
        if timeout_s <= 0 or (time.time() - start) >= timeout_s:
            return False
        time.sleep(poll_s)


def _parse_tokenize_response(data: Any) -> Optional[TokenizeResult]:
    if isinstance(data, dict):
        for key in ("tokens", "token_ids", "token", "ids"):
            raw = data.get(key)
            if isinstance(raw, list):
                return TokenizeResult(token_count=len(raw), tokens=[int(x) for x in raw if isinstance(x, (int, float, str))])
        for key in ("token_count", "count", "n_tokens"):
            raw = data.get(key)
            try:
                if raw is not None:
                    return TokenizeResult(token_count=int(raw), tokens=None)
            except Exception:
                pass
    if isinstance(data, list):
        try:
            ints = [int(x) for x in data]
            return TokenizeResult(token_count=len(ints), tokens=ints)
        except Exception:
            return None
    return None


def tokenize_count(
    text: str,
    endpoint: str,
    *,
    model: str | None = None,
    timeout_s: float = 4.0,
) -> Optional[int]:
    """
    Ask llama-server to tokenize a string and return token count.

    Supports common llama.cpp server variants:
    - POST /tokenize
    - POST /v1/tokenize
    Payload fields vary across builds; we try several.
    """
    if not text:
        return 0

    enabled = _as_bool(os.getenv("EMB_TOKENIZE_ENABLED"), True)
    if not enabled:
        return None

    if endpoint in _TOKENIZE_URL_CACHE:
        urls = _TOKENIZE_URL_CACHE[endpoint]
    else:
        urls = _candidate_tokenize_urls(endpoint)
    if not urls:
        return None

    payloads: list[dict[str, Any]] = [
        {"content": text},
        {"text": text},
        {"input": text},
    ]
    if model:
        payloads = [{**p, "model": model} for p in payloads]

    last_err: Exception | None = None
    for url in urls:
        for payload in payloads:
            try:
                resp = requests.post(url, json=payload, timeout=timeout_s)
                if not resp.ok:
                    continue
                data = resp.json()
                parsed = _parse_tokenize_response(data)
                if parsed is None:
                    continue
                _TOKENIZE_URL_CACHE[endpoint] = [url]
                if endpoint not in _TOKENIZE_URL_LOGGED and _as_bool(os.getenv("EMB_TOKENIZE_LOG"), False):
                    _TOKENIZE_URL_LOGGED.add(endpoint)
                    print(f"[llama_server] tokenize endpoint selected: {url}")
                return parsed.token_count
            except Exception as e:
                last_err = e
                continue
    _ = last_err
    return None


def split_text_sliding_window(
    text: str,
    endpoint: str,
    *,
    model: str | None = None,
    max_tokens: int,
    stride_tokens: int | None = None,
    min_chars: int = 32,
) -> list[str]:
    """
    Split a text into overlapping segments whose token count <= max_tokens.

    We do not require /detokenize: we find per-segment char cut points using
    tokenize_count + binary search, then approximate stride with half overlap.
    """
    if not text:
        return []
    if max_tokens <= 0:
        return [text]

    total = tokenize_count(text, endpoint, model=model)
    if total is None:
        # Fallback: approximate by chars when /tokenize is unavailable.
        try:
            approx = float(os.getenv("EMB_APPROX_CHARS_PER_TOKEN", "2.0") or 2.0)
        except Exception:
            approx = 2.0
        max_chars = max(min_chars, int(max_tokens * approx))
        if max_chars <= 0:
            return [text]
        overlap = max(min_chars, max_chars // 2)
        out: list[str] = []
        start = 0
        n = len(text)
        while start < n:
            end = min(n, start + max_chars)
            seg = text[start:end]
            if seg.strip():
                out.append(seg)
            if end >= n:
                break
            start = max(0, end - overlap)
            if start >= n:
                break
        return out
    if total <= max_tokens:
        return [text]

    stride_tokens = stride_tokens or max(1, max_tokens // 2)
    if stride_tokens >= max_tokens:
        stride_tokens = max(1, max_tokens // 2)

    # cache token counts for substrings by (start,end)
    cache: dict[tuple[int, int], Optional[int]] = {}

    def count_range(start: int, end: int) -> Optional[int]:
        key = (start, end)
        if key in cache:
            return cache[key]
        val = tokenize_count(text[start:end], endpoint, model=model)
        cache[key] = val
        return val

    out: list[str] = []
    start = 0
    n = len(text)

    # rough mapping from tokens->chars based on average density
    avg_chars_per_token = max(1.0, n / max(1, float(total)))

    while start < n:
        # Find the largest end such that token_count(start:end) <= max_tokens
        lo = start + 1
        hi = n
        best = None
        while lo <= hi:
            mid = (lo + hi) // 2
            cnt = count_range(start, mid)
            if cnt is None:
                best = None
                break
            if cnt <= max_tokens:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1

        if best is None:
            # fallback: hard split by chars
            best = min(n, start + max(min_chars, int(max_tokens * avg_chars_per_token)))
        if best <= start:
            best = min(n, start + max(1, min_chars))

        seg = text[start:best]
        if seg.strip():
            out.append(seg)

        if best >= n:
            break

        # approximate stride in chars (window//2)
        stride_chars = int(max(1, float(stride_tokens) * avg_chars_per_token))
        stride_chars = min(stride_chars, max(1, (best - start) // 2))
        new_start = best - stride_chars
        if new_start <= start:
            new_start = best
        start = new_start

    return out


def split_text_sliding_window_with_counts(
    text: str,
    endpoint: str,
    *,
    model: str | None = None,
    max_tokens: int,
    stride_tokens: int | None = None,
    min_chars: int = 32,
) -> list[tuple[str, int]]:
    """
    Like split_text_sliding_window, but returns (segment, token_count) for weighting.
    """
    if not text:
        return []
    total = tokenize_count(text, endpoint, model=model)
    if total is None:
        # Fallback: approximate split by chars when /tokenize is unavailable.
        approx = split_text_sliding_window(
            text,
            endpoint,
            model=model,
            max_tokens=max_tokens,
            stride_tokens=stride_tokens,
            min_chars=min_chars,
        )
        return [(seg, 0) for seg in approx]
    if total <= max_tokens:
        return [(text, int(total))]

    stride_tokens = stride_tokens or max(1, max_tokens // 2)
    if stride_tokens >= max_tokens:
        stride_tokens = max(1, max_tokens // 2)

    cache: dict[tuple[int, int], Optional[int]] = {}

    def count_range(start: int, end: int) -> Optional[int]:
        key = (start, end)
        if key in cache:
            return cache[key]
        val = tokenize_count(text[start:end], endpoint, model=model)
        cache[key] = val
        return val

    out: list[tuple[str, int]] = []
    start = 0
    n = len(text)
    avg_chars_per_token = max(1.0, n / max(1, float(total)))

    while start < n:
        lo = start + 1
        hi = n
        best = None
        while lo <= hi:
            mid = (lo + hi) // 2
            cnt = count_range(start, mid)
            if cnt is None:
                best = None
                break
            if cnt <= max_tokens:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1

        if best is None:
            best = min(n, start + max(min_chars, int(max_tokens * avg_chars_per_token)))

        if best <= start:
            best = min(n, start + max(1, min_chars))

        seg = text[start:best]
        seg_cnt = count_range(start, best)
        if seg_cnt is None:
            seg_cnt = int(tokenize_count(seg, endpoint, model=model) or 0)
        if seg.strip():
            out.append((seg, int(seg_cnt)))

        if best >= n:
            break

        stride_chars = int(max(1, float(stride_tokens) * avg_chars_per_token))
        stride_chars = min(stride_chars, max(1, (best - start) // 2))
        new_start = best - stride_chars
        if new_start <= start:
            new_start = best
        start = new_start

    return out


def stable_text_key(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8", errors="ignore")).hexdigest()
