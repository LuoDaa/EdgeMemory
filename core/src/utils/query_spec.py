from __future__ import annotations

import re
from typing import Iterable, List

_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_FILENAME_RE = re.compile(
    r"[\w\u4e00-\u9fff][\w\u4e00-\u9fff ._\-]{0,80}\.(?:pdf|docx|doc|pptx|ppt|txt|md|jpg|jpeg|png|gif|csv|xlsx|json)\b",
    re.I,
)
_QUOTE_RE = re.compile(r"[\"“”](.{2,200}?)[\"“”]")

_QUESTION_CUES = ("?", "？", "吗", "什么", "哪", "谁", "怎么", "为何", "为什么", "几", "多少")

_STOPWORDS = {
    "什么",
    "怎么",
    "为何",
    "为什么",
    "请问",
    "可以",
    "一下",
    "这个",
    "这份",
    "这些",
    "那个",
    "那些",
    "里面",
    "其中",
    "上面",
    "上述",
    "刚才",
    "刚刚",
    "如何",
    "是不是",
    "能不能",
    "有没有",
    "以及",
    "关于",
    "相关",
    "内容",
    "一下",
}

_DOC_INTENT_MARKERS = (
    "里面",
    "其中",
    "上面",
    "上述",
    "这段",
    "那段",
    "这条",
    "那条",
    "这份",
    "那份",
    "本文",
    "文中",
    "图中",
    "表中",
    "段落",
    "章节",
    "第几页",
    "第几条",
    "第几段",
    "哪一页",
    "哪一段",
)


def _dedupe_keep_order(items: Iterable[str]) -> List[str]:
    """按顺序去重。"""
    seen = set()
    out: List[str] = []
    for item in items:
        s = (item or "").strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def looks_like_question(query: str) -> bool:
    """判断输入是否像问句。"""
    q = (query or "").strip()
    if not q:
        return False
    return any(cue in q for cue in _QUESTION_CUES)


def looks_like_doc_query(query: str) -> bool:
    """判断输入是否指向文档内容。"""
    q = (query or "").strip()
    if not q:
        return False
    lower = q.lower()
    if any(m in q for m in _DOC_INTENT_MARKERS):
        return True
    if _FILENAME_RE.search(q):
        return True
    if any(k in lower for k in ("file", "document", "attachment", "ppt", "slide", "image", "picture")):
        return True
    return False


def extract_entities(query: str, *, max_entities: int = 8) -> List[str]:
    """从问题中抽取文件名或引号实体。"""
    q = (query or "").strip()
    if not q:
        return []
    ents: List[str] = []
    for m in _FILENAME_RE.finditer(q):
        ents.append((m.group(0) or "").strip())
    for m in _QUOTE_RE.finditer(q):
        val = (m.group(1) or "").strip()
        if 2 <= len(val) <= 64:
            ents.append(val)
    return _dedupe_keep_order(ents)[: max(0, int(max_entities))]


def extract_keyphrases(query: str, *, max_phrases: int = 8) -> List[str]:
    """抽取检索关键短语。"""
    q = (query or "").strip()
    if not q:
        return []

    candidates: List[str] = []
    candidates.extend(extract_entities(q, max_entities=6))

    for w in _WORD_RE.findall(q.lower()):
        if len(w) < 2:
            continue
        if w in _STOPWORDS:
            continue
        candidates.append(w)

    for seg in _CJK_RE.findall(q):
        seg = seg.strip()
        if len(seg) < 2:
            continue
        if seg in _STOPWORDS:
            continue
        if 2 <= len(seg) <= 6:
            candidates.append(seg)
            continue
        # 对长中文段，抽取少量 2-4 字 ngram，作为检索 keyphrase
        cleaned = seg
        for n in (2, 3, 4):
            if len(cleaned) < n:
                continue
            step = 1
            limit = 12
            for i in range(0, len(cleaned) - n + 1, step):
                if limit <= 0:
                    break
                gram = cleaned[i : i + n]
                if gram in _STOPWORDS:
                    continue
                candidates.append(gram)
                limit -= 1

    out = _dedupe_keep_order(candidates)
    # 去掉太通用/太短的词
    out = [x for x in out if len(x) >= 2 and x not in _STOPWORDS]
    return out[: max(0, int(max_phrases))]


def build_keyphrase_query(keyphrases: List[str], *, max_join: int = 8) -> str:
    """将关键短语拼接为检索字符串。"""
    ks = [k.strip() for k in (keyphrases or []) if (k or "").strip()]
    if max_join > 0:
        ks = ks[:max_join]
    return " ".join(ks).strip()
