from __future__ import annotations

import os
import re
from typing import Dict, List

from src.state import AgentState
from src.llm.local_llm import get_base_llm

# ----------------------------
# 最小化的文档指代识别
# ----------------------------
# 显式：这个/这份/这些/该/上述 + (文件/文档/附件/图片/表格/报告/PPT)
_EXPLICIT_REF_PAT = re.compile(
    r"(这个|这份|这些|该|上述|上面|前文|上文|下文|后文).{0,8}(文件|文档|附件|图片|图像|表格|材料|资料|报告|ppt|pptx|slide)",
    re.I,
)

# 隐式：里面/其中/这段/那段/文中/图中/表中/段落/章节/第X页…
_IMPLICIT_REF_PAT = re.compile(
    r"(里面|其中|上面|上述|前面|后面|这段|那段|这条|那条|文中|图中|表中|段落|章节|第\s*\d+\s*页|第\s*\d+\s*段|哪一页|哪一段)",
    re.I,
)

# 文档语义 cue（不用把词表写到几百个，够用就行）
_DOC_CUE_PAT = re.compile(
    r"(写了|提到|提及|包含|列出|总结|摘要|概述|结论|要点|关键词|结构|翻译|解读|什么意思|是什么|怎么说|怎么写)",
    re.I,
)

# “上传”相关 hint（用于把 session_uploads 打开）
_UPLOAD_HINT_PAT = re.compile(r"(上传|刚上传|我上传|附件|文件|文档|图片|图像|表格|report|document|file|attachment|image)", re.I)

# ----------------------------
# 路由关键词（业务层）
# ----------------------------
QUESTION_TOKENS = ["吗", "？", "?", "什么", "哪", "谁", "怎么", "为何", "为什么", "是否", "能不能", "可不可以"]

PROCESS_KEYWORDS = [
    "提取",
    "字段",
    "转换",
    "清洗",
    "整理",
    "总结",
    "表格",
    "结构化",
    "标准化",
    "格式化",
    "csv",
    "json",
    "表头",
    "列",
]

RECOMMEND_TRIGGER_TOKENS = [
    "推荐",
    "建议",
    "帮我",
    "给我",
    "如何",
    "怎么",
    "安排",
    "选",
    "挑",
    "适合",
    "吃什么",
    "喝什么",
    "去哪",
    "去哪儿",
    "住哪",
    "住哪里",
    "玩什么",
    "晚餐",
    "午餐",
    "早餐",
    "宵夜",
]

# “问自己的偏好”不应触发推荐路由
_SELF_PREF_Q_PAT = re.compile(
    r"(我|自己).*(喜欢吃什么|爱吃什么|爱喝什么|不吃什么|忌口什么|过敏什么|对什么过敏|不能吃什么|不能喝什么|喜欢什么|爱什么)",
    re.I,
)

RAG_KEYWORDS = [
    "是什么",
    "介绍",
    "原理",
    "定义",
    "依据",
    "根据",
    "参考",
    "说明",
    "数据",
    "报告",
    "资料",
    "文档",
    "文件",
    "偏好",
    "喜欢",
]

GREETING_KEYWORDS = ["你好", "您好", "哈喽", "嗨", "在吗", "早上好", "下午好", "晚上好", "hello", "hi", "hey"]

DOC_TITLE_KEYWORDS = ["报告", "规划", "方案", "指南", "手册", "说明", "总结", "课件", "培训", "白皮书", "调研", "ppt", "pptx"]

DELETE_VERB_PAT = re.compile(
    r"(删除|删掉|清除|清空|移除|忘掉|别记|不要记住|不要再记|不再记|取消记住|抹掉|去掉|forget|delete|remove)",
    re.I,
)
DELETE_TARGET_HINTS = [
    "记忆",
    "记住",
    "偏好",
    "口味",
    "忌口",
    "过敏",
    "身高",
    "体重",
    "年龄",
    "生日",
    "名字",
    "姓名",
    "语言",
    "床型",
    "辣度",
    "一句话",
    "座右铭",
    "名言",
    "格言",
    "台词",
    "原文",
]
DELETE_PREF_PAT = re.compile(r"(喜欢吃|爱吃|喜欢喝|爱喝|不喜欢|不爱吃|不爱喝|不吃|不喝|忌口|过敏)([^，。！？?\n]{1,30})", re.I)
DELETE_QUOTE_HINTS = ["一句话", "座右铭", "格言", "名言", "台词", "引用", "原文", "金句"]

PREFERENCE_QUERY_PAT = re.compile(
    r"(喜欢什么|喜欢吃什么|喜欢喝什么|爱吃什么|爱喝什么|最喜欢什么|最爱吃什么|最爱喝什么|喜欢哪|爱吃哪|爱喝哪|口味|偏好|忌口|过敏)",
    re.I,
)




def _extract_json(text: str) -> dict:
    """从模型输出中提取 JSON 对象。"""
    if not text:
        return {}
    raw = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.S | re.I)
    if m:
        try:
            import json
            return json.loads(m.group(1))
        except Exception:
            pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    frag = raw[start:end+1]
    try:
        import json
        return json.loads(frag)
    except Exception:
        pass
    try:
        from json_repair import repair_json
    except Exception:
        return {}
    try:
        import json
        repaired = repair_json(frag)
        parsed = json.loads(repaired)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}
def _detect_domain(query: str) -> str:
    """根据 query 关键词推断推荐领域。"""
    q = (query or "").lower()
    food_kw = ["吃", "喝", "餐", "饭", "菜", "早餐", "午餐", "晚餐", "宵夜", "美食", "点餐", "饮料"]
    place_kw = ["去哪", "哪里", "地点", "地方", "约会", "谈事", "办公", "咖啡", "会客", "场地"]
    travel_kw = ["旅行", "旅游", "出行", "行程", "周末", "假期", "安排"]
    content_kw = ["看什么", "新闻", "资讯", "内容", "读什么"]
    if any(k in q for k in food_kw):
        return "food"
    if any(k in q for k in place_kw):
        return "place"
    if any(k in q for k in travel_kw):
        return "travel"
    if any(k in q for k in content_kw):
        return "content"
    return "general"


def looks_like_doc_title(q: str) -> bool:
    """判断输入是否像文档标题。"""
    q = (q or "").strip()
    if not q:
        return False
    if any(k in q for k in RECOMMEND_TRIGGER_TOKENS):
        return False
    return any(k in q for k in DOC_TITLE_KEYWORDS)


def _fallback_for(decision: str) -> str:
    """为路由选择兜底分支。"""
    if decision == "rag":
        return "process"
    return "rag"


def _is_memory_delete_intent(query: str) -> bool:
    """判断是否为删除记忆意图。"""
    q = (query or "").strip()
    if not q:
        return False
    if not DELETE_VERB_PAT.search(q):
        return False
    if any(k in q for k in DELETE_TARGET_HINTS):
        return True
    if DELETE_PREF_PAT.search(q):
        return True
    if any(k in q for k in DELETE_QUOTE_HINTS):
        return True
    return False


def _prefer_ephemeral(query: str, has_context: bool) -> bool:
    """
    只在用户明确指代“上面/里面/这段/该文件…”时，把 session_uploads 放在最高优先级。
    注意：即使 prefer_ephemeral=False，仍然可以检索 session_uploads（你想要的“同时查”）。
    """
    if not has_context:
        return False
    q = (query or "").strip()
    if not q:
        return False
    if _EXPLICIT_REF_PAT.search(q):
        return True
    if _IMPLICIT_REF_PAT.search(q) and _DOC_CUE_PAT.search(q):
        return True
    return False


def _retrieve_sources(state: AgentState, decision: str, prefer_ephemeral: bool) -> List[str]:
    """
    给下游 rag_retrieve/query_plan 用：决定查哪些源。
    - 核心目标：默认混合检索（Kuzu + Lance + KB），不要把“是否查上传”当路由。
    """
    rag_enabled = bool(state.get("rag_enabled", True))
    has_ephemeral_context = bool(state.get("ephemeral_context"))

    if decision in {"process", "clarify", "chitchat", "memory_delete"}:
        return []

    # advisor 也可能需要用记忆（kuzu），以及用 session_uploads（如果用户刚给了文档/菜单/行程表）
    if decision == "advisor":
        src: List[str] = ["kuzu_memory"]
        if has_ephemeral_context:
            src.insert(0, "session_uploads" if prefer_ephemeral else "session_uploads")
        if rag_enabled:
            src.append("rag_kb")
        return src

    # rag：默认全查
    src = ["kuzu_memory"]
    if has_ephemeral_context:
        src.insert(0, "session_uploads")  # 顺序表示优先级；prefer_ephemeral 再让下游加权
    if rag_enabled:
        src.append("rag_kb")
    return src




def _route_llm(query: str, *, has_ephemeral: bool, rag_enabled: bool) -> dict:
    """调用 LLM 做路由判定。"""
    q = (query or "").strip()
    if not q:
        return {"decision": "rag"}
    llm = get_base_llm()
    prompt = f"""你是路由器，只输出一个 JSON 对象（不要 markdown / 不要多余说明）。
输出字段定义：
- decision: rag | advisor | process | clarify | chitchat | memory_delete
- domain: 仅当 decision=advisor 时返回，取值 food/place/travel/content/general
- prefer_ephemeral: 是否优先使用本次上传上下文
- retrieve_use: 仅当 decision 为 rag/advisor 时返回，取值来自 [session_uploads, kuzu_memory, rag_kb]
- confidence: 0-1
判定说明：
- rag：使用 Kuzu 记忆 + 文档检索回答
- advisor：推荐/建议类问题，可用记忆
- process：转换/清洗/格式化等处理任务
- clarify：信息不足需澄清
- chitchat：闲聊
- memory_delete：用户要求遗忘/删除记忆
提示：
- 陈述类偏好/事实/日程陈述仍可选择 rag（memory_write 由 planner 决定）。
- “我喜欢吃什么/我叫什么/我住哪”等查询自身记忆的请求，优先选 rag。
- 陈述式日程/会议/提醒（包含明确时间+地点）优先选 rag。
示例：
- 输入：我喜欢吃什么 -> {"decision":"rag", "domain":"general", "prefer_ephemeral":false, "retrieve_use":["kuzu_memory"], "confidence":0.7}
- 输入：帮我推荐晚餐 -> {"decision":"advisor", "domain":"food", "prefer_ephemeral":false, "retrieve_use":["kuzu_memory"], "confidence":0.7}
- 输入：请把这段话转成表格 -> {"decision":"process", "domain":"", "prefer_ephemeral":false, "retrieve_use":[], "confidence":0.7}
返回格式示例：{{"decision":"rag", "domain":"general", "prefer_ephemeral":false, "retrieve_use":["kuzu_memory"], "confidence":0.0}}
rag_enabled={str(bool(rag_enabled)).lower()}
ephemeral_context={str(bool(has_ephemeral)).lower()}
用户输入：{q}"""
    raw = llm.generate_from_text(prompt, task="route", caller="router_llm", queue_timeout=8, priority="foreground")
    data = _extract_json(raw or "")
    if not isinstance(data, dict):
        return {"decision": "rag"}
    return data


def router_node(state: AgentState) -> Dict:
    """路由节点：决定走 RAG/处理/闲聊/删除等分支。"""
    force_env = os.getenv("ROUTER_FORCE", "").lower()
    forced_state = (state.get("router_decision") or "").lower()
    forced = force_env or forced_state

    query = (state.get("raw_query") or state.get("query", "") or "").strip()
    has_ephemeral_context = bool(state.get("ephemeral_context"))
    rag_enabled = bool(state.get("rag_enabled", True))

    prefer_ephemeral = False

    if forced in {"rag", "process", "clarify", "chitchat", "advisor", "memory_delete"}:
        decision = forced
    else:
        try:
            llm_out = _route_llm(query, has_ephemeral=has_ephemeral_context, rag_enabled=rag_enabled)
        except Exception:
            llm_out = {}
        decision = str(llm_out.get("decision") or "rag").strip().lower()
        if decision not in {"rag", "process", "clarify", "chitchat", "advisor", "memory_delete"}:
            decision = "rag"
        prefer_ephemeral = bool(llm_out.get("prefer_ephemeral") or False)

    if not rag_enabled and decision in {"rag", "advisor"}:
        decision = "chitchat"

    domain = ""
    try:
        llm_out = locals().get("llm_out", {})
        domain = str((llm_out or {}).get("domain") or "").strip().lower()
    except Exception:
        domain = ""
    if decision == "advisor" and domain not in {"food", "place", "travel", "content", "general"}:
        domain = "general"
    if decision != "advisor":
        domain = ""

    retrieve_use = None
    if decision in {"rag", "advisor"}:
        try:
            ru = (llm_out or {}).get("retrieve_use")
            if isinstance(ru, list):
                allowed = {"session_uploads", "kuzu_memory", "rag_kb"}
                cleaned = [str(x) for x in ru if str(x) in allowed]
                if cleaned:
                    retrieve_use = cleaned
        except Exception:
            retrieve_use = None
    if retrieve_use is None:
        retrieve_use = _retrieve_sources(state, decision, prefer_ephemeral)

    return {
        "router_decision": decision,
        "router_fallback": _fallback_for(decision),
        "domain": domain,
        "prefer_ephemeral": prefer_ephemeral,
        "retrieve_use": retrieve_use,
    }
