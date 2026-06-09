from __future__ import annotations

import re
from typing import Dict

from src.llm.local_llm import get_base_llm, is_fg_llm_strict
from src.state import AgentState

# ====== 轻量规则：只做“路由级别”判断 ======
# 核心理念：
# - 入口 intent 只决定大方向（task / recommendation / fact_qa / chitchat）
# - “是否需要澄清”主要交给 answer_plan（证据闸门）来定
# - 不再用“喜欢”这种泛词直接判 fact_qa

GREETING_KEYWORDS = ["你好", "您好", "嗨", "嗨呀", "hello", "hi", "hey"]
TASK_KEYWORDS = ["写", "生成", "改写", "总结", "撰写", "归纳", "提取", "整理", "制作", "翻译", "润色", "扩写", "缩写"]

# 推荐/求建议（用户要你给方案/选择）
RECOMMEND_KEYWORDS = [
    "推荐",
    "建议",
    "吃什么",
    "喝什么",
    "点什么",
    "去哪",
    "去哪里",
    "玩什么",
    "去哪玩",
    "怎么安排",
    "安排下",
    "适合",
    "住哪",
    "住哪里",
    "餐厅",
    "饭店",
    "晚餐",
    "午餐",
    "早餐",
    "宵夜",
]

# “问自己的偏好/过敏/忌口”属于 fact_qa（查询记忆）
SELF_PREF_Q_PAT = re.compile(
    r"(我|自己).*(喜欢吃什么|爱吃什么|爱喝什么|不吃什么|忌口什么|过敏什么|对什么过敏|不能吃什么|不能喝什么)",
    re.I,
)

# 注意：这里的“喜欢/偏好”等只作为“候选信号”，不能单独决定 intent
PREF_CANDIDATE_CUES = ["喜欢", "爱吃", "爱喝", "偏好", "口味", "不吃", "忌口", "不喜欢", "不想吃", "过敏"]

FACT_KEYWORDS = [
    "是什么",
    "怎么",
    "如何",
    "为什么",
    "原理",
    "定义",
    "介绍",
    # 日程/安排类：你们项目会走记忆/RAG，仍归 fact_qa
    "日程",
    "行程",
    "会议",
    "聚会",
    "提醒",
    "计划",
]

# 纯指代/指示词：没有上下文时很可能需要澄清；有 ephemeral_context 时倾向 fact_qa（去查 ephemeral）
DEIXIS_ONLY_PAT = re.compile(r"^(这个|那个|这段|上面|上述|刚才|前面|里面|其中|这份|那份|它|这条|第\d+条)[。！？!? ]*$")

QUESTION_MARK = re.compile(r"[?？]")
QUESTION_CUES = re.compile(
    r"(吗|么|咋|怎样|如何|多少|几|是不是|能不能|可不可以|要不要|什么(?!都)|啥(?!都)|哪个|哪种|哪些|哪类|哪里|哪儿|哪家|哪一家)",
    re.I,
)

def _extract_json(text: str) -> dict:
    """从文本中提取 JSON 片段。"""
    if not text:
        return {}
    raw = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.S | re.I)
    if m:
        try:
            import json
            return json.loads(m.group(1))
        except Exception:
            return {}
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    frag = raw[start : end + 1]
    try:
        import json
        return json.loads(frag)
    except Exception:
        return {}




def _intent_llm(query: str, *, has_ephemeral: bool = False) -> dict:
    """调用 LLM 判断意图与领域标签。"""
    q = (query or "").strip()
    if not q:
        return {"intent": "unknown"}
    llm = get_base_llm()
    prompt = f"""你是意图分类器，只输出一个 JSON 对象（不要 markdown / 不要多余说明）。
输出字段定义：
- intent: chitchat | fact_qa | task | recommendation | clarify | unknown
- domain: 仅当 intent=recommendation 时返回，取值 food/place/travel/content/general
- confidence: 0-1
判定说明：
- fact_qa：查询记忆（Kuzu Entity/Event/Assertion）或文档事实
- recommendation：请求建议/选择
- task：改写/总结/提取/处理类任务
- clarify：问题过于模糊且缺少上下文
提示：
- 用户自指（我/本人/自己/我的）视为用户本人，不要输出用户名称。
- “我喜欢吃什么/我叫什么/我住哪”更像查询记忆（fact_qa），不是 recommendation。
- 陈述类偏好/事实不要误判成 recommendation。
示例：
- 输入：我喜欢吃牛肉 -> {{"intent":"fact_qa","domain":"general","confidence":0.7}}
- 输入：帮我推荐晚餐 -> {{"intent":"recommendation","domain":"food","confidence":0.8}}
- 输入：请把这段话总结一下 -> {{"intent":"task","domain":"general","confidence":0.8}}
- 输入：你好 -> {{"intent":"chitchat","domain":"general","confidence":0.7}}
返回格式示例：{{"intent":"fact_qa", "domain":"general", "confidence":0.0}}
ephemeral_context={str(bool(has_ephemeral)).lower()}
用户输入：{q}"""
    raw = llm.generate_from_text(prompt, task="route", caller="intent_llm")
    data = _extract_json(raw or "")
    if not isinstance(data, dict):
        return {"intent": "unknown"}
    return data


def _looks_like_question(text: str) -> bool:
    """粗略判断是否为疑问句。"""
    q = (text or "").strip()
    if not q:
        return False
    if QUESTION_MARK.search(q):
        return True
    return bool(QUESTION_CUES.search(q))


def _detect_domain(query: str) -> str:
    """基于关键词推断推荐场景的领域。"""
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


def _is_short_greeting(query: str) -> bool:
    """判断是否为短促寒暄。"""
    q = (query or "").strip()
    if not q:
        return False
    # 很短且主要是问候/寒暄
    if len(q) <= 6 and any(k in q for k in GREETING_KEYWORDS):
        return True
    return False


def _is_task_request(query: str) -> bool:
    """判断是否为任务型请求。"""
    q = (query or "").strip()
    if not q:
        return False
    # 明确动词 + 常见任务触发
    if any(k in q for k in TASK_KEYWORDS):
        return True
    # “帮我/请你/把…改成…”这类也偏 task
    if re.search(r"(帮我|请你|麻烦你).*(写|改|整理|总结|生成|翻译|润色)", q):
        return True
    return False


def _is_recommendation_request(query: str) -> bool:
    """判断是否为推荐/建议诉求。"""
    q = (query or "").strip()
    if not q:
        return False
    # 必须像“在求建议”的问句（避免陈述句被误判）
    if not _looks_like_question(q):
        # 允许少量口语命令式“推荐下/安排下”
        if re.search(r"(推荐|安排)下", q):
            return True
        return False

    # “问自己的偏好”不算 recommendation（应该查记忆）
    if SELF_PREF_Q_PAT.search(q):
        return False

    # 命中推荐关键词就算
    if any(k in q for k in RECOMMEND_KEYWORDS):
        return True

    return False


def _needs_clarify_due_to_deixis(query: str, state: AgentState) -> bool:
    """
    只有在“纯指代 + 没有 ephemeral_context（或类似上下文）”时才入口 clarify。
    真正证据不足的澄清应交给 answer_plan。
    """
    q = (query or "").strip()
    if not q:
        return True
    if not DEIXIS_ONLY_PAT.match(q):
        return False
    # 有 ephemeral context（比如刚上传文件/刚解析结果）就不入口澄清，交给检索
    if state.get("ephemeral_context") or state.get("ephemeral") or state.get("recent_uploads"):
        return False
    return True



def intent_node(state: AgentState) -> Dict:
    """入口意图识别节点，返回 intent/domain。"""
    query = (state.get("raw_query") or state.get("query", "") or "").strip()
    if not query:
        return {"intent": "unknown"}
    has_ephemeral = bool(state.get("ephemeral_context") or state.get("ephemeral") or state.get("recent_uploads"))
    try:
        data = _intent_llm(query, has_ephemeral=has_ephemeral)
    except Exception:
        data = {}
    label = str((data or {}).get("intent") or "unknown").lower()
    if label not in {"chitchat", "fact_qa", "task", "recommendation", "clarify", "unknown"}:
        label = "unknown"
    payload = {"intent": label}
    domain = str((data or {}).get("domain") or "").lower()
    if label == "recommendation" and domain in {"food", "place", "travel", "content", "general"}:
        payload["domain"] = domain
    return payload
