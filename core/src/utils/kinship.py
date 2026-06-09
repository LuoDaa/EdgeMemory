from __future__ import annotations

from typing import Dict, List

KINSHIP_TERMS: List[str] = [
    "爸爸",
    "父亲",
    "爹",
    "母亲",
    "妈妈",
    "妈",
    "妈咪",
    "父母",
    "爷爷",
    "奶奶",
    "姥姥",
    "姥爷",
    "老爸",
    "老妈",
    "哥哥",
    "姐姐",
    "弟弟",
    "妹妹",
    "姐弟",
    "兄弟",
    "表姐",
    "表弟",
    "姐夫",
    "妹夫",
    "岳父",
    "岳母",
    "婆婆",
    "公公",
    "小王",
    "小咪",
    "朋友",
    "同事",
    "客户",
    "队友",
    "同学",
    "邻居",
]

KINSHIP_RELATION_MAP: Dict[str, str] = {
    "爸爸": "parent",
    "父亲": "parent",
    "爹": "parent",
    "老爸": "parent",
    "母亲": "parent",
    "妈妈": "parent",
    "妈": "parent",
    "妈咪": "parent",
    "父母": "parent",
    "爷爷": "grandparent",
    "奶奶": "grandparent",
    "姥姥": "grandparent",
    "姥爷": "grandparent",
    "哥哥": "sibling",
    "姐姐": "sibling",
    "弟弟": "sibling",
    "妹妹": "sibling",
    "姐弟": "sibling",
    "兄弟": "sibling",
    "表姐": "sibling",
    "表弟": "sibling",
    "姐夫": "inlaw",
    "妹夫": "inlaw",
    "岳父": "inlaw",
    "岳母": "inlaw",
    "婆婆": "inlaw",
    "公公": "inlaw",
    "朋友": "friend",
    "同事": "colleague",
    "客户": "client",
    "队友": "teammate",
    "同学": "classmate",
    "邻居": "neighbor",
}

PRIORITY_RELATION_TERMS: List[str] = ["爸爸", "妈妈", "小王", "小咪", "朋友", "同事"]


def normalize_relation_label(value: str | None) -> str:
    if not value:
        return ""
    return value.strip()


def relation_type_for_label(label: str | None) -> str | None:
    normalized = normalize_relation_label(label)
    if not normalized:
        return None
    return KINSHIP_RELATION_MAP.get(normalized)
