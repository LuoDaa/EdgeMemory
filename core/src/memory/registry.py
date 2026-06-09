from __future__ import annotations

"""
记忆 schema/注册表：
- schema_version：当 key 语义变化时递增
- allowed_keys：merge_policy / default_ttl / value_normalizer 名称
- key_aliases：旧 key -> 规范 key
"""

schema_version = "v1"

# merge_policy: overwrite（覆盖）| append_set（追加集合）
allowed_keys = {
    "food_dislike": {"merge_policy": "append_set", "default_ttl": "long", "normalizer": "spice", "schema_version": schema_version},
    "food_like": {"merge_policy": "append_set", "default_ttl": "long", "normalizer": "spice", "schema_version": schema_version},
    "entity_like": {"merge_policy": "append_set", "default_ttl": "long", "normalizer": "text", "schema_version": schema_version},
    "entity_dislike": {"merge_policy": "append_set", "default_ttl": "long", "normalizer": "text", "schema_version": schema_version},
    "user_name": {"merge_policy": "overwrite", "default_ttl": "long", "normalizer": "text", "schema_version": schema_version},
    "height_cm": {"merge_policy": "overwrite", "default_ttl": "long", "normalizer": "num", "schema_version": schema_version},
    "weight_kg": {"merge_policy": "overwrite", "default_ttl": "long", "normalizer": "num", "schema_version": schema_version},
    "age_years": {"merge_policy": "overwrite", "default_ttl": "long", "normalizer": "num", "schema_version": schema_version},
    "birthday": {"merge_policy": "overwrite", "default_ttl": "long", "normalizer": "date", "schema_version": schema_version},
    "language_pref": {"merge_policy": "overwrite", "default_ttl": "long", "normalizer": "lang", "schema_version": schema_version},
    "bed_size": {"merge_policy": "overwrite", "default_ttl": "long", "normalizer": "bed", "schema_version": schema_version},
    "spicy_pref": {"merge_policy": "overwrite", "default_ttl": "long", "normalizer": "spice", "schema_version": schema_version},
}

key_aliases = {
    "lodging_bed_size": "bed_size",
    "taste_pref": "spicy_pref",
    "birthdate": "birthday",
    "birth_date": "birthday",
    "name": "user_name",
    "username": "user_name",
    "height": "height_cm",
    "weight": "weight_kg",
    "age": "age_years",
}


def canonical_key(key: str) -> str:
    """将别名映射到规范 key。"""
    return key_aliases.get(key, key)
