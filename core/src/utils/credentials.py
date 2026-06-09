from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from src.utils.app_paths import _load_app_config, get_app_root, get_artifacts_root


def _resolve_path(raw: str | Path, base: Path) -> Path:
    value = os.path.expandvars(os.path.expanduser(str(raw)))
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def get_credentials_path(app_root: Path | None = None) -> Path:
    root = app_root or get_app_root()
    env = (os.getenv("EDGE_AGENT_CREDENTIALS_PATH") or "").strip()
    if env:
        return _resolve_path(env, root)

    cfg, cfg_path = _load_app_config(root)
    raw = cfg.get("credentials_path")
    if not raw:
        raw = (cfg.get("paths") or {}).get("credentials_path")
    if raw:
        base = cfg_path.parent if cfg_path else root
        return _resolve_path(raw, base)

    return get_artifacts_root(root) / "credentials.json"


def load_credentials(app_root: Path | None = None) -> dict:
    path = get_credentials_path(app_root)
    try:
        if not path.exists():
            return {}
        data = json.loads(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def save_credentials(data: dict, app_root: Path | None = None) -> Path:
    path = get_credentials_path(app_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def merge_credentials(update: dict, *, app_root: Path | None = None) -> dict:
    base = load_credentials(app_root)
    merged = dict(base)
    for key, val in (update or {}).items():
        if val is None:
            continue
        merged[key] = val
    save_credentials(merged, app_root)
    return merged


def get_credential(
    key: str,
    default: Any | None = None,
    *,
    env_keys: list[str] | None = None,
    app_root: Path | None = None,
) -> Any:
    env_keys = env_keys or []
    for env_key in env_keys:
        val = os.getenv(env_key, "").strip()
        if val:
            return val
    data = load_credentials(app_root)
    if key in data and data[key] not in (None, ""):
        return data[key]
    return default
