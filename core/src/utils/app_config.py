from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from src.utils.app_paths import _load_app_config, get_app_root

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    yaml = None


def load_app_config(app_root: Path | None = None) -> tuple[dict, Path | None]:
    return _load_app_config(app_root)


def _default_config_path(app_root: Path | None = None) -> Path:
    root = app_root or get_app_root()
    return root / "edge_agent.yaml"


def merge_config(base: dict | None, updates: dict | None) -> dict:
    base = base or {}
    updates = updates or {}
    merged = dict(base)
    for key, val in updates.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_config(merged[key], val)
        else:
            merged[key] = val
    return merged


def save_app_config(data: dict, path: Path | None = None) -> Path:
    target = path or _default_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    if yaml is not None:
        text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    else:
        text = json.dumps(data, ensure_ascii=False, indent=2)
    target.write_text(text, encoding="utf-8")
    return target


def apply_env_defaults(app_root: Path | None = None) -> None:
    cfg, _ = load_app_config(app_root)
    ports = cfg.get("ports") or {}
    models = cfg.get("models") or {}
    paths = cfg.get("paths") or {}

    if not os.getenv("EDGE_AGENT_API_PORT") and ports.get("api"):
        os.environ["EDGE_AGENT_API_PORT"] = str(ports["api"])
    if not os.getenv("EDGE_AGENT_LLM_PORT") and ports.get("llm"):
        os.environ["EDGE_AGENT_LLM_PORT"] = str(ports["llm"])
    if not os.getenv("EDGE_AGENT_EMB_PORT") and ports.get("emb"):
        os.environ["EDGE_AGENT_EMB_PORT"] = str(ports["emb"])
    if not os.getenv("EDGE_AGENT_LORA_PORT") and ports.get("lora"):
        os.environ["EDGE_AGENT_LORA_PORT"] = str(ports["lora"])

    if not os.getenv("LOCAL_LLM_MODEL") and models.get("base"):
        os.environ["LOCAL_LLM_MODEL"] = str(models["base"])
    if not os.getenv("LLAMA_EMB_MODEL") and models.get("emb"):
        os.environ["LLAMA_EMB_MODEL"] = str(models["emb"])
    if not os.getenv("EDGE_AGENT_MODELS_DIR") and paths.get("models_dir"):
        os.environ["EDGE_AGENT_MODELS_DIR"] = str(paths["models_dir"])
    if not os.getenv("BASE_LLM_ENDPOINT") and models.get("base_endpoint"):
        os.environ["BASE_LLM_ENDPOINT"] = str(models["base_endpoint"])
    if not os.getenv("BASE_LLM_MODEL") and models.get("base_model"):
        os.environ["BASE_LLM_MODEL"] = str(models["base_model"])

    try:
        from src.utils.credentials import load_credentials

        creds = load_credentials(app_root)
        if not os.getenv("OPENAI_API_KEY") and creds.get("openai_api_key"):
            os.environ["OPENAI_API_KEY"] = str(creds["openai_api_key"])
        if not os.getenv("OPENAI_BASE_URL") and creds.get("openai_base_url"):
            os.environ["OPENAI_BASE_URL"] = str(creds["openai_base_url"])
        if not os.getenv("EDGE_AGENT_TTS_TOKEN") and creds.get("tts_token"):
            os.environ["EDGE_AGENT_TTS_TOKEN"] = str(creds["tts_token"])
    except Exception:
        pass
