from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional

from src.utils.app_paths import get_app_root


def _first_existing(paths: Iterable[Path]) -> Optional[Path]:
    for path in paths:
        try:
            if path.exists():
                return path
        except Exception:
            continue
    return None


def _resolve_active_lora_file() -> Optional[Path]:
    raw = (os.getenv("ACTIVE_LORA_FILE") or "").strip()
    if not raw:
        app_root = get_app_root()
        candidates = [
            app_root / "tools" / "mount_lora" / "active_lora.txt",
            app_root / "mount_lora" / "active_lora.txt",
            app_root / "_internal" / "tools" / "mount_lora" / "active_lora.txt",
            app_root / "_internal" / "mount_lora" / "active_lora.txt",
        ]
        for cand in candidates:
            try:
                if cand.exists():
                    return cand
            except Exception:
                continue
        return candidates[0]
    path = Path(raw)
    if not path.is_absolute():
        path = get_app_root() / path
    return path


def has_active_lora() -> bool:
    """
    Return True only when an active LoRA adapter is actually configured.
    This is stricter than "LORA endpoint exists", which may be true even
    when no adapter is mounted.
    """
    active_file = _resolve_active_lora_file()
    if not active_file or not active_file.exists():
        return False
    try:
        content = active_file.read_text(encoding="utf-8").strip()
    except Exception:
        return False
    if not content:
        return False

    candidate = Path(content)
    if candidate.is_absolute():
        return candidate.exists()

    app_root = get_app_root()
    candidates = [
        app_root / candidate,
        app_root / "_internal" / candidate,
        active_file.parent / candidate,
        active_file.parent / "lora_GGUF" / candidate,
        app_root / "tools" / "mount_lora" / candidate,
        app_root / "tools" / "mount_lora" / "lora_GGUF" / candidate,
        app_root / "mount_lora" / candidate,
        app_root / "mount_lora" / "lora_GGUF" / candidate,
        app_root / "_internal" / "tools" / "mount_lora" / candidate,
        app_root / "_internal" / "tools" / "mount_lora" / "lora_GGUF" / candidate,
        app_root / "_internal" / "mount_lora" / candidate,
        app_root / "_internal" / "mount_lora" / "lora_GGUF" / candidate,
    ]
    return _first_existing(candidates) is not None
