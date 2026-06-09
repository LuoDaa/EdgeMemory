from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterable

APP_CONFIG_NAMES = ("edge_agent.yaml", "edge_agent_config.yaml")


def _find_repo_root(start: Path) -> Path:
    cursor = start.parent if start.is_file() else start
    for parent in [cursor, *cursor.parents]:
        for name in APP_CONFIG_NAMES:
            if (parent / name).exists():
                return parent
        if (parent / "core" / "src").exists():
            return parent
        if (parent / "apps").exists() and (parent / "src").exists():
            return parent
    return cursor


def _load_yaml(path: Path) -> dict:
    try:
        import yaml
    except Exception:
        return {}
    if not path.exists():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _load_app_config(app_root: Path | None = None) -> tuple[dict, Path | None]:
    root = app_root or get_app_root()
    internal = get_internal_root(root)
    env = (os.getenv("EDGE_AGENT_APP_CONFIG") or os.getenv("EDGE_AGENT_CONFIG") or "").strip()
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env))
    for name in APP_CONFIG_NAMES:
        candidates.append(root / name)
        if internal != root:
            candidates.append(internal / name)
    for path in candidates:
        try:
            if path.exists():
                data = _load_yaml(path)
                if data:
                    return data, path
        except Exception:
            continue
    return {}, None


def _resolve_root_path(raw: str | Path, base: Path) -> Path:
    value = os.path.expandvars(os.path.expanduser(str(raw)))
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def get_app_root() -> Path:
    env = os.getenv("EDGE_AGENT_APP_ROOT", "").strip()
    if env:
        return Path(env)
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return _find_repo_root(Path(__file__).resolve())


def _first_existing(candidates: Iterable[Path]) -> Path:
    items = list(candidates)
    for path in items:
        try:
            if path.exists():
                return path
        except Exception:
            continue
    return items[0]


def get_internal_root(app_root: Path | None = None) -> Path:
    root = app_root or get_app_root()
    internal = root / "_internal"
    return internal if internal.exists() else root


def get_src_root(app_root: Path | None = None) -> Path:
    root = app_root or get_app_root()
    internal = get_internal_root(root)
    if (root / "core" / "src").exists() or (internal / "core" / "src").exists():
        return _first_existing([root / "core", internal / "core"])
    if (root / "src").exists() or (internal / "src").exists():
        return _first_existing([root, internal])
    return root


def get_memory_proc_root(app_root: Path | None = None) -> Path:
    root = app_root or get_app_root()
    internal = get_internal_root(root)
    dev_root = _find_repo_root(Path(__file__).resolve())
    env = os.getenv("EDGE_AGENT_MEMORY_PROC_ROOT", "").strip()
    if env:
        return _resolve_root_path(env, root)

    cfg, cfg_path = _load_app_config(root)
    mem_root = cfg.get("memory_dataprocess_root")
    if not mem_root:
        mem_root = (cfg.get("paths") or {}).get("memory_dataprocess_root")
    if mem_root:
        base = cfg_path.parent if cfg_path else root
        return _resolve_root_path(mem_root, base)

    return _first_existing(
        [
            root / "pipelines" / "memory_dataprocess(7)",
            internal / "pipelines" / "memory_dataprocess(7)",
            dev_root / "pipelines" / "memory_dataprocess(7)",
            root / "memory_dataprocess(7)",
            internal / "memory_dataprocess(7)",
            dev_root / "memory_dataprocess(7)",
            root / "pipelines" / "memory_dataprocess(6)" / "memory_dataprocess(5)",
            internal / "pipelines" / "memory_dataprocess(6)" / "memory_dataprocess(5)",
            dev_root / "pipelines" / "memory_dataprocess(6)" / "memory_dataprocess(5)",
            root / "memory_dataprocess(6)" / "memory_dataprocess(5)",
            internal / "memory_dataprocess(6)" / "memory_dataprocess(5)",
            dev_root / "memory_dataprocess(6)" / "memory_dataprocess(5)",
            root / "pipelines" / "memory_dataprocess(4)",
            internal / "pipelines" / "memory_dataprocess(4)",
            dev_root / "pipelines" / "memory_dataprocess(4)",
            root / "memory_dataprocess(4)",
            internal / "memory_dataprocess(4)",
            dev_root / "memory_dataprocess(4)",
        ]
    )


def get_static_dir(app_root: Path | None = None) -> Path:
    root = app_root or get_app_root()
    internal = get_internal_root(root)
    # ??????????????? `_internal/src/static`??? sys.path ????? `src` ???
    # ??????? Python ? `src.*`??? `import src.server` ????
    # ?????? `static/` ???????????? `src/static`?
    return _first_existing(
        [
            root / "static",
            internal / "static",
            root / "core" / "src" / "static",
            internal / "core" / "src" / "static",
            root / "src" / "static",
            internal / "src" / "static",
        ]
    )


def get_artifacts_root(app_root: Path | None = None) -> Path:
    root = app_root or get_app_root()
    return root / "artifacts"
