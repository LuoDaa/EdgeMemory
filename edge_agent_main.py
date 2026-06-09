from __future__ import annotations

import runpy
import sys
from pathlib import Path


def _bootstrap() -> Path:
    root = Path(__file__).resolve().parent
    core_root = root / "core"
    apps_root = root / "apps"
    if core_root.exists() and str(core_root) not in sys.path:
        sys.path.insert(0, str(core_root))
    if apps_root.exists() and str(apps_root) not in sys.path:
        sys.path.insert(0, str(apps_root))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def main() -> None:
    root = _bootstrap()
    target = root / "apps" / "launcher" / "edge_agent_main.py"
    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()
