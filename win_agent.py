from __future__ import annotations

import runpy
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent
    target = root / "apps" / "win_agent" / "win_agent.py"
    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()
