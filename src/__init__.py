from __future__ import annotations

from pathlib import Path
from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)
core_src = Path(__file__).resolve().parent.parent / "core" / "src"
if core_src.exists():
    __path__.append(str(core_src))
