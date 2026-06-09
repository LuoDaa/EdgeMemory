from __future__ import annotations

import os
import subprocess
from typing import Any


def _default_startupinfo() -> Any:
    if os.name != "nt":
        return None
    info = subprocess.STARTUPINFO()
    info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    info.wShowWindow = subprocess.SW_HIDE
    return info


def _default_creationflags() -> int:
    if os.name != "nt":
        return 0
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def run_hidden(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess:
    if os.name == "nt":
        kwargs.setdefault("creationflags", _default_creationflags())
        kwargs.setdefault("startupinfo", _default_startupinfo())
    return subprocess.run(*args, **kwargs)


def popen_hidden(*args: Any, **kwargs: Any) -> subprocess.Popen:
    if os.name == "nt":
        kwargs.setdefault("creationflags", _default_creationflags())
        kwargs.setdefault("startupinfo", _default_startupinfo())
    return subprocess.Popen(*args, **kwargs)
