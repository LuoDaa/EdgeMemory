from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

try:
    from src.utils.app_paths import get_app_root
except Exception:  # pragma: no cover - fallback for tool context
    def _find_repo_root(start: Path) -> Path:
        cursor = start.parent if start.is_file() else start
        for parent in [cursor, *cursor.parents]:
            if (parent / "edge_agent.yaml").exists():
                return parent
            if (parent / "core" / "src").exists():
                return parent
            if (parent / "apps").exists() and (parent / "src").exists():
                return parent
        return cursor

    def get_app_root() -> Path:
        return _find_repo_root(Path(__file__).resolve())


def _lock_path() -> Path:
    root = get_app_root()
    lock_dir = root / "artifacts" / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    return lock_dir / "embeddings.lock"


def _try_lock(fp) -> bool:
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except Exception:
        return False


def _unlock(fp) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fp.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
    except Exception:
        pass


@contextmanager
def emb_global_lock(timeout_s: float = 15.0, poll_s: float = 0.1) -> Iterator[bool]:
    path = _lock_path()
    start = time.time()
    fp = path.open("a+b")
    locked = False
    try:
        while True:
            locked = _try_lock(fp)
            if locked:
                break
            if timeout_s <= 0 or (time.time() - start) >= timeout_s:
                break
            time.sleep(poll_s)
        yield locked
    finally:
        if locked:
            _unlock(fp)
        try:
            fp.close()
        except Exception:
            pass
