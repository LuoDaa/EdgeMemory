from __future__ import annotations

import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

# =========================
# Paths / knobs
# =========================
KUZU_DB_PATH = Path(os.getenv("KUZU_PATH", "artifacts/kuzu_memory.db"))

# 你原来的 KUZU_SNAPSHOT_PATH 我这里保留含义：
# - 如果 DB 是“文件”，它就是快照文件路径
# - 如果 DB 是“目录”，它就是快照根目录（root），里面会存 versions + CURRENT 指针
KUZU_SNAPSHOT_PATH = Path(os.getenv("KUZU_SNAPSHOT_PATH", str(KUZU_DB_PATH.with_name("kuzu_memory_view.db"))))

KUZU_SNAPSHOT_DISABLE = os.getenv("KUZU_SNAPSHOT_DISABLE", "false").lower() in {"1", "true", "yes", "on"}

KUZU_SNAPSHOT_MIN_INTERVAL = float(os.getenv("KUZU_SNAPSHOT_MIN_INTERVAL", "10") or 10)
KUZU_SNAPSHOT_MAX_INTERVAL = float(os.getenv("KUZU_SNAPSHOT_MAX_INTERVAL", "60") or 60)
KUZU_SNAPSHOT_MIN_WRITES = int(os.getenv("KUZU_SNAPSHOT_MIN_WRITES", "5") or 5)
KUZU_SNAPSHOT_LOCK_TIMEOUT = float(os.getenv("KUZU_SNAPSHOT_LOCK_TIMEOUT", "4") or 4)

# file 模式下的 chunk copy size（你原来有）
KUZU_SNAPSHOT_COPY_CHUNK = int(os.getenv("KUZU_SNAPSHOT_COPY_CHUNK", str(1024 * 1024)) or 1024 * 1024)

# dir 模式：最多保留多少份历史快照（避免 Windows 删除失败/句柄占用导致清理失败）
# dir mode: keep recent snapshots (avoid Windows delete failures)
KUZU_SNAPSHOT_KEEP = int(os.getenv("KUZU_SNAPSHOT_KEEP", "3") or 3)
# file mode: use versioned snapshots + pointer to avoid replace failures
KUZU_SNAPSHOT_FILE_UNIQUE = os.getenv("KUZU_SNAPSHOT_FILE_UNIQUE", "true").lower() in {"1", "true", "yes", "on"}
KUZU_SNAPSHOT_FILE_POINTER = Path(
    os.getenv(
        "KUZU_SNAPSHOT_FILE_POINTER",
        str(KUZU_SNAPSHOT_PATH.with_suffix(KUZU_SNAPSHOT_PATH.suffix + ".latest")),
    )
)


# =========================
# Internals
# =========================
_SNAPSHOT_LOCK = threading.Lock()
_SNAPSHOT_RUNNING = False
_SNAPSHOT_PENDING = False
_PENDING_LOCK = threading.Lock()
_PENDING_SCHEDULED = False
_LAST_SNAPSHOT_TS = 0.0
_DIRTY_WRITES = 0
_LAST_READ_SNAPSHOT: Optional[Path] = None



def _is_dir_db(path: Path) -> bool:
    try:
        return path.exists() and path.is_dir()
    except Exception:
        return False


def _is_file_db(path: Path) -> bool:
    try:
        return path.exists() and path.is_file()
    except Exception:
        return False


def _db_mode() -> str:
    # 推断：存在且是目录 => dir；存在且是文件 => file；不存在时先按“目录型”处理也更接近 Kùzu 真实形态
    if _is_dir_db(KUZU_DB_PATH):
        return "dir"
    if _is_file_db(KUZU_DB_PATH):
        return "file"
    # 默认按 dir（kuzu 通常是 directory）
    return "dir"


def _snapshot_root_dir() -> Path:
    # dir 模式：KUZU_SNAPSHOT_PATH 作为 root 目录使用
    return KUZU_SNAPSHOT_PATH


def _snapshot_versions_dir() -> Path:
    return _snapshot_root_dir() / "versions"


def _snapshot_current_ptr() -> Path:
    return _snapshot_root_dir() / "CURRENT"


def _snapshot_lock_path() -> Path:
    # 快照全局锁（在 root 下）
    return _snapshot_root_dir() / ".snapshot.lock"


def _ready_marker(path: Path) -> Path:
    return path / "READY"


def _acquire_snapshot_lock(lock_path: Path, timeout_s: float) -> Optional[int]:
    deadline = time.time() + max(0.0, timeout_s)
    while True:
        try:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
            os.write(fd, str(os.getpid()).encode("utf-8"))
            return fd
        except FileExistsError:
            if time.time() >= deadline:
                return None
            time.sleep(0.2)
        except Exception:
            return None


def _release_snapshot_lock(fd: Optional[int], lock_path: Path) -> None:
    if fd is None:
        return
    try:
        os.close(fd)
    except Exception:
        pass
    try:
        lock_path.unlink()
    except Exception:
        pass


def _apply_snapshot_success(dirty_before: int) -> None:
    with _SNAPSHOT_LOCK:
        global _LAST_SNAPSHOT_TS, _DIRTY_WRITES
        _LAST_SNAPSHOT_TS = time.time()
        if dirty_before <= 0:
            return
        if _DIRTY_WRITES <= dirty_before:
            _DIRTY_WRITES = 0
        else:
            _DIRTY_WRITES -= dirty_before


def _schedule_pending_snapshot(*, reason: str) -> None:
    delay = max(0.0, float(KUZU_SNAPSHOT_MIN_INTERVAL or 0))

    def _delayed() -> None:
        if delay > 0:
            time.sleep(delay)
        with _SNAPSHOT_LOCK:
            should_run = (not _SNAPSHOT_RUNNING) and (_DIRTY_WRITES > 0)
        with _PENDING_LOCK:
            global _PENDING_SCHEDULED
            _PENDING_SCHEDULED = False
        if not should_run:
            return
        schedule_kuzu_snapshot(reason=reason, force=True)

    with _PENDING_LOCK:
        global _PENDING_SCHEDULED
        if _PENDING_SCHEDULED:
            return
        _PENDING_SCHEDULED = True
    t = threading.Thread(target=_delayed, daemon=True, name="kuzu_snapshot_pending")
    t.start()


def _read_lock_pid(db_path: Path) -> int:
    # 你原来用 db_path + ".lock" 读取 pid；保留兼容
    lock_path = Path(str(db_path) + ".lock")
    try:
        raw = lock_path.read_text(encoding="utf-8").strip()
        return int(raw) if raw.isdigit() else 0
    except Exception:
        return 0

def _is_db_locked(db_path: Path) -> bool:
    lock_path = Path(str(db_path) + ".lock")
    if not lock_path.exists():
        return False
    pid = _read_lock_pid(db_path)
    if pid and pid != os.getpid():
        return True
    if not pid:
        return True
    return False


def _file_pointer_path() -> Path:
    return KUZU_SNAPSHOT_FILE_POINTER


def _write_file_ptr(version_path: Path) -> None:
    ptr = _file_pointer_path()
    ptr.parent.mkdir(parents=True, exist_ok=True)
    tmp = ptr.with_suffix(".tmp")
    tmp.write_text(str(version_path), encoding="utf-8")
    os.replace(tmp, ptr)


def _read_file_ptr() -> Path | None:
    ptr = _file_pointer_path()
    try:
        raw = ptr.read_text(encoding="utf-8").strip()
        if not raw:
            return None
        return Path(raw)
    except Exception:
        return None


def _prune_file_versions() -> None:
    keep = max(1, int(KUZU_SNAPSHOT_KEEP))
    if keep <= 0:
        return
    stem = KUZU_SNAPSHOT_PATH.stem
    suffix = KUZU_SNAPSHOT_PATH.suffix
    try:
        paths = sorted(
            KUZU_SNAPSHOT_PATH.parent.glob(f"{stem}_*{suffix}"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    except Exception:
        return
    for p in paths[keep:]:
        try:
            p.unlink()
        except Exception:
            pass


def _should_snapshot(now: float, *, force: bool) -> bool:
    if force:
        return True
    if _DIRTY_WRITES <= 0:
        return False
    if KUZU_SNAPSHOT_MIN_INTERVAL > 0 and (now - _LAST_SNAPSHOT_TS) < KUZU_SNAPSHOT_MIN_INTERVAL:
        return False
    if _DIRTY_WRITES >= max(1, KUZU_SNAPSHOT_MIN_WRITES):
        return True
    if KUZU_SNAPSHOT_MAX_INTERVAL > 0 and (now - _LAST_SNAPSHOT_TS) >= KUZU_SNAPSHOT_MAX_INTERVAL:
        return True
    return False


def mark_kuzu_dirty(write_count: int = 1, *, reason: str = "") -> None:
    """
    写侧（包括 delete / update）提交后调用：
    - 增加 dirty 计数
    - 触发后台快照更新（节流）
    """
    if KUZU_SNAPSHOT_DISABLE:
        return
    delta = max(1, int(write_count or 1))
    with _SNAPSHOT_LOCK:
        global _DIRTY_WRITES
        _DIRTY_WRITES += delta
    schedule_kuzu_snapshot(reason=reason)


def schedule_kuzu_snapshot(*, reason: str = "", force: bool = False) -> None:
    if KUZU_SNAPSHOT_DISABLE:
        return
    with _SNAPSHOT_LOCK:
        global _SNAPSHOT_RUNNING, _SNAPSHOT_PENDING
        now = time.time()
        if _SNAPSHOT_RUNNING:
            _SNAPSHOT_PENDING = True
            return
        if not _should_snapshot(now, force=force):
            return
        _SNAPSHOT_RUNNING = True

    t = threading.Thread(
        target=_snapshot_worker,
        kwargs={"force": force, "reason": reason},
        daemon=True,
        name="kuzu_snapshot",
    )
    t.start()


def _snapshot_worker(*, force: bool, reason: str) -> None:
    try:
        maybe_update_kuzu_snapshot(force=force, reason=reason)
    finally:
        with _SNAPSHOT_LOCK:
            global _SNAPSHOT_RUNNING, _SNAPSHOT_PENDING
            _SNAPSHOT_RUNNING = False
            pending = _SNAPSHOT_PENDING or _DIRTY_WRITES > 0
            _SNAPSHOT_PENDING = False
        if pending:
            _schedule_pending_snapshot(reason="pending")


def _write_current_ptr(version_path: Path) -> None:
    ptr = _snapshot_current_ptr()
    ptr.parent.mkdir(parents=True, exist_ok=True)
    tmp = ptr.with_suffix(".tmp")
    tmp.write_text(str(version_path), encoding="utf-8")
    os.replace(tmp, ptr)


def _read_current_ptr() -> Optional[Path]:
    ptr = _snapshot_current_ptr()
    try:
        raw = ptr.read_text(encoding="utf-8").strip()
        if not raw:
            return None
        p = Path(raw)
        return p
    except Exception:
        return None


def _prune_old_versions() -> None:
    keep = max(1, int(KUZU_SNAPSHOT_KEEP))
    vdir = _snapshot_versions_dir()
    try:
        if not vdir.exists():
            return
        versions = [p for p in vdir.iterdir() if p.is_dir()]
        # 只保留 READY 的
        ready_versions = []
        for p in versions:
            if _ready_marker(p).exists():
                ready_versions.append(p)
        ready_versions.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        survivors = set(ready_versions[:keep])
        for p in ready_versions[keep:]:
            # Windows 上可能删不掉（句柄占用），失败就算了，下次再清
            if p in survivors:
                continue
            try:
                shutil.rmtree(p, ignore_errors=False)
            except Exception:
                pass
    except Exception:
        return


def _copy_dir_snapshot(src_dir: Path, *, reason: str = "", dirty_before: int = 0) -> Optional[Path]:
    """
    dir 模式：
    - 拷贝整个数据库目录到 versions/<uuid>/
    - 写 READY 标记
    - 原子更新 CURRENT 指针（只切换指针，不删除旧版本）
    """
    root = _snapshot_root_dir()
    vdir = _snapshot_versions_dir()
    root.mkdir(parents=True, exist_ok=True)
    vdir.mkdir(parents=True, exist_ok=True)

    version = vdir / f"view.{int(time.time())}.{uuid.uuid4().hex}"
    tmp = vdir / f".tmp.{uuid.uuid4().hex}"

    try:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        # copytree: dirs_exist_ok=False 保证不覆盖
        shutil.copytree(src_dir, tmp, dirs_exist_ok=False)
        # READY 标记：防止读到半截
        _ready_marker(tmp).write_text(f"ready_ts={time.time()}\n", encoding="utf-8")

        # rename tmp -> version（同目录下 rename 通常更稳定）
        tmp.rename(version)

        # 原子切换 CURRENT
        _write_current_ptr(version)

        # 更新计数/时间戳
        _apply_snapshot_success(dirty_before)

        _prune_old_versions()

        if reason:
            print(f"[auto_task] kuzu snapshot updated ({reason}) -> {version}")
        return version
    except Exception as exc:
        try:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
        except Exception:
            pass
        print(f"[auto_task] kuzu snapshot error(dir): {exc}")
        return None


def _copy_file_snapshot(src_file: Path, *, reason: str = "", dirty_before: int = 0) -> Optional[Path]:
    """
    file mode: versioned snapshots + pointer file to avoid Windows replace failures.
    """
    snapshot_file = KUZU_SNAPSHOT_PATH
    snapshot_file.parent.mkdir(parents=True, exist_ok=True)

    if not KUZU_SNAPSHOT_FILE_UNIQUE:
        tmp_path = snapshot_file.with_suffix(snapshot_file.suffix + f".tmp.{uuid.uuid4().hex}")
        try:
            if tmp_path.exists():
                tmp_path.unlink()
            with open(src_file, "rb") as src, open(tmp_path, "wb") as dst:
                shutil.copyfileobj(src, dst, length=KUZU_SNAPSHOT_COPY_CHUNK)
            os.replace(tmp_path, snapshot_file)
            _apply_snapshot_success(dirty_before)
            if reason:
                print(f"[auto_task] kuzu snapshot updated ({reason}) -> {snapshot_file}")
            return snapshot_file
        except Exception as exc:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except Exception:
                pass
            if not isinstance(exc, PermissionError):
                print(f"[auto_task] kuzu snapshot error(file): {exc}")
            return None

    version = snapshot_file.with_name(
        f"{snapshot_file.stem}_{int(time.time())}_{os.getpid()}_{uuid.uuid4().hex[:6]}{snapshot_file.suffix}"
    )
    tmp_path = version.with_suffix(version.suffix + f".tmp.{uuid.uuid4().hex}")
    try:
        if tmp_path.exists():
            tmp_path.unlink()
        with open(src_file, "rb") as src, open(tmp_path, "wb") as dst:
            shutil.copyfileobj(src, dst, length=KUZU_SNAPSHOT_COPY_CHUNK)
        os.replace(tmp_path, version)
        _write_file_ptr(version)
        _prune_file_versions()
        _apply_snapshot_success(dirty_before)
        if reason:
            print(f"[auto_task] kuzu snapshot updated ({reason}) -> {version}")
        return version
    except Exception as exc:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass
        if not isinstance(exc, PermissionError):
            print(f"[auto_task] kuzu snapshot error(file): {exc}")
        return None
def maybe_update_kuzu_snapshot(*, force: bool = False, reason: str = "") -> Optional[Path]:
    """
    触发一次快照生成：
    - 如果 KUZU_DB_PATH 是目录：生成版本化快照并切 CURRENT
    - 如果 KUZU_DB_PATH 是文件：生成单文件快照
    """
    if KUZU_SNAPSHOT_DISABLE:
        return None

    mode = _db_mode()
    src_path = KUZU_DB_PATH

    if not src_path.exists():
        return None

    # 你原来的“跨进程锁 owner 检查”保留：若发现 lock pid 不是自己且不 force，则跳过
    if _is_db_locked(src_path) and not force:
        return None

    # 快照全局互斥锁：避免多个线程同时拷贝
    lock_fd = _acquire_snapshot_lock(_snapshot_lock_path() if mode == "dir" else KUZU_SNAPSHOT_PATH.with_suffix(KUZU_SNAPSHOT_PATH.suffix + ".lock"),
                                     KUZU_SNAPSHOT_LOCK_TIMEOUT)
    if lock_fd is None:
        return None

    with _SNAPSHOT_LOCK:
        dirty_before = _DIRTY_WRITES

    try:
        if mode == "dir":
            if not src_path.is_dir():
                # 防御：推断为 dir 但实际不是，回退 file
                return _copy_file_snapshot(src_path, reason=reason, dirty_before=dirty_before)
            return _copy_dir_snapshot(src_path, reason=reason, dirty_before=dirty_before)
        else:
            if not src_path.is_file():
                # 防御：推断为 file 但实际不是，回退 dir
                return _copy_dir_snapshot(src_path, reason=reason, dirty_before=dirty_before)
            return _copy_file_snapshot(src_path, reason=reason, dirty_before=dirty_before)
    finally:
        _release_snapshot_lock(lock_fd, _snapshot_lock_path() if mode == "dir" else KUZU_SNAPSHOT_PATH.with_suffix(KUZU_SNAPSHOT_PATH.suffix + ".lock"))


def get_kuzu_snapshot_path(*, require_fresh: bool = False) -> Optional[Path]:
    """
    返回“读库应该打开的快照路径”：
    - dir 模式：返回 CURRENT 指向的版本目录（必须 READY）
    - file 模式：返回快照文件路径
    """
    if KUZU_SNAPSHOT_DISABLE:
        return None

    mode = _db_mode()

    if mode == "dir":
        cur = _read_current_ptr()
        if cur and cur.exists() and _ready_marker(cur).exists():
            if require_fresh and KUZU_SNAPSHOT_MAX_INTERVAL > 0:
                try:
                    age = time.time() - cur.stat().st_mtime
                    if age >= KUZU_SNAPSHOT_MAX_INTERVAL:
                        schedule_kuzu_snapshot(reason="stale", force=False)
                except Exception:
                    pass
            return cur

        # 没有 CURRENT 或不 READY：强制 init 一次
        maybe_update_kuzu_snapshot(force=True, reason="init")
        cur = _read_current_ptr()
        if cur and cur.exists() and _ready_marker(cur).exists():
            return cur
        return None

    # file mode
    path = _read_file_ptr() if KUZU_SNAPSHOT_FILE_UNIQUE else KUZU_SNAPSHOT_PATH
    if path and path.exists() and path.stat().st_size > 0:
        if require_fresh and KUZU_SNAPSHOT_MAX_INTERVAL > 0:
            try:
                age = time.time() - path.stat().st_mtime
                if age >= KUZU_SNAPSHOT_MAX_INTERVAL:
                    schedule_kuzu_snapshot(reason="stale", force=False)
            except Exception:
                pass
        return path

    maybe_update_kuzu_snapshot(force=True, reason="init")
    path = _read_file_ptr() if KUZU_SNAPSHOT_FILE_UNIQUE else KUZU_SNAPSHOT_PATH
    if path and path.exists() and path.stat().st_size > 0:
        return path
    return None

def get_kuzu_read_store():
    """
    读侧入口：优先打开快照（read_only=True）。
    如果快照不可用，最后才回退主库路径（注意：如果你要严格避免锁，建议把这条回退关掉）。
    """
    try:
        from src.memory.kuzu_memory import drop_kuzu_store, get_kuzu_store
    except Exception:
        return None

    snap = get_kuzu_snapshot_path(require_fresh=False)
    if snap is not None:
        try:
            global _LAST_READ_SNAPSHOT
            if _LAST_READ_SNAPSHOT is not None and snap != _LAST_READ_SNAPSHOT:
                drop_kuzu_store(str(_LAST_READ_SNAPSHOT), read_only=True)
            _LAST_READ_SNAPSHOT = snap
            return get_kuzu_store(str(snap), read_only=True)
        except Exception:
            pass

    # 回退：主库（如果你遇到锁问题，可以改成 return None）
    try:
        return get_kuzu_store(str(KUZU_DB_PATH))
    except Exception:
        return None
