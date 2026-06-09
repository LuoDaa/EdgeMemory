from __future__ import annotations

import argparse
import atexit
import json
import os
import socket
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlparse

import importlib.util
import yaml

try:
    from src.utils.app_paths import get_app_root, get_memory_proc_root, get_src_root
except Exception:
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

    def get_src_root(root: Path) -> Path:
        if (root / "core" / "src").exists():
            return root / "core"
        if (root / "src").exists():
            return root
        return root

    def get_memory_proc_root(root: Path) -> Path:
        preferred = root / "pipelines" / "memory_dataprocess(7)"
        if preferred.exists():
            return preferred
        fallback = root / "memory_dataprocess(7)"
        if fallback.exists():
            return fallback
        preferred = root / "pipelines" / "memory_dataprocess(6)" / "memory_dataprocess(5)"
        if preferred.exists():
            return preferred
        fallback = root / "memory_dataprocess(6)" / "memory_dataprocess(5)"
        if fallback.exists():
            return fallback
        preferred = root / "pipelines" / "memory_dataprocess(4)"
        if preferred.exists():
            return preferred
        return root / "memory_dataprocess(4)"

PROJECT_ROOT = get_app_root()
SRC_ROOT = get_src_root(PROJECT_ROOT)
for p in (PROJECT_ROOT, SRC_ROOT):
    if str(p) not in sys.path:
        sys.path.append(str(p))

from src.finetune.job_store import JobStore
from src.utils.resource_guard import load_settings, resources_ok
from src.utils.subprocess_utils import popen_hidden, run_hidden
MEMORY_ROOT = get_memory_proc_root(PROJECT_ROOT)
LANGEXTRACT_ROOT = MEMORY_ROOT / "langextract"
if LANGEXTRACT_ROOT.exists() and str(LANGEXTRACT_ROOT) not in sys.path:
    sys.path.append(str(LANGEXTRACT_ROOT))
CONFIG_PATH = MEMORY_ROOT / "configs" / "configs.yaml"
RABBIT_PATH = MEMORY_ROOT / "configs" / "Rabbitmq.yaml"
USER_PATH = MEMORY_ROOT / "configs" / "user.yaml"

DEFAULT_JOB_DB = PROJECT_ROOT / "data" / "finetune_jobs.sqlite"
DEFAULT_LOCK_PATH = PROJECT_ROOT / "data" / "finetune_worker.lock"
DEFAULT_GGUF_DIR = PROJECT_ROOT / "tools" / "mount_lora" / "lora_GGUF"
DEFAULT_ACTIVE_FILE = PROJECT_ROOT / "tools" / "mount_lora" / "active_lora.txt"
DEFAULT_START_SCRIPT = PROJECT_ROOT / "scripts" / "start_llama_and_server.ps1"
RUNS_ROOT = PROJECT_ROOT / "data" / "finetune_runs"
GGUF_MIN_BYTES = int(os.getenv("FINETUNE_GGUF_MIN_BYTES", str(1024 * 1024)))

if not DEFAULT_GGUF_DIR.exists():
    DEFAULT_GGUF_DIR = PROJECT_ROOT / "mount_lora" / "lora_GGUF"
if not DEFAULT_ACTIVE_FILE.exists():
    DEFAULT_ACTIVE_FILE = PROJECT_ROOT / "mount_lora" / "active_lora.txt"
if not DEFAULT_START_SCRIPT.exists():
    DEFAULT_START_SCRIPT = PROJECT_ROOT / "start_llama_and_server.ps1"

_UPLOAD_MODULE = None
_LOCK_PATH: Optional[Path] = None


def _load_yaml(path: Path) -> dict:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except Exception:
        return ""


def _read_stage(run_dir: Path) -> Dict[str, Any]:
    stage_path = run_dir / "stage.json"
    if not stage_path.exists():
        return {}
    try:
        return json.loads(stage_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_stage(run_dir: Path, stage: str, extra: Optional[Dict[str, Any]] = None) -> None:
    payload: Dict[str, Any] = {"stage": stage, "updated_at": time.time()}
    if extra:
        payload.update(extra)
    _atomic_write_text(run_dir / "stage.json", json.dumps(payload, ensure_ascii=True))


@contextmanager
def _chdir(path: Path):
    prev = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _acquire_lock(lock_path: Path) -> None:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(f"{os.getpid()}:{int(time.time())}")
            return
        except FileExistsError:
            try:
                existing = _read_text(lock_path)
                parts = existing.split(":", 1)
                existing_pid = int(parts[0]) if parts and parts[0].isdigit() else 0
            except Exception:
                existing_pid = 0
            if not _pid_alive(existing_pid):
                try:
                    lock_path.unlink()
                except Exception:
                    pass
                continue
            raise RuntimeError(f"lock already held by pid {existing_pid}")
    raise RuntimeError("failed to acquire lock")


def _release_lock() -> None:
    if _LOCK_PATH and _LOCK_PATH.exists():
        try:
            _LOCK_PATH.unlink()
        except Exception:
            pass


def _handle_signal(_sig, _frame) -> None:
    _release_lock()
    raise SystemExit(0)


def _infer_local_ip(target_host: str, target_port: int = 80) -> str:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect((target_host, target_port))
        ip = sock.getsockname()[0]
        sock.close()
        return ip
    except Exception:
        return "127.0.0.1"


def _build_callback_url(upload_url: str | None, callback_host: str | None, callback_port: int | None) -> str | None:
    host = (callback_host or "").strip()
    port = int(callback_port or 9999)
    if not host or host.lower() in {"auto", "0.0.0.0", "localhost", "127.0.0.1"}:
        target_host = ""
        target_port = 80
        if upload_url:
            try:
                parsed = urlparse(upload_url)
                target_host = parsed.hostname or ""
                target_port = parsed.port or (443 if parsed.scheme == "https" else 80)
            except Exception:
                target_host = ""
        if not target_host:
            target_host = "8.8.8.8"
            target_port = 80
        host = _infer_local_ip(target_host, target_port)
    if not host:
        return None
    return f"http://{host}:{port}/callback"


def _get_upload_module():
    global _UPLOAD_MODULE
    if _UPLOAD_MODULE is not None:
        return _UPLOAD_MODULE
    module_path = MEMORY_ROOT / "task" / "upload.py"
    if not module_path.exists():
        raise FileNotFoundError(f"upload module not found: {module_path}")
    spec = importlib.util.spec_from_file_location("finetune_upload", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load upload module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["finetune_upload"] = module
    spec.loader.exec_module(module)
    module.PROJECT_ROOT = PROJECT_ROOT
    module.MOUNT_LORA_ROOT = PROJECT_ROOT / "tools" / "mount_lora"
    _UPLOAD_MODULE = module
    return module


def _build_strategy(payload: Dict[str, Any]) -> Any:
    cfg = _load_yaml(CONFIG_PATH)
    rb = _load_yaml(RABBIT_PATH)
    save_path = cfg.get("save_path")
    app_name = cfg.get("app_name")
    train_rel = cfg.get("train_data")
    model_rel = cfg.get("model_save")
    if not (save_path and app_name and train_rel and model_rel):
        raise RuntimeError("missing configs.yaml values for save_path/app_name/train_data/model_save")
    monitor_dir = Path(payload.get("train_dir") or (Path(save_path) / app_name / train_rel))
    weights_save_path = Path(save_path) / app_name / model_rel

    upload_url = rb.get("API_BASE")
    rabbit_url = rb.get("Rabbitmq")
    callback_host = rb.get("CALLBACK_HOST")
    callback_port = rb.get("CALLBACK_PORT")
    if not (upload_url and rabbit_url):
        raise RuntimeError("missing Rabbitmq.yaml values for API_BASE/Rabbitmq")
    callback_url = _build_callback_url(upload_url, callback_host, callback_port)
    if not callback_url:
        raise RuntimeError("missing callback_url for finetune")

    size_threshold_mb = float(os.getenv("FINETUNE_MIN_MB", "0.01"))
    retention_days = float(os.getenv("FINETUNE_MIN_DAYS", "1"))
    access_token = rb.get("access_token") or None

    upload_module = _get_upload_module()
    if hasattr(upload_module, "training_completed_event"):
        upload_module.training_completed_event.clear()
    if hasattr(upload_module, "download_info"):
        upload_module.download_info.clear()

    with _chdir(MEMORY_ROOT):
        strategy = upload_module.FileUploadStrategy_Train(
            monitor_directory=str(monitor_dir),
            size_threshold_mb=size_threshold_mb,
            retention_days=retention_days,
            upload_url=upload_url,
            rabbit_url=rabbit_url,
            callback_url=callback_url,
            auth_token=access_token,
            weights_save_path=str(weights_save_path),
            prot=int(callback_port or 9999),
        )
    strategy.rabbit_config = str(RABBIT_PATH)
    strategy.user_config = str(USER_PATH)
    return strategy


def _find_latest_gguf(gguf_dir: Path, since_ts: float) -> Optional[Path]:
    if not gguf_dir.exists():
        return None
    candidates = []
    cutoff = since_ts - 5
    for item in gguf_dir.glob("*.gguf"):
        try:
            if item.stat().st_mtime >= cutoff:
                candidates.append(item)
        except Exception:
            continue
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _validate_gguf(path: Path, min_bytes: int) -> bool:
    try:
        if not path.exists():
            return False
        if path.stat().st_size < min_bytes:
            return False
        with open(path, "rb") as fh:
            magic = fh.read(4)
        return magic == b"GGUF"
    except Exception:
        return False


def _read_active_lora(active_file: Path) -> str:
    if not active_file.exists():
        return ""
    return _read_text(active_file)


def _resolve_active_lora_path(raw: str) -> Optional[Path]:
    if not raw:
        return None
    path = Path(raw)
    if path.is_absolute():
        return path
    for base in (PROJECT_ROOT, PROJECT_ROOT / "_internal"):
        candidate = base / path
        if candidate.exists():
            return candidate
    return path


def _activate_gguf(gguf_path: Path, active_file: Path) -> bool:
    active_file.parent.mkdir(parents=True, exist_ok=True)
    # If user explicitly disabled LoRA (active_lora.txt exists but is empty),
    # do not auto-activate newly downloaded GGUF unless override is disabled.
    if _parse_bool(os.getenv("FINETUNE_RESPECT_LORA_DISABLE", "true"), default=True):
        try:
            if active_file.exists() and not active_file.read_text(encoding="utf-8").strip():
                print("[finetune_worker] LoRA disabled by user; skip auto activation")
                return False
        except Exception:
            pass
    current = _read_active_lora(active_file)
    current_path = _resolve_active_lora_path(current) if current else None
    try:
        if current_path and current_path.resolve() == gguf_path.resolve():
            print(f"[finetune_worker] active LoRA unchanged: {gguf_path}")
            return False
    except Exception:
        pass
    target = str(gguf_path)
    if current == target or (current_path and current_path.name == gguf_path.name):
        print(f"[finetune_worker] active LoRA unchanged: {gguf_path}")
        return False
    try:
        target = str(gguf_path.resolve().relative_to(PROJECT_ROOT))
    except Exception:
        pass
    _atomic_write_text(active_file, target)
    print(f"[finetune_worker] active LoRA -> {gguf_path}")
    return True


def _kill_ports(ports: list[int]) -> None:
    if not ports:
        return
    if os.name != "nt":
        return
    try:
        result = run_hidden(
            ["netstat", "-ano", "-p", "tcp"],
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        return
    pids = set()
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line.startswith("TCP"):
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        local = parts[1]
        state = parts[3]
        pid = parts[4]
        if state.upper() != "LISTENING":
            continue
        port_str = local.rsplit(":", 1)[-1]
        try:
            port = int(port_str)
        except ValueError:
            continue
        if port in ports:
            try:
                pids.add(int(pid))
            except ValueError:
                continue
    for pid in sorted(pids):
        run_hidden(["taskkill", "/PID", str(pid), "/F"], check=False)


def _restart_local_llm() -> None:
    if not _parse_bool(os.getenv("FINETUNE_RESTART", "true"), default=True):
        return
    ports_env = os.getenv("FINETUNE_RESTART_PORTS", "8080,8081,8003")
    ports = []
    for p in ports_env.split(","):
        p = p.strip()
        if not p:
            continue
        try:
            ports.append(int(p))
        except ValueError:
            continue
    _kill_ports(ports)
    time.sleep(2)
    restart_cmd = os.getenv("FINETUNE_RESTART_CMD") or os.getenv("LLAMA_RESTART_CMD")
    if restart_cmd:
        proc = popen_hidden(restart_cmd, shell=True, cwd=str(PROJECT_ROOT))
        print(f"[finetune_worker] restart command launched (pid={proc.pid})")
        return
    if DEFAULT_START_SCRIPT.exists():
        proc = popen_hidden(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(DEFAULT_START_SCRIPT)],
            cwd=str(PROJECT_ROOT),
        )
        print(f"[finetune_worker] restart script launched (pid={proc.pid})")


def _run_job(payload: Dict[str, Any]) -> Optional[Path]:
    start_ts = time.time()
    strategy = _build_strategy(payload)
    job_id = payload.get("job_id") or f"job-{int(time.time())}"
    out_dir = payload.get("out_dir") or str(RUNS_ROOT / job_id)
    resume = payload.get("resume")
    stage = payload.get("stage") or "all"
    ok = strategy.execute_upload_strategy(
        job_id=job_id,
        out_dir=out_dir,
        resume=_parse_bool(str(resume)) if resume is not None else True,
        stage=stage,
    )
    if not ok:
        return None
    run_state_path = Path(out_dir) / "run_state.json"
    if run_state_path.exists():
        try:
            state = json.loads(run_state_path.read_text(encoding="utf-8"))
            gguf_path = state.get("gguf_path")
            if gguf_path and _validate_gguf(Path(gguf_path), GGUF_MIN_BYTES):
                return Path(gguf_path)
        except Exception:
            pass
    gguf_dir = Path(os.getenv("FINETUNE_GGUF_DIR", str(DEFAULT_GGUF_DIR)))
    gguf_path = _find_latest_gguf(gguf_dir, start_ts)
    if not gguf_path:
        return None
    if not _validate_gguf(gguf_path, GGUF_MIN_BYTES):
        return None
    return gguf_path


def _heartbeat(store: JobStore, job_id: str, stop_event: threading.Event, interval: int) -> None:
    while not stop_event.wait(interval):
        try:
            store.touch(job_id)
        except Exception:
            pass


def _retry_delay(attempt: int) -> int:
    base = int(os.getenv("FINETUNE_RETRY_BASE_SECONDS", "30"))
    max_delay = int(os.getenv("FINETUNE_RETRY_MAX_SECONDS", "900"))
    power = max(0, attempt - 1)
    return min(max_delay, base * (2**power))


def _is_retryable_error(error: str) -> bool:
    lowered = (error or "").lower()
    non_retry_tokens = [
        "missing config",
        "upload module not found",
        "convert script not found",
        "base_model is required",
        "no such file",
    ]
    return not any(token in lowered for token in non_retry_tokens)


def _build_backoff_steps(poll_seconds: int) -> list[int]:
    base = max(1, poll_seconds)
    steps = [base, 5, 10, 30]
    out: list[int] = []
    for step in steps:
        if not out or step > out[-1]:
            out.append(step)
    return out


def run_worker(
    db_path: str,
    poll_seconds: int,
    once: bool = False,
    idle_exit: int = 0,
    dry_run: bool = False,
) -> None:
    store = JobStore(db_path)
    resource_cfg = load_settings("FINETUNE", default_sleep=max(1, poll_seconds))
    last_resource_log = 0.0
    stale_seconds = int(os.getenv("FINETUNE_STALE_SECONDS", "3600"))
    recovered = store.recover_stale_running(stale_seconds)
    if recovered:
        print(f"[finetune_worker] recovered {recovered} stale jobs")

    idle = 0
    backoff_steps = _build_backoff_steps(poll_seconds)
    backoff_idx = 0
    while True:
        if not resources_ok(resource_cfg["cpu_max"], resource_cfg["gpu_max"], resource_cfg["guard"]):
            now = time.time()
            if now - last_resource_log > 30:
                print("[finetune_worker] resources busy, waiting...")
                last_resource_log = now
            time.sleep(resource_cfg["sleep"])
            continue
        job = store.claim_next_job()
        if not job:
            if once:
                break
            sleep_for = backoff_steps[min(backoff_idx, len(backoff_steps) - 1)]
            time.sleep(sleep_for)
            idle += sleep_for
            if backoff_idx < len(backoff_steps) - 1:
                backoff_idx += 1
            if idle_exit and idle >= idle_exit:
                print(f"[finetune_worker] idle for {idle}s, auto exit.")
                break
            if stale_seconds > 0:
                store.recover_stale_running(stale_seconds)
            continue

        backoff_idx = 0
        idle = 0
        job_id = job["job_id"]
        payload = job.get("payload") or {}
        attempts = int(job.get("attempts") or 0)
        max_attempts = int(job.get("max_attempts") or int(os.getenv("FINETUNE_MAX_ATTEMPTS", "3")))
        out_dir = payload.get("out_dir") or str(RUNS_ROOT / job_id)
        payload["out_dir"] = out_dir
        run_dir = Path(out_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        stage = _read_stage(run_dir)
        active_file = Path(os.getenv("ACTIVE_LORA_FILE", str(DEFAULT_ACTIVE_FILE)))

        stop_event = threading.Event()
        heartbeat_interval = int(os.getenv("FINETUNE_HEARTBEAT_SECONDS", "30"))
        hb_thread = threading.Thread(
            target=_heartbeat,
            args=(store, job_id, stop_event, heartbeat_interval),
            daemon=True,
        )
        hb_thread.start()
        try:
            if stage.get("stage") in {"converted", "activated"}:
                gguf_path_str = stage.get("gguf_path") or ""
                gguf_path = Path(gguf_path_str) if gguf_path_str else None
                if gguf_path and _validate_gguf(gguf_path, GGUF_MIN_BYTES):
                    changed = _activate_gguf(gguf_path, active_file)
                    if changed:
                        _restart_local_llm()
                    _write_stage(
                        run_dir,
                        "activated",
                        {"job_id": job_id, "gguf_path": str(gguf_path), "resumed": True},
                    )
                    store.update_status(job_id, "done")
                    print(f"[finetune_worker] job {job_id} resumed from stage")
                    if once:
                        break
                    continue

            if dry_run or _parse_bool(os.getenv("FINETUNE_DRY_RUN")):
                _write_stage(run_dir, "dry_run", {"job_id": job_id, "attempts": attempts})
                store.update_status(job_id, "done")
                print(f"[finetune_worker] job {job_id} dry-run done")
                if once:
                    break
                continue

            _write_stage(run_dir, "running", {"job_id": job_id, "attempts": attempts})
            print(f"[finetune_worker] running job {job_id}")
            gguf_path = _run_job(payload)
            if not gguf_path:
                raise RuntimeError("finetune returned no gguf")
            _write_stage(run_dir, "converted", {"job_id": job_id, "gguf_path": str(gguf_path)})
            changed = _activate_gguf(gguf_path, active_file)
            if changed:
                _restart_local_llm()
            _write_stage(run_dir, "activated", {"job_id": job_id, "gguf_path": str(gguf_path)})
            store.update_status(job_id, "done")
            print(f"[finetune_worker] job {job_id} done")
        except Exception as exc:
            error_msg = str(exc)
            if attempts < max_attempts and _is_retryable_error(error_msg):
                delay = _retry_delay(attempts)
                next_run_at = time.time() + delay
                store.update_status(job_id, "pending", error=error_msg, next_run_at=next_run_at)
                _write_stage(
                    run_dir,
                    "retry",
                    {"job_id": job_id, "attempts": attempts, "error": error_msg, "next_run_at": next_run_at},
                )
                print(f"[finetune_worker] job {job_id} retry in {delay}s: {error_msg}")
            else:
                store.update_status(job_id, "failed", error=error_msg)
                _write_stage(
                    run_dir,
                    "failed",
                    {"job_id": job_id, "attempts": attempts, "error": error_msg},
                )
                print(f"[finetune_worker] job {job_id} failed: {error_msg}")
        finally:
            stop_event.set()
        if once:
            break


def main() -> None:
    parser = argparse.ArgumentParser(description="Finetune worker (upload -> train -> download -> convert).")
    parser.add_argument("--db", default=os.getenv("FINETUNE_JOB_DB", str(DEFAULT_JOB_DB)))
    parser.add_argument("--poll", type=int, default=int(os.getenv("FINETUNE_POLL_SECONDS", "2")))
    parser.add_argument("--lock", default=os.getenv("FINETUNE_WORKER_LOCK", str(DEFAULT_LOCK_PATH)))
    parser.add_argument("--once", action="store_true", help="Process at most one pending job.")
    parser.add_argument("--dry-run", action="store_true", help="Skip training and mark jobs as done.")
    parser.add_argument(
        "--idle-exit",
        type=int,
        default=int(os.getenv("FINETUNE_IDLE_EXIT", "0")),
        help="Exit after idle seconds (0 disables).",
    )
    args = parser.parse_args()

    global _LOCK_PATH
    _LOCK_PATH = Path(args.lock)
    _acquire_lock(_LOCK_PATH)
    atexit.register(_release_lock)
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    run_worker(
        db_path=args.db,
        poll_seconds=args.poll,
        once=args.once,
        idle_exit=args.idle_exit,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
