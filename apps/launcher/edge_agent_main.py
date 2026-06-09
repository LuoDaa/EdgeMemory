from __future__ import annotations

"""端侧启动器：负责拉起后端/API、llama-server、看护端口并启动 Qt 前端。"""

import atexit
import ctypes
import hashlib
import logging
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Optional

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


def _bootstrap_sys_path() -> Path:
    if getattr(sys, "frozen", False):
        root = Path(sys.executable).resolve().parent
        internal = root / "_internal"
        candidates = [
            root,
            internal,
            root / "core",
            internal / "core",
        ]
        for path in candidates:
            if path.exists() and str(path) not in sys.path:
                sys.path.insert(0, str(path))
        return root
    root = _find_repo_root(Path(__file__).resolve())
    core_root = root / "core"
    apps_root = root / "apps"
    if core_root.exists() and str(core_root) not in sys.path:
        sys.path.insert(0, str(core_root))
    if apps_root.exists() and str(apps_root) not in sys.path:
        sys.path.insert(0, str(apps_root))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


_BOOTSTRAP_ROOT = _bootstrap_sys_path()

import requests

try:
    from src.utils.app_config import apply_env_defaults

    apply_env_defaults()
except Exception:
    pass

APP_ID = os.getenv("EDGE_AGENT_APP_ID", "edge_agent")
APP_VERSION = os.getenv("EDGE_AGENT_VERSION", "dev")
LLM_PORT = int(os.getenv("EDGE_AGENT_LLM_PORT", "8080"))
LORA_PORT = int(os.getenv("EDGE_AGENT_LORA_PORT", "8082"))
EMB_PORT = int(os.getenv("EDGE_AGENT_EMB_PORT", "8081"))
API_PORT = int(os.getenv("EDGE_AGENT_API_PORT", "8003"))
HOST = os.getenv("EDGE_AGENT_HOST", "127.0.0.1")
LLM_MODEL_ALIAS = os.getenv("LOCAL_LLM_MODEL", "qwen3-vl-plus")
EMB_MODEL_ALIAS = os.getenv("LLAMA_EMB_MODEL", "bge-small-zh-v1.5")

_LOG_PATH: Optional[Path] = None
_SERVER_THREAD: Optional[threading.Thread] = None
_SERVER_REF = None
_SERVER_THREAD_ERR: Optional[str] = None
_SERVER_THREAD_STARTED_AT: float = 0.0
_API_WATCHDOG_THREAD: Optional[threading.Thread] = None
_API_RESTART_LOCK = threading.Lock()
_API_WATCHDOG_LAST_RESTART: float = 0.0
_PROCESSES: list[subprocess.Popen] = []
_LOG_HANDLES: list[object] = []
_LOCK_FD: Optional[int] = None
_LOCK_PATH: Optional[Path] = None
_EMB_PROC: Optional[subprocess.Popen] = None
_EMB_CMD: Optional[list[str]] = None
_EMB_CWD: Optional[Path] = None
_EMB_WATCHDOG_THREAD: Optional[threading.Thread] = None
_EMB_RESTART_LOCK = threading.Lock()
_LAST_EMB_RESTART = 0.0
_LLM_PROC: Optional[subprocess.Popen] = None
_LLM_CMD: Optional[list[str]] = None
_LLM_CWD: Optional[Path] = None
_LLM_RESTART_LOCK = threading.Lock()
_LLM_HOTSWAP_THREAD: Optional[threading.Thread] = None
_LLM_WATCHDOG_THREAD: Optional[threading.Thread] = None
_LLM_WATCHDOG_LAST_RESTART: float = 0.0
_LLM_LAUNCH_TS: float = 0.0
_LLM_WATCHDOG_FAILS: int = 0
_LLM_WATCHDOG_LAST_FAIL: float = 0.0
_LAST_LORA_APPLIED: str = ""
_LAST_LORA_SWITCH_TS: float = 0.0
_LORA_PROC: Optional[subprocess.Popen] = None
_LORA_CMD: Optional[list[str]] = None
_LORA_CWD: Optional[Path] = None
_LORA_RESTART_LOCK = threading.Lock()


def _app_root() -> Path:
    """???????????????????????"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return _BOOTSTRAP_ROOT or _find_repo_root(Path(__file__).resolve())


def _resource_path(*parts: str) -> Path:
    """在 app 目录与打包资源目录中解析资源路径。"""
    root = _app_root()
    candidates = [root / Path(*parts)]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / Path(*parts))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _detect_gpu_available() -> bool:
    """检测系统是否存在可用的 NVIDIA GPU。"""
    try:
        if os.name == "nt":
            ctypes.WinDLL("nvcuda.dll")
            return True
    except Exception:
        pass
    try:
        if shutil.which("nvidia-smi"):
            proc = subprocess.run(
                ["nvidia-smi", "-L"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if proc.returncode == 0 and "GPU" in (proc.stdout or ""):
                return True
    except Exception:
        pass
    if os.name != "nt" and Path("/dev/nvidia0").exists():
        return True
    return False


def _cuda_backend_present(llama_exe: Path) -> bool:
    """检查 llama-server 目录内是否存在 CUDA 相关 DLL。"""
    llama_dir = llama_exe.parent
    if (llama_dir / "ggml-cuda.dll").exists():
        return True
    try:
        for p in llama_dir.iterdir():
            name = p.name.lower()
            if name.startswith(("cudart", "cublas", "cublaslt")) and name.endswith(".dll"):
                return True
    except Exception:
        pass
    return False


def _build_llama_env(llama_dir: Path) -> dict:
    """构建 llama-server 的运行环境变量（补齐 PATH）。"""
    env = os.environ.copy()
    llama_path = str(llama_dir)
    path = env.get("PATH", "")
    parts = [p for p in path.split(os.pathsep) if p]
    if llama_path not in parts:
        env["PATH"] = llama_path + os.pathsep + path
    return env


def _dll_exists(llama_dir: Path, name: str) -> bool:
    """判断指定 DLL 是否位于 llama 目录。"""
    return (llama_dir / name).exists()


def _try_load_dll(dll: str | Path) -> str:
    """尝试加载 DLL，用于记录加载结果。"""
    if isinstance(dll, Path):
        if not dll.exists():
            return "missing"
        target = str(dll)
    else:
        target = dll
    try:
        ctypes.WinDLL(target)
        return "ok"
    except Exception as exc:
        return f"error:{exc}"


def _default_gpu_layers(llama_exe: Path) -> str:
    """根据 GPU 与 CUDA 可用性选择默认 offload 层数。"""
    gpu_layers_env = (os.getenv("LLAMA_N_GPU_LAYERS") or "").strip()
    if gpu_layers_env:
        return gpu_layers_env

    default_layers = (os.getenv("LLAMA_DEFAULT_GPU_LAYERS") or "").strip() or "36"
    exe_lower = str(llama_exe).lower()
    gpu_available = _detect_gpu_available()
    if not gpu_available:
        return "0"

    if ("cuda" in exe_lower) or ("win-cuda" in exe_lower) or _cuda_backend_present(llama_exe):
        return default_layers
    logging.warning(
        "GPU detected but CUDA backend not found next to llama-server. Falling back to CPU."
    )
    return "0"


def _ensure_active_lora_env(root: Path) -> Path:
    """?? active_lora.txt ??????????????????"""
    env = (os.getenv("ACTIVE_LORA_FILE") or "").strip()
    if env:
        p = Path(env)
        if not p.is_absolute():
            p = root / p
        p.parent.mkdir(parents=True, exist_ok=True)
        os.environ["ACTIVE_LORA_FILE"] = str(p)
        return p

    preferred = root / "_internal" / "tools" / "mount_lora" / "active_lora.txt"
    if not preferred.parent.exists():
        preferred = root / "tools" / "mount_lora" / "active_lora.txt"
    if not preferred.parent.exists():
        preferred = root / "_internal" / "mount_lora" / "active_lora.txt"
    if not preferred.parent.exists():
        preferred = root / "mount_lora" / "active_lora.txt"
    preferred.parent.mkdir(parents=True, exist_ok=True)
    os.environ["ACTIVE_LORA_FILE"] = str(preferred)
    return preferred


def _resolve_model_path(env_key: str, *parts: str) -> str:
    """解析模型文件路径并写回环境变量。"""
    env_value = (os.getenv(env_key) or "").strip()
    if env_value:
        env_path = Path(env_value)
        if env_path.exists():
            return str(env_path)

    candidates: list[Path] = []
    root = _app_root()
    env_models_root = (os.getenv("EDGE_AGENT_MODELS_DIR") or os.getenv("EDGE_AGENT_ASSETS_DIR") or "").strip()
    if env_models_root:
        env_root = Path(env_models_root)
        if not env_root.is_absolute():
            env_root = root / env_root
        if env_root.exists():
            if env_root.is_dir():
                candidates.append(env_root / Path(*parts))
                if parts and parts[0].lower() == "models":
                    candidates.append(env_root / Path(*parts[1:]))
            else:
                return str(env_root)
    appdata = os.getenv("LOCALAPPDATA")
    if appdata:
        candidates.append(Path(appdata) / APP_ID / Path(*parts))
    candidates.append(_resource_path(*parts))
    candidates.append(root / Path(*parts))
    candidates.append(root / "_internal" / Path(*parts))
    if not getattr(sys, "frozen", False):
        dist_root = root / "dist" / APP_ID / "_internal"
        candidates.append(dist_root / Path(*parts))

    for candidate in candidates:
        if candidate.exists():
            os.environ.setdefault(env_key, str(candidate))
            return str(candidate)

    return str(candidates[0])


def popup_error(title: str, msg: str) -> None:
    """弹窗提示错误（Windows 使用 MessageBox，其它系统输出到 stderr）。"""
    try:
        if os.name == "nt":
            ctypes.windll.user32.MessageBoxW(None, msg, title, 0x10)
        else:
            print(f"{title}: {msg}", file=sys.stderr)
    except Exception:
        pass


def die(reason: str, extra: str = "") -> None:
    """记录错误并弹窗提示，随后退出启动器。"""
    log_path = _LOG_PATH or (_app_root() / "edge_agent_launcher.log")
    detail = f"{reason}\n\nLog: {log_path}"
    if extra:
        detail = f"{detail}\n\nDetails:\n{extra}"
    logging.error(reason)
    if extra:
        logging.error(extra)
    popup_error("edge_agent startup failed", detail)
    raise SystemExit(1)


def _pid_alive(pid: int) -> bool:
    """检查进程是否仍存活。"""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except Exception:
        return False
    return True


def _silent_lock() -> bool:
    """是否静默锁冲突（不弹窗）。"""
    return os.getenv("EDGE_AGENT_SILENT_LOCK", "").strip().lower() in {"1", "true", "yes", "on"}


def _acquire_lock() -> None:
    """获取单实例锁，避免重复启动。"""
    global _LOCK_FD, _LOCK_PATH
    env_path = (os.getenv("EDGE_AGENT_LOCK_FILE") or os.getenv("EDGE_AGENT_LOCK_PATH") or "").strip()
    if env_path:
        lock_path = Path(env_path)
        if not lock_path.is_absolute():
            lock_path = _app_root() / lock_path
    else:
        root_id = hashlib.sha1(str(_app_root()).encode("utf-8")).hexdigest()[:10]
        lock_path = Path(tempfile.gettempdir()) / f"{APP_ID}.{root_id}.lock"

    for _ in range(3):
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
            os.write(fd, str(os.getpid()).encode("utf-8"))
            _LOCK_FD = fd
            _LOCK_PATH = lock_path
            return
        except FileExistsError:
            try:
                raw = lock_path.read_text(encoding="utf-8").strip()
                existing_pid = int(raw) if raw.isdigit() else 0
            except Exception:
                existing_pid = 0
            if existing_pid and _pid_alive(existing_pid):
                if not _silent_lock():
                    popup_error("edge_agent already running", f"Lock file: {lock_path}")
                raise SystemExit(0)
            removed = False
            for _rm in range(5):
                try:
                    lock_path.unlink()
                    removed = True
                    break
                except Exception:
                    time.sleep(0.2)
            if removed:
                continue
            # 尽力处理：将旧锁文件改名，继续尝试获取锁。
            try:
                stale = lock_path.with_suffix(lock_path.suffix + f".stale.{int(time.time())}")
                os.replace(lock_path, stale)
                continue
            except Exception:
                break

    popup_error(
        "edge_agent startup failed",
        f"Unable to acquire lock:\n{lock_path}\n\n"
        f"解决方法：关闭所有 edge_agent.exe 后重试；或手动删除该 lock 文件。",
    )
    raise SystemExit(1)


def _release_lock() -> None:
    """释放单实例锁。"""
    global _LOCK_FD, _LOCK_PATH
    if _LOCK_FD is not None:
        try:
            os.close(_LOCK_FD)
        except Exception:
            pass
        _LOCK_FD = None
    if _LOCK_PATH and _LOCK_PATH.exists():
        try:
            _LOCK_PATH.unlink()
        except Exception:
            pass
        _LOCK_PATH = None


def _ensure_log_bom(log_path: Path) -> None:
    """确保日志文件以 UTF-8 BOM 开头，避免中文乱码。"""
    try:
        if not log_path.exists() or log_path.stat().st_size == 0:
            log_path.write_bytes(b"\xef\xbb\xbf")
    except Exception:
        pass


def _setup_logging() -> Path:
    """初始化启动器日志输出。"""
    log_name = os.getenv("EDGE_AGENT_LAUNCHER_LOG", "edge_agent_launcher.log").strip()
    if not log_name:
        log_name = "edge_agent_launcher.log"
    log_path = (_app_root() / log_name).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    _ensure_log_bom(log_path)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_path, encoding="utf-8")],
    )
    logging.info("launcher log: %s", log_path)
    return log_path


def _ensure_utf8_stdio() -> None:
    """强制 stdout/stderr 使用 UTF-8。"""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


def _port_open(host: str, port: int, timeout_s: float = 1.0) -> bool:
    """探测端口是否已开放。"""
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _healthz_url() -> str:
    """生成后端健康检查 URL。"""
    return f"http://{HOST}:{API_PORT}/healthz"


def _get_json(url: str, timeout_s: float = 2.0) -> Optional[dict]:
    """发起 GET 请求并解析 JSON。"""
    try:
        resp = requests.get(url, timeout=timeout_s)
        if not resp.ok:
            return None
        data = resp.json()
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _truncate(text: str, max_len: int) -> str:
    """截断日志文本，避免输出过长。"""
    if not text or max_len <= 0:
        return ""
    text = text.strip()
    if len(text) <= max_len:
        return text
    return text[:max_len] + "...(truncated)"


def _probe_http(url: str, timeout_s: float = 2.0) -> tuple[bool, Optional[int], Optional[str], Optional[str]]:
    """探测 HTTP 可达性并返回简要信息。"""
    try:
        resp = requests.get(url, timeout=timeout_s)
        text = (resp.text or "").strip()
        text = _truncate(text, 200) if text else None
        return bool(resp.ok), int(resp.status_code), text, None
    except Exception as exc:
        return False, None, None, f"{type(exc).__name__}: {exc}"


def _healthz_ok() -> bool:
    """检查后端 /healthz 是否正常。"""
    data = _get_json(_healthz_url(), timeout_s=2.0)
    return bool(data and data.get("app") == APP_ID and data.get("ok") is True)


def _wait_healthz(timeout_s: float = 30.0) -> bool:
    """等待后端健康检查通过。"""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if _healthz_ok():
            return True
        time.sleep(0.5)
    return False


def _llama_models_ok(port: int) -> bool:
    """检查 llama-server 是否可用（/v1/models）。"""
    url = f"http://{HOST}:{port}/v1/models"
    data = _get_json(url, timeout_s=2.0)
    return bool(data)


def _api_watchdog_in_cooldown(now: Optional[float] = None) -> bool:
    """API watchdog 冷却期判断。"""
    cooldown_s = float(os.getenv("API_WATCHDOG_COOLDOWN_S", os.getenv("EDGE_AGENT_API_WATCHDOG_COOLDOWN_S", "20")) or 20)
    if cooldown_s <= 0:
        return False
    now = time.time() if now is None else float(now)
    if _API_WATCHDOG_LAST_RESTART <= 0:
        return False
    return (now - _API_WATCHDOG_LAST_RESTART) < cooldown_s


def _api_watchdog_in_grace(now: Optional[float] = None) -> bool:
    """API watchdog 启动宽限期判断。"""
    grace_s = float(os.getenv("API_WATCHDOG_GRACE_S", os.getenv("EDGE_AGENT_API_WATCHDOG_GRACE_S", "25")) or 25)
    if grace_s <= 0:
        return False
    now = time.time() if now is None else float(now)
    if _SERVER_THREAD_STARTED_AT <= 0:
        return False
    return (now - _SERVER_THREAD_STARTED_AT) < grace_s


def _wait_embeddings_ready(endpoint: str, model: str, timeout_s: float = 12.0) -> bool:
    """轮询 embedding 服务是否可用。"""
    url = f"{endpoint.rstrip('/')}/embeddings"
    payload = {"model": model, "input": ["ping"]}
    deadline = time.time() + timeout_s
    last_err = ""
    while time.time() < deadline:
        try:
            resp = requests.post(url, json=payload, timeout=6)
            if resp.ok:
                data = resp.json()
                if isinstance(data, dict) and data.get("data"):
                    return True
            else:
                last_err = f"{resp.status_code} {(resp.text or '')[:200]}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(0.8)
    if last_err:
        logging.warning("embeddings not ready: url=%s model=%s last_err=%s", url, model, last_err)
    return False


def _emb_health_ok(timeout_s: float = 2.0) -> Optional[bool]:
    """尽力检查 embedding /health；None 表示不支持或不可用。"""
    url = f"http://{HOST}:{EMB_PORT}/health"
    try:
        resp = requests.get(url, timeout=timeout_s)
        if resp.status_code == 404:
            return None
        if not resp.ok:
            return False
        data = resp.json()
        if isinstance(data, dict):
            ok = data.get("status") or data.get("ok") or data.get("healthy")
            if isinstance(ok, bool):
                return ok
        return True
    except Exception:
        return None


def _llm_watchdog_in_cooldown(now: Optional[float] = None) -> bool:
    """LLM watchdog 冷却期判断。"""
    cooldown_s = float(os.getenv("LLM_WATCHDOG_COOLDOWN_S", "20") or 20)
    if cooldown_s <= 0:
        return False
    now = time.time() if now is None else float(now)
    if _LLM_WATCHDOG_LAST_RESTART <= 0:
        return False
    return (now - _LLM_WATCHDOG_LAST_RESTART) < cooldown_s


def _llm_watchdog_in_grace(now: Optional[float] = None) -> bool:
    """LLM watchdog 启动宽限期判断。"""
    grace_s = float(os.getenv("LLM_WATCHDOG_GRACE_S", "25") or 25)
    if grace_s <= 0:
        return False
    now = time.time() if now is None else float(now)
    if _LLM_LAUNCH_TS <= 0:
        return False
    return (now - _LLM_LAUNCH_TS) < grace_s


def _restart_embedding_server(log_path: Path) -> bool:
    """重启 embedding llama-server 并等待就绪。"""
    global _EMB_PROC, _LAST_EMB_RESTART
    with _EMB_RESTART_LOCK:
        cooldown_s = float(os.getenv("EMB_WATCHDOG_COOLDOWN_S", "15") or 15)
        now = time.time()
        if cooldown_s > 0 and (now - _LAST_EMB_RESTART) < cooldown_s:
            return False
        _LAST_EMB_RESTART = now

        if not _EMB_CMD or not _EMB_CWD:
            return False

        # 若端口被其它 llama-server 占用，先清理。
        try:
            if _port_open(HOST, EMB_PORT):
                pid = _find_listening_pid(EMB_PORT)
                if pid and (_EMB_PROC is None or pid != getattr(_EMB_PROC, "pid", None)):
                    _kill_external_llama_on_port(EMB_PORT, label="embeddings")
        except Exception:
            pass

        try:
            if _EMB_PROC is not None and _EMB_PROC.poll() is None:
                _EMB_PROC.terminate()
        except Exception:
            pass

        try:
            proc = _spawn_process(
                _EMB_CMD,
                _EMB_CWD,
                log_path,
                show_window=False,
                env=_build_llama_env(_EMB_CWD),
            )
        except Exception:
            return False
        _EMB_PROC = proc

        ready_timeout = float(os.getenv("EMB_READY_TIMEOUT", "15"))
        ok = _wait_embeddings_ready(f"http://{HOST}:{EMB_PORT}/v1", EMB_MODEL_ALIAS, timeout_s=ready_timeout)
        if ok:
            try:
                from src.utils import emb_watchdog
                emb_watchdog.mark_restarted()
                emb_watchdog.reset()
            except Exception:
                pass
        return bool(ok)


def _start_embedding_watchdog(log_path: Path) -> None:
    """启动 embedding 看护线程，自动检测并重启服务。"""
    global _EMB_WATCHDOG_THREAD
    try:
        from src.utils import emb_watchdog
    except Exception:
        emb_watchdog = None

    poll_s = float(os.getenv("EMB_WATCHDOG_POLL_S", "2") or 2)
    if poll_s <= 0:
        poll_s = 2.0

    def loop() -> None:
        while True:
            try:
                # 触发条件：近期 embedding 失败次数达到阈值
                if emb_watchdog and emb_watchdog.should_restart():
                    reason = emb_watchdog.last_reason()
                    logging.warning("embedding watchdog restart triggered: %s", reason or "threshold")
                    if _restart_embedding_server(log_path):
                        emb_watchdog.reset()
                else:
                    if emb_watchdog and emb_watchdog.in_cooldown():
                        time.sleep(poll_s)
                        continue
                    if not _port_open(HOST, EMB_PORT) or not _llama_models_ok(EMB_PORT):
                        logging.warning("embedding port not ready; attempting restart")
                        _restart_embedding_server(log_path)
                    else:
                        ok = _emb_health_ok(timeout_s=1.5)
                        if ok is False:
                            logging.warning("embedding /health unhealthy; attempting restart")
                            _restart_embedding_server(log_path)
            except Exception:
                pass
            time.sleep(poll_s)

    if _EMB_WATCHDOG_THREAD and _EMB_WATCHDOG_THREAD.is_alive():
        return
    _EMB_WATCHDOG_THREAD = threading.Thread(target=loop, daemon=True, name="emb_watchdog")
    _EMB_WATCHDOG_THREAD.start()


def _start_llm_watchdog(log_path: Path) -> None:
    """启动 LLM 看护线程，监测 8080 并自动重启。"""
    global _LLM_WATCHDOG_THREAD, _LLM_WATCHDOG_LAST_RESTART, _LLM_WATCHDOG_FAILS, _LLM_WATCHDOG_LAST_FAIL
    enabled = os.getenv("LLM_WATCHDOG_ENABLE", os.getenv("EDGE_AGENT_LLM_WATCHDOG_ENABLE", "true"))
    if (enabled or "").strip().lower() not in {"1", "true", "yes", "on"}:
        return

    poll_s = float(os.getenv("LLM_WATCHDOG_POLL_S", "3") or 3)
    if poll_s <= 0:
        poll_s = 3.0
    threshold = int(
        os.getenv("LLM_WATCHDOG_THRESHOLD", os.getenv("EDGE_AGENT_LLM_WATCHDOG_THRESHOLD", "3")) or 3
    )
    threshold = max(1, threshold)
    window_s = float(
        os.getenv("LLM_WATCHDOG_WINDOW_S", os.getenv("EDGE_AGENT_LLM_WATCHDOG_WINDOW_S", "20")) or 20
    )
    if window_s <= 0:
        window_s = 20.0

    def loop() -> None:
        while True:
            try:
                now = time.time()
                if _llm_watchdog_in_grace(now) or _llm_watchdog_in_cooldown(now):
                    time.sleep(poll_s)
                    continue
                if _port_open(HOST, LLM_PORT) and _llama_models_ok(LLM_PORT):
                    _LLM_WATCHDOG_FAILS = 0
                    time.sleep(poll_s)
                    continue
                if now - _LLM_WATCHDOG_LAST_FAIL > window_s:
                    _LLM_WATCHDOG_FAILS = 0
                _LLM_WATCHDOG_FAILS += 1
                _LLM_WATCHDOG_LAST_FAIL = now
                if _LLM_WATCHDOG_FAILS < threshold:
                    time.sleep(poll_s)
                    continue
                logging.warning("llm watchdog detected unhealthy port; attempting restart")
                _log_port_diagnosis(LLM_PORT, "llama", [f"http://{HOST}:{LLM_PORT}/v1/models"])
                if not _ensure_managed_llm_cmd(log_path):
                    logging.warning("llm watchdog restart skipped: managed cmd unavailable")
                    time.sleep(poll_s)
                    continue
                if _port_open(HOST, LLM_PORT):
                    _kill_external_llama_on_port(LLM_PORT, label="llama")
                if _restart_llm_server(log_path):
                    _LLM_WATCHDOG_LAST_RESTART = time.time()
                _LLM_WATCHDOG_FAILS = 0
            except Exception:
                pass
            time.sleep(poll_s)

    if _LLM_WATCHDOG_THREAD and _LLM_WATCHDOG_THREAD.is_alive():
        return
    _LLM_WATCHDOG_THREAD = threading.Thread(target=loop, daemon=True, name="llm_watchdog")
    _LLM_WATCHDOG_THREAD.start()


def _restart_api_server() -> bool:
    """重启 API 服务并等待健康检查通过。"""
    global _SERVER_THREAD, _SERVER_THREAD_ERR, _SERVER_THREAD_STARTED_AT, _SERVER_REF, _API_WATCHDOG_LAST_RESTART
    with _API_RESTART_LOCK:
        if _api_watchdog_in_cooldown():
            return False
        _API_WATCHDOG_LAST_RESTART = time.time()

        try:
            if _SERVER_REF is not None:
                _SERVER_REF.should_exit = True
        except Exception:
            pass

        close_deadline = time.time() + 8.0
        while time.time() < close_deadline and _port_open(HOST, API_PORT):
            time.sleep(0.2)

        if _port_open(HOST, API_PORT):
            pid = _find_listening_pid(API_PORT)
            if pid and pid != os.getpid() and _force_kill_ports_enabled():
                _kill_any_process_on_port(API_PORT, label="api")
            close_deadline = time.time() + 6.0
            while time.time() < close_deadline and _port_open(HOST, API_PORT):
                time.sleep(0.2)

        if _port_open(HOST, API_PORT):
            logging.warning("api restart aborted: port still in use")
            return False

        _SERVER_THREAD_ERR = None
        _SERVER_THREAD_STARTED_AT = time.time()
        _SERVER_THREAD = threading.Thread(target=_run_uvicorn, daemon=True)
        _SERVER_THREAD.start()
        health_timeout = float(os.getenv("EDGE_AGENT_HEALTH_TIMEOUT", "90") or 90)
        ok = _wait_healthz(timeout_s=health_timeout)
        if not ok:
            thread_alive = bool(_SERVER_THREAD and _SERVER_THREAD.is_alive())
            logging.error("api watchdog restart failed (thread_alive=%s)", thread_alive)
            if _SERVER_THREAD_ERR:
                logging.error("uvicorn thread error:\n%s", _SERVER_THREAD_ERR)
            _log_port_diagnosis(API_PORT, "api", [_healthz_url()])
        return ok


def _start_api_watchdog(log_path: Path) -> None:
    """启动 API 看护线程，自动检测并重启后端。"""
    global _API_WATCHDOG_THREAD
    enabled = os.getenv("API_WATCHDOG_ENABLE", os.getenv("EDGE_AGENT_API_WATCHDOG_ENABLE", "true"))
    if (enabled or "").strip().lower() not in {"1", "true", "yes", "on"}:
        return

    poll_s = float(os.getenv("API_WATCHDOG_POLL_S", os.getenv("EDGE_AGENT_API_WATCHDOG_POLL_S", "3")) or 3)
    if poll_s <= 0:
        poll_s = 3.0

    def loop() -> None:
        while True:
            try:
                if _api_watchdog_in_grace() or _api_watchdog_in_cooldown():
                    time.sleep(poll_s)
                    continue
                if _healthz_ok():
                    time.sleep(poll_s)
                    continue
                logging.warning("api watchdog detected unhealthy backend; attempting restart")
                _log_port_diagnosis(API_PORT, "api", [_healthz_url()])
                _restart_api_server()
            except Exception:
                pass
            time.sleep(poll_s)

    if _API_WATCHDOG_THREAD and _API_WATCHDOG_THREAD.is_alive():
        return
    _API_WATCHDOG_THREAD = threading.Thread(target=loop, daemon=True, name="api_watchdog")
    _API_WATCHDOG_THREAD.start()


def _iter_lora_roots(root: Path) -> list[Path]:
    """?? LoRA ?????????"""
    roots = [root / "tools" / "mount_lora", root / "mount_lora"]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass) / "tools" / "mount_lora")
        roots.append(Path(meipass) / "mount_lora")
    roots.append(root / "_internal" / "tools" / "mount_lora")
    roots.append(root / "_internal" / "mount_lora")
    return roots


def _iter_active_lora_files(root: Path) -> list[Path]:
    """?? active_lora.txt ?????"""
    candidates: list[Path] = []
    env = (os.getenv("ACTIVE_LORA_FILE") or "").strip()
    if env:
        p = Path(env)
        if p.is_absolute():
            candidates.append(p)
        else:
            candidates.append(root / p)
            meipass = getattr(sys, "_MEIPASS", None)
            if meipass:
                candidates.append(Path(meipass) / p)
    candidates.append(root / "tools" / "mount_lora" / "active_lora.txt")
    candidates.append(root / "mount_lora" / "active_lora.txt")
    candidates.append(_resource_path("tools", "mount_lora", "active_lora.txt"))
    candidates.append(_resource_path("mount_lora", "active_lora.txt"))
    candidates.append(root / "_internal" / "tools" / "mount_lora" / "active_lora.txt")
    candidates.append(root / "_internal" / "mount_lora" / "active_lora.txt")
    return candidates


def _resolve_lora_path(root: Path, raw_path: str) -> Optional[Path]:
    """将 LoRA 相对路径解析为实际文件路径。"""
    if not raw_path:
        return None
    path = Path(raw_path)
    if not path.is_absolute():
        for base in (root, getattr(sys, "_MEIPASS", None), root / "_internal"):
            if not base:
                continue
            candidate = Path(base) / path
            if candidate.exists():
                return candidate
    if path.exists():
        return path
    file_name = path.name
    for lora_root in _iter_lora_roots(root):
        gguf_dir = lora_root / "lora_GGUF"
        candidate = gguf_dir / file_name
        if candidate.exists():
            return candidate
    return None


def _pick_latest_lora(root: Path) -> Optional[Path]:
    """在 LoRA 目录中选择最新的 gguf 文件。"""
    latest: Optional[Path] = None
    for lora_root in _iter_lora_roots(root):
        gguf_dir = lora_root / "lora_GGUF"
        if not gguf_dir.exists():
            continue
        try:
            files = list(gguf_dir.glob("*.gguf"))
        except Exception:
            continue
        if not files:
            continue
        candidate = max(files, key=lambda p: p.stat().st_mtime)
        if latest is None or candidate.stat().st_mtime > latest.stat().st_mtime:
            latest = candidate
    return latest


def _read_active_lora(root: Path) -> Optional[str]:
    """读取 active_lora.txt 并解析为可用 LoRA 路径。"""
    for active_file in _iter_active_lora_files(root):
        try:
            if not active_file.exists():
                continue
            raw = active_file.read_text(encoding="utf-8")
            # 明确空文件表示禁用 LoRA（不进行兜底回退）。
            if not (raw or "").strip():
                return None
            line = raw.strip().splitlines()
            if not line or not line[0].strip():
                return None
            resolved = _resolve_lora_path(root, line[0].strip())
            if resolved and resolved.exists():
                return str(resolved)
        except Exception:
            continue
    fallback_enabled = (os.getenv("LORA_FALLBACK_LATEST") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if fallback_enabled:
        fallback = _pick_latest_lora(root)
        if fallback:
            logging.warning("active LoRA not found, fallback to latest: %s", fallback)
            return str(fallback)
    return None


def _spawn_process(
    cmd: list[str],
    cwd: Path,
    log_path: Path,
    *,
    show_window: bool = False,
    env: Optional[dict] = None,
) -> subprocess.Popen:
    """启动进程并将日志重定向到统一文件。"""
    flags = 0
    if os.name == "nt":
        flags |= getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        flags |= getattr(subprocess, "DETACHED_PROCESS", 0)
        if not show_window:
            flags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)
    log_handle = open(log_path, "a", encoding="utf-8")
    _LOG_HANDLES.append(log_handle)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=log_handle,
        stderr=log_handle,
        creationflags=flags,
        env=env,
    )
    _PROCESSES.append(proc)
    return proc


def _ensure_llama_port_ready(port: int, label: str) -> None:
    """校验端口上的 llama-server 是否可用，否则报错退出。"""
    if not _llama_models_ok(port):
        _log_port_diagnosis(port, label, [f"http://{HOST}:{port}/v1/models"])
        die(f"Port {port} in use but {label} server did not respond.")


def _wait_llm_ready(timeout_s: float = 60.0) -> bool:
    """等待主 LLM 端口就绪。"""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if _port_open(HOST, LLM_PORT) and _llama_models_ok(LLM_PORT):
            return True
        time.sleep(0.5)
    return False


def _wait_lora_ready(timeout_s: float = 60.0) -> bool:
    """等待 LoRA 端口就绪。"""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if _port_open(HOST, LORA_PORT) and _llama_models_ok(LORA_PORT):
            return True
        time.sleep(0.5)
    return False


def _strip_flag_with_value(cmd: list[str], flag: str) -> list[str]:
    """从命令行中移除形如 --flag value 的参数对。"""
    out: list[str] = []
    skip_next = False
    for arg in cmd:
        if skip_next:
            skip_next = False
            continue
        if arg == flag:
            skip_next = True
            continue
        out.append(arg)
    return out


def _restart_llm_server(log_path: Path) -> bool:
    """重启主 LLM 服务（不挂载 LoRA）。"""
    global _LLM_PROC, _LLM_CMD, _LLM_CWD, _LAST_LORA_SWITCH_TS, _LLM_LAUNCH_TS
    with _LLM_RESTART_LOCK:
        if not _LLM_CMD or not _LLM_CWD:
            return False

        cooldown_s = float(os.getenv("LLM_HOTSWAP_COOLDOWN_S", "8") or 8)
        now = time.time()
        if cooldown_s > 0 and (now - _LAST_LORA_SWITCH_TS) < cooldown_s:
            return False
        _LAST_LORA_SWITCH_TS = now

        # 基模服务不挂载 LoRA：永远去掉 --lora，避免影响路由/检索/抽取等流程。
        cmd = _strip_flag_with_value(list(_LLM_CMD), "--lora")

        try:
            if _LLM_PROC is not None and _LLM_PROC.poll() is None:
                _LLM_PROC.terminate()
        except Exception:
            pass

        close_deadline = time.time() + 8.0
        while time.time() < close_deadline and _port_open(HOST, LLM_PORT):
            time.sleep(0.2)

        try:
            proc = _spawn_process(
                cmd,
                _LLM_CWD,
                log_path,
                show_window=False,
                env=_build_llama_env(_LLM_CWD),
            )
        except Exception as exc:
            logging.error("LLM hotswap spawn failed: %s", exc)
            return False
        _LLM_PROC = proc
        _LLM_LAUNCH_TS = time.time()

        ready_timeout = float(os.getenv("LLM_READY_TIMEOUT", "60") or 60)
        ok = _wait_llm_ready(timeout_s=ready_timeout)
        if not ok:
            logging.error("LLM hotswap timed out waiting for readiness.")
            return False

        _LLM_CMD = cmd
        logging.info("LLM restarted (base model, no LoRA).")
        return True


def _find_listening_pid(port: int) -> Optional[int]:
    """通过 netstat 查找监听指定端口的进程 PID。"""
    try:
        out = subprocess.check_output(["netstat", "-ano", "-p", "tcp"], text=True, encoding="utf-8", errors="ignore")
    except Exception:
        return None
    needle = f":{int(port)}"
    for raw in out.splitlines():
        line = (raw or "").strip()
        if not line.startswith("TCP"):
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        local_addr = parts[1]
        state = parts[3].upper()
        pid_s = parts[4]
        if needle not in local_addr:
            continue
        if state != "LISTENING":
            continue
        try:
            return int(pid_s)
        except Exception:
            continue
    return None


def _pid_process_name(pid: int) -> str:
    """查询 Windows 进程名，用于诊断日志。"""
    try:
        out = subprocess.check_output(
            ["tasklist", "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"],
            text=True,
            encoding="utf-8",
            errors="ignore",
        ).strip()
    except Exception:
        return ""
    if not out or out.startswith("INFO:"):
        return ""
    # 输出格式："Image Name","PID","Session Name","Session#","Mem Usage"
    if out.startswith('"'):
        try:
            return out.split('","', 1)[0].strip('"').strip()
        except Exception:
            return ""
    return out.split(",", 1)[0].strip().strip('"')


def _log_port_diagnosis(port: int, label: str, urls: Optional[list[str]] = None) -> None:
    """打印端口、进程与 HTTP 探测信息。"""
    open_ok = _port_open(HOST, port)
    pid = _find_listening_pid(port) if open_ok else None
    name = _pid_process_name(pid) if pid else ""
    logging.warning(
        "[port_diag] %s port=%s open=%s pid=%s name=%s",
        label,
        port,
        open_ok,
        pid or "",
        name or "",
    )
    if urls:
        for url in urls:
            ok, status, body, err = _probe_http(url, timeout_s=2.0)
            logging.warning(
                "[port_diag] %s url=%s ok=%s status=%s err=%s body=%s",
                label,
                url,
                ok,
                status if status is not None else "",
                err or "",
                body or "",
            )


def _kill_pid(pid: int) -> bool:
    """强制结束指定 PID 进程。"""
    try:
        subprocess.check_call(["taskkill", "/PID", str(int(pid)), "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False


def _kill_external_llama_on_port(port: int, *, label: str) -> bool:
    """终止占用端口的 llama-server 进程。"""
    if not _port_open(HOST, port):
        return False
    pid = _find_listening_pid(port)
    if not pid:
        return False
    name = _pid_process_name(pid)
    name_lower = name.lower()
    if "llama-server" not in name_lower:
        logging.warning(
            "[port_diag] %s port=%s occupied by non-llama process pid=%s name=%s",
            label,
            port,
            pid,
            name or "",
        )
        return False
    logging.info("killing external llama-server on port %s (pid=%s, name=%s)", port, pid, name or "")
    if not _kill_pid(pid):
        return False
    close_deadline = time.time() + 8.0
    while time.time() < close_deadline and _port_open(HOST, port):
        time.sleep(0.2)
    return not _port_open(HOST, port)


def _force_kill_ports_enabled() -> bool:
    """是否允许启动时强制清理端口占用。"""
    return os.getenv("EDGE_AGENT_FORCE_KILL_PORTS", "true").strip().lower() in {"1", "true", "yes", "on"}


def _kill_any_process_on_port(port: int, *, label: str) -> bool:
    """终止占用端口的任意进程（非 llama 也会被结束）。"""
    if not _port_open(HOST, port):
        return True
    pid = _find_listening_pid(port)
    if not pid:
        return False
    if pid == os.getpid():
        return True
    name = _pid_process_name(pid)
    logging.warning("killing port owner: label=%s port=%s pid=%s name=%s", label, port, pid, name or "")
    if not _kill_pid(pid):
        return False
    close_deadline = time.time() + 8.0
    while time.time() < close_deadline and _port_open(HOST, port):
        time.sleep(0.2)
    return not _port_open(HOST, port)


def _kill_ports_on_startup() -> None:
    """启动前清理关键端口，避免端口占用导致启动失败。"""
    if not _force_kill_ports_enabled():
        return
    targets = [
        (API_PORT, "api", [_healthz_url()]),
        (LLM_PORT, "llama", [f"http://{HOST}:{LLM_PORT}/v1/models"]),
        (EMB_PORT, "embeddings", [f"http://{HOST}:{EMB_PORT}/health", f"http://{HOST}:{EMB_PORT}/v1/models"]),
        (LORA_PORT, "lora", [f"http://{HOST}:{LORA_PORT}/v1/models"]),
    ]
    for port, label, urls in targets:
        if not _port_open(HOST, port):
            continue
        _log_port_diagnosis(port, label, urls)
        if not _kill_any_process_on_port(port, label=label):
            _log_port_diagnosis(port, label, urls)
            die(f"Port {port} is in use by another process.")


def _ensure_managed_llm_cmd(log_path: Path) -> bool:
    """初始化主 LLM 启动命令，便于后续自动重启。"""
    global _LLM_CMD, _LLM_CWD
    if _LLM_CMD and _LLM_CWD:
        return True

    allow_external = os.getenv("EDGE_AGENT_ALLOW_EXTERNAL_LLM_RESTART", "true").strip().lower() in {"1", "true", "yes", "on"}
    if not allow_external:
        return False

    llama_exe = _resolve_llama_exe()
    llama_dir = llama_exe.parent
    base_model = _resolve_model_path(
        "LLAMA_MODEL_PATH",
        "models",
        "Qwen3-VL-4B-Instruct",
        "Qwen3-VL-4B-Instruct-Q8_0.gguf",
    )
    mmproj = _resolve_model_path(
        "LLAMA_MMPROJ_PATH",
        "models",
        "Qwen3-VL-4B-Instruct",
        "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",
    )

    n_gpu_layers = _default_gpu_layers(llama_exe)

    cmd = [
        str(llama_exe),
        "-m",
        str(base_model),
        "--mmproj",
        str(mmproj),
        "--host",
        "0.0.0.0",
        "--port",
        str(LLM_PORT),
        "--alias",
        LLM_MODEL_ALIAS,
        "-c",
        "8192",
        "--n-gpu-layers",
        n_gpu_layers,
        "--threads",
        "12",
        "--threads-batch",
        "12",
        "--batch-size",
        "1024",
        "--ubatch-size",
        "256",
        "--temp",
        "0.7",
        "--top-k",
        "40",
        "--top-p",
        "0.9",
        "--repeat-penalty",
        "1.1",
        "-n",
        "-1",
        "--verbose",
    ]
    # 若端口被占用，先尝试结束对应 llama-server。
    if _port_open(HOST, LLM_PORT):
        pid = _find_listening_pid(LLM_PORT)
        if pid:
            name = _pid_process_name(pid).lower()
            if "llama-server" in name:
                logging.info("killing external llama-server on port %s (pid=%s, name=%s)", LLM_PORT, pid, name)
                _kill_pid(pid)
                close_deadline = time.time() + 8.0
                while time.time() < close_deadline and _port_open(HOST, LLM_PORT):
                    time.sleep(0.2)

    _LLM_CMD = cmd
    _LLM_CWD = llama_dir
    return True


def _ensure_managed_lora_cmd(log_path: Path) -> bool:
    """初始化 LoRA 专用 llama-server 启动命令。"""
    global _LORA_CMD, _LORA_CWD
    if _LORA_CMD and _LORA_CWD:
        return True

    allow_external = os.getenv("EDGE_AGENT_ALLOW_EXTERNAL_LLM_RESTART", "true").strip().lower() in {"1", "true", "yes", "on"}
    if not allow_external:
        return False

    llama_exe = _resolve_llama_exe()
    llama_dir = llama_exe.parent
    base_model = _resolve_model_path(
        "LLAMA_MODEL_PATH",
        "models",
        "Qwen3-VL-4B-Instruct",
        "Qwen3-VL-4B-Instruct-Q8_0.gguf",
    )
    mmproj = _resolve_model_path(
        "LLAMA_MMPROJ_PATH",
        "models",
        "Qwen3-VL-4B-Instruct",
        "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",
    )

    # LoRA 服务默认走 CPU，避免占用过多显存。
    lora_gpu_layers = (os.getenv("LLAMA_LORA_N_GPU_LAYERS") or "").strip() or "0"
    lora_ctx = (os.getenv("LLM_LORA_CTX") or os.getenv("LLM_CTX") or "4096").strip() or "4096"
    lora_threads = (os.getenv("LLAMA_LORA_THREADS") or os.getenv("LLAMA_THREADS") or "12").strip() or "12"
    lora_threads_batch = (os.getenv("LLAMA_LORA_THREADS_BATCH") or lora_threads).strip() or lora_threads
    lora_batch = (os.getenv("LLAMA_LORA_BATCH_SIZE") or "256").strip() or "256"
    lora_ubatch = (os.getenv("LLAMA_LORA_UBATCH_SIZE") or "64").strip() or "64"

    cmd = [
        str(llama_exe),
        "-m",
        str(base_model),
        "--mmproj",
        str(mmproj),
        "--host",
        "0.0.0.0",
        "--port",
        str(LORA_PORT),
        "--alias",
        LLM_MODEL_ALIAS,
        "-c",
        str(lora_ctx),
        "--n-gpu-layers",
        str(lora_gpu_layers),
        "--threads",
        str(lora_threads),
        "--threads-batch",
        str(lora_threads_batch),
        "--batch-size",
        str(lora_batch),
        "--ubatch-size",
        str(lora_ubatch),
        "--temp",
        "0.7",
        "--top-k",
        "40",
        "--top-p",
        "0.9",
        "--repeat-penalty",
        "1.1",
        "-n",
        "-1",
        "--verbose",
    ]

    _LORA_CMD = cmd
    _LORA_CWD = llama_dir
    return True


def _stop_lora_server() -> None:
    """停止 LoRA 专用服务并释放端口。"""
    global _LORA_PROC
    try:
        if _LORA_PROC is not None and _LORA_PROC.poll() is None:
            _LORA_PROC.terminate()
    except Exception:
        pass
    close_deadline = time.time() + 8.0
    while time.time() < close_deadline and _port_open(HOST, LORA_PORT):
        time.sleep(0.2)
    _LORA_PROC = None


def _restart_lora_server(log_path: Path, active_lora: Optional[str]) -> bool:
    """重启 LoRA 服务并应用指定适配器。"""
    global _LORA_PROC, _LORA_CMD, _LORA_CWD, _LAST_LORA_SWITCH_TS, _LAST_LORA_APPLIED
    with _LORA_RESTART_LOCK:
        if not _LORA_CMD or not _LORA_CWD:
            return False

        cooldown_s = float(os.getenv("LLM_HOTSWAP_COOLDOWN_S", "8") or 8)
        now = time.time()
        if cooldown_s > 0 and (now - _LAST_LORA_SWITCH_TS) < cooldown_s:
            return False
        _LAST_LORA_SWITCH_TS = now

        desired = (active_lora or "").strip()
        if desired:
            try:
                resolved = _resolve_lora_path(_app_root(), desired)
                desired = str(resolved) if resolved and resolved.exists() else ""
            except Exception:
                desired = ""

        # 禁用 LoRA：停止服务并清理 LoRA 端点环境变量。
        if not desired:
            _stop_lora_server()
            os.environ.pop("LOCAL_LLM_ENDPOINT_LORA", None)
            os.environ.pop("LOCAL_LLM_MODEL_LORA", None)
            _LAST_LORA_APPLIED = ""
            logging.info("LoRA disabled (no active adapter).")
            return True

        cmd = _strip_flag_with_value(list(_LORA_CMD), "--lora")
        cmd += ["--lora", desired]

        # 若端口被占用，先尝试终止对应 llama-server。
        if _port_open(HOST, LORA_PORT):
            _kill_external_llama_on_port(LORA_PORT, label="lora")

        try:
            if _LORA_PROC is not None and _LORA_PROC.poll() is None:
                _LORA_PROC.terminate()
        except Exception:
            pass

        close_deadline = time.time() + 8.0
        while time.time() < close_deadline and _port_open(HOST, LORA_PORT):
            time.sleep(0.2)

        try:
            proc = _spawn_process(
                cmd,
                _LORA_CWD,
                log_path,
                show_window=False,
                env=_build_llama_env(_LORA_CWD),
            )
        except Exception as exc:
            logging.error("LoRA spawn failed: %s", exc)
            return False
        _LORA_PROC = proc

        ready_timeout = float(os.getenv("LORA_READY_TIMEOUT", os.getenv("LLM_READY_TIMEOUT", "60")) or 60)
        ok = _wait_lora_ready(timeout_s=ready_timeout)
        if not ok:
            logging.error("LoRA timed out waiting for readiness.")
            return False

        _LORA_CMD = cmd
        _LAST_LORA_APPLIED = desired
        os.environ["LOCAL_LLM_ENDPOINT_LORA"] = f"http://{HOST}:{LORA_PORT}/v1"
        os.environ.setdefault("LOCAL_LLM_MODEL_LORA", LLM_MODEL_ALIAS)
        logging.info("LoRA applied on %s:%s (%s)", HOST, LORA_PORT, _LAST_LORA_APPLIED)
        return True


def switch_llm_lora_and_wait(active_lora: Optional[str]) -> tuple[bool, str]:
    """供 Qt 调用：切换 LoRA 并等待服务可用，返回 (ok, message)。"""
    log_path = _LOG_PATH or (_app_root() / "edge_agent_launcher.log")
    if not _LORA_CMD or not _LORA_CWD:
        if not _ensure_managed_lora_cmd(log_path):
            return False, "LoRA 服务未由本程序管理，且未允许外部重启（可设置 EDGE_AGENT_ALLOW_EXTERNAL_LLM_RESTART=true）"

    if active_lora:
        try:
            resolved = _resolve_lora_path(_app_root(), active_lora.strip())
            if not resolved or not resolved.exists():
                return False, f"LoRA 文件不存在：{active_lora}"
            active_lora = str(resolved)
        except Exception:
            pass

    ok = _restart_lora_server(log_path, active_lora or None)
    if not ok:
        return False, "LoRA 切换触发失败（可能切换过于频繁或重启失败），请稍后重试"
    return True, ""


def _start_lora_hotswap(log_path: Path) -> None:
    """启动 LoRA 热切换轮询线程。"""
    global _LLM_HOTSWAP_THREAD, _LAST_LORA_APPLIED
    enabled = os.getenv("LLM_HOTSWAP", os.getenv("EDGE_AGENT_LLM_HOTSWAP", "true")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if not enabled:
        return
    if not _LORA_CMD or not _LORA_CWD:
        return
    if _LLM_HOTSWAP_THREAD and _LLM_HOTSWAP_THREAD.is_alive():
        return
    poll_s = float(os.getenv("LLM_HOTSWAP_POLL_S", "1.0") or 1.0)
    poll_s = max(0.5, poll_s)
    root = _app_root()
    try:
        active_files = _iter_active_lora_files(root)
        active_hint = str(active_files[0]) if active_files else ""
    except Exception:
        active_hint = ""
    logging.info(
        "lora hotswap enabled (poll=%.2fs, active_file=%s, initial=%s)",
        poll_s,
        active_hint or "(auto)",
        _LAST_LORA_APPLIED or "(none)",
    )

    def loop() -> None:
        while True:
            try:
                desired = _read_active_lora(root) or ""
                if desired != _LAST_LORA_APPLIED:
                    logging.info("lora hotswap detected change: %s -> %s", _LAST_LORA_APPLIED or "(none)", desired or "(none)")
                    time.sleep(0.8)
                    desired2 = _read_active_lora(root) or ""
                    if desired2 != desired:
                        continue
                    if _restart_lora_server(log_path, desired2 or None):
                        _LAST_LORA_APPLIED = desired2 or ""
                    else:
                        logging.warning("lora hotswap restart failed (desired=%s)", desired2 or "(none)")
            except Exception:
                pass
            time.sleep(poll_s)

    _LLM_HOTSWAP_THREAD = threading.Thread(target=loop, daemon=True, name="llm_hotswap")
    _LLM_HOTSWAP_THREAD.start()


def _find_llama_exe_in(dir_path: Path) -> Optional[Path]:
    """在目录内查找 llama-server.exe。"""
    if not dir_path.exists():
        return None
    direct = dir_path / "llama-server.exe"
    if direct.exists():
        return direct
    try:
        for p in dir_path.rglob("llama-server.exe"):
            return p
    except Exception:
        return None
    return None


def _resolve_llama_exe() -> Path:
    """解析 llama-server.exe 的可用路径。"""
    env = (os.getenv("LLAMA_SERVER_DIR") or "").strip()
    candidates: list[Path] = []

    if env:
        p = Path(env)
        if not p.is_absolute():
            p = _app_root() / p
        candidates.append(p)

    root = _app_root()
    candidates += [
        root / "runtime" / "llama-cuda",
        root / "_internal" / "runtime" / "llama-cuda",
        root / "llama-server",
        root / "_internal" / "llama-server",
        root / "_internal" / "llama-b7342-bin-win-cuda-12.4-x64",
        root / "llama-b7342-bin-win-cuda-12.4-x64",
        root / "_internal",
        root,  # 最后兜底：在整个 app_root 下递归找
    ]

    for d in candidates:
        exe = _find_llama_exe_in(d)
        if exe:
            logging.info("llama-server.exe found: %s", exe.resolve())
            return exe

    tried = "\n".join([f"- {str(d)}" for d in candidates])
    die(
        "llama-server.exe not found in any expected location.",
        extra=(
            f"Tried:\n{tried}\n\n"
            f"Found dist layout hint:\n当前常见位置：{root}\\_internal\\llama-b7342-bin-win-cuda-12.4-x64\\llama-server.exe"
        ),
    )
    raise SystemExit(1)


def _start_llama_servers(log_path: Path, *, require_embeddings: bool = False) -> None:
    """启动主 LLM、Embedding 与 LoRA 服务，并处理端口占用与健康检查。"""
    global _EMB_PROC, _EMB_CMD, _EMB_CWD, _LLM_PROC, _LLM_CMD, _LLM_CWD, _LORA_PROC, _LORA_CMD, _LORA_CWD, _LLM_LAUNCH_TS
    if _port_open(HOST, LLM_PORT):
        force_restart = os.getenv("EDGE_AGENT_FORCE_LLM_RESTART", "true").strip().lower() in {"1", "true", "yes", "on"}
        if force_restart:
            if not _kill_external_llama_on_port(LLM_PORT, label="llama"):
                logging.warning("LLM port open; force restart requested but could not terminate existing server.")
        if _port_open(HOST, LLM_PORT):
            _ensure_llama_port_ready(LLM_PORT, "llama")

    llama_exe = _resolve_llama_exe()
    llama_dir = llama_exe.parent

    logging.info("llama dir: %s", llama_dir)
    logging.info("llama exe: %s", llama_exe)
    logging.info("gpu env LLAMA_N_GPU_LAYERS=%s LLAMA_DEFAULT_GPU_LAYERS=%s",
                 os.getenv("LLAMA_N_GPU_LAYERS"), os.getenv("LLAMA_DEFAULT_GPU_LAYERS"))
    logging.info("cuda backend present: %s", _cuda_backend_present(llama_exe))
    logging.info("dll ggml-cuda=%s cudart64_12=%s cublas64_12=%s cublasLt64_12=%s",
                 _dll_exists(llama_dir, "ggml-cuda.dll"),
                 _dll_exists(llama_dir, "cudart64_12.dll"),
                 _dll_exists(llama_dir, "cublas64_12.dll"),
                 _dll_exists(llama_dir, "cublasLt64_12.dll"))
    logging.info("dll load nvcuda=%s ggml-cuda=%s",
                 _try_load_dll("nvcuda.dll"),
                 _try_load_dll(llama_dir / "ggml-cuda.dll"))

    base_model = _resolve_model_path(
        "LLAMA_MODEL_PATH",
        "models",
        "Qwen3-VL-4B-Instruct",
        "Qwen3VL-4B-Instruct-Q8_0.gguf",
    )
    mmproj = _resolve_model_path(
        "LLAMA_MMPROJ_PATH",
        "models",
        "Qwen3-VL-4B-Instruct",
        "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",
    )
    embed_model = _resolve_model_path(
        "EMBED_MODEL_PATH",
        "models",
        "bge-small-zh-v1.5-gguf",
        "bge-small-zh-v1.5-q4_k_m.gguf",
    )

    if not Path(base_model).exists():
        die(f"Base model not found: {base_model}")
    if not Path(mmproj).exists():
        die(f"MMProj not found: {mmproj}")
    if not Path(embed_model).exists():
        die(f"Embedding model not found: {embed_model}")

    active_lora = _read_active_lora(_app_root())

    show_llama = os.getenv("EDGE_AGENT_LLAMA_VISIBLE", "1").strip().lower() in {"1", "true", "yes", "on"}

    gpu_available = _detect_gpu_available()
    logging.info("GPU available: %s", gpu_available)

    n_gpu_layers = _default_gpu_layers(llama_exe)

    if not _port_open(HOST, LLM_PORT):
        llm_cmd = [
            str(llama_exe),
            "-m",
            str(base_model),
            "--mmproj",
            str(mmproj),
            "--host",
            "0.0.0.0",
            "--port",
            str(LLM_PORT),
            "--alias",
            LLM_MODEL_ALIAS,
            "-c",
            "8192",
            "--n-gpu-layers",
            n_gpu_layers,
            "--threads",
            "12",
            "--threads-batch",
            "12",
            "--batch-size",
            "1024",
            "--ubatch-size",
            "256",
            "--temp",
            "0.7",
            "--top-k",
            "40",
            "--top-p",
            "0.9",
            "--repeat-penalty",
            "1.1",
            "-n",
            "-1",
            "--verbose",
        ]
        logging.info("starting llama-server (llm) on %s:%s (n_gpu_layers=%s)", HOST, LLM_PORT, n_gpu_layers)
        _LLM_CMD = llm_cmd
        _LLM_CWD = llama_dir
        _LLM_PROC = _spawn_process(
            llm_cmd,
            llama_dir,
            log_path,
            show_window=show_llama,
            env=_build_llama_env(llama_dir),
        )
        _LLM_LAUNCH_TS = time.time()
    else:
        logging.info("llm port already open: %s", LLM_PORT)

    # 启动 LoRA 专用服务并开启热切换，即使 embedding 启动失败也不影响。
    _ensure_managed_lora_cmd(log_path)
    try:
        _restart_lora_server(log_path, active_lora or None)
    except Exception as exc:
        logging.warning("LoRA server start skipped: %s", exc)
    _start_lora_hotswap(log_path)

    emb_ctx = os.getenv("EMB_SERVER_CTX", os.getenv("EMB_CTX", "512")).strip() or "512"
    emb_threads = os.getenv("EMB_THREADS", "8").strip() or "8"
    # 批大小需大于单条输入 token，避免 “increase the physical batch size”
    emb_batch = os.getenv("EMB_SERVER_BATCH_SIZE", "2048").strip() or "2048"
    emb_ubatch = os.getenv("EMB_SERVER_UBATCH_SIZE", "512").strip() or "512"
    emb_pooling = os.getenv("EMB_POOLING", "mean").strip() or "mean"
    emb_cmd = [
        str(llama_exe),
        "-m",
        str(embed_model),
        "--host",
        HOST,
        "--port",
        str(EMB_PORT),
        "--alias",
        EMB_MODEL_ALIAS,
        "--embeddings",
        "--pooling",
        emb_pooling,
        "-c",
        emb_ctx,
        "--n-gpu-layers",
        "0",
        "--threads",
        emb_threads,
        "--threads-batch",
        emb_threads,
        "--batch-size",
        emb_batch,
        "--ubatch-size",
        emb_ubatch,
    ]
    global _EMB_CMD, _EMB_CWD
    _EMB_CMD = emb_cmd
    _EMB_CWD = llama_dir
    logging.info("embedding cmd: %s", " ".join(emb_cmd))
    emb_force_restart = os.getenv("EMB_FORCE_RESTART", "true").lower() in {"1", "true", "yes", "on"}
    max_retries = int(os.getenv("EMB_START_RETRIES", "5"))
    ready_timeout = float(os.getenv("EMB_READY_TIMEOUT", "15"))
    retry_delay = float(os.getenv("EMB_RETRY_DELAY", "2"))
    emb_ready = False
    for attempt in range(1, max_retries + 1):
        if _port_open(HOST, EMB_PORT):
            if emb_force_restart:
                logging.info("embedding port open; force restart enabled")
                if _restart_embedding_server(log_path):
                    emb_ready = True
                    break
            if _wait_embeddings_ready(f"http://{HOST}:{EMB_PORT}/v1", EMB_MODEL_ALIAS, timeout_s=6.0):
                emb_ready = True
                break
            logging.warning(
                "embedding port open but not ready (attempt %s/%s)", attempt, max_retries
            )
            _log_port_diagnosis(
                EMB_PORT,
                "embeddings",
                [f"http://{HOST}:{EMB_PORT}/health", f"http://{HOST}:{EMB_PORT}/v1/models"],
            )
        else:
            logging.info(
                "starting llama-server (embeddings) on %s:%s (attempt %s/%s)",
                HOST,
                EMB_PORT,
                attempt,
                max_retries,
            )
            proc = _spawn_process(
                emb_cmd,
                llama_dir,
                log_path,
                show_window=show_llama,
                env=_build_llama_env(llama_dir),
            )
            _EMB_PROC = proc
            if _wait_embeddings_ready(f"http://{HOST}:{EMB_PORT}/v1", EMB_MODEL_ALIAS, timeout_s=ready_timeout):
                emb_ready = True
                break
            try:
                if proc.poll() is None:
                    proc.terminate()
            except Exception:
                pass
            _log_port_diagnosis(
                EMB_PORT,
                "embeddings",
                [f"http://{HOST}:{EMB_PORT}/health", f"http://{HOST}:{EMB_PORT}/v1/models"],
            )
        time.sleep(retry_delay)

    if not emb_ready:
        _log_port_diagnosis(
            EMB_PORT,
            "embeddings",
            [f"http://{HOST}:{EMB_PORT}/health", f"http://{HOST}:{EMB_PORT}/v1/models"],
        )
        msg = "Embedding server did not become ready in time."
        if require_embeddings:
            die(msg)
        logging.error(msg)
        return


def _run_uvicorn() -> None:
    """启动 uvicorn 后端服务（运行在独立线程）。"""
    global _SERVER_REF, _SERVER_THREAD_ERR
    try:
        import uvicorn
        import src.server  # 确保打包时包含后端模块
    except Exception:
        _SERVER_THREAD_ERR = traceback.format_exc()
        logging.error("uvicorn import failed:\n%s", _SERVER_THREAD_ERR)
        return
    config = uvicorn.Config(
        "src.server:app",
        host=HOST,
        port=API_PORT,
        log_level="info",
        access_log=False,
        loop="asyncio",
        log_config=None,
    )
    server = uvicorn.Server(config)
    _SERVER_REF = server
    try:
        logging.info("uvicorn starting on %s:%s", HOST, API_PORT)
        server.run()
        logging.warning("uvicorn server stopped.")
    except Exception:
        _SERVER_THREAD_ERR = traceback.format_exc()
        logging.error("uvicorn server crashed:\n%s", _SERVER_THREAD_ERR)


def _start_api_server() -> None:
    """启动 API 服务并等待健康检查。"""
    global _SERVER_THREAD, _SERVER_THREAD_STARTED_AT, _SERVER_THREAD_ERR
    if _port_open(HOST, API_PORT) and not _healthz_ok():
        _log_port_diagnosis(API_PORT, "api", [_healthz_url()])
        die(f"Port {API_PORT} is in use by another process.")
    if _healthz_ok():
        logging.info("backend already running on %s:%s", HOST, API_PORT)
        return
    _SERVER_THREAD_ERR = None
    _SERVER_THREAD_STARTED_AT = time.time()
    _SERVER_THREAD = threading.Thread(target=_run_uvicorn, daemon=True)
    _SERVER_THREAD.start()
    health_timeout = float(os.getenv("EDGE_AGENT_HEALTH_TIMEOUT", "90") or 90)
    if not _wait_healthz(timeout_s=health_timeout):
        thread_alive = bool(_SERVER_THREAD and _SERVER_THREAD.is_alive())
        logging.error(
            "backend health check timed out after %.1fs (thread_alive=%s)",
            health_timeout,
            thread_alive,
        )
        if _SERVER_THREAD_ERR:
            logging.error("uvicorn thread error:\n%s", _SERVER_THREAD_ERR)
        _log_port_diagnosis(API_PORT, "api", [_healthz_url()])
        die("Backend health check timed out.")


def _cleanup_processes() -> None:
    """清理启动器创建的子进程与日志句柄。"""
    for proc in list(_PROCESSES):
        try:
            if proc.poll() is None:
                proc.terminate()
        except Exception:
            pass
    for handle in list(_LOG_HANDLES):
        try:
            handle.close()
        except Exception:
            pass
    _LOG_HANDLES.clear()
    if _SERVER_REF is not None:
        try:
            _SERVER_REF.should_exit = True
        except Exception:
            pass


def _prepare_env(root: Path) -> None:
    """设置默认环境变量（端口、RAG 预算、缓存、守卫策略等）。"""
    os.environ.setdefault("EDGE_AGENT_APP_ROOT", str(root))
    os.environ.setdefault("EDGE_AGENT_URL", f"http://{HOST}:{API_PORT}")
    os.environ.setdefault("EDGE_AGENT_AUTOSTART", "0")
    os.environ.setdefault("EDGE_AGENT_APP_ID", APP_ID)
    os.environ.setdefault("EDGE_AGENT_VERSION", APP_VERSION)
    os.environ.setdefault("KUZU_RESET_ON_START", "false")
    os.environ.setdefault("LOCAL_LLM_ENDPOINT", f"http://{HOST}:{LLM_PORT}/v1")
    os.environ.setdefault("LOCAL_LLM_MODEL", LLM_MODEL_ALIAS)
    os.environ.setdefault("LLAMA_EMB_ENDPOINT", f"http://{HOST}:{EMB_PORT}/v1")
    os.environ.setdefault("LLAMA_EMB_MODEL", EMB_MODEL_ALIAS)
    os.environ.setdefault("EMB_DIM", "512")
    os.environ.setdefault("EMB_SERVER_CTX", os.getenv("EMB_CTX", "512") or "512")
    os.environ.setdefault("EMB_SERVER_BATCH_SIZE", "2048")
    os.environ.setdefault("EMB_SERVER_UBATCH_SIZE", "512")
    os.environ.setdefault("EMB_THREADS", "8")
    os.environ.setdefault("EMB_FORCE_RESTART", "true")
    os.environ.setdefault("EMB_BATCH_SIZE", "1")
    os.environ.setdefault("EMB_CLIENT_BATCH_TEXTS", "1")
    # 限制单条 embedding 输入长度，避免 500
    os.environ.setdefault("EMB_CHUNK_MAX_TOKENS", "192")
    os.environ.setdefault("EMB_CHUNK_STRIDE_TOKENS", "0")
    os.environ.setdefault("EMB_MAX_CHARS", "400")
    os.environ.setdefault("EDGE_AGENT_EMB_MAX_CONCURRENCY", os.getenv("EMB_MAX_CONCURRENCY", "1"))
    os.environ.setdefault("EMB_QUEUE_TIMEOUT", "30")
    os.environ.setdefault("EDGE_AGENT_EMB_QUEUE_TIMEOUT", os.getenv("EMB_QUEUE_TIMEOUT", "30"))
    os.environ.setdefault("EMB_BG_QUEUE_TIMEOUT", os.getenv("EMB_BG_QUEUE_TIMEOUT", "0.2"))

    # LLM 并发与后台槽位（保障画像等后台任务能排队执行）
    os.environ.setdefault("LLM_MAX_CONCURRENCY", "2")
    os.environ.setdefault("LLM_FG_SLOTS", "1")
    os.environ.setdefault("LLM_BG_SLOTS", "1")
    os.environ.setdefault("LLM_BG_QUEUE_TIMEOUT", "30")

    # RAG prompt 预算（命中多时避免 prompt 过长导致延迟/抖动）
    os.environ.setdefault("EDGE_AGENT_RAG_BUDGET_ENABLE", "true")
    os.environ.setdefault("EDGE_AGENT_RAG_MAX_ITEMS", "8")
    os.environ.setdefault("EDGE_AGENT_RAG_MAX_TOKENS", "1200")
    os.environ.setdefault("EDGE_AGENT_RAG_ITEM_MAX_TOKENS", "220")
    os.environ.setdefault("EDGE_AGENT_RAG_MIN_ITEMS", "3")
    os.environ.setdefault("EDGE_AGENT_RAG_TOKEN_ESTIMATOR", "approx")

    # RAG 缓存与热优先（不改存储结构，只加逻辑层护栏）
    os.environ.setdefault("EDGE_AGENT_QUERY_EMB_CACHE_ENABLE", "true")
    os.environ.setdefault("EDGE_AGENT_QUERY_EMB_CACHE_TTL_SEC", "1800")
    os.environ.setdefault("EDGE_AGENT_QUERY_EMB_CACHE_MAX", "512")
    os.environ.setdefault("EDGE_AGENT_QUERY_EMB_CACHE_MAX_CHARS", "2048")

    os.environ.setdefault("EDGE_AGENT_RAG_CACHE_ENABLE", "true")
    os.environ.setdefault("EDGE_AGENT_RAG_CACHE_TTL_SEC", "300")
    os.environ.setdefault("EDGE_AGENT_RAG_CACHE_MAX", "256")
    os.environ.setdefault("EDGE_AGENT_RAG_CACHE_LOG", "false")

    # 候选集缓存（优先使用；便于后续调 rerank/预算而不影响命中率）
    os.environ.setdefault("EDGE_AGENT_RAG_CAND_CACHE_ENABLE", os.environ.get("EDGE_AGENT_RAG_CACHE_ENABLE", "true"))
    os.environ.setdefault("EDGE_AGENT_RAG_CAND_CACHE_TTL_SEC", os.environ.get("EDGE_AGENT_RAG_CACHE_TTL_SEC", "300"))
    os.environ.setdefault("EDGE_AGENT_RAG_CAND_CACHE_MAX", os.environ.get("EDGE_AGENT_RAG_CACHE_MAX", "256"))
    os.environ.setdefault("EDGE_AGENT_RAG_CAND_CACHE_LOG", "false")
    os.environ.setdefault("EDGE_AGENT_RAG_CAND_CACHE_VERSION", "1")
    os.environ.setdefault("EDGE_AGENT_RAG_CAND_PREVIEW_CHARS", "800")
    os.environ.setdefault("EDGE_AGENT_RAG_SCHEDULE_CAND_CACHE_ENABLE", "true")
    os.environ.setdefault("EDGE_AGENT_RAG_SCHEDULE_CAND_CACHE_TTL_SEC", "120")
    os.environ.setdefault("EDGE_AGENT_RAG_SCHEDULE_CAND_CACHE_MAX", "128")

    os.environ.setdefault("EDGE_AGENT_RAG_HOT_FIRST_ENABLE", "true")
    os.environ.setdefault("EDGE_AGENT_RAG_HOT_DAYS", "30")
    os.environ.setdefault("EDGE_AGENT_RAG_TOPK_HOT", "12")
    os.environ.setdefault("EDGE_AGENT_RAG_TOPK_TOTAL", "24")
    os.environ.setdefault("EDGE_AGENT_RAG_HOT_MIN_HITS", "4")

    # rerank doc embedding cache（稳定 rerank 延迟）
    os.environ.setdefault("EDGE_AGENT_RERANK_DOC_EMB_CACHE_ENABLE", "true")
    os.environ.setdefault("EDGE_AGENT_RERANK_DOC_EMB_CACHE_TTL_SEC", "1800")
    os.environ.setdefault("EDGE_AGENT_RERANK_DOC_EMB_CACHE_MAX", "2048")
    os.environ.setdefault("EDGE_AGENT_RERANK_DOC_EMB_CACHE_LOG", "false")

    # 让写回任务不被资源守卫长期阻塞（聊天记忆必须及时落库）
    os.environ.setdefault("WRITE_TASK_RESOURCE_GUARD", "false")
    os.environ.setdefault("WRITE_TASK_CPU_MAX", "95")
    os.environ.setdefault("WRITE_TASK_GPU_MAX", "95")

    # merge 阶段预算（防止融合器 prompt 再次膨胀）
    os.environ.setdefault("EDGE_AGENT_MERGE_BUDGET_ENABLE", "true")
    os.environ.setdefault("EDGE_AGENT_MERGE_MAX_TOKENS", "1400")
    os.environ.setdefault("EDGE_AGENT_MERGE_DIRECT_ANSWER_MAX_TOKENS", "280")
    os.environ.setdefault("EDGE_AGENT_MERGE_RAG_ANSWER_MAX_TOKENS", "450")
    os.environ.setdefault("EDGE_AGENT_MERGE_MEMORY_MAX_TOKENS", "650")
    os.environ.setdefault("EDGE_AGENT_MERGE_TOKEN_ESTIMATOR", "approx")
    os.environ.setdefault("EDGE_AGENT_MERGE_RAG_TRUNC_STRATEGY", "head_tail")
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.chdir(root)


def main() -> int:
    import multiprocessing

    multiprocessing.freeze_support()
    _ensure_utf8_stdio()
    root = _app_root()
    log_path = _setup_logging()
    global _LOG_PATH
    _LOG_PATH = log_path
    _prepare_env(root)
    active_file = _ensure_active_lora_env(root)
    logging.info("ACTIVE_LORA_FILE: %s", active_file)
    _acquire_lock()
    atexit.register(_release_lock)
    atexit.register(_cleanup_processes)
    _kill_ports_on_startup()

    if not _healthz_ok():
        if _port_open(HOST, API_PORT) and not _healthz_ok():
            _log_port_diagnosis(API_PORT, "api", [_healthz_url()])
            die(f"Port {API_PORT} is in use by another process.")
        logging.info("starting backend (uvicorn)")
        # 拉起后端 API 服务
        _start_api_server()
        require_embeddings = (os.getenv("EDGE_AGENT_EMB_REQUIRED", "false") or "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        # 启动 LLM/Embedding/LoRA 服务
        _start_llama_servers(log_path, require_embeddings=require_embeddings)
        # 启动端口看护线程（自动重启）
        _start_embedding_watchdog(log_path)
        _start_llm_watchdog(log_path)
        _start_api_watchdog(log_path)

    os.environ.setdefault("EDGE_AGENT_BACKEND_MANAGED", "1")
    from qt_client import main as qt_main

    # 进入 Qt 客户端主循环
    return qt_main.main()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        detail = traceback.format_exc()
        hint = ""
        if "DLL load failed" in detail:
            hint = "DLL load failed: install VC++ Redistributable or required GPU drivers."
        die("Launcher crashed.", extra=f"{detail}\n{hint}".strip())
