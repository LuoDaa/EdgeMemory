from __future__ import annotations

import html
import importlib.util
import logging
import math
import os
import json
import re
import socket
import subprocess
import sys
import time
import uuid
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests
from PySide6 import QtCore, QtGui, QtWidgets

try:
    from PySide6 import QtWebEngineCore, QtWebEngineWidgets
    WEBENGINE_AVAILABLE = True
except Exception:
    QtWebEngineCore = None
    QtWebEngineWidgets = None
    WEBENGINE_AVAILABLE = False

try:
    from PySide6 import QtMultimedia
    QT_MULTIMEDIA_AVAILABLE = True
except Exception:
    QtMultimedia = None
    QT_MULTIMEDIA_AVAILABLE = False

try:
    import winsound
    HAVE_WINSOUND = True
except Exception:
    winsound = None
    HAVE_WINSOUND = False


DEFAULT_BASE_URL = os.getenv("EDGE_AGENT_URL", "http://127.0.0.1:8003").rstrip("/")
MAX_HISTORY = 4
EPHEMERAL_MAX_FILES = int(os.getenv("EPHEMERAL_MAX_FILES", "6"))
EPHEMERAL_MAX_IMAGES = int(os.getenv("EPHEMERAL_MAX_IMAGES", "2"))
EPHEMERAL_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_LOG_HANDLE = None
_STDIO_LOCK = QtCore.QMutex()


class _TimestampedWriter:
    def __init__(self, fh) -> None:
        self._fh = fh
        self._buf = ""

    def write(self, s: str) -> int:
        if not s:
            return 0
        raw_len = len(s)
        try:
            _STDIO_LOCK.lock()
            self._buf += str(s)
            while "\n" in self._buf:
                line, rest = self._buf.split("\n", 1)
                self._buf = rest
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                self._fh.write(f"{ts} {line}\n")
            self._fh.flush()
            return raw_len
        finally:
            try:
                _STDIO_LOCK.unlock()
            except Exception:
                pass

    def flush(self) -> None:
        try:
            _STDIO_LOCK.lock()
            if self._buf:
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                self._fh.write(f"{ts} {self._buf}")
                self._buf = ""
            self._fh.flush()
        finally:
            try:
                _STDIO_LOCK.unlock()
            except Exception:
                pass

    @property
    def encoding(self) -> str:
        return getattr(self._fh, "encoding", "utf-8")

    def isatty(self) -> bool:
        return False

    def fileno(self) -> int:
        try:
            return int(self._fh.fileno())
        except Exception:
            return -1


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except Exception:
        return default


def _parse_float(value: str | None, default: float) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except Exception:
        return default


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


def _get_app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return _find_repo_root(Path(__file__).resolve())


def _resolve_packaged_path(app_root: Path, relative: str | Path) -> Path:
    rel = Path(relative)
    candidates = [
        app_root / rel,
        app_root / "_internal" / rel,
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        base = Path(meipass)
        candidates.extend(
            [
                base / rel,
                base / "_internal" / rel,
            ]
        )
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def _load_logo_pixmap(app_root: Path, size: int) -> Optional[QtGui.QPixmap]:
    candidates = [
        Path("core") / "src" / "logo" / "EdgeMemory-黑.png",
        Path("src") / "logo" / "EdgeMemory-黑.png",
    ]
    for rel in candidates:
        path = _resolve_packaged_path(app_root, rel)
        if not path.exists():
            continue
        pix = QtGui.QPixmap(str(path))
        if pix.isNull():
            continue
        return pix.scaled(size, size, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
    return None


def _session_state_path(app_root: Path) -> Path:
    env_path = os.getenv("EDGE_AGENT_SESSION_FILE", "").strip()
    if env_path:
        return Path(env_path)
    return app_root / "data" / "session.json"


def _load_session_state(app_root: Path) -> Dict[str, Any]:
    path = _session_state_path(app_root)
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return {}


def _save_session_state(app_root: Path, state: Dict[str, Any]) -> bool:
    path = _session_state_path(app_root)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(state, ensure_ascii=True, separators=(",", ":"))
        path.write_text(payload, encoding="utf-8")
        return True
    except Exception:
        return False


def _clear_session_state(app_root: Path) -> None:
    path = _session_state_path(app_root)
    try:
        if path.exists():
            path.unlink()
    except Exception:
        pass


def _resolve_lora_root(app_root: Path) -> Path:
    candidates = [
        app_root / "tools" / "mount_lora",
        app_root / "_internal" / "tools" / "mount_lora",
        app_root / "mount_lora",
        app_root / "_internal" / "mount_lora",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def _resolve_lora_path(app_root: Path, lora_root: Path, raw_path: str) -> Optional[Path]:
    if not raw_path:
        return None
    path = Path(raw_path)
    if path.is_absolute():
        return path if path.exists() else None
    candidates = [
        app_root / path,
        app_root / "_internal" / path,
        lora_root / path,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    name = path.name
    for base in (
        lora_root,
        app_root / "_internal" / "tools" / "mount_lora",
        app_root / "_internal" / "mount_lora",
    ):
        gguf = base / "lora_GGUF" / name
        if gguf.exists():
            return gguf
    return None


def _read_active_lora_path(lora_root: Path) -> Optional[Path]:
    active_file = Path(os.getenv("ACTIVE_LORA_FILE", str(lora_root / "active_lora.txt")))
    try:
        if active_file.exists():
            line = active_file.read_text(encoding="utf-8").strip().splitlines()
            if line:
                app_root = _get_app_root()
                return _resolve_lora_path(app_root, lora_root, line[0].strip())
    except Exception:
        return None
    return None


def _find_latest_lora(lora_root: Path) -> Optional[Path]:
    gguf_dir = lora_root / "lora_GGUF"
    if not gguf_dir.exists():
        return None
    candidates = []
    try:
        candidates = list(gguf_dir.glob("*.gguf"))
    except Exception:
        return None
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _list_lora_candidates(lora_root: Path) -> List[Path]:
    gguf_dir = lora_root / "lora_GGUF"
    if not gguf_dir.exists():
        return []
    try:
        files = list(gguf_dir.glob("*.gguf"))
    except Exception:
        return []
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files


def _write_active_lora_path(lora_root: Path, target: Optional[Path]) -> bool:
    active_file = Path(os.getenv("ACTIVE_LORA_FILE", str(lora_root / "active_lora.txt")))
    try:
        active_file.parent.mkdir(parents=True, exist_ok=True)
        if target is None:
            active_file.write_text("", encoding="utf-8")
        else:
            app_root = _get_app_root()
            value = str(target)
            try:
                value = str(target.resolve().relative_to(app_root))
            except Exception:
                pass
            active_file.write_text(value, encoding="utf-8")
        return True
    except Exception:
        return False


def _is_local_base_url(base_url: str) -> bool:
    try:
        parsed = urlparse(base_url)
    except Exception:
        return False
    host = (parsed.hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def _find_start_script() -> Optional[Path]:
    candidates: List[Path] = []
    env_path = os.getenv("EDGE_AGENT_START_SCRIPT", "").strip()
    if env_path:
        candidates.append(Path(env_path))
    root = _get_app_root()
    candidates.append(root / "scripts" / "start_llama_and_server.ps1")
    candidates.append(root / "start_llama_and_server.ps1")
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "scripts" / "start_llama_and_server.ps1")
        candidates.append(Path(meipass) / "start_llama_and_server.ps1")
    for path in candidates:
        try:
            if path.exists():
                return path
        except Exception:
            continue
    return None


def _launch_backend_script() -> bool:
    if os.getenv("EDGE_AGENT_BACKEND_MANAGED", "").strip().lower() in {"1", "true", "yes", "on"}:
        return True
    try:
        host = "127.0.0.1"
        port = int(os.getenv("EDGE_AGENT_API_PORT", "8003"))
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex((host, port)) == 0:
                return True
    except Exception:
        pass
    script = _find_start_script()
    if not script:
        return False
    cmd = [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(script),
    ]
    env = os.environ.copy()
    env["EDGE_AGENT_SILENT_LOCK"] = "1"
    creationflags = 0
    if os.name == "nt":
        creationflags |= getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        creationflags |= getattr(subprocess, "DETACHED_PROCESS", 0)
        creationflags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        subprocess.Popen(
            cmd,
            cwd=str(script.parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            creationflags=creationflags,
        )
        return True
    except Exception:
        return False


def _probe_health(base_url: str, timeout_s: float = 2.0) -> bool:
    url = f"{base_url.rstrip('/')}/health"
    try:
        resp = requests.get(url, timeout=timeout_s)
        return resp.ok
    except Exception:
        return False


def _ensure_log_bom(log_path: Path) -> None:
    try:
        if not log_path.exists() or log_path.stat().st_size == 0:
            log_path.write_bytes(b"\xef\xbb\xbf")
    except Exception:
        pass


def _setup_logging() -> Path:
    global _LOG_HANDLE
    log_name = os.getenv("EDGE_AGENT_LOG_FILE", "edge_agent.log").strip() or "edge_agent.log"
    base_dir = _get_app_root()
    log_path = (base_dir / log_name).resolve()
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        _ensure_log_bom(log_path)
        handler = logging.FileHandler(log_path, encoding="utf-8")
    except Exception:
        log_path = (Path.cwd() / log_name).resolve()
        _ensure_log_bom(log_path)
        handler = logging.FileHandler(log_path, encoding="utf-8")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[handler],
    )
    try:
        _LOG_HANDLE = open(log_path, "a", encoding="utf-8", buffering=1)
        sys.stdout = _TimestampedWriter(_LOG_HANDLE)
        sys.stderr = _TimestampedWriter(_LOG_HANDLE)
    except Exception:
        pass
    logging.info("log file: %s", log_path)
    return log_path


class ApiError(RuntimeError):
    pass


@dataclass
class ApiResult:
    ok: bool
    data: Dict[str, Any]


def _raise_for_status(resp: requests.Response) -> Dict[str, Any]:
    try:
        payload = resp.json()
    except Exception:
        payload = {}
    if resp.ok:
        return payload if isinstance(payload, dict) else {"data": payload}
    detail = payload.get("detail") if isinstance(payload, dict) else None
    msg = detail or resp.text or f"请求失败: 状态码 {resp.status_code}"
    raise ApiError(msg)


class ApiClient:
    def __init__(self, base_url: str, timeout_s: int = 90) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def set_base_url(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def chat(
        self,
        *,
        query: str,
        messages: List[Dict[str, str]],
        user_id: str,
        thread_id: str,
        deep_think: bool = True,
    ) -> ApiResult:
        url = f"{self.base_url}/chat"
        payload = {
            "query": query,
            "messages": messages,
            "user_id": user_id,
            "thread_id": thread_id,
            "deep_think": deep_think,
        }
        resp = requests.post(url, json=payload, timeout=self.timeout_s)
        data = _raise_for_status(resp)
        return ApiResult(ok=True, data=data)

    def chat_compare(
        self,
        *,
        query: str,
        messages: List[Dict[str, str]],
        user_id: str,
        thread_id: str,
    ) -> ApiResult:
        url = f"{self.base_url}/chat_compare"
        payload = {
            "query": query,
            "messages": messages,
            "user_id": user_id,
            "thread_id": thread_id,
        }
        resp = requests.post(url, json=payload, timeout=self.timeout_s)
        data = _raise_for_status(resp)
        return ApiResult(ok=True, data=data)

    def upload(self, *, file_path: str, user_id: str | None = None, thread_id: str | None = None) -> ApiResult:
        url = f"{self.base_url}/upload"
        with open(file_path, "rb") as f:
            files = {"file": (os.path.basename(file_path), f)}
            data = {}
            if user_id:
                data["user_id"] = user_id
            if thread_id:
                data["thread_id"] = thread_id
            resp = requests.post(url, files=files, data=data, timeout=self.timeout_s)
        data = _raise_for_status(resp)
        return ApiResult(ok=True, data=data)

    def clear_ephemeral(self, *, thread_id: str, user_id: str | None = None) -> ApiResult:
        url = f"{self.base_url}/ephemeral_clear"
        payload = {"thread_id": thread_id}
        if user_id:
            payload["user_id"] = user_id
        resp = requests.post(url, json=payload, timeout=min(self.timeout_s, 10))
        data = _raise_for_status(resp)
        return ApiResult(ok=True, data=data)

    def upload_status(self, *, job_id: str) -> ApiResult:
        url = f"{self.base_url}/upload_status/{job_id}"
        resp = requests.get(url, timeout=self.timeout_s)
        data = _raise_for_status(resp)
        return ApiResult(ok=True, data=data)

    def finetune_run(self) -> ApiResult:
        url = f"{self.base_url}/finetune/run"
        resp = requests.post(url, timeout=self.timeout_s)
        data = _raise_for_status(resp)
        return ApiResult(ok=True, data=data)

    def finetune_status(self, *, job_id: str) -> ApiResult:
        url = f"{self.base_url}/finetune/status/{job_id}"
        resp = requests.get(url, timeout=self.timeout_s)
        data = _raise_for_status(resp)
        return ApiResult(ok=True, data=data)

    def chat_ephemeral(self, *, file_path: str, query: str) -> ApiResult:
        url = f"{self.base_url}/chat_ephemeral"
        with open(file_path, "rb") as f:
            files = {"file": (os.path.basename(file_path), f)}
            data = {"query": query}
            resp = requests.post(url, files=files, data=data, timeout=self.timeout_s)
        payload = _raise_for_status(resp)
        return ApiResult(ok=True, data=payload)

    def chat_ephemeral_multi(self, *, file_paths: List[str], query: str) -> ApiResult:
        url = f"{self.base_url}/chat_ephemeral_multi"
        files: List[Tuple[str, Tuple[str, Any]]] = []
        handles: List[Any] = []
        try:
            for path in file_paths:
                handle = open(path, "rb")
                handles.append(handle)
                files.append(("files", (os.path.basename(path), handle)))
            data = {"query": query}
            resp = requests.post(url, files=files, data=data, timeout=self.timeout_s)
        finally:
            for handle in handles:
                try:
                    handle.close()
                except Exception:
                    pass
        payload = _raise_for_status(resp)
        return ApiResult(ok=True, data=payload)

    def graph(self, *, user_id: str, limit: int = 200) -> ApiResult:
        url = f"{self.base_url}/api/graph"
        resp = requests.get(
            url, params={"user_id": user_id, "limit": limit}, timeout=self.timeout_s
        )
        data = _raise_for_status(resp)
        return ApiResult(ok=True, data=data)

    def profile_summary(self, *, user_id: str, limit: int = 120) -> ApiResult:
        url = f"{self.base_url}/api/profile_summary"
        resp = requests.get(
            url, params={"user_id": user_id, "limit": limit}, timeout=self.timeout_s
        )
        data = _raise_for_status(resp)
        return ApiResult(ok=True, data=data)

    def graph_memory_create(
        self,
        *,
        user_id: str,
        text: str,
        memory_type: str,
        sensitivity: str,
        importance: float,
    ) -> ApiResult:
        url = f"{self.base_url}/api/graph/memory"
        payload = {
            "user_id": user_id,
            "text": text,
            "memory_type": memory_type,
            "sensitivity": sensitivity,
            "importance": importance,
        }
        resp = requests.post(url, json=payload, timeout=self.timeout_s)
        data = _raise_for_status(resp)
        return ApiResult(ok=True, data=data)

    def graph_memory_update(
        self,
        *,
        mem_id: str,
        text: str,
        memory_type: str,
        sensitivity: str,
        importance: float,
    ) -> ApiResult:
        url = f"{self.base_url}/api/graph/memory/{mem_id}"
        payload = {
            "text": text,
            "memory_type": memory_type,
            "sensitivity": sensitivity,
            "importance": importance,
        }
        resp = requests.put(url, json=payload, timeout=self.timeout_s)
        data = _raise_for_status(resp)
        return ApiResult(ok=True, data=data)

    def graph_memory_delete(self, *, mem_id: str) -> ApiResult:
        url = f"{self.base_url}/api/graph/memory/{mem_id}"
        resp = requests.delete(url, timeout=self.timeout_s)
        data = _raise_for_status(resp)
        return ApiResult(ok=True, data=data)

    def lance_graph(self, *, user_id: str, limit: int = 120) -> ApiResult:
        url = f"{self.base_url}/api/lance_graph"
        resp = requests.get(
            url, params={"user_id": user_id, "limit": limit}, timeout=self.timeout_s
        )
        data = _raise_for_status(resp)
        return ApiResult(ok=True, data=data)


class WorkerSignals(QtCore.QObject):
    finished = QtCore.Signal(object)
    error = QtCore.Signal(str)


class Worker(QtCore.QRunnable):
    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.signals = WorkerSignals()

    def run(self) -> None:
        try:
            result = self.fn(*self.args, **self.kwargs)
        except Exception as exc:  # pragma: no cover
            self.signals.error.emit(str(exc))
            return
        self.signals.finished.emit(result)


class BlockingOverlay(QtWidgets.QFrame):
    def __init__(self, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("blockingOverlay")
        self.setVisible(False)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setAutoFillBackground(False)
        self.setStyleSheet(
            """
            QFrame#blockingOverlay {
                background-color: rgba(255, 255, 255, 235);
            }
            QLabel#blockingOverlayTitle {
                font-size: 16px;
                color: #0f172a;
            }
            """
        )

        self.title = QtWidgets.QLabel("处理中…")
        self.title.setObjectName("blockingOverlayTitle")
        self.title.setAlignment(QtCore.Qt.AlignCenter)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 0)  # indeterminate
        self.progress.setFixedWidth(360)

        box = QtWidgets.QVBoxLayout()
        box.setSpacing(12)
        box.addStretch(1)
        box.addWidget(self.title, alignment=QtCore.Qt.AlignHCenter)
        box.addWidget(self.progress, alignment=QtCore.Qt.AlignHCenter)
        box.addStretch(2)
        self.setLayout(box)

    def set_message(self, text: str) -> None:
        self.title.setText(text or "处理中…")

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        self.raise_()
        self.setFocus()
        self.grabKeyboard()

    def hideEvent(self, event: QtGui.QHideEvent) -> None:
        try:
            self.releaseKeyboard()
        except Exception:
            pass
        super().hideEvent(event)


def _guess_audio_ext(payload: bytes) -> str:
    if payload.startswith(b"RIFF") and b"WAVE" in payload[:12]:
        return ".wav"
    if payload.startswith(b"ID3") or payload[:2] == b"\xff\xfb":
        return ".mp3"
    return ".wav"


class TTSManager(QtCore.QObject):
    def __init__(self, pool: QtCore.QThreadPool, app_root: Path, parent: Optional[QtCore.QObject] = None) -> None:
        super().__init__(parent)
        self.pool = pool
        self.app_root = app_root
        self.enabled = False
        self._req_id = 0
        self._tts_client = None
        self._tts_client_error: Optional[str] = None
        self._tts_cls = None
        self._player = None
        self._audio_output = None

    def _tts_debug_context(self) -> str:
        try:
            voice_path = self._resolve_voice_path()
        except Exception as exc:
            voice_path = f"error:{exc}"
        try:
            api_path = self._resolve_tts_api()
        except Exception as exc:
            api_path = f"error:{exc}"
        base_url = os.getenv("EDGE_AGENT_TTS_URL", "").strip()
        if not base_url and self._tts_client is not None and hasattr(self._tts_client, "url"):
            base_url = getattr(self._tts_client, "url", "")
        token_set = bool(os.getenv("EDGE_AGENT_TTS_TOKEN", "").strip())
        return (
            "tts_api="
            + str(api_path)
            + " voice_file="
            + str(voice_path)
            + " base_url="
            + (base_url or "unset")
            + " token="
            + ("set" if token_set else "unset")
        )

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        if not self.enabled:
            self.stop()

    def stop(self) -> None:
        self._req_id += 1
        if QT_MULTIMEDIA_AVAILABLE and self._player is not None:
            self._player.stop()
        if HAVE_WINSOUND and winsound is not None:
            winsound.PlaySound(None, winsound.SND_PURGE)

    def speak(self, text: str) -> None:
        if not self.enabled:
            return
        cleaned = self._clean_text(text)
        if not cleaned:
            return
        self._req_id += 1
        req_id = self._req_id
        worker = Worker(self._synthesize, req_id, cleaned)
        worker.signals.finished.connect(self._on_tts_ready)
        worker.signals.error.connect(self._on_tts_error)
        self.pool.start(worker)

    def close(self) -> None:
        if self._tts_client and hasattr(self._tts_client, "close"):
            try:
                self._tts_client.close()
            except Exception:
                pass
        self._tts_client = None

    def _clean_text(self, text: str) -> str:
        msg = (text or "").strip()
        if not msg:
            return ""
        msg = re.sub(r"^\\[(Base|LoRA|Error)\\]\\s*", "", msg, flags=re.I)
        return msg.strip()

    def _resolve_voice_path(self) -> Path:
        env = os.getenv("EDGE_AGENT_TTS_VOICE", "").strip()
        if env:
            env_path = Path(env)
            if env_path.exists():
                return env_path
            fallback = _resolve_packaged_path(self.app_root, env)
            if fallback.exists():
                return fallback
            return env_path
        default_path = _resolve_packaged_path(self.app_root, Path("TTS") / "热点1128(2).MP3")
        if default_path.exists():
            return default_path
        tts_dir = _resolve_packaged_path(self.app_root, "TTS")
        if tts_dir.exists() and tts_dir.is_dir():
            audio_candidates = []
            try:
                for item in tts_dir.iterdir():
                    if item.is_file() and item.suffix.lower() in {".mp3", ".wav", ".m4a", ".flac", ".aac"}:
                        audio_candidates.append(item)
            except Exception:
                audio_candidates = []
            if audio_candidates:
                audio_candidates.sort(key=lambda p: p.name.lower())
                return audio_candidates[0]
        return default_path

    def _resolve_tts_api(self) -> Path:
        env = os.getenv("EDGE_AGENT_TTS_API", "").strip()
        if env:
            env_path = Path(env)
            if env_path.exists():
                return env_path
            fallback = _resolve_packaged_path(self.app_root, env)
            if fallback.exists():
                return fallback
            return env_path
        return _resolve_packaged_path(self.app_root, Path("TTS") / "tts_api.py")

    def _load_tts_class(self):
        if self._tts_cls is not None:
            return self._tts_cls
        api_path = self._resolve_tts_api()
        if not api_path.exists():
            raise FileNotFoundError(f"TTS api not found: {api_path}")
        spec = importlib.util.spec_from_file_location("edge_tts_api", api_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"failed to load TTS api: {api_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self._tts_cls = getattr(module, "TTSClient")
        return self._tts_cls

    def _get_client(self):
        if self._tts_client_error:
            raise RuntimeError(self._tts_client_error)
        if self._tts_client is not None:
            return self._tts_client
        cls = self._load_tts_class()
        voice_path = self._resolve_voice_path()
        if not voice_path.exists():
            raise FileNotFoundError(f"TTS voice file not found: {voice_path}")
        kwargs: Dict[str, Any] = {"voice_file": str(voice_path)}
        token = os.getenv("EDGE_AGENT_TTS_TOKEN", "").strip()
        if token:
            kwargs["token"] = token
        base_url = os.getenv("EDGE_AGENT_TTS_URL", "").strip()
        if base_url:
            kwargs["base_url"] = base_url
        timeout = os.getenv("EDGE_AGENT_TTS_TIMEOUT", "").strip()
        if timeout:
            try:
                kwargs["timeout"] = int(timeout)
            except Exception:
                pass
        self._tts_client = cls(**kwargs)
        return self._tts_client

    def _reset_voice_file(self, client) -> None:
        try:
            file_obj = client.voice_file["voice_file"][1]
            file_obj.seek(0)
        except Exception:
            pass

    def _synthesize(self, req_id: int, text: str) -> Tuple[int, bytes]:
        client = self._get_client()
        self._reset_voice_file(client)
        try:
            audio = client.synthesize(text)
        except Exception as exc:
            raise RuntimeError(f"{exc} | {self._tts_debug_context()}") from exc
        return req_id, audio

    def _on_tts_ready(self, result: Tuple[int, bytes]) -> None:
        req_id, payload = result
        if req_id != self._req_id or not self.enabled:
            return
        if not payload:
            return
        out_dir = self.app_root / "artifacts" / "tts"
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            out_dir = Path.cwd()
        suffix = _guess_audio_ext(payload)
        out_path = out_dir / f"tts_{int(time.time() * 1000)}_{req_id}{suffix}"
        try:
            out_path.write_bytes(payload)
        except Exception:
            return
        self._play_audio(out_path)

    def _play_audio(self, path: Path) -> None:
        if QT_MULTIMEDIA_AVAILABLE and QtMultimedia is not None:
            if self._player is None:
                self._audio_output = QtMultimedia.QAudioOutput()
                self._player = QtMultimedia.QMediaPlayer()
                self._player.setAudioOutput(self._audio_output)
            self._player.stop()
            self._player.setSource(QtCore.QUrl.fromLocalFile(str(path)))
            self._player.play()
            return
        if HAVE_WINSOUND and winsound is not None and path.suffix.lower() == ".wav":
            winsound.PlaySound(str(path), winsound.SND_ASYNC | winsound.SND_FILENAME | winsound.SND_PURGE)

    def _on_tts_error(self, msg: str) -> None:
        logging.warning("TTS failed: %s | %s", msg, self._tts_debug_context())
        if self._tts_client is None and any(key in msg for key in ("TTS api", "voice file", "not found")):
            self._tts_client_error = msg


LABEL_TRANSLATIONS = {
    "work": "工作",
    "study": "学习",
    "finance": "财务",
    "legal_admin": "法律/行政",
    "schedule_plan": "日程",
    "family": "家庭",
    "health": "健康",
    "hobby": "爱好",
    "entertainment": "娱乐",
    "shopping": "购物",
    "travel": "旅行",
    "personal_growth": "成长",
    "misc_other": "其他",
    "other": "其他",
}

GROUP_TRANSLATIONS = {
    "user": "User",
    "memory": "Memory",
    "entity": "Entity",
    "event": "Event",
    "assertion": "Assertion",
    "source": "Source",
    "type": "Type",
    "doc": "Doc",
    "summary": "Summary",
    "other": "Other",
}

VALUE_TRANSLATIONS = {
    "public": "public",
    "normal": "normal",
    "sensitive": "sensitive",
    "secret": "secret",
}

MEMORY_FIELD_ORDER_BY_GROUP = {
    "user": ["id", "label", "group"],
    "entity": ["id", "label", "group", "entity_type", "description", "aliases", "privacy_level", "updated_at"],
    "event": ["id", "label", "group", "summary", "event_type", "importance", "status", "privacy_level", "start_ts"],
    "assertion": [
        "id",
        "label",
        "group",
        "predicate",
        "object_kind",
        "object_literal",
        "confidence",
        "importance",
        "status",
        "privacy_level",
        "valid_from",
        "dispute_status",
        "assertion_key",
    ],
    "source": ["id", "label", "group", "source_type", "snippet", "privacy_level", "ts", "session_id"],
    "default": ["id", "label", "group", "title"],
}

MEMORY_FIELD_LABELS = {
    "id": "ID",
    "label": "Label",
    "group": "Group",
    "title": "Title",
    "entity_type": "Entity Type",
    "description": "Description",
    "aliases": "Aliases",
    "privacy_level": "Privacy",
    "updated_at": "Updated",
    "summary": "Summary",
    "event_type": "Event Type",
    "importance": "Importance",
    "status": "Status",
    "start_ts": "Start Time",
    "predicate": "Predicate",
    "object_kind": "Object Kind",
    "object_literal": "Object",
    "confidence": "Confidence",
    "valid_from": "Valid From",
    "dispute_status": "Dispute",
    "assertion_key": "Key",
    "source_type": "Source Type",
    "snippet": "Snippet",
    "ts": "Time",
    "session_id": "Session",
}

FILE_FIELD_ORDER = [
    "label",
    "keywords",
    "tags",
    "source_type",
    "created_at",
    "source",
    "text",
]

FILE_FIELD_LABELS = {
    "label": "标题",
    "keywords": "关键词",
    "tags": "标签",
    "source_type": "来源类型",
    "created_at": "创建时间",
    "source": "来源",
    "text": "内容",
}


def _translate_label(text: str) -> str:
    if not text:
        return text
    key = text.strip().lower()
    return LABEL_TRANSLATIONS.get(key, text)


def _translate_group(text: str) -> str:
    if not text:
        return text
    key = text.strip().lower()
    if key.startswith("entity"):
        return GROUP_TRANSLATIONS.get("entity", text)
    return GROUP_TRANSLATIONS.get(key, text)


def _translate_value(key: str, value: Any) -> Any:
    if value is None:
        return value
    if key in {"sensitivity", "privacy_level"}:
        return VALUE_TRANSLATIONS.get(str(value).strip().lower(), value)
    return value


def _strip_uuid_prefix(text: str) -> str:
    if not text:
        return text
    value = str(text)
    prefix = ""
    if value.startswith("doc:"):
        prefix = "doc:"
    if value.startswith("summary:"):
        prefix = "summary:"
    if prefix:
        value = value[len(prefix) :]
    if len(value) >= 37 and value[36] in {"_", "-"}:
        head = value[:36]
        if head.count("-") == 4:
            hex_part = head.replace("-", "")
            if len(hex_part) == 32 and all(c in "0123456789abcdefABCDEF" for c in hex_part):
                return prefix + value[37:]
    return prefix + value


def _translate_tag_text(text: str) -> str:
    if not text:
        return text
    output = text
    for key, cn in LABEL_TRANSLATIONS.items():
        output = output.replace(f"category:{key}", f"类别:{cn}")
    return output


def _format_detail_lines(
    node: Dict[str, Any], order: List[str], labels: Dict[str, str]
) -> List[str]:
    lines: List[str] = []
    for key in order:
        if key not in node:
            continue
        value = node.get(key)
        if value in (None, ""):
            continue
        if key == "label":
            value = _translate_label(str(value))
        elif key == "group":
            value = _translate_group(str(value))
        value = _translate_value(key, value)
        if key in {"label", "title", "source", "keywords"}:
            value = _strip_uuid_prefix(str(value))
        if key in {"keywords", "tags"}:
            value = _translate_tag_text(str(value))
        label = labels.get(key, key)
        lines.append(f"{label}: {value}")
    return lines


class GraphNodeItem(QtWidgets.QGraphicsObject):
    clicked = QtCore.Signal(object)

    def __init__(self, node: Dict[str, Any], radius: float, color: QtGui.QColor) -> None:
        super().__init__()
        self.node = node
        self.radius = radius
        self.color = color
        label = node.get("label") or node.get("id") or ""
        label = _strip_uuid_prefix(str(label))
        label = _translate_label(str(label))
        label = label if len(label) <= 18 else f"{label[:18]}..."
        self.label_item = QtWidgets.QGraphicsSimpleTextItem(label, self)
        self.label_item.setBrush(QtGui.QBrush(QtGui.QColor("#111827")))
        self.label_item.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations)
        self.label_item.setPos(radius + 4, -radius * 0.6)

    def boundingRect(self) -> QtCore.QRectF:
        size = self.radius * 2
        return QtCore.QRectF(-self.radius, -self.radius, size, size)

    def paint(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionGraphicsItem,
        widget: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        pen = QtGui.QPen(QtGui.QColor("#111827"))
        pen.setWidthF(1.2)
        painter.setPen(pen)
        painter.setBrush(QtGui.QBrush(self.color))
        painter.drawEllipse(self.boundingRect())

    def mousePressEvent(self, event: QtWidgets.QGraphicsSceneMouseEvent) -> None:
        self.clicked.emit(self.node)
        super().mousePressEvent(event)


class GraphView(QtWidgets.QGraphicsView):
    def __init__(self) -> None:
        super().__init__()
        self.setRenderHints(
            QtGui.QPainter.Antialiasing | QtGui.QPainter.SmoothPixmapTransform
        )
        self.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self.setViewportUpdateMode(QtWidgets.QGraphicsView.FullViewportUpdate)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        if event.angleDelta().y() == 0:
            return
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale(factor, factor)


def _group_key_memory(node: Dict[str, Any]) -> str:
    group = (node.get("group") or "").lower()
    if group == "user":
        return "user"
    if group.startswith("entity"):
        return "entity"
    if group == "event":
        return "event"
    if group == "assertion":
        return "assertion"
    if group == "source":
        return "source"
    return "other"


def _group_key_file(node: Dict[str, Any]) -> str:
    group = (node.get("group") or "").lower()
    if group == "user":
        return "user"
    if group == "type":
        return "type"
    if group == "doc":
        return "doc"
    if group == "summary":
        return "summary"
    return "other"


def _node_color(mode: str, group: str) -> QtGui.QColor:
    g = (group or "").lower()
    if g == "user":
        return QtGui.QColor("#2563eb")
    if mode == "memory":
        if g.startswith("entity"):
            return QtGui.QColor("#22c55e")
        if g == "event":
            return QtGui.QColor("#f97316")
        if g == "assertion":
            return QtGui.QColor("#8b5cf6")
        if g == "source":
            return QtGui.QColor("#64748b")
    if mode == "file":
        if g == "type":
            return QtGui.QColor("#22c55e")
        if g == "doc":
            return QtGui.QColor("#8b5cf6")
        if g == "summary":
            return QtGui.QColor("#f97316")
    return QtGui.QColor("#6b7280")


def _layout_nodes(
    nodes: List[Dict[str, Any]],
    group_key: Callable[[Dict[str, Any]], str],
    ring_order: List[str],
    base_radius: float = 140.0,
    ring_gap: float = 130.0,
) -> Tuple[Dict[str, QtCore.QPointF], float]:
    positions: Dict[str, QtCore.QPointF] = {}
    user_nodes = [n for n in nodes if group_key(n) == "user"]
    if user_nodes:
        positions[user_nodes[0]["id"]] = QtCore.QPointF(0, 0)
    max_radius = base_radius
    for idx, key in enumerate(ring_order, start=1):
        group_nodes = [n for n in nodes if group_key(n) == key]
        if not group_nodes:
            continue
        radius = base_radius + ring_gap * (idx - 1)
        max_radius = max(max_radius, radius)
        step = 2 * 3.1415926535 / max(1, len(group_nodes))
        for i, node in enumerate(group_nodes):
            angle = step * i
            x = radius * math.cos(angle)
            y = radius * math.sin(angle)
            positions[node["id"]] = QtCore.QPointF(x, y)
    other_nodes = [n for n in nodes if group_key(n) == "other"]
    if other_nodes:
        radius = base_radius + ring_gap * len(ring_order)
        max_radius = max(max_radius, radius)
        step = 2 * 3.1415926535 / max(1, len(other_nodes))
        for i, node in enumerate(other_nodes):
            angle = step * i
            x = radius * math.cos(angle)
            y = radius * math.sin(angle)
            positions[node["id"]] = QtCore.QPointF(x, y)
    return positions, max_radius


class GraphScene(QtWidgets.QGraphicsScene):
    node_clicked = QtCore.Signal(dict)

    def __init__(self) -> None:
        super().__init__()
        self._background_item: Optional[QtWidgets.QGraphicsPixmapItem] = None
        self._background_pixmap: Optional[QtGui.QPixmap] = None

    def set_background_image(self, path: Optional[str]) -> None:
        if not path:
            self._background_pixmap = None
            if self._background_item is not None:
                self.removeItem(self._background_item)
                self._background_item = None
            self._background_item = None
            return
        pix = QtGui.QPixmap(path)
        if pix.isNull():
            self._background_pixmap = None
            if self._background_item is not None:
                self.removeItem(self._background_item)
                self._background_item = None
            self._background_item = None
            return
        self._background_pixmap = pix
        self._set_background_item()

    def _set_background_item(self) -> None:
        if self._background_pixmap is None:
            return
        if self._background_item is not None:
            self.removeItem(self._background_item)
        self._background_item = QtWidgets.QGraphicsPixmapItem(self._background_pixmap)
        self._background_item.setZValue(-10)
        self.addItem(self._background_item)
        self.setSceneRect(QtCore.QRectF(self._background_pixmap.rect()))

    def set_graph(self, nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]], mode: str) -> None:
        bg_pix = self._background_pixmap
        self.clear()
        self._background_item = None
        if bg_pix is not None:
            self._set_background_item()

        if not nodes:
            rect = self.sceneRect()
            if rect.isNull():
                rect = QtCore.QRectF(-200, -120, 400, 240)
                self.setSceneRect(rect)
            text_item = QtWidgets.QGraphicsSimpleTextItem("暂无图谱数据")
            text_item.setBrush(QtGui.QBrush(QtGui.QColor("#94a3b8")))
            text_item.setPos(rect.center() - QtCore.QPointF(60, 10))
            self.addItem(text_item)
            return

        if mode == "memory":
            positions, max_radius = _layout_nodes(
                nodes, _group_key_memory, ["entity", "event", "assertion", "source"]
            )
        else:
            positions, max_radius = _layout_nodes(
                nodes, _group_key_file, ["type", "doc", "summary"]
            )

        if self._background_item is not None:
            rect = self._background_item.boundingRect()
            cx = rect.width() / 2
            cy = rect.height() / 2
            scale = min(rect.width(), rect.height()) * 0.42 / max(1.0, max_radius)
            for nid, point in positions.items():
                positions[nid] = QtCore.QPointF(
                    cx + point.x() * scale, cy + point.y() * scale
                )

        for edge in edges:
            src = edge.get("from") or edge.get("source")
            dst = edge.get("to") or edge.get("target")
            if not src or not dst:
                continue
            if src not in positions or dst not in positions:
                continue
            p1 = positions[src]
            p2 = positions[dst]
            line = QtCore.QLineF(p1, p2)
            item = QtWidgets.QGraphicsLineItem(line)
            pen = QtGui.QPen(QtGui.QColor("#9ca3af"))
            pen.setWidthF(1.0)
            item.setPen(pen)
            item.setZValue(-5)
            self.addItem(item)

        for node in nodes:
            nid = node.get("id")
            if not nid or nid not in positions:
                continue
            color = _node_color(mode, node.get("group", ""))
            radius = 10 if mode == "file" else 12
            item = GraphNodeItem(node, radius, color)
            item.setPos(positions[nid])
            item.clicked.connect(self.node_clicked.emit)
            self.addItem(item)

        if self._background_item is None:
            margin = 120
            rect = self.itemsBoundingRect().adjusted(-margin, -margin, margin, margin)
            self.setSceneRect(rect)


class GraphWidget(QtWidgets.QWidget):
    node_clicked = QtCore.Signal(dict)

    def __init__(self) -> None:
        super().__init__()
        self.view = GraphView()
        self.scene = GraphScene()
        self.view.setScene(self.scene)
        self._last_nodes: List[Dict[str, Any]] = []
        self._last_edges: List[Dict[str, Any]] = []
        self._last_mode: str = "memory"
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view)
        self.scene.node_clicked.connect(self.node_clicked.emit)

    def set_graph(self, nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]], mode: str) -> None:
        self._last_nodes = nodes
        self._last_edges = edges
        self._last_mode = mode
        self.scene.set_graph(nodes, edges, mode)
        self.view.fitInView(self.scene.sceneRect(), QtCore.Qt.KeepAspectRatio)

    def set_background_image(self, path: Optional[str]) -> None:
        self.scene.set_background_image(path)
        if self._last_nodes or self._last_edges:
            self.scene.set_graph(self._last_nodes, self._last_edges, self._last_mode)
        self.view.fitInView(self.scene.sceneRect(), QtCore.Qt.KeepAspectRatio)


def _profile_data() -> List[Dict[str, Any]]:
    return [
        {
            "key": "基础信息",
            "items": [
                "姓名: 小智",
                "年龄: 25岁",
                "性别: 男性",
                "国籍: 中国人",
                "星座: 巨蟹座",
            ],
            "color": "#7dd3fc",
        },
        {
            "key": "性格与价值观",
            "items": [
                "性格: 内向但友好温和可靠",
                "世界观: 重视家庭温暖、平衡工作生活、包容文化差异、理性稳健",
                "生活仪式感: 强（固定美食、规律运动）",
            ],
            "color": "#fca5a5",
        },
        {
            "key": "职业与教育",
            "items": [
                "职业: 医药行业程序员",
                "教育背景: 大学数据分析专业",
                "工作态度: 经常加班但不抵触（公司丰厚补偿，视作增加收入方式）",
            ],
            "color": "#c4b5fd",
        },
        {
            "key": "居住与婚姻",
            "items": [
                "居住地: 成都（与未婚妻买房定居）",
                "婚姻状态: 即将结婚",
                "未婚妻特征: 金发大波浪美国姑娘（跨文化婚姻）",
            ],
            "color": "#fdba74",
        },
        {
            "key": "饮食偏好",
            "items": [
                "热爱中餐与快餐",
                "最爱: 麦当劳板烧鸡腿堡、麦辣鸡腿堡",
                "最爱面包: 碱水面包",
                "固定习惯: 每周六下午吃火锅（品牌不固定）",
            ],
            "color": "#86efac",
        },
        {
            "key": "运动与习惯",
            "items": [
                "运动爱好: 打羽毛球和健身",
            ],
            "color": "#f9a8d4",
        },
        {
            "key": "家庭成员",
            "items": [
                "父亲: 国企副科级退休",
                "母亲: 私企员工即将退休",
                "父母定居: 南充常旅游",
                "姐姐: 未婚互联网HRBP，常年北京工作仅春节回家",
                "表妹: 成都大学大二学生常来蹭住",
            ],
            "color": "#fcd34d",
        },
        {
            "key": "家庭传统",
            "items": [
                "春节全家（含未婚妻）回南充团聚",
                "小智每年准备贴心礼物给父母",
            ],
            "color": "#a5b4fc",
        },
        {
            "key": "跨文化适应",
            "items": [
                "积极开放（未婚妻融入家庭，辅导表妹英语）",
            ],
            "color": "#fda4af",
        },
        {
            "key": "经济观念",
            "items": [
                "理性消费、稳健理财、通过加班积累家庭基础",
            ],
            "color": "#6ee7b7",
        },
    ]


class MindMapNodeItem(QtWidgets.QGraphicsObject):
    clicked = QtCore.Signal(str, list)

    def __init__(self, key: str, items: List[str], radius: float, color: QtGui.QColor) -> None:
        super().__init__()
        self.key = key
        self.items = items
        self.radius = radius
        self.color = color
        self._edges: List[Tuple["MindMapNodeItem", QtWidgets.QGraphicsLineItem]] = []
        self.setFlag(QtWidgets.QGraphicsItem.ItemIsMovable, True)
        self.setFlag(QtWidgets.QGraphicsItem.ItemIsSelectable, True)
        self.setFlag(QtWidgets.QGraphicsItem.ItemSendsGeometryChanges, True)
        self.setCursor(QtCore.Qt.PointingHandCursor)

        label = key if len(key) <= 8 else f"{key[:8]}..."
        self.label_item = QtWidgets.QGraphicsSimpleTextItem(label, self)
        font = QtGui.QFont("Microsoft YaHei UI", 12)
        font.setBold(True)
        self.label_item.setFont(font)
        self.label_item.setBrush(QtGui.QBrush(QtGui.QColor("#0f172a")))
        self.label_item.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations)
        self.label_item.setPos(-self.radius * 0.6, -self.radius * 0.35)

    def add_edge(self, other: "MindMapNodeItem", line: QtWidgets.QGraphicsLineItem) -> None:
        self._edges.append((other, line))

    def boundingRect(self) -> QtCore.QRectF:
        size = self.radius * 2
        return QtCore.QRectF(-self.radius, -self.radius, size, size)

    def paint(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionGraphicsItem,
        widget: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        pen = QtGui.QPen(QtGui.QColor("#0f172a"))
        pen.setWidthF(1.4)
        painter.setPen(pen)
        painter.setBrush(QtGui.QBrush(self.color))
        painter.drawEllipse(self.boundingRect())

    def mousePressEvent(self, event: QtWidgets.QGraphicsSceneMouseEvent) -> None:
        self.clicked.emit(self.key, self.items)
        super().mousePressEvent(event)

    def itemChange(self, change: QtWidgets.QGraphicsItem.GraphicsItemChange, value: Any) -> Any:
        if change == QtWidgets.QGraphicsItem.ItemPositionChange and self._edges:
            new_pos = value
            for other, line in self._edges:
                line.setLine(QtCore.QLineF(new_pos, other.pos()))
        return super().itemChange(change, value)


class MindMapDialog(QtWidgets.QDialog):
    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("profileDialog")
        self.setWindowTitle("微调用户画像")
        self.resize(980, 640)

        self.view = GraphView()
        self.view.setObjectName("profileMapView")
        self.scene = QtWidgets.QGraphicsScene()
        self.view.setScene(self.scene)

        self.detail_title = QtWidgets.QLabel("用户画像 · 小智")
        self.detail_title.setObjectName("profileDetailTitle")
        self.detail_text = QtWidgets.QTextEdit()
        self.detail_text.setObjectName("profileDetailText")
        self.detail_text.setReadOnly(True)
        self.detail_text.setText("点击任意分类圆形查看详细信息。")

        right = QtWidgets.QVBoxLayout()
        right.addWidget(self.detail_title)
        right.addWidget(self.detail_text)
        right_widget = QtWidgets.QWidget()
        right_widget.setObjectName("profileDetailPanel")
        right_widget.setLayout(right)
        right_widget.setMinimumWidth(320)

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(16)
        layout.addWidget(self.view, 3)
        layout.addWidget(right_widget, 1)

        self._build_scene()

    def _build_scene(self) -> None:
        self.scene.clear()
        center = MindMapNodeItem(
            "小智",
            [
                "职业: 医药行业程序员",
                "居住地: 成都",
                "婚姻状态: 即将结婚",
                "核心特质: 温和可靠、重视家庭",
            ],
            radius=58,
            color=QtGui.QColor("#86efac"),
        )
        center.clicked.connect(self._on_node_clicked)
        center.setPos(0, 0)
        self.scene.addItem(center)

        categories = _profile_data()
        count = len(categories)
        radius = 220
        step = 2 * math.pi / max(1, count)
        nodes: List[MindMapNodeItem] = []
        for idx, info in enumerate(categories):
            angle = step * idx
            x = radius * math.cos(angle)
            y = radius * math.sin(angle)
            node = MindMapNodeItem(
                info["key"],
                info["items"],
                radius=44,
                color=QtGui.QColor(info["color"]),
            )
            node.setPos(x, y)
            node.clicked.connect(self._on_node_clicked)
            line = QtWidgets.QGraphicsLineItem(QtCore.QLineF(center.pos(), node.pos()))
            pen = QtGui.QPen(QtGui.QColor("#cbd5f5"))
            pen.setWidthF(1.2)
            line.setPen(pen)
            line.setZValue(-1)
            self.scene.addItem(line)
            center.add_edge(node, line)
            node.add_edge(center, line)
            self.scene.addItem(node)
            nodes.append(node)

        margin = 140
        rect = self.scene.itemsBoundingRect().adjusted(-margin, -margin, margin, margin)
        self.scene.setSceneRect(rect)
        self.view.fitInView(self.scene.sceneRect(), QtCore.Qt.KeepAspectRatio)

    def _on_node_clicked(self, key: str, items: List[str]) -> None:
        self.detail_title.setText(f"分类 · {key}")
        self.detail_text.setPlainText("\n".join(f"- {item}" for item in items))


class ProfileSummaryDialog(QtWidgets.QDialog):
    def __init__(
        self,
        api: ApiClient,
        pool: QtCore.QThreadPool,
        user_id_provider: Callable[[], str],
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("profileSummaryDialog")
        self.setWindowTitle("用户画像")
        self.resize(720, 520)
        self._api = api
        self._pool = pool
        self._user_id_provider = user_id_provider
        self._loading = False
        self._retry_delay_s = 8
        self._retry_max_s = 60
        self._retry_pending = False

        self.title = QtWidgets.QLabel("用户画像 · 总结")
        self.title.setObjectName("profileSummaryTitle")
        self.status = QtWidgets.QLabel("")
        self.status.setObjectName("profileSummaryStatus")
        self.refresh_btn = QtWidgets.QPushButton("刷新")
        self.refresh_btn.setObjectName("profileSummaryRefresh")
        self.copy_btn = QtWidgets.QPushButton("复制")
        self.copy_btn.setObjectName("profileSummaryCopy")

        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.title)
        top.addStretch(1)
        top.addWidget(self.status)
        top.addWidget(self.copy_btn)
        top.addWidget(self.refresh_btn)

        self.summary_text = QtWidgets.QTextEdit()
        self.summary_text.setObjectName("profileSummaryText")
        self.summary_text.setReadOnly(True)
        self.summary_text.setPlaceholderText("点击“刷新”生成画像总结。")

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        layout.addLayout(top)
        layout.addWidget(self.summary_text, 1)

        self.refresh_btn.clicked.connect(self._refresh)
        self.copy_btn.clicked.connect(self._copy)
        QtCore.QTimer.singleShot(150, self._refresh)

    def _refresh(self) -> None:
        if not self.isVisible():
            return
        if self._loading:
            return
        self._loading = True
        user_id = (self._user_id_provider() or "").strip() or "小智"
        self.title.setText(f"用户画像 · {user_id}")
        self.status.setText("生成中…")
        worker = Worker(self._api.profile_summary, user_id=user_id, limit=160)
        worker.signals.finished.connect(self._on_summary)
        worker.signals.error.connect(self._on_error)
        self._pool.start(worker)

    def _on_summary(self, result: ApiResult) -> None:
        self._loading = False
        data = result.data or {}
        summary = (data.get("summary") or "").strip()
        status = (data.get("status") or "ok").strip().lower()
        self.summary_text.setPlainText(summary or "暂无画像内容。")
        stats = data.get("stats") or {}
        if stats:
            self.status.setText(
                f"断言 {stats.get('assertions', 0)} · 事件 {stats.get('events', 0)} · 关系 {stats.get('relations', 0)}"
            )
        else:
            self.status.setText("完成")
        if status == "busy":
            retry_after = int(data.get("retry_after") or self._retry_delay_s)
            retry_after = max(6, min(self._retry_max_s, retry_after))
            self.status.setText(f"繁忙，{retry_after}s 后自动重试…")
            if not self._retry_pending and self.isVisible():
                self._retry_pending = True
                QtCore.QTimer.singleShot(int(retry_after * 1000), self._retry_once)
            self._retry_delay_s = min(self._retry_delay_s * 2, self._retry_max_s)
        else:
            self._retry_pending = False
            self._retry_delay_s = 8

    def _on_error(self, msg: str) -> None:
        self._loading = False
        self.status.setText(f"失败: {msg}")

    def _copy(self) -> None:
        text = self.summary_text.toPlainText().strip()
        if not text:
            return
        QtWidgets.QApplication.clipboard().setText(text)
        self.status.setText("已复制")

    def _retry_once(self) -> None:
        self._retry_pending = False
        if not self.isVisible():
            return
        self._refresh()


class WebGraphTab(QtWidgets.QWidget):
    def __init__(self, base_url: str, path: str) -> None:
        super().__init__()
        self._base_url = base_url.rstrip("/")
        self._path = path
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        if WEBENGINE_AVAILABLE and QtWebEngineWidgets is not None and QtWebEngineCore is not None:
            class QuietWebPage(QtWebEngineCore.QWebEnginePage):
                def javaScriptConsoleMessage(self, level, message, lineNumber, sourceID):
                    if "deprecated" in message or "Multiple instances of Three.js" in message:
                        return
                    super().javaScriptConsoleMessage(level, message, lineNumber, sourceID)

            self.view = QtWebEngineWidgets.QWebEngineView()
            self.view.setPage(QuietWebPage(self.view))
            self.view.setContextMenuPolicy(QtCore.Qt.NoContextMenu)
            self.view.setUrl(QtCore.QUrl(self._full_url()))
            layout.addWidget(self.view)
        else:
            self.view = None
            placeholder = QtWidgets.QWidget()
            placeholder_layout = QtWidgets.QVBoxLayout(placeholder)
            placeholder_layout.setContentsMargins(24, 24, 24, 24)
            placeholder_layout.addStretch(1)
            info = QtWidgets.QLabel("当前环境未安装 Qt WebEngine，无法内嵌 3D 图谱。")
            info.setWordWrap(True)
            info.setAlignment(QtCore.Qt.AlignCenter)
            open_btn = QtWidgets.QPushButton("打开网页端 3D 图谱")
            open_btn.setProperty("variant", "ghost")
            open_btn.clicked.connect(self._open_external)
            placeholder_layout.addWidget(info, 0, QtCore.Qt.AlignCenter)
            placeholder_layout.addWidget(open_btn, 0, QtCore.Qt.AlignCenter)
            placeholder_layout.addStretch(1)
            layout.addWidget(placeholder)

    def _full_url(self) -> str:
        return f"{self._base_url}{self._path}"

    def _open_external(self) -> None:
        QtGui.QDesktopServices.openUrl(QtCore.QUrl(self._full_url()))

    def set_base_url(self, base_url: str) -> None:
        self._base_url = base_url.rstrip("/")
        if self.view is not None:
            self.view.setUrl(QtCore.QUrl(self._full_url()))


class FileDropListWidget(QtWidgets.QListWidget):
    files_dropped = QtCore.Signal(list)

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("attachmentList")
        self.setAcceptDrops(True)
        self.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.setAlternatingRowColors(True)
        self.setMinimumHeight(90)
        self.setToolTip("拖拽文件到这里")

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event: QtGui.QDragMoveEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        if event.mimeData().hasUrls():
            paths = []
            for url in event.mimeData().urls():
                if not url.isLocalFile():
                    continue
                path = url.toLocalFile()
                if os.path.isfile(path):
                    paths.append(path)
            if paths:
                self.files_dropped.emit(paths)
            event.acceptProposedAction()
            return
        super().dropEvent(event)

class DropPlainTextEdit(QtWidgets.QPlainTextEdit):
    files_dropped = QtCore.Signal(list)
    send_requested = QtCore.Signal()

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event: QtGui.QDragMoveEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        if event.mimeData().hasUrls():
            paths = []
            for url in event.mimeData().urls():
                if not url.isLocalFile():
                    continue
                path = url.toLocalFile()
                if os.path.isfile(path):
                    paths.append(path)
            if paths:
                self.files_dropped.emit(paths)
            event.acceptProposedAction()
            return
        super().dropEvent(event)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            if event.modifiers() & QtCore.Qt.ShiftModifier:
                super().keyPressEvent(event)
                return
            event.accept()
            self.send_requested.emit()
            return
        super().keyPressEvent(event)


class ArcSpinner(QtWidgets.QWidget):
    def __init__(self, size: int = 18) -> None:
        super().__init__()
        self._angle = 0
        self._state = "loading"
        self._size = size
        self.setFixedSize(size, size)
        self.setObjectName("uploadSpinner")
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(80)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    def set_state(self, state: str) -> None:
        if state == self._state:
            return
        self._state = state
        if state in {"loading", "processing", "queued"}:
            if not self._timer.isActive():
                self._timer.start()
        else:
            self._timer.stop()
        self.update()

    def _tick(self) -> None:
        self._angle = (self._angle + 24) % 360
        self.update()

    def _accent_color(self) -> QtGui.QColor:
        if self._state == "done":
            return QtGui.QColor("#10b981")
        if self._state == "failed":
            return QtGui.QColor("#ef4444")
        return QtGui.QColor("#0ea5e9")

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = QtCore.QRectF(2, 2, self._size - 4, self._size - 4)
        base_pen = QtGui.QPen(QtGui.QColor("#e2e8f0"), 2)
        painter.setPen(base_pen)
        painter.drawEllipse(rect)

        accent = self._accent_color()
        if self._state in {"loading", "processing", "queued"}:
            arc_pen = QtGui.QPen(accent, 2, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
            painter.setPen(arc_pen)
            painter.drawArc(rect, int(-self._angle * 16), int(110 * 16))
            return

        if self._state == "done":
            pen = QtGui.QPen(accent, 2, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin)
            painter.setPen(pen)
            p1 = QtCore.QPointF(rect.left() + rect.width() * 0.28, rect.top() + rect.height() * 0.55)
            p2 = QtCore.QPointF(rect.left() + rect.width() * 0.45, rect.top() + rect.height() * 0.7)
            p3 = QtCore.QPointF(rect.left() + rect.width() * 0.74, rect.top() + rect.height() * 0.35)
            painter.drawLine(p1, p2)
            painter.drawLine(p2, p3)
            return

        if self._state == "failed":
            pen = QtGui.QPen(accent, 2, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin)
            painter.setPen(pen)
            p1 = QtCore.QPointF(rect.left() + rect.width() * 0.3, rect.top() + rect.height() * 0.3)
            p2 = QtCore.QPointF(rect.left() + rect.width() * 0.7, rect.top() + rect.height() * 0.7)
            p3 = QtCore.QPointF(rect.left() + rect.width() * 0.7, rect.top() + rect.height() * 0.3)
            p4 = QtCore.QPointF(rect.left() + rect.width() * 0.3, rect.top() + rect.height() * 0.7)
            painter.drawLine(p1, p2)
            painter.drawLine(p3, p4)


class DeepThinkToggle(QtWidgets.QWidget):
    toggled = QtCore.Signal(bool)

    def __init__(self, label: str = "深度思考") -> None:
        super().__init__()
        self._label = label
        self._checked = True
        self._knob_pos = 1.0
        self._hovered = False
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setFixedHeight(34)
        self.setMinimumWidth(140)
        self._anim = QtCore.QPropertyAnimation(self, b"knobPos", self)
        self._anim.setDuration(180)
        self._anim.setEasingCurve(QtCore.QEasingCurve.OutCubic)

    def isChecked(self) -> bool:
        return self._checked

    def setChecked(self, checked: bool) -> None:
        if checked == self._checked:
            return
        self._checked = checked
        self._anim.stop()
        self._anim.setStartValue(self._knob_pos)
        self._anim.setEndValue(1.0 if checked else 0.0)
        self._anim.start()
        self.toggled.emit(self._checked)
        self.update()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.LeftButton:
            self.setChecked(not self._checked)
            event.accept()
            return
        super().mousePressEvent(event)

    def enterEvent(self, event: QtCore.QEnterEvent) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(160, 34)

    def _blend(self, a: QtGui.QColor, b: QtGui.QColor, t: float) -> QtGui.QColor:
        r = int(a.red() + (b.red() - a.red()) * t)
        g = int(a.green() + (b.green() - a.green()) * t)
        bl = int(a.blue() + (b.blue() - a.blue()) * t)
        return QtGui.QColor(r, g, bl)

    def _lift(self, c: QtGui.QColor, amount: int = 8) -> QtGui.QColor:
        return QtGui.QColor(
            min(255, c.red() + amount),
            min(255, c.green() + amount),
            min(255, c.blue() + amount),
        )

    def _get_knob_pos(self) -> float:
        return self._knob_pos

    def _set_knob_pos(self, value: float) -> None:
        self._knob_pos = max(0.0, min(1.0, float(value)))
        self.update()

    knobPos = QtCore.Property(float, _get_knob_pos, _set_knob_pos)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = self.rect().adjusted(1, 1, -1, -1)
        t = self._knob_pos

        off_bg = QtGui.QColor("#eef4ff")
        on_bg = QtGui.QColor("#e0f2fe")
        off_border = QtGui.QColor("#c7d2fe")
        on_border = QtGui.QColor("#93c5fd")
        off_text = QtGui.QColor("#334155")
        on_text = QtGui.QColor("#2563eb")

        bg = self._blend(off_bg, on_bg, t)
        border = self._blend(off_border, on_border, t)
        text_color = self._blend(off_text, on_text, t)
        if self._hovered:
            bg = self._lift(bg, 6)

        gradient = QtGui.QLinearGradient(rect.topLeft(), rect.bottomRight())
        gradient.setColorAt(0.0, self._lift(bg, 10))
        gradient.setColorAt(1.0, bg)

        painter.setPen(QtGui.QPen(border, 1))
        painter.setBrush(gradient)
        radius = rect.height() / 2
        painter.drawRoundedRect(rect, radius, radius)

        knob_d = rect.height() - 6
        knob_x = rect.x() + 3 + t * (rect.width() - knob_d - 6)
        knob_rect = QtCore.QRectF(knob_x, rect.y() + 3, knob_d, knob_d)
        painter.setPen(QtGui.QPen(QtGui.QColor("#e2e8f0"), 1))
        painter.setBrush(QtGui.QColor("#ffffff"))
        painter.drawEllipse(knob_rect)

        dot_color = self._blend(QtGui.QColor("#93c5fd"), QtGui.QColor("#2563eb"), t)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(dot_color)
        dot_r = knob_d * 0.28
        painter.drawEllipse(knob_rect.center(), dot_r, dot_r)

        label_rect = rect.adjusted(int(knob_d + 12), 0, -10, 0)
        font = QtGui.QFont("SimSun", 10)
        font.setWeight(QtGui.QFont.DemiBold if self._checked else QtGui.QFont.Normal)
        painter.setFont(font)
        painter.setPen(text_color)
        painter.drawText(label_rect, QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, self._label)


class UploadStatusWidget(QtWidgets.QFrame):
    def __init__(self, title: str, state: str, detail: str = "") -> None:
        super().__init__()
        self.setObjectName("uploadChip")
        self.title_label = QtWidgets.QLabel(title)
        self.title_label.setObjectName("uploadChipTitle")
        self.title_label.setWordWrap(False)
        self.meta_label = QtWidgets.QLabel("")
        self.meta_label.setObjectName("uploadChipMeta")
        self.meta_label.setWordWrap(False)
        self.spinner = ArcSpinner(18)

        title_row = QtWidgets.QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(6)
        title_row.addWidget(self.title_label)
        title_row.addWidget(self.spinner)

        text_layout = QtWidgets.QVBoxLayout()
        text_layout.setSpacing(2)
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.addLayout(title_row)
        text_layout.addWidget(self.meta_label)

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)
        layout.addLayout(text_layout)

        self.set_status(title, state, detail)

    def set_status(self, title: str, state: str, detail: str = "") -> None:
        self.title_label.setText(title)
        self.meta_label.setText(detail)
        self.spinner.set_state(state)


def _render_markdown(text: str) -> str:
    escaped = html.escape(text or "")
    lines = escaped.splitlines()
    rendered: List[str] = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("###"):
            content = stripped[3:].strip()
            line_html = f"<b>{content}</b>"
        elif stripped.startswith("##"):
            content = stripped[2:].strip()
            line_html = f"<b>{content}</b>"
        elif stripped.startswith("#"):
            content = stripped[1:].strip()
            line_html = f"<b>{content}</b>"
        elif stripped.startswith("- "):
            line_html = f"• {stripped[2:].strip()}"
        elif stripped.startswith("* "):
            line_html = f"• {stripped[2:].strip()}"
        else:
            line_html = stripped
        line_html = re.sub(r"\*\*\*(.+?)\*\*\*", r"<b>\1</b>", line_html)
        line_html = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", line_html)
        rendered.append(line_html)
    return "<br>".join(rendered)


class ChatMessageWidget(QtWidgets.QWidget):
    def __init__(self, text: str, role: str) -> None:
        super().__init__()
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Minimum)
        self._role = role
        self._label = QtWidgets.QLabel()
        label_font = QtGui.QFont("SimSun", 12)
        label_font.setWeight(QtGui.QFont.DemiBold)
        self._label.setFont(label_font)
        self._label.setWordWrap(True)
        self._label.setTextFormat(QtCore.Qt.RichText)
        self._label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        if role == "system":
            self._label.setAlignment(QtCore.Qt.AlignCenter | QtCore.Qt.AlignVCenter)
        else:
            self._label.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        self.set_text(text)

        self._bubble = QtWidgets.QFrame()
        if role == "user":
            self._bubble.setObjectName("bubbleUser")
        elif role == "assistant":
            self._bubble.setObjectName("bubbleAssistant")
        else:
            self._bubble.setObjectName("bubbleSystem")

        bubble_layout = QtWidgets.QVBoxLayout(self._bubble)
        bubble_layout.setContentsMargins(12, 8, 12, 8)
        bubble_layout.addWidget(self._label)

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(6, 4, 24, 4)
        if role == "user":
            layout.addStretch(1)
            layout.addWidget(self._bubble, 0, QtCore.Qt.AlignRight)
        elif role == "assistant":
            layout.addWidget(self._bubble, 0, QtCore.Qt.AlignLeft)
            layout.addStretch(1)
        else:
            layout.addStretch(1)
            layout.addWidget(self._bubble, 0, QtCore.Qt.AlignCenter)
            layout.addStretch(1)

    def set_text(self, text: str) -> None:
        self._label.setText(_render_markdown(text))

    def set_max_width(self, width: int) -> None:
        safe_width = max(240, int(width * 0.68))
        self._label.setMaximumWidth(safe_width)
        self._bubble.setMaximumWidth(safe_width)


class ChatListWidget(QtWidgets.QListWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("chatList")
        self.setSpacing(10)
        self.setViewportMargins(0, 0, 24, 0)
        self.setContentsMargins(0, 0, 24, 0)
        self.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.setFocusPolicy(QtCore.Qt.NoFocus)
        self.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)

    def add_message(self, widget: ChatMessageWidget) -> None:
        item = QtWidgets.QListWidgetItem()
        self.addItem(item)
        self.setItemWidget(item, widget)
        self._update_item(item, widget)
        self.scrollToBottom()

    def _update_item(self, item: QtWidgets.QListWidgetItem, widget: ChatMessageWidget) -> None:
        width = int(self.viewport().width())
        widget.set_max_width(width)
        widget.setMinimumWidth(width)
        widget.adjustSize()
        hint = widget.sizeHint()
        item.setSizeHint(QtCore.QSize(width, hint.height()))

    def refresh_message(self, widget: ChatMessageWidget) -> None:
        for i in range(self.count()):
            item = self.item(i)
            if self.itemWidget(item) is widget:
                self._update_item(item, widget)
                break

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        for i in range(self.count()):
            item = self.item(i)
            widget = self.itemWidget(item)
            if isinstance(widget, ChatMessageWidget):
                self._update_item(item, widget)


class ChatTab(QtWidgets.QWidget):
    lora_switch_started = QtCore.Signal(str)
    lora_switch_finished = QtCore.Signal(bool, str)

    def __init__(
        self,
        api: ApiClient,
        pool: QtCore.QThreadPool,
        tts_manager: Optional[TTSManager] = None,
    ) -> None:
        super().__init__()
        self.api = api
        self.pool = pool
        self.tts_manager = tts_manager
        self.messages: List[Dict[str, str]] = []
        self._app_root = _get_app_root()
        self.thread_id: str = ""
        self._chat_mode = False
        self._upload_queue: List[str] = []
        self._upload_in_progress = False
        self._upload_status: Dict[str, str] = {}
        self._upload_items: Dict[str, QtWidgets.QListWidgetItem] = {}
        self._upload_widgets: Dict[str, UploadStatusWidget] = {}
        self._uploaded_paths: set[str] = set()
        self._pending_send: Optional[Dict[str, Any]] = None
        self._pending_compare: Optional[Dict[str, Any]] = None
        self._lora_root = _resolve_lora_root(_get_app_root())
        self._backend_waiting = False
        self._backend_wait_actions: List[Callable[[], None]] = []
        self._backend_wait_fails: List[Callable[[str], None]] = []
        self._backend_action_label = ""
        self._backend_launch_attempted = False
        self._backend_probe_attempts = 0
        self._backend_probe_max = _parse_int(os.getenv("EDGE_AGENT_AUTOSTART_MAX_ATTEMPTS"), 60)
        self._backend_probe_interval_ms = int(_parse_float(os.getenv("EDGE_AGENT_AUTOSTART_POLL"), 1.0) * 1000)
        self._backend_probe_timeout_s = _parse_float(os.getenv("EDGE_AGENT_AUTOSTART_TIMEOUT"), 2.5)
        self._finetune_job_id: Optional[str] = None
        self._finetune_busy = False
        self._finetune_polling = False
        self._finetune_poll_timer: Optional[QtCore.QTimer] = None
        self._lora_switching = False
        self._lora_switch_target: Optional[Path] = None

        self.setAcceptDrops(True)

        self.chat_list = ChatListWidget()
        self.chat_list.setMinimumHeight(360)

        self.user_id_input = QtWidgets.QLineEdit("小智")
        self.session_label = QtWidgets.QLabel("会话: (未开始)")
        self.reset_btn = QtWidgets.QPushButton("新对话")
        self.reset_btn.setProperty("variant", "ghost")
        self.user_id_input.setVisible(False)
        self.session_label.setVisible(False)

        self.attach_btn = QtWidgets.QPushButton("附件")
        self.attach_btn.setProperty("variant", "ghost")
        self.attach_hint = QtWidgets.QLabel("拖入文件或图片")
        self.attach_hint.setObjectName("attachHint")
        self.attach_clear_btn = QtWidgets.QPushButton("清空")
        self.attach_clear_btn.setProperty("variant", "ghost")
        self.deep_think_toggle = DeepThinkToggle()
        self.deep_think_toggle.setChecked(True)
        self.deep_think_toggle.setToolTip("开启：正常逻辑（含RAG）\n关闭：仅本地模型直答")

        self.attach_list = FileDropListWidget()
        self.attach_list.setObjectName("attachmentChips")
        self.attach_list.setFlow(QtWidgets.QListView.LeftToRight)
        self.attach_list.setWrapping(False)
        self.attach_list.setResizeMode(QtWidgets.QListView.Adjust)
        self.attach_list.setSpacing(8)
        self.attach_list.setMinimumHeight(96)
        self.attach_list.setMaximumHeight(160)
        self.attach_list.setVisible(False)
        self.attach_list.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.attach_list.setAlternatingRowColors(False)
        self.attach_list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self.attach_list.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.attach_list.setLayoutDirection(QtCore.Qt.RightToLeft)
        self.attach_list.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )

        self.input_box = DropPlainTextEdit()
        self.input_box.setObjectName("composerInput")
        self.input_box.setPlaceholderText("输入你的问题，Shift+Enter 换行")
        self.input_box.setFont(QtGui.QFont("SimSun", 11))
        self.input_box.setMinimumHeight(80)

        self.send_btn = QtWidgets.QPushButton("发送")
        self.send_btn.setProperty("variant", "primary")
        self.finetune_btn = QtWidgets.QPushButton("微调数据上传")
        self.finetune_btn.setProperty("variant", "ghost")
        self.finetune_btn.setToolTip("整理对话与文件数据并上传微调，完成后挂载最新 LoRA")
        self.lora_combo = QtWidgets.QComboBox()
        self.lora_combo.setObjectName("loraCombo")
        self.lora_combo.setToolTip("选择 LoRA（需要重启后端生效）")
        self.status = QtWidgets.QLabel("")
        self.status.setObjectName("composerStatus")

        self.composer = QtWidgets.QFrame()
        self.composer.setObjectName("composerCard")
        self.composer.setMaximumWidth(3000)
        self.composer.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Minimum
        )
        composer_layout = QtWidgets.QVBoxLayout(self.composer)
        composer_layout.setContentsMargins(18, 14, 18, 14)
        composer_layout.setSpacing(10)
        composer_top = QtWidgets.QHBoxLayout()
        composer_top.addWidget(self.attach_btn)
        composer_top.addWidget(self.attach_hint)
        composer_top.addWidget(self.deep_think_toggle)
        composer_top.addStretch(1)
        composer_top.addWidget(self.attach_clear_btn)
        composer_layout.addLayout(composer_top)
        composer_layout.addWidget(self.attach_list)
        composer_layout.addWidget(self.input_box)
        composer_bottom = QtWidgets.QHBoxLayout()
        composer_bottom.addWidget(self.reset_btn)
        composer_bottom.addWidget(self.status)
        composer_bottom.addStretch(1)
        composer_bottom.addWidget(self.finetune_btn)
        composer_bottom.addWidget(self.lora_combo)
        composer_bottom.addWidget(self.send_btn)
        composer_layout.addLayout(composer_bottom)

        self.hero_panel = QtWidgets.QWidget()
        self.hero_panel.setSizePolicy(
            QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Preferred
        )
        self.hero_logo = QtWidgets.QLabel()
        self.hero_logo.setObjectName("heroLogo")
        hero_pix = _load_logo_pixmap(self._app_root, 50)
        if hero_pix:
            self.hero_logo.setPixmap(hero_pix)
            self.hero_logo.setFixedSize(50, 50)
            self.hero_logo.setAlignment(QtCore.Qt.AlignHCenter | QtCore.Qt.AlignVCenter)
        else:
            self.hero_logo.setVisible(False)
        self.hero_brand = QtWidgets.QLabel("AI Memory")
        self.hero_brand.setObjectName("heroBrand")
        self.hero_title = QtWidgets.QLabel("有什么可以帮忙的？")
        self.hero_title.setObjectName("heroTitle")
        self.hero_subtitle = QtWidgets.QLabel("拖入文件或图片，等待加载完成后开始对话")
        self.hero_subtitle.setObjectName("heroSubtitle")
        hero_layout = QtWidgets.QVBoxLayout(self.hero_panel)
        hero_layout.setContentsMargins(12, 12, 12, 12)
        hero_layout.addStretch(1)
        hero_layout.addWidget(self.hero_logo, 0, QtCore.Qt.AlignHCenter)
        hero_layout.addWidget(self.hero_brand, 0, QtCore.Qt.AlignHCenter)
        hero_layout.addWidget(self.hero_title, 0, QtCore.Qt.AlignHCenter)
        hero_layout.addWidget(self.hero_subtitle, 0, QtCore.Qt.AlignHCenter)
        hero_layout.addSpacing(10)
        self._hero_insert_index = hero_layout.count()
        hero_layout.addWidget(self.composer)
        hero_layout.addStretch(2)
        self._hero_layout = hero_layout

        self.hero_container = QtWidgets.QWidget()
        hero_outer = QtWidgets.QHBoxLayout(self.hero_container)
        hero_outer.setContentsMargins(0, 0, 0, 0)
        hero_outer.addStretch(1)
        hero_outer.addWidget(self.hero_panel)
        hero_outer.addStretch(1)

        self.chat_column = QtWidgets.QWidget()
        self.chat_column.setSizePolicy(
            QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Expanding
        )
        chat_column_layout = QtWidgets.QVBoxLayout(self.chat_column)
        chat_column_layout.setContentsMargins(0, 0, 0, 0)
        chat_column_layout.setSpacing(10)
        chat_column_layout.addWidget(self.chat_list, 1)
        self._chat_layout = chat_column_layout

        self.chat_container = QtWidgets.QWidget()
        chat_outer = QtWidgets.QHBoxLayout(self.chat_container)
        chat_outer.setContentsMargins(0, 0, 0, 0)
        chat_outer.addStretch(1)
        chat_outer.addWidget(self.chat_column)
        chat_outer.addStretch(1)

        self.stack = QtWidgets.QStackedLayout(self)
        self.stack.addWidget(self.hero_container)
        self.stack.addWidget(self.chat_container)
        self.stack.setCurrentWidget(self.hero_container)

        self.send_btn.clicked.connect(self._send)
        self.lora_combo.currentIndexChanged.connect(self._on_lora_changed)
        self.finetune_btn.clicked.connect(self._start_finetune_upload)
        self.reset_btn.clicked.connect(self._reset)
        self.attach_btn.clicked.connect(self._browse_attachments)
        self.attach_clear_btn.clicked.connect(self._clear_attachments)
        self.attach_list.files_dropped.connect(self._add_attachments)
        self.input_box.files_dropped.connect(self._add_attachments)
        self.input_box.send_requested.connect(self._send)

        self._load_persisted_thread_id()
        self._init_lora_combo()
        self._update_send_state()
        self._update_attachment_hint()

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event: QtGui.QDragMoveEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        if event.mimeData().hasUrls():
            paths = []
            for url in event.mimeData().urls():
                if not url.isLocalFile():
                    continue
                path = url.toLocalFile()
                if os.path.isfile(path):
                    paths.append(path)
            if paths:
                self._add_attachments(paths)
            event.acceptProposedAction()
            return
        super().dropEvent(event)

    def _append(self, role: str, text: str) -> None:
        widget = ChatMessageWidget(text, role)
        self.chat_list.add_message(widget)

    def _enter_chat_mode(self) -> None:
        if self._chat_mode:
            return
        self._chat_mode = True
        self._place_composer_in_chat()
        self.stack.setCurrentWidget(self.chat_container)
        self.chat_list.setVisible(True)
        self._sync_compact_layout()

    def _enter_hero_mode(self) -> None:
        if self._chat_mode:
            self._chat_mode = False
            self._place_composer_in_hero()
        self.stack.setCurrentWidget(self.hero_container)
        self._sync_compact_layout()

    def _place_composer_in_hero(self) -> None:
        self.composer.setParent(None)
        self._hero_layout.insertWidget(self._hero_insert_index, self.composer, 0)

    def _place_composer_in_chat(self) -> None:
        self.composer.setParent(None)
        self._chat_layout.addWidget(self.composer)

    def _update_attachment_hint(self) -> None:
        count = self.attach_list.count()
        if count:
            self.attach_hint.setText(f"已添加 {count} 个文件")
            self.attach_list.setVisible(True)
        else:
            self.attach_hint.setText("拖入文件或图片")
            self.attach_list.setVisible(False)
        self._sync_compact_layout()

    def _init_lora_combo(self) -> None:
        self.lora_combo.blockSignals(True)
        self.lora_combo.clear()
        self.lora_combo.addItem("无", "")
        candidates = _list_lora_candidates(self._lora_root)
        for item in candidates:
            self.lora_combo.addItem(item.name, str(item))

        active = _read_active_lora_path(self._lora_root)
        if active and active.exists():
            active_resolved = active.resolve()
            match_index = 0
            for idx in range(1, self.lora_combo.count()):
                data = self.lora_combo.itemData(idx)
                if not data:
                    continue
                try:
                    if Path(str(data)).resolve() == active_resolved:
                        match_index = idx
                        break
                except Exception:
                    continue
            self.lora_combo.setCurrentIndex(match_index)
        else:
            self.lora_combo.setCurrentIndex(0)
        self.lora_combo.blockSignals(False)

    def _on_lora_changed(self, _index: int) -> None:
        data = self.lora_combo.currentData()
        target = Path(data) if data else None
        ok = _write_active_lora_path(self._lora_root, target)
        if not ok:
            self.status.setText("LoRA 设置失败，请检查路径或权限")
            return
        self._lora_switch_target = target
        name = "无" if target is None else target.name
        # 测试环境不要求 launcher 托管：无论 LLM 是否由本程序拉起，都尝试自动重启并等待就绪。
        self._start_lora_switch(f"LoRA 记忆切换中：{name}…")
        return

    def _start_lora_switch(self, overlay_text: str) -> None:
        if self._lora_switching:
            return
        self._lora_switching = True
        self.status.setText(overlay_text)
        self._update_send_state()
        self.lora_switch_started.emit(overlay_text)

        worker = Worker(self._do_lora_switch, str(self._lora_switch_target) if self._lora_switch_target else "")
        worker.signals.finished.connect(self._on_lora_switch_done)
        worker.signals.error.connect(self._on_lora_switch_error)
        self.pool.start(worker)

    def _do_lora_switch(self, target: str) -> Tuple[bool, str]:
        try:
            import edge_agent_main
        except Exception as exc:
            return False, f"无法导入 launcher 模块：{exc}"
        fn = getattr(edge_agent_main, "switch_llm_lora_and_wait", None)
        if not callable(fn):
            return False, "当前版本不支持自动重启 llama.cpp（缺少 switch_llm_lora_and_wait）"
        return fn(target.strip() or None)

    def _finish_lora_switch(self, ok: bool, msg: str) -> None:
        self._lora_switching = False
        self._update_send_state()
        self.lora_switch_finished.emit(ok, msg)
        if ok:
            if self._lora_switch_target is None:
                self.status.setText("LoRA 切换完成：已关闭")
            else:
                self.status.setText(f"LoRA 切换完成：{self._lora_switch_target.name}")
        else:
            self.status.setText(f"LoRA 切换失败：{msg}")

    def _on_lora_switch_done(self, result: object) -> None:
        try:
            ok, msg = result  # type: ignore[misc]
        except Exception:
            ok, msg = False, "未知返回"
        self._finish_lora_switch(bool(ok), str(msg or ""))

    def _on_lora_switch_error(self, msg: str) -> None:
        self._finish_lora_switch(False, msg)

    def _sync_compact_layout(self) -> None:
        width = self.width()
        if width <= 0:
            return
        dpi = self.logicalDpiX() or 96.0
        side_margin = int(dpi / 2.54 * 5)  # 每侧约 5cm
        if width < side_margin * 2 + 360:
            target_width = width - 32
        else:
            target_width = width - side_margin * 2
        target_width = max(520, min(target_width, width - 16))
        self.chat_column.setFixedWidth(target_width)
        self.hero_panel.setFixedWidth(target_width)
        self.composer.setFixedWidth(target_width)

        height = self.height()
        if height > 0:
            input_height = max(72, int(height * 0.07))
            self.input_box.setFixedHeight(input_height)
            layout = self.composer.layout()
            if layout is not None:
                layout.invalidate()
                layout.activate()
                min_height = layout.sizeHint().height()
                self.composer.setMinimumHeight(min_height)
            else:
                min_height = 0
            if self.attach_list.isVisible():
                composer_max = max(min_height, int(height * 0.28))
            else:
                composer_max = max(min_height, int(height * 0.22))
            self.composer.setMaximumHeight(composer_max)

    def _set_prechat_visible(self) -> None:
        return



    def _format_upload_meta(self, state: str, detail: str = "") -> str:
        mapping = {
            "queued": "排队中",
            "processing": "解析中",
            "done": "已完成",
            "failed": "失败",
            "timeout": "超时",
        }
        label = mapping.get(state, "处理中")
        if state in {"failed", "timeout"} and detail:
            detail = detail.strip()
            if len(detail) > 60:
                detail = detail[:57] + "..."
            return f"{label} · {detail}"
        return label

    def _set_upload_status(self, path: str, name: str, state: str, detail: str = "") -> None:
        meta = self._format_upload_meta(state, detail)
        display = f"{name} · {meta}"
        self._upload_status[path] = display
        item = self._upload_items.get(path)
        widget = self._upload_widgets.get(path)
        if item is None or widget is None:
            widget = UploadStatusWidget(name, state, meta)
            item = QtWidgets.QListWidgetItem()
            item.setData(QtCore.Qt.UserRole, path)
            self.attach_list.addItem(item)
            self.attach_list.setItemWidget(item, widget)
            self._upload_items[path] = item
            self._upload_widgets[path] = widget
        else:
            widget.set_status(name, state, meta)
        item.setSizeHint(widget.sizeHint())
        self._update_attachment_hint()

    def _ensure_thread_id(self) -> str:
        if not self.thread_id:
            self.thread_id = uuid.uuid4().hex
        self._persist_thread_id()
        self.session_label.setText(f"Session: {self.thread_id[:8]}")
        return self.thread_id

    def _load_persisted_thread_id(self) -> None:
        state = _load_session_state(self._app_root)
        thread_id = str(state.get("thread_id") or "").strip()
        if thread_id:
            self.thread_id = thread_id
            self.session_label.setText(f"Session: {self.thread_id[:8]}")

    def _persist_thread_id(self) -> None:
        if not self.thread_id:
            return
        _save_session_state(
            self._app_root,
            {"thread_id": self.thread_id, "updated_at": int(time.time())},
        )

    def _clear_persisted_thread_id(self) -> None:
        _clear_session_state(self._app_root)

    def _set_finetune_busy(self, busy: bool) -> None:
        self._finetune_busy = bool(busy)
        self._update_send_state()

    def _update_send_state(self) -> None:
        blocked = self._upload_in_progress or bool(self._upload_queue) or self._finetune_busy or self._lora_switching
        self.send_btn.setEnabled(not blocked)
        self.lora_combo.setEnabled(not blocked)
        self.input_box.setEnabled(not (self._finetune_busy or self._lora_switching))
        self.attach_btn.setEnabled(not blocked)
        self.attach_clear_btn.setEnabled(not blocked)
        self.reset_btn.setEnabled(not blocked)
        self.finetune_btn.setEnabled(not blocked)
        if self._finetune_busy:
            self.status.setText("微调上传中，聊天暂不可用")
        elif self._lora_switching:
            if not self.status.text().strip():
                self.status.setText("LoRA 记忆切换中，请稍等…")
        elif blocked:
            self.status.setText("文件解析中，暂不可发送")

    def _queue_uploads(self, paths: List[str]) -> None:
        self._ensure_thread_id()
        for path in paths:
            if path in self._uploaded_paths or path in self._upload_queue:
                continue
            name = os.path.basename(path)
            self._upload_queue.append(path)
            self._set_upload_status(path, name, "processing")
        if not self._upload_in_progress:
            self._start_upload_batch()

    def _start_upload_batch(self) -> None:
        if self._upload_in_progress or not self._upload_queue:
            self._update_send_state()
            return
        self._update_send_state()
        self._ensure_backend_ready(
            self._start_upload_batch_after_backend,
            action_label="upload",
            on_fail=self._upload_backend_failed,
        )

    def _start_upload_batch_after_backend(self) -> None:
        if self._upload_in_progress or not self._upload_queue:
            self._update_send_state()
            return
        batch = self._upload_queue[:]
        self._upload_queue.clear()
        self._upload_in_progress = True
        self.status.setText("Processing files...")
        self._update_send_state()
        thread_id = self._ensure_thread_id()
        user_id = self.user_id_input.text().strip() or "小智"
        worker = Worker(self._upload_many, batch, user_id, thread_id)
        worker.signals.finished.connect(self._on_upload_done)
        worker.signals.error.connect(self._on_upload_error)
        self.pool.start(worker)

    def _wait_upload_done(self, job_id: str, timeout_s: int = 120) -> Tuple[str, Dict[str, Any]]:
        deadline = time.time() + timeout_s
        last: Dict[str, Any] = {}
        last_error = ""
        while time.time() < deadline:
            try:
                result = self.api.upload_status(job_id=job_id)
                last = result.data
                status = (last.get("status") or "").lower()
                if status in {"done", "failed"}:
                    return status, last
            except Exception as exc:
                last_error = str(exc)
                time.sleep(1)
                continue
            time.sleep(1)
        if last_error:
            if not last:
                last = {"detail": last_error}
            elif "detail" not in last:
                last["detail"] = last_error
        return "timeout", last

    def _upload_many(
        self, paths: List[str], user_id: str, thread_id: str
    ) -> List[Tuple[str, bool, str]]:
        results: List[Tuple[str, bool, str]] = []
        for path in paths:
            name = os.path.basename(path)
            try:
                result = self.api.upload(file_path=path, user_id=user_id, thread_id=thread_id)
                data = result.data
                job_id = data.get("job_id") or ""
                title = data.get("title") or name
                if job_id:
                    status, detail = self._wait_upload_done(job_id)
                    if status == "done":
                        results.append((path, True, str(detail.get("title") or title)))
                    else:
                        reason = detail.get("detail") or detail.get("message") or detail.get("status") or status
                        results.append((path, False, str(reason)))
                else:
                    results.append((path, True, str(title)))
            except Exception as exc:
                results.append((path, False, str(exc)))
        return results

    def _on_upload_done(self, results: List[Tuple[str, bool, str]]) -> None:
        ok = 0
        for path, success, info in results:
            name = os.path.basename(path)
            if success:
                ok += 1
                self._uploaded_paths.add(path)
            if success:
                self._set_upload_status(path, name, "done")
            else:
                self._set_upload_status(path, name, "failed", info)
        total = len(results)
        if total:
            if ok == total:
                self.status.setText("文件解析完成，可以开始对话")
            else:
                self.status.setText("部分文件解析失败，可继续对话")
        self._upload_in_progress = False
        if self._upload_queue:
            self._start_upload_batch()
        else:
            self._update_send_state()

    def _on_upload_error(self, msg: str) -> None:
        self.status.setText(f"解析失败：{msg}")
        self._upload_in_progress = False
        self._update_send_state()

    def _upload_backend_failed(self, reason: str) -> None:
        for path in list(self._upload_queue):
            name = os.path.basename(path)
            self._set_upload_status(path, name, 'failed', reason)
        self._upload_queue.clear()
        self._upload_in_progress = False
        self.status.setText('Backend not ready: upload failed.')
        self._update_send_state()

    def _ensure_backend_ready(
        self,
        on_ready: Callable[[], None],
        action_label: str = '',
        on_fail: Optional[Callable[[str], None]] = None,
    ) -> None:
        if not _is_local_base_url(self.api.base_url):
            on_ready()
            return
        if self._backend_waiting:
            self._backend_wait_actions.append(on_ready)
            if on_fail:
                self._backend_wait_fails.append(on_fail)
            self.status.setText('Backend starting, please wait...')
            return
        self._backend_waiting = True
        self._backend_wait_actions = [on_ready]
        self._backend_wait_fails = [on_fail] if on_fail else []
        self._backend_action_label = action_label
        self._backend_launch_attempted = False
        self._backend_probe_attempts = 0
        self._probe_backend_once()

    def _probe_backend_once(self) -> None:
        if not self._backend_waiting:
            return
        worker = Worker(_probe_health, self.api.base_url, self._backend_probe_timeout_s)
        worker.signals.finished.connect(self._on_backend_probe)
        worker.signals.error.connect(lambda _msg: self._on_backend_probe(False))
        self.pool.start(worker)

    def _on_backend_probe(self, ok: bool) -> None:
        if not self._backend_waiting:
            return
        if ok:
            actions = list(self._backend_wait_actions)
            self._backend_waiting = False
            self._backend_wait_actions = []
            self._backend_wait_fails = []
            self._backend_action_label = ''
            for action in actions:
                action()
            return
        if not self._backend_launch_attempted:
            launched = _launch_backend_script()
            self._backend_launch_attempted = True
            if not launched:
                self._backend_waiting = False
                fails = list(self._backend_wait_fails)
                self._backend_wait_actions = []
                self._backend_wait_fails = []
                self.status.setText('Backend script not found.')
                for fail in fails:
                    fail('backend script not found')
                return
            self.status.setText('Backend starting, please wait...')
        self._backend_probe_attempts += 1
        if self._backend_probe_attempts >= self._backend_probe_max:
            self._backend_waiting = False
            fails = list(self._backend_wait_fails)
            self._backend_wait_actions = []
            self._backend_wait_fails = []
            self.status.setText('Backend not ready. Check logs.')
            for fail in fails:
                fail('backend not ready')
            return
        QtCore.QTimer.singleShot(self._backend_probe_interval_ms, self._probe_backend_once)

    def _dispatch_pending_send(self) -> None:
        pending = self._pending_send
        if not pending:
            return
        self._pending_send = None
        self.status.setText('Requesting response...')
        worker = Worker(self.api.chat, **pending)
        worker.signals.finished.connect(self._on_chat_done)
        worker.signals.error.connect(self._on_error)
        self.pool.start(worker)

    def _dispatch_pending_compare(self) -> None:
        pending = self._pending_compare
        if not pending:
            return
        self._pending_compare = None
        self.status.setText('Comparing responses...')
        worker = Worker(self.api.chat_compare, **pending)
        worker.signals.finished.connect(self._on_compare_done)
        worker.signals.error.connect(self._on_error)
        self.pool.start(worker)

    def _fail_pending_send(self, reason: str) -> None:
        if self._pending_send:
            self._pending_send = None
            self._append('assistant', f'[Error] {reason}')
        self.status.setText('Error')
        self.send_btn.setEnabled(True)
        self.lora_combo.setEnabled(True)
        self.finetune_btn.setEnabled(not self._finetune_busy)

    def _fail_pending_compare(self, reason: str) -> None:
        if self._pending_compare:
            self._pending_compare = None
            self._append('assistant', f'[Error] {reason}')
        self.status.setText('Error')
        self.send_btn.setEnabled(True)
        self.lora_combo.setEnabled(True)
        self.finetune_btn.setEnabled(not self._finetune_busy)

    def _reset(self) -> None:
        self.messages = []
        self._clear_attachments(force=True)
        self.thread_id = ""
        self._clear_persisted_thread_id()
        self._upload_queue.clear()
        self._upload_in_progress = False
        self._upload_status.clear()
        self._upload_items.clear()
        self._upload_widgets.clear()
        self._uploaded_paths.clear()
        self._pending_compare = None
        self.chat_list.clear()
        self.input_box.clear()
        self.session_label.setText("会话: (未开始)")
        self.status.setText("")
        self._enter_hero_mode()

    def _send(self) -> None:
        if self._upload_in_progress or self._upload_queue:
            self.status.setText('Processing files, please wait...')
            return
        text = self.input_box.toPlainText().strip()
        if not text:
            return
        if not self._chat_mode:
            self._enter_chat_mode()
        self._ensure_thread_id()
        user_id = self.user_id_input.text().strip() or "小智"
        self.messages.append({'role': 'user', 'content': text})
        self._append('user', text)
        self.input_box.clear()
        self.send_btn.setEnabled(False)
        self.lora_combo.setEnabled(False)
        self.finetune_btn.setEnabled(False)
        self.status.setText('Preparing request...')

        payload_messages = self.messages[-MAX_HISTORY:]
        self._pending_send = {
            'query': text,
            'messages': payload_messages,
            'user_id': user_id,
            'thread_id': self.thread_id,
            'deep_think': self.deep_think_toggle.isChecked(),
        }
        self._ensure_backend_ready(
            self._dispatch_pending_send,
            action_label='chat',
            on_fail=self._fail_pending_send,
        )

    def _compare(self) -> None:
        if self._upload_in_progress or self._upload_queue:
            self.status.setText('Processing files, please wait...')
            return
        text = self.input_box.toPlainText().strip()
        if not text:
            return
        if not self._chat_mode:
            self._enter_chat_mode()
        self._ensure_thread_id()
        user_id = self.user_id_input.text().strip() or "小智"
        self.messages.append({'role': 'user', 'content': text})
        self._append('user', text)
        self.input_box.clear()
        self.send_btn.setEnabled(False)
        self.lora_combo.setEnabled(False)
        self.finetune_btn.setEnabled(False)
        self.status.setText('Preparing compare...')

        payload_messages = self.messages[-MAX_HISTORY:]
        self._pending_compare = {
            'query': text,
            'messages': payload_messages,
            'user_id': user_id,
            'thread_id': self.thread_id,
        }
        self._ensure_backend_ready(
            self._dispatch_pending_compare,
            action_label='compare',
            on_fail=self._fail_pending_compare,
        )

    def _start_finetune_upload(self) -> None:
        if self._finetune_busy:
            return
        self._ensure_thread_id()
        self._ensure_backend_ready(
            self._dispatch_finetune_start,
            action_label='finetune',
            on_fail=self._on_finetune_start_failed,
        )

    def _dispatch_finetune_start(self) -> None:
        self._set_finetune_busy(True)
        self.status.setText("微调任务启动中，请稍候...")
        worker = Worker(self.api.finetune_run)
        worker.signals.finished.connect(self._on_finetune_started)
        worker.signals.error.connect(self._on_finetune_start_failed)
        self.pool.start(worker)

    def _on_finetune_started(self, result: ApiResult) -> None:
        data = result.data
        job_id = str(data.get("job_id") or "").strip()
        self._finetune_job_id = job_id or None
        self.status.setText("微调任务已启动，等待训练完成...")
        self._start_finetune_poll()

    def _on_finetune_start_failed(self, msg: str) -> None:
        self.status.setText(f"微调启动失败: {msg}")
        self._set_finetune_busy(False)

    def _start_finetune_poll(self) -> None:
        if not self._finetune_job_id:
            self._set_finetune_busy(False)
            return
        if self._finetune_poll_timer is None:
            self._finetune_poll_timer = QtCore.QTimer(self)
            self._finetune_poll_timer.timeout.connect(self._poll_finetune_status)
        self._finetune_poll_timer.start(3000)
        self._poll_finetune_status()

    def _stop_finetune_poll(self) -> None:
        if self._finetune_poll_timer is not None:
            self._finetune_poll_timer.stop()
        self._finetune_polling = False
        self._finetune_job_id = None

    def _poll_finetune_status(self) -> None:
        if not self._finetune_job_id or self._finetune_polling:
            return
        self._finetune_polling = True
        worker = Worker(self.api.finetune_status, job_id=self._finetune_job_id)
        worker.signals.finished.connect(self._on_finetune_status)
        worker.signals.error.connect(self._on_finetune_status_error)
        self.pool.start(worker)

    def _on_finetune_status(self, result: ApiResult) -> None:
        self._finetune_polling = False
        data = result.data
        status = str(data.get("status") or "").lower()
        detail = data.get("detail") or {}
        stage = str(detail.get("stage") or detail.get("status") or "").strip()
        if status in {"done", "failed", "blocked"}:
            self._stop_finetune_poll()
            self._set_finetune_busy(False)
            if status == "done":
                self.status.setText("微调完成，已挂载最新 LoRA")
                self._init_lora_combo()
            elif status == "blocked":
                self.status.setText("微调被占用，请稍后再试")
            else:
                err = detail.get("error") or ""
                self.status.setText(f"微调失败: {err}" if err else "微调失败")
            return
        if stage:
            self.status.setText(f"微调进行中: {stage}")

    def _on_finetune_status_error(self, msg: str) -> None:
        self._finetune_polling = False
        self.status.setText(f"微调状态查询失败: {msg}")

    def _on_compare_done(self, result: ApiResult) -> None:
        data = result.data
        base_answer = (data.get("base_answer") or "").strip()
        lora_answer = (data.get("lora_answer") or "").strip()
        base_error = (data.get("base_error") or "").strip()
        lora_error = (data.get("lora_error") or "").strip()

        if base_error:
            base_text = f"[Base] 错误: {base_error}"
        elif base_answer:
            base_text = f"[Base] {base_answer}"
        else:
            base_text = "[Base] 未返回内容"

        if lora_error:
            lora_text = f"[LoRA] 错误: {lora_error}"
        elif lora_answer:
            lora_text = f"[LoRA] {lora_answer}"
        else:
            lora_text = "[LoRA] 未返回内容"

        self._append("assistant", base_text)
        self._append("assistant", lora_text)
        if lora_answer:
            self.messages.append({"role": "assistant", "content": lora_answer})
            self._speak_answer(lora_answer)
        self.status.setText("对比完成")
        self.send_btn.setEnabled(True)
        self.lora_combo.setEnabled(True)
        self.finetune_btn.setEnabled(not self._finetune_busy)

    def _speak_answer(self, text: str) -> None:
        if not self.tts_manager:
            return
        self.tts_manager.speak(text)

    def _on_chat_done(self, result: ApiResult) -> None:
        answer = result.data.get("answer") or ""
        self.messages.append({"role": "assistant", "content": answer})
        if answer:
            self._speak_answer(answer)
        self._append("assistant", answer if answer else "[未返回内容]")
        self.status.setText("完成")
        self.send_btn.setEnabled(True)
        self.lora_combo.setEnabled(True)
        self.finetune_btn.setEnabled(not self._finetune_busy)

    def _on_error(self, msg: str) -> None:
        self._append("assistant", f"[错误] {msg}")
        self.status.setText("出错")
        self.send_btn.setEnabled(True)
        self.lora_combo.setEnabled(True)
        self.finetune_btn.setEnabled(not self._finetune_busy)

    def _get_attachments(self) -> List[str]:
        paths: List[str] = []
        for i in range(self.attach_list.count()):
            item = self.attach_list.item(i)
            path = item.data(QtCore.Qt.UserRole)
            if path:
                paths.append(path)
        return paths

    def _add_attachments(self, paths: List[str]) -> None:
        existing = set(self._get_attachments())
        new_paths = []
        for path in paths:
            if not os.path.isfile(path) or path in existing:
                continue
            name = os.path.basename(path)
            self._set_upload_status(path, name, "queued")
            existing.add(path)
            new_paths.append(path)
        if new_paths:
            self._update_attachment_hint()
            self._queue_uploads(new_paths)
        else:
            self._update_attachment_hint()

    def _browse_attachments(self) -> None:
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "选择文件")
        if paths:
            self._add_attachments(paths)

    def _clear_attachments(self, force: bool = False) -> None:
        if not force and (self._upload_in_progress or self._upload_queue):
            self.status.setText("文件解析中，无法清空")
            return
        self.attach_list.clear()
        self._upload_items.clear()
        self._upload_widgets.clear()
        self._upload_status.clear()
        self._uploaded_paths.clear()
        if self.thread_id:
            try:
                user_id = self.user_id_input.text().strip() or "小智"
                self.api.clear_ephemeral(thread_id=self.thread_id, user_id=user_id)
            except Exception:
                pass
        if force:
            self._update_attachment_hint()
        else:
            self._update_attachment_hint()

class UploadTab(QtWidgets.QWidget):
    def __init__(self, api: ApiClient, pool: QtCore.QThreadPool) -> None:
        super().__init__()
        self.api = api
        self.pool = pool
        self.file_path = QtWidgets.QLineEdit()
        self.browse_btn = QtWidgets.QPushButton("浏览")
        self.upload_btn = QtWidgets.QPushButton("上传并入库")
        self.upload_btn.setProperty("variant", "primary")
        self.output = QtWidgets.QPlainTextEdit()
        self.output.setReadOnly(True)
        self.status = QtWidgets.QLabel("")

        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.file_path)
        row.addWidget(self.browse_btn)
        row.addWidget(self.upload_btn)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(row)
        layout.addWidget(self.output)
        layout.addWidget(self.status)

        self.browse_btn.clicked.connect(self._browse)
        self.upload_btn.clicked.connect(self._upload)

    def _browse(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "选择文件")
        if path:
            self.file_path.setText(path)

    def _upload(self) -> None:
        path = self.file_path.text().strip()
        if not path or not os.path.exists(path):
            self.status.setText("未找到文件")
            return
        self.upload_btn.setEnabled(False)
        self.status.setText("上传中...")
        worker = Worker(self.api.upload, file_path=path)
        worker.signals.finished.connect(self._on_done)
        worker.signals.error.connect(self._on_error)
        self.pool.start(worker)

    def _on_done(self, result: ApiResult) -> None:
        data = result.data
        title = data.get("title") or ""
        chunks = data.get("chunks") or 0
        msg = data.get("message") or ""
        self.output.appendPlainText(f"标题: {title}")
        self.output.appendPlainText(f"分块数: {chunks}")
        if msg:
            self.output.appendPlainText(f"消息: {msg}")
        self.output.appendPlainText("")
        self.status.setText("完成")
        self.upload_btn.setEnabled(True)

    def _on_error(self, msg: str) -> None:
        self.output.appendPlainText(f"[错误] {msg}\n")
        self.status.setText("错误")
        self.upload_btn.setEnabled(True)


class EphemeralTab(QtWidgets.QWidget):
    def __init__(self, api: ApiClient, pool: QtCore.QThreadPool) -> None:
        super().__init__()
        self.api = api
        self.pool = pool
        self.file_path = QtWidgets.QLineEdit()
        self.browse_btn = QtWidgets.QPushButton("浏览")
        self.question = QtWidgets.QLineEdit()
        self.run_btn = QtWidgets.QPushButton("运行")
        self.run_btn.setProperty("variant", "primary")
        self.output = QtWidgets.QPlainTextEdit()
        self.output.setReadOnly(True)
        self.status = QtWidgets.QLabel("")

        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.file_path)
        row.addWidget(self.browse_btn)
        row.addWidget(QtWidgets.QLabel("问题"))
        row.addWidget(self.question)
        row.addWidget(self.run_btn)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(row)
        layout.addWidget(self.output)
        layout.addWidget(self.status)

        self.browse_btn.clicked.connect(self._browse)
        self.run_btn.clicked.connect(self._run)

    def _browse(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "选择文件")
        if path:
            self.file_path.setText(path)

    def _run(self) -> None:
        path = self.file_path.text().strip()
        question = self.question.text().strip()
        if not path or not os.path.exists(path):
            self.status.setText("未找到文件")
            return
        if not question:
            self.status.setText("请输入问题")
            return
        self.run_btn.setEnabled(False)
        self.status.setText("处理中...")
        worker = Worker(self.api.chat_ephemeral, file_path=path, query=question)
        worker.signals.finished.connect(self._on_done)
        worker.signals.error.connect(self._on_error)
        self.pool.start(worker)

    def _on_done(self, result: ApiResult) -> None:
        data = result.data
        answer = data.get("answer") or ""
        mode = data.get("mode") or ""
        source = data.get("source") or ""
        self.output.appendPlainText(f"回答: {answer}")
        self.output.appendPlainText(f"模式: {mode} 来源: {source}")
        self.output.appendPlainText("")
        self.status.setText("完成")
        self.run_btn.setEnabled(True)

    def _on_error(self, msg: str) -> None:
        self.output.appendPlainText(f"[错误] {msg}\n")
        self.status.setText("错误")
        self.run_btn.setEnabled(True)


class MemoryGraphTab(QtWidgets.QWidget):
    def __init__(self, api: ApiClient, pool: QtCore.QThreadPool) -> None:
        super().__init__()
        self.api = api
        self.pool = pool
        self.selected_node: Optional[Dict[str, Any]] = None
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(15000)
        self.timer.timeout.connect(self._refresh)

        self.user_id = QtWidgets.QLineEdit("小智")
        self.refresh_btn = QtWidgets.QPushButton("刷新")
        self.auto_check = QtWidgets.QCheckBox("自动刷新")

        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("用户ID"))
        top.addWidget(self.user_id)
        top.addWidget(self.refresh_btn)
        top.addWidget(self.auto_check)
        top.addStretch(1)

        self.graph = GraphWidget()
        self.graph.node_clicked.connect(self._on_node_click)

        self.details = QtWidgets.QPlainTextEdit()
        self.details.setReadOnly(True)
        self.mem_text = QtWidgets.QPlainTextEdit()
        self.mem_type = QtWidgets.QLineEdit("note")
        self.mem_sens = QtWidgets.QComboBox()
        self.mem_sens.addItem("public", "public")
        self.mem_sens.addItem("normal", "normal")
        self.mem_sens.addItem("sensitive", "sensitive")
        self.mem_sens.addItem("secret", "secret")
        self.mem_importance = QtWidgets.QDoubleSpinBox()
        self.mem_importance.setRange(0.0, 1.0)
        self.mem_importance.setSingleStep(0.1)
        self.mem_importance.setValue(0.5)
        self.create_btn = QtWidgets.QPushButton("Create Event")
        self.update_btn = QtWidgets.QPushButton("Update Event")
        self.delete_btn = QtWidgets.QPushButton("Delete Event")
        self.status = QtWidgets.QLabel("")

        form = QtWidgets.QFormLayout()
        form.addRow("Summary", self.mem_text)
        form.addRow("Event Type", self.mem_type)
        form.addRow("Privacy", self.mem_sens)
        form.addRow("Importance", self.mem_importance)
        form.addRow(self.create_btn)
        form.addRow(self.update_btn)
        form.addRow(self.delete_btn)

        right = QtWidgets.QVBoxLayout()
        right.addWidget(QtWidgets.QLabel("节点详情"))
        right.addWidget(self.details)
        right.addLayout(form)
        right.addWidget(self.status)

        body = QtWidgets.QHBoxLayout()
        body.addWidget(self.graph, 3)
        right_widget = QtWidgets.QWidget()
        right_widget.setLayout(right)
        right_widget.setMinimumWidth(320)
        body.addWidget(right_widget, 2)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(top)
        layout.addLayout(body)

        self.refresh_btn.clicked.connect(self._refresh)
        self.auto_check.toggled.connect(self._toggle_auto)
        self.create_btn.clicked.connect(self._create_memory)
        self.update_btn.clicked.connect(self._update_memory)
        self.delete_btn.clicked.connect(self._delete_memory)

    def _toggle_auto(self, checked: bool) -> None:
        if checked:
            self.timer.start()
        else:
            self.timer.stop()

    def _refresh(self) -> None:
        uid = self.user_id.text().strip() or "小智"
        self.status.setText("加载中...")
        worker = Worker(self.api.graph, user_id=uid, limit=200)
        worker.signals.finished.connect(self._on_graph_loaded)
        worker.signals.error.connect(self._on_error)
        self.pool.start(worker)

    def _on_graph_loaded(self, result: ApiResult) -> None:
        data = result.data
        nodes = data.get("nodes") or []
        edges = data.get("edges") or []
        self.graph.set_graph(nodes, edges, "memory")
        self.status.setText(f"节点: {len(nodes)} 关系: {len(edges)}")

    def _on_node_click(self, node: Dict[str, Any]) -> None:
        self.selected_node = node
        group = (node.get("group") or "").lower()
        group_key = "entity" if group.startswith("entity") else group
        order = MEMORY_FIELD_ORDER_BY_GROUP.get(group_key, MEMORY_FIELD_ORDER_BY_GROUP["default"])
        lines = _format_detail_lines(node, order, MEMORY_FIELD_LABELS)
        self.details.setPlainText("\n".join(lines) if lines else "暂无详情")
        if group == "event":
            self.mem_text.setPlainText(node.get("summary") or "")
            self.mem_type.setText(node.get("event_type") or "note")
            sens = str(node.get("privacy_level") or "normal").lower()
            idx = self.mem_sens.findData(sens)
            if idx < 0:
                idx = self.mem_sens.findText(VALUE_TRANSLATIONS.get(sens, sens))
            if idx >= 0:
                self.mem_sens.setCurrentIndex(idx)
            try:
                self.mem_importance.setValue(float(node.get("importance") or 0.5))
            except Exception:
                self.mem_importance.setValue(0.5)

    def _create_memory(self) -> None:
        uid = self.user_id.text().strip() or "小智"
        text = self.mem_text.toPlainText().strip()
        if not text:
            self.status.setText("Summary is required")
            return
        self.status.setText("Creating...")
        worker = Worker(
            self.api.graph_memory_create,
            user_id=uid,
            text=text,
            memory_type=self.mem_type.text().strip() or "note",
            sensitivity=self.mem_sens.currentData() or self.mem_sens.currentText(),
            importance=float(self.mem_importance.value()),
        )
        worker.signals.finished.connect(self._on_mutation_done)
        worker.signals.error.connect(self._on_error)
        self.pool.start(worker)

    def _update_memory(self) -> None:
        if not self.selected_node or str(self.selected_node.get("group") or "").lower() != "event":
            self.status.setText("Select an event node")
            return
        mem_id = self.selected_node.get("id")
        if not mem_id:
            self.status.setText("Event ID missing")
            return
        self.status.setText("Updating...")
        worker = Worker(
            self.api.graph_memory_update,
            mem_id=mem_id,
            text=self.mem_text.toPlainText().strip(),
            memory_type=self.mem_type.text().strip() or "note",
            sensitivity=self.mem_sens.currentData() or self.mem_sens.currentText(),
            importance=float(self.mem_importance.value()),
        )
        worker.signals.finished.connect(self._on_mutation_done)
        worker.signals.error.connect(self._on_error)
        self.pool.start(worker)

    def _delete_memory(self) -> None:
        if not self.selected_node or str(self.selected_node.get("group") or "").lower() != "event":
            self.status.setText("Select an event node")
            return
        mem_id = self.selected_node.get("id")
        if not mem_id:
            self.status.setText("Event ID missing")
            return
        confirm = QtWidgets.QMessageBox.question(
            self,
            "确认删除",
            "确定要删除该事件吗？此操作不可撤销。",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        if confirm != QtWidgets.QMessageBox.Yes:
            self.status.setText("已取消")
            return
        self.status.setText("Deleting...")
        worker = Worker(self.api.graph_memory_delete, mem_id=mem_id)
        worker.signals.finished.connect(self._on_mutation_done)
        worker.signals.error.connect(self._on_error)
        self.pool.start(worker)

    def _on_mutation_done(self, result: ApiResult) -> None:
        _ = result
        self.status.setText("完成")
        self._refresh()

    def _on_error(self, msg: str) -> None:
        self.status.setText(f"错误: {msg}")


class FileGraphTab(QtWidgets.QWidget):
    def __init__(self, api: ApiClient, pool: QtCore.QThreadPool) -> None:
        super().__init__()
        self.api = api
        self.pool = pool
        self.selected_node: Optional[Dict[str, Any]] = None

        self.user_id = QtWidgets.QLineEdit("小智")
        self.limit = QtWidgets.QSpinBox()
        self.limit.setRange(1, 500)
        self.limit.setValue(120)
        self.refresh_btn = QtWidgets.QPushButton("刷新")

        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("用户ID"))
        top.addWidget(self.user_id)
        top.addWidget(QtWidgets.QLabel("数量上限"))
        top.addWidget(self.limit)
        top.addWidget(self.refresh_btn)
        top.addStretch(1)

        self.graph = GraphWidget()
        self.graph.node_clicked.connect(self._on_node_click)
        self.details = QtWidgets.QPlainTextEdit()
        self.details.setReadOnly(True)
        self.status = QtWidgets.QLabel("")

        body = QtWidgets.QHBoxLayout()
        body.addWidget(self.graph, 3)
        right = QtWidgets.QVBoxLayout()
        right.addWidget(QtWidgets.QLabel("文档详情"))
        right.addWidget(self.details)
        right.addWidget(self.status)
        right_widget = QtWidgets.QWidget()
        right_widget.setLayout(right)
        right_widget.setMinimumWidth(320)
        body.addWidget(right_widget, 2)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(top)
        layout.addLayout(body)

        self.refresh_btn.clicked.connect(self._refresh)

    def _refresh(self) -> None:
        uid = self.user_id.text().strip() or "小智"
        limit = int(self.limit.value())
        self.status.setText("加载中...")
        worker = Worker(self.api.lance_graph, user_id=uid, limit=limit)
        worker.signals.finished.connect(self._on_graph_loaded)
        worker.signals.error.connect(self._on_error)
        self.pool.start(worker)

    def _on_graph_loaded(self, result: ApiResult) -> None:
        data = result.data
        nodes = data.get("nodes") or []
        edges = data.get("edges") or []
        self.graph.set_graph(nodes, edges, "file")
        self.status.setText(f"节点: {len(nodes)} 关系: {len(edges)}")

    def _on_node_click(self, node: Dict[str, Any]) -> None:
        self.selected_node = node
        lines = _format_detail_lines(node, FILE_FIELD_ORDER, FILE_FIELD_LABELS)
        self.details.setPlainText("\n".join(lines) if lines else "暂无详情")

    def _on_error(self, msg: str) -> None:
        self.status.setText(f"错误: {msg}")


class ImageGraphTab(QtWidgets.QWidget):
    def __init__(self, api: ApiClient, pool: QtCore.QThreadPool) -> None:
        super().__init__()
        self.api = api
        self.pool = pool
        self.image_path: Optional[str] = None

        self.user_id = QtWidgets.QLineEdit("小智")
        self.limit = QtWidgets.QSpinBox()
        self.limit.setRange(1, 500)
        self.limit.setValue(120)
        self.load_image_btn = QtWidgets.QPushButton("加载图片")
        self.load_graph_btn = QtWidgets.QPushButton("加载文件图谱")

        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("用户ID"))
        top.addWidget(self.user_id)
        top.addWidget(QtWidgets.QLabel("数量上限"))
        top.addWidget(self.limit)
        top.addWidget(self.load_image_btn)
        top.addWidget(self.load_graph_btn)
        top.addStretch(1)

        self.graph = GraphWidget()
        self.details = QtWidgets.QPlainTextEdit()
        self.details.setReadOnly(True)
        self.status = QtWidgets.QLabel("")

        body = QtWidgets.QHBoxLayout()
        body.addWidget(self.graph, 3)
        right = QtWidgets.QVBoxLayout()
        right.addWidget(QtWidgets.QLabel("节点详情"))
        right.addWidget(self.details)
        right.addWidget(self.status)
        right_widget = QtWidgets.QWidget()
        right_widget.setLayout(right)
        right_widget.setMinimumWidth(320)
        body.addWidget(right_widget, 2)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(top)
        layout.addLayout(body)

        self.load_image_btn.clicked.connect(self._load_image)
        self.load_graph_btn.clicked.connect(self._load_graph)
        self.graph.node_clicked.connect(self._on_node_click)

    def _load_image(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "选择图片")
        if not path:
            return
        self.image_path = path
        self.graph.set_background_image(path)
        self.status.setText("图片已加载")

    def _load_graph(self) -> None:
        uid = self.user_id.text().strip() or "小智"
        limit = int(self.limit.value())
        self.status.setText("加载中...")
        worker = Worker(self.api.lance_graph, user_id=uid, limit=limit)
        worker.signals.finished.connect(self._on_graph_loaded)
        worker.signals.error.connect(self._on_error)
        self.pool.start(worker)

    def _on_graph_loaded(self, result: ApiResult) -> None:
        data = result.data
        nodes = data.get("nodes") or []
        edges = data.get("edges") or []
        self.graph.set_graph(nodes, edges, "file")
        self.status.setText(f"节点: {len(nodes)} 关系: {len(edges)}")

    def _on_node_click(self, node: Dict[str, Any]) -> None:
        lines = _format_detail_lines(node, FILE_FIELD_ORDER, FILE_FIELD_LABELS)
        self.details.setPlainText("\n".join(lines) if lines else "暂无详情")

    def _on_error(self, msg: str) -> None:
        self.status.setText(f"错误: {msg}")


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AI Memory")
        self.resize(1200, 820)
        self.pool = QtCore.QThreadPool.globalInstance()
        self.api = ApiClient(DEFAULT_BASE_URL)
        self.tts_manager = TTSManager(self.pool, _get_app_root(), self)

        self.brand_logo = QtWidgets.QLabel()
        logo_pix = _load_logo_pixmap(_get_app_root(), 50)
        if logo_pix:
            self.brand_logo.setPixmap(logo_pix)
            self.brand_logo.setFixedSize(50, 50)
            self.brand_logo.setAlignment(QtCore.Qt.AlignCenter)
        else:
            self.brand_logo.setVisible(False)

        self.brand_btn = QtWidgets.QPushButton("AI Memory")
        self.brand_btn.setProperty("role", "brand")
        self.brand_btn.setCursor(QtCore.Qt.PointingHandCursor)

        self.nav_memory = QtWidgets.QPushButton("记忆图谱")
        self.nav_memory.setProperty("role", "nav")
        self.nav_memory.setCursor(QtCore.Qt.PointingHandCursor)
        self.nav_file = QtWidgets.QPushButton("文件图谱")
        self.nav_file.setProperty("role", "nav")
        self.nav_file.setCursor(QtCore.Qt.PointingHandCursor)
        self.profile_btn = QtWidgets.QPushButton("微调用户画像")
        self.profile_btn.setObjectName("profileButton")
        self.profile_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.profile_summary_btn = QtWidgets.QPushButton("用户画像")
        self.profile_summary_btn.setObjectName("profileSummaryButton")
        self.profile_summary_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.tts_btn = QtWidgets.QPushButton()
        self.tts_btn.setObjectName("ttsButton")
        self.tts_btn.setCheckable(True)
        self.tts_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.tts_btn.setToolTip("朗读回答")
        self.tts_btn.toggled.connect(self._toggle_tts)
        self._update_tts_icon()

        top = QtWidgets.QHBoxLayout()
        top.setContentsMargins(16, 10, 16, 10)
        top.setSpacing(10)
        top.addWidget(self.brand_logo)
        top.addWidget(self.brand_btn)
        top.addStretch(1)
        top.addWidget(self.nav_memory)
        top.addWidget(self.nav_file)
        top.addWidget(self.profile_btn)
        top.addWidget(self.profile_summary_btn)
        top.addWidget(self.tts_btn)
        top_widget = QtWidgets.QWidget()
        top_widget.setObjectName("topNav")
        top_widget.setLayout(top)

        self.pages = QtWidgets.QStackedWidget()
        self.chat_page = ChatTab(self.api, self.pool, self.tts_manager)
        if WEBENGINE_AVAILABLE:
            self.memory_page = WebGraphTab(self.api.base_url, "/graph")
            self.file_page = WebGraphTab(self.api.base_url, "/lance_graph")
        else:
            self.memory_page = MemoryGraphTab(self.api, self.pool)
            self.file_page = FileGraphTab(self.api, self.pool)
        self.pages.addWidget(self.chat_page)
        self.pages.addWidget(self.memory_page)
        self.pages.addWidget(self.file_page)

        central = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(central)
        layout.addWidget(top_widget)
        layout.addWidget(self.pages)
        self.setCentralWidget(central)

        self._blocking_overlay = BlockingOverlay(self.centralWidget())
        self._blocking_overlay.setGeometry(self.centralWidget().rect())
        self._blocking_overlay.hide()
        self.chat_page.lora_switch_started.connect(self._on_lora_switch_started)
        self.chat_page.lora_switch_finished.connect(self._on_lora_switch_finished)

        self.brand_btn.clicked.connect(lambda: self._show_page("chat"))
        self.nav_memory.clicked.connect(lambda: self._show_page("memory"))
        self.nav_file.clicked.connect(lambda: self._show_page("file"))
        self.profile_btn.clicked.connect(self._show_profile_map)
        self.profile_summary_btn.clicked.connect(self._show_profile_summary)
        self._show_page("chat")
        self._backend_launch_attempted = False
        self._backend_probe_attempts = 0
        self._backend_probe_max = _parse_int(os.getenv("EDGE_AGENT_AUTOSTART_MAX_ATTEMPTS"), 60)
        self._backend_probe_interval_ms = int(_parse_float(os.getenv("EDGE_AGENT_AUTOSTART_POLL"), 1.0) * 1000)
        self._backend_probe_timeout_s = _parse_float(os.getenv("EDGE_AGENT_AUTOSTART_TIMEOUT"), 2.5)
        self._backend_autostart = _parse_bool(os.getenv("EDGE_AGENT_AUTOSTART"), True)
        QtCore.QTimer.singleShot(300, self._maybe_autostart_backend)
        self._profile_dialog: Optional[MindMapDialog] = None
        self._profile_summary_dialog: Optional[ProfileSummaryDialog] = None

    @QtCore.Slot(str)
    def _on_lora_switch_started(self, text: str) -> None:
        self._blocking_overlay.set_message(text or "LoRA 记忆切换中…")
        self._blocking_overlay.setGeometry(self.centralWidget().rect())
        self._blocking_overlay.show()

    @QtCore.Slot(bool, str)
    def _on_lora_switch_finished(self, ok: bool, msg: str) -> None:
        self._blocking_overlay.hide()
        if not ok and msg:
            QtWidgets.QMessageBox.warning(self, "LoRA 切换失败", msg)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        try:
            self._blocking_overlay.setGeometry(self.centralWidget().rect())
        except Exception:
            pass

    def _update_tts_icon(self) -> None:
        style = self.style()
        icon = style.standardIcon(
            QtWidgets.QStyle.SP_MediaVolume if self.tts_btn.isChecked() else QtWidgets.QStyle.SP_MediaVolumeMuted
        )
        self.tts_btn.setIcon(icon)

    def _toggle_tts(self, checked: bool) -> None:
        self.tts_manager.set_enabled(checked)
        self._update_tts_icon()

    def _set_nav_active(self, active: str) -> None:
        self.nav_memory.setProperty("active", active == "memory")
        self.nav_file.setProperty("active", active == "file")
        for btn in (self.nav_memory, self.nav_file):
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _show_page(self, page: str) -> None:
        if page == "memory":
            self.pages.setCurrentWidget(self.memory_page)
            self._set_nav_active("memory")
            return
        if page == "file":
            self.pages.setCurrentWidget(self.file_page)
            self._set_nav_active("file")
            return
        self.pages.setCurrentWidget(self.chat_page)
        self._set_nav_active("")

    def _show_profile_map(self) -> None:
        if self._profile_dialog is None:
            self._profile_dialog = MindMapDialog(self)
        self._profile_dialog.show()
        self._profile_dialog.raise_()
        self._profile_dialog.activateWindow()

    def _show_profile_summary(self) -> None:
        if self._profile_summary_dialog is None:
            self._profile_summary_dialog = ProfileSummaryDialog(
                self.api,
                self.pool,
                lambda: self.chat_page.user_id_input.text().strip() or "小智",
                self,
            )
        self._profile_summary_dialog.show()
        self._profile_summary_dialog.raise_()
        self._profile_summary_dialog.activateWindow()

    def _should_autostart_backend(self) -> bool:
        if not self._backend_autostart:
            return False
        return _is_local_base_url(self.api.base_url)

    def _maybe_autostart_backend(self) -> None:
        if not self._should_autostart_backend():
            return
        self._probe_backend()

    def _probe_backend(self) -> None:
        worker = Worker(_probe_health, self.api.base_url, self._backend_probe_timeout_s)
        worker.signals.finished.connect(self._on_backend_probe)
        self.pool.start(worker)

    def _on_backend_probe(self, ok: bool) -> None:
        if ok:
            if self._backend_launch_attempted:
                if self.chat_page.status.text().startswith("Starting local backend"):
                    self.chat_page.status.setText("")
            return
        if not self._backend_launch_attempted:
            launched = _launch_backend_script()
            self._backend_launch_attempted = True
            if launched:
                self.chat_page.status.setText("Starting local backend...")
            else:
                self.chat_page.status.setText("Local backend script not found.")
                return
        self._backend_probe_attempts += 1
        if self._backend_probe_attempts >= self._backend_probe_max:
            self.chat_page.status.setText("Backend not ready. Check logs.")
            return
        QtCore.QTimer.singleShot(self._backend_probe_interval_ms, self._probe_backend)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.tts_manager.close()
        super().closeEvent(event)


def apply_app_style(app: QtWidgets.QApplication) -> None:
    app.setStyle("Fusion")
    app.setFont(QtGui.QFont("Microsoft YaHei UI", 13))
    palette = QtGui.QPalette()
    palette.setColor(QtGui.QPalette.Window, QtGui.QColor("#ffffff"))
    palette.setColor(QtGui.QPalette.WindowText, QtGui.QColor("#0f172a"))
    palette.setColor(QtGui.QPalette.Base, QtGui.QColor("#ffffff"))
    palette.setColor(QtGui.QPalette.AlternateBase, QtGui.QColor("#ffffff"))
    palette.setColor(QtGui.QPalette.Text, QtGui.QColor("#0f172a"))
    palette.setColor(QtGui.QPalette.Button, QtGui.QColor("#eef2f7"))
    palette.setColor(QtGui.QPalette.ButtonText, QtGui.QColor("#0f172a"))
    palette.setColor(QtGui.QPalette.Highlight, QtGui.QColor("#10b981"))
    palette.setColor(QtGui.QPalette.HighlightedText, QtGui.QColor("#ffffff"))
    app.setPalette(palette)
    app.setStyleSheet(
        """        QWidget {
            background-color: #ffffff;
            color: #0f172a;
        }
        QLineEdit, QPlainTextEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 6px 10px;
            selection-background-color: #0f172a;
        }
        QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
            border: 1px solid #2563eb;
        }
        QPushButton {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 4px 12px;
        }
        QPushButton:hover {
            background-color: #eef2f7;
        }
        QPushButton:pressed {
            background-color: #e2e8f0;
        }
        QPushButton:disabled {
            background-color: #f1f5f9;
            border-color: #e2e8f0;
            color: #94a3b8;
        }
        QPushButton[variant="primary"] {
            background-color: #0f172a;
            border-color: #0f172a;
            color: #f8fafc;
        }
        QPushButton[variant="primary"]:hover {
            background-color: #1f2937;
            border-color: #1f2937;
        }
        QPushButton[variant="ghost"] {
            background-color: transparent;
            border-color: #e2e8f0;
            color: #475569;
        }
        QWidget#topNav {
            background-color: #ffffff;
            border-bottom: 1px solid #e2e8f0;
        }
        QPushButton[role="brand"] {
            background: transparent;
            border: none;
            font-size: 14px;
            font-weight: 600;
            padding: 0 4px;
            color: #0f172a;
        }
        QPushButton[role="nav"] {
            background: #ffffff;
            border: 1px solid #cbd5f5;
            border-radius: 999px;
            padding: 6px 16px;
            font-size: 13px;
            font-weight: 600;
            color: #1f2937;
        }
        QPushButton[role="nav"]:hover {
            background: #eef2ff;
            border-color: #818cf8;
            color: #1d4ed8;
        }
        QPushButton[role="nav"][active="true"] {
            background: #0f172a;
            border-color: #0f172a;
            color: #ffffff;
        }
        QPushButton#profileButton {
            background: #111827;
            border-color: #111827;
            color: #ffffff;
            font-size: 13px;
            font-weight: 600;
            padding: 6px 16px;
            border-radius: 999px;
        }
        QPushButton#profileButton:hover {
            background: #1f2937;
            border-color: #1f2937;
        }
        QPushButton#profileSummaryButton {
            background: #ffffff;
            border: 1px solid #111827;
            color: #111827;
            font-size: 13px;
            font-weight: 600;
            padding: 6px 16px;
            border-radius: 999px;
        }
        QPushButton#profileSummaryButton:hover {
            background: #f8fafc;
            border-color: #1f2937;
        }
        QTabWidget::pane {
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            margin-top: -1px;
            background: #ffffff;
        }
        QTabBar::tab {
            background: #f1f5f9;
            color: #475569;
            border: 1px solid #e2e8f0;
            border-bottom: none;
            padding: 6px 14px;
            border-top-left-radius: 14px;
            border-top-right-radius: 14px;
            margin-right: 4px;
        }
        QTabBar::tab:selected {
            background: #ffffff;
            color: #0f172a;
            border-color: #e2e8f0;
        }
        QTabBar::tab:hover {
            background: #e2e8f0;
        }
        QCheckBox::indicator {
            width: 16px;
            height: 16px;
        }
        QCheckBox::indicator:unchecked {
            border: 1px solid #d1d5db;
            border-radius: 4px;
            background: #ffffff;
        }
        QCheckBox::indicator:checked {
            border: 1px solid #0f172a;
            border-radius: 4px;
            background: #0f172a;
        }
        QGraphicsView {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
        }
        QDialog#profileDialog {
            background: #f8fafc;
        }
        QDialog#profileSummaryDialog {
            background: #f8fafc;
        }
        QLabel#profileSummaryTitle {
            font-size: 17px;
            font-weight: 700;
        }
        QLabel#profileSummaryStatus {
            color: #64748b;
            font-size: 13px;
        }
        QTextEdit#profileSummaryText {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 12px;
            font-size: 14px;
        }
        QGraphicsView#profileMapView {
            background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                stop:0 #ffffff, stop:1 #eef2ff);
            border: 1px solid #dbeafe;
        }
        QWidget#profileDetailPanel {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
        }
        QLabel#profileDetailTitle {
            font-size: 15px;
            font-weight: 700;
            padding: 4px 2px;
        }
        QTextEdit#profileDetailText {
            border: none;
            background: transparent;
            font-size: 12px;
        }
        QScrollBar:vertical {
            background: #f5f6f9;
            width: 12px;
            margin: 2px;
        }
        QScrollBar::handle:vertical {
            background: #cbd5f5;
            border-radius: 6px;
            min-height: 20px;
        }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
            height: 0;
        }
        QGroupBox {
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            margin-top: 10px;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 4px;
            color: #64748b;
        }
        QListWidget {
            background-color: #ffffff;
            border-radius: 16px;
            padding: 10px;
        }
        QListWidget#chatList {
            border: none;
            background: transparent;
            padding: 0;
            padding-right: 24px;
        }
        QListWidget#attachmentChips {
            border: none;
            background: transparent;
            padding: 0;
        }
        QListWidget#attachmentChips::item {
            background: transparent;
            border: none;
        }
        QListWidget#prechatList {
            border: 1px solid #e2e8f0;
            background: #ffffff;
        }
        QListWidget#prechatList::item {
            background: transparent;
            border: none;
        }
        QListWidget#attachmentList {
            border: 1px dashed #d1d5db;
        }
        QListWidget::item:selected {
            background-color: #f1f5f9;
        }
        QFrame#composerCard {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 24px;
        }
        QPlainTextEdit#composerInput {
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 10px;
            background: #ffffff;
        }
        QLabel#composerStatus {
            color: #64748b;
        }
        QLabel#heroBrand {
            font-size: 15px;
            font-weight: 600;
            letter-spacing: 0.5px;
        }
        QLabel#heroTitle {
            font-size: 20px;
            font-weight: 600;
        }
        QLabel#heroSubtitle {
            color: #64748b;
            font-size: 12px;
        }
        QLabel#attachHint {
            color: #64748b;
        }
        QLabel#brandSmall {
            font-weight: 600;
        }
        QFrame#bubbleUser {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 18px;
        }
        QFrame#bubbleAssistant {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 18px;
        }
        QFrame#bubbleSystem {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 18px;
            color: #0f172a;
        }
        QFrame#bubbleSystem QLabel {
            color: #0f172a;
        }
        QFrame#uploadChip {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
        }
        QLabel#uploadChipTitle {
            font-weight: 600;
            color: #0f172a;
        }
        QLabel#uploadChipMeta {
            color: #64748b;
            font-size: 11px;
        }
        QToolTip {
            background-color: #ffffff;
            color: #0f172a;
            border: 1px solid #e2e8f0;
        }
"""
    )


def main() -> int:
    _setup_logging()
    app = QtWidgets.QApplication(sys.argv)
    apply_app_style(app)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
