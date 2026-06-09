from __future__ import annotations

"""
FastAPI 入口：
- POST /upload : 上传 docx/pdf/txt/csv/xls/xlsx，进入队列（保存文件，后台向量化）
- POST /chat   : 在线对话，走 LangGraph（RAG/Process/Clarify）
- GET  /health : 简单健康检查
- GET  /upload_status/{job_id} : 查询上传/入库任务状态
"""

import asyncio
import datetime
import difflib
import io
import logging
import sys
import uuid
import json
import shutil
import os
import re
import sqlite3
import socket
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set
from urllib.parse import urlparse

try:
    from zoneinfo import ZoneInfo
except Exception:
    ZoneInfo = None

import pandas as pd
import requests
from PIL import Image
from docx import Document as DocxDocument
from fastapi import FastAPI, File, HTTPException, UploadFile, Form, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.documents import Document as LC_Document
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    messages_to_dict,
)
from pydantic import BaseModel
from pypdf import PdfReader

from src.utils.app_paths import (
    get_app_root,
    get_artifacts_root,
    get_memory_proc_root,
    get_src_root,
    get_static_dir,
)
from src.utils.query_spec import looks_like_doc_query
try:
    from src.utils.app_config import apply_env_defaults

    apply_env_defaults()
except Exception:
    pass
from src.utils.app_config import load_app_config, merge_config, save_app_config
from src.utils.credentials import get_credentials_path, load_credentials, merge_credentials
from src.utils.style_policy import build_style_policy, extract_style_hints_from_assertions

# 确保项目根目录加入 sys.path，便于 uvicorn 启动时导入
PROJECT_ROOT = get_app_root()
SRC_ROOT = get_src_root(PROJECT_ROOT)
for path in (PROJECT_ROOT, SRC_ROOT):
    if str(path) not in sys.path:
        sys.path.append(str(path))
MEMORY_PROC_ROOT = get_memory_proc_root(PROJECT_ROOT)
if MEMORY_PROC_ROOT.exists() and str(MEMORY_PROC_ROOT) not in sys.path:
    sys.path.append(str(MEMORY_PROC_ROOT))
LANGEXTRACT_ROOT = MEMORY_PROC_ROOT / "langextract"
if LANGEXTRACT_ROOT.exists() and str(LANGEXTRACT_ROOT) not in sys.path:
    sys.path.append(str(LANGEXTRACT_ROOT))

FINETUNE_RUNS_ROOT = Path(os.getenv("FINETUNE_RUNS_ROOT", str(PROJECT_ROOT / "data" / "finetune_runs")))

APP_ID = os.getenv("EDGE_AGENT_APP_ID", "edge_agent")
APP_VERSION = os.getenv("EDGE_AGENT_VERSION", "dev")
BASE_LLM_ENDPOINT = os.getenv("BASE_LLM_ENDPOINT", "").strip()
BASE_LLM_MODEL = os.getenv("BASE_LLM_MODEL", os.getenv("LOCAL_LLM_MODEL", "qwen3-vl-plus"))
BASE_LLM_TIMEOUT = float(os.getenv("BASE_LLM_TIMEOUT", "60"))
BASE_LLM_CHECK_TIMEOUT = float(os.getenv("BASE_LLM_CHECK_TIMEOUT", "1.5"))
CHAT_TIMEOUT_S = float(os.getenv("CHAT_TIMEOUT_S", "90"))
CHAT_FALLBACK_TIMEOUT_S = float(os.getenv("CHAT_FALLBACK_TIMEOUT_S", "45"))
REQUEST_SLOW_MS = int(os.getenv("REQUEST_SLOW_MS", "5000"))
CHAT_CONTEXT_ENABLED = os.getenv("CHAT_CONTEXT_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}


def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def _env_int(name: str, default: int) -> int:
    """读取环境变量并转为整数，失败则返回默认值。"""
    try:
        return int(os.getenv(name, str(default)))
    except Exception:
        return default
def _jsonify_state_value(value: Any) -> Any:
    if isinstance(value, BaseMessage):
        return messages_to_dict([value])[0]
    if isinstance(value, LC_Document):
        return {"page_content": value.page_content, "metadata": value.metadata}
    if isinstance(value, dict):
        return {k: _jsonify_state_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonify_state_value(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)



LLM_FG_CALL_LIMIT = _env_int("LLM_FG_CALL_LIMIT", 8)

from src.graph import (
    compile_graph,
    delete_thread,
    get_checkpoint_state,
    has_thread,
    list_checkpoints,
    list_threads,
)
from src.rag.retriever import (
    get_retriever,
    EMB_DIM,
    DEFAULT_VECTOR_URI,
    DEFAULT_TABLE,
)
from src.llm.local_llm import (
    BaseLLM,
    clear_llm_call_budget,
    get_base_llm,
    get_lora_llm,
    init_llm_call_budget,
    reset_llm_fg_call_limit,
    set_llm_call_context,
    set_llm_fg_call_limit,
)
from src.db.chat_logger import log_message, enqueue_write_task
try:
    from src.memory.kuzu_memory import disable_reset_on_start, get_kuzu_store
except Exception:
    disable_reset_on_start = None
    get_kuzu_store = None
try:
    from src.memory.kuzu_snapshot import get_kuzu_read_store, maybe_update_kuzu_snapshot
except Exception:
    get_kuzu_read_store = None
    maybe_update_kuzu_snapshot = None
import shutil

import threading
import time

try:
    from src.workers.ingest_worker import run_ingest
except Exception:
    run_ingest = None
try:
    from src.workers.kuzu_extract_worker import run_extract
except Exception:
    run_extract = None
try:
    from src.utils.resource_guard import load_settings as load_resource_settings, resources_ok as resources_ok_fn
except Exception:
    load_resource_settings = None
    resources_ok_fn = None
from src.vector_store.lancedb_store import LanceVectorStore
from src.tools.clean_pipeline import clean_uploaded_file, get_clean_paths
from src.tools.sync_clean_to_jobs import create_job_for_clean

ARTIFACTS_ROOT = get_artifacts_root(PROJECT_ROOT)
STATIC_DIR = get_static_dir(PROJECT_ROOT)
KUZU_DB_PATH = os.getenv("KUZU_PATH", "artifacts/kuzu_memory.db")
KUZU_RESTORE_SNAPSHOT_PATH = os.getenv("KUZU_RESTORE_SNAPSHOT_PATH", "").strip()
KUZU_WORKER_MODE = os.getenv("KUZU_WORKER_MODE", "off").strip().lower()
GRAPH_MAX_MEM = int(os.getenv("GRAPH_MAX_MEM", "200"))
GRAPH_MAX_ENTITY_RELS = int(os.getenv("GRAPH_MAX_ENTITY_RELS", "500"))
LANCE_GRAPH_MAX_DOCS = int(os.getenv("LANCE_GRAPH_MAX_DOCS", "200"))
LANCE_GRAPH_LLM_CLASSIFY = os.getenv("LANCE_GRAPH_LLM_CLASSIFY", "true").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
_LANCE_GRAPH_CATEGORY_CACHE: Dict[str, str] = {}
EPHEMERAL_MAX_FILES = int(os.getenv("EPHEMERAL_MAX_FILES", "6"))
EPHEMERAL_MAX_IMAGES = int(os.getenv("EPHEMERAL_MAX_IMAGES", "2"))
EPHEMERAL_IMAGE_MAX_SIDE = int(os.getenv("EPHEMERAL_IMAGE_MAX_SIDE", "1024"))
EPHEMERAL_CONTEXT_CHARS = int(os.getenv("EPHEMERAL_CONTEXT_CHARS", "6000"))
EPHEMERAL_CHUNK_CHARS = int(os.getenv("EPHEMERAL_CHUNK_CHARS", "800"))
EPHEMERAL_SESSION_TTL = int(os.getenv("EPHEMERAL_SESSION_TTL", "7200"))
EPHEMERAL_SESSION_MAX = int(os.getenv("EPHEMERAL_SESSION_MAX", "50"))
EPHEMERAL_SESSION_MAX_DOCS = int(os.getenv("EPHEMERAL_SESSION_MAX_DOCS", "12"))
EPHEMERAL_DOC_MAX_CHUNKS = int(os.getenv("EPHEMERAL_DOC_MAX_CHUNKS", "12"))

EPHEMERAL_SESSIONS: Dict[str, Dict[str, Any]] = {}
EPHEMERAL_LOCK = threading.RLock()
EPHEMERAL_CLEAN_INTERVAL = int(os.getenv("EPHEMERAL_CLEAN_INTERVAL", "300"))

_LOG = logging.getLogger("edge_agent.server")
_GRAPH_REF = None
_GRAPH_LOCK = threading.Lock()
_GRAPH_PREWARM = os.getenv("EDGE_AGENT_PREWARM_GRAPH", "1").strip().lower() in {"1", "true", "yes", "on"}


def _get_graph():
    """获取或编译 LangGraph 工作流实例。"""
    global _GRAPH_REF
    if _GRAPH_REF is None:
        with _GRAPH_LOCK:
            if _GRAPH_REF is None:
                _LOG.info("compiling LangGraph...")
                _GRAPH_REF = compile_graph()
                _LOG.info("LangGraph ready.")
    return _GRAPH_REF


def _invoke_graph_with_budget(state: Dict[str, Any], config: Dict[str, Any], budget_key: str | None):
    """在预算上下文中调用工作流。"""
    if budget_key:
        set_llm_call_context(budget_key)
    try:
        return _get_graph().invoke(state, config)
    finally:
        if budget_key:
            set_llm_call_context(None)


def _normalize_user_id(value: str | None) -> str:
    """规范化用户 ID，空值回退为默认用户。"""
    uid = (value or "").strip()
    if not uid or uid in {"未知", "?", "？"}:
        return "小智"
    return uid

app = FastAPI(title="Edge Agent", version="0.2.0")
_ACTIVE_HTTP = 0
_ACTIVE_HTTP_LOCK = threading.Lock()
ACTIVE_TASKS: Dict[str, Dict[str, Any]] = {}
ACTIVE_TASKS_LOCK = threading.RLock()
ACTIVE_TASK_TTL = 1800  # 30 分钟

FINETUNE_JOBS: Dict[str, Dict[str, Any]] = {}
FINETUNE_JOBS_LOCK = threading.RLock()
FINETUNE_JOB_TTL = int(os.getenv("FINETUNE_JOB_TTL", "86400"))


@app.middleware("http")
async def _log_http_request(request: Request, call_next):
    global _ACTIVE_HTTP
    start = time.perf_counter()
    with _ACTIVE_HTTP_LOCK:
        _ACTIVE_HTTP += 1
    response = None
    try:
        response = await call_next(request)
        return response
    except HTTPException:
        raise
    except Exception:
        _LOG.exception(
            "unhandled error path=%s method=%s",
            request.url.path,
            request.method,
        )
        raise
    finally:
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        with _ACTIVE_HTTP_LOCK:
            _ACTIVE_HTTP = max(0, _ACTIVE_HTTP - 1)
            active_now = _ACTIVE_HTTP
        if elapsed_ms >= REQUEST_SLOW_MS:
            status = getattr(response, "status_code", "error")
            _LOG.warning(
                "slow request path=%s method=%s status=%s elapsed_ms=%s active=%s",
                request.url.path,
                request.method,
                status,
                elapsed_ms,
                active_now,
            )

@app.on_event("startup")
async def _startup_bg_tasks():
    """启动时初始化后台任务与图谱缓存。"""
    _init_kuzu_runtime()
    _start_background_tasks()
    if maybe_update_kuzu_snapshot is not None:
        try:
            maybe_update_kuzu_snapshot(force=True, reason="startup")
        except Exception:
            pass
    if _GRAPH_PREWARM:
        threading.Thread(target=_get_graph, daemon=True, name="graph_prewarm").start()

# --------- 会话辅助 ---------
SESSION_PREFIX = f"http-{datetime.datetime.utcnow().strftime('%Y%m%d%H%M%S')}-{os.getpid()}"
_session_counter = 0

def _next_session_id() -> str:
    """生成新的临时会话 ID。"""
    global _session_counter
    _session_counter += 1
    return f"{SESSION_PREFIX}-{_session_counter:04d}"


def _cleanup_ephemeral_sessions(now: float | None = None) -> None:
    """清理过期的临时会话上下文。"""
    with EPHEMERAL_LOCK:
        if not EPHEMERAL_SESSIONS:
            return
        ts = now or time.time()
        expired = [
            key
            for key, value in EPHEMERAL_SESSIONS.items()
            if ts - value.get("updated_at", ts) > EPHEMERAL_SESSION_TTL
        ]
        for key in expired:
            EPHEMERAL_SESSIONS.pop(key, None)
        if len(EPHEMERAL_SESSIONS) > EPHEMERAL_SESSION_MAX:
            ordered = sorted(
                EPHEMERAL_SESSIONS.items(),
                key=lambda item: item[1].get("updated_at", 0),
            )
            for key, _ in ordered[: len(EPHEMERAL_SESSIONS) - EPHEMERAL_SESSION_MAX]:
                EPHEMERAL_SESSIONS.pop(key, None)


def _extract_clean_payload(clean_file: Path) -> tuple[str, List[str]]:
    """从清洗后的 JSON 文件中提取标题与文本列表。"""
    try:
        payload = json.loads(clean_file.read_text(encoding="utf-8"))
    except Exception:
        return clean_file.stem, []
    title = payload.get("input_name") or clean_file.stem
    info = payload.get("information")
    if isinstance(info, list):
        texts = [str(item).strip() for item in info if str(item).strip()]
    elif isinstance(info, str):
        texts = [info.strip()] if info.strip() else []
    elif info is None:
        texts = []
    else:
        texts = [str(info).strip()] if str(info).strip() else []
    return title, texts


def _store_ephemeral_docs(
    thread_id: str | None,
    user_id: str | None,
    docs: List[Dict[str, Any]],
    *,
    doc_ids: List[str] | None = None,
) -> None:
    """写入会话级临时文档上下文（用于即时 RAG）。"""
    if not thread_id or not docs:
        return
    _cleanup_ephemeral_sessions()
    now = time.time()
    with EPHEMERAL_LOCK:
        session = EPHEMERAL_SESSIONS.get(thread_id)
        if session is None:
            session = {"user_id": _normalize_user_id(user_id), "docs": [], "doc_ids": [], "updated_at": now}
            EPHEMERAL_SESSIONS[thread_id] = session
        session["docs"].extend(docs)
        session["updated_at"] = now
        if len(session["docs"]) > EPHEMERAL_SESSION_MAX_DOCS:
            session["docs"] = session["docs"][-EPHEMERAL_SESSION_MAX_DOCS:]
        merged_ids = list(session.get("doc_ids") or [])
        if doc_ids:
            merged_ids.extend([d for d in doc_ids if d])
        for doc in docs:
            doc_id = doc.get("doc_id")
            if doc_id:
                merged_ids.append(str(doc_id))
        if merged_ids:
            session["doc_ids"] = list(dict.fromkeys(merged_ids))[: EPHEMERAL_SESSION_MAX_DOCS]


def _get_ephemeral_doc_ids(thread_id: str | None) -> List[str]:
    """获取会话内已关联的文档 ID 列表。"""
    if not thread_id:
        return []
    _cleanup_ephemeral_sessions()
    with EPHEMERAL_LOCK:
        session = EPHEMERAL_SESSIONS.get(thread_id) or {}
        ids = session.get("doc_ids") or []
    return [str(x) for x in ids if x]


def _clear_ephemeral_session(thread_id: str) -> bool:
    """清理会话临时上下文并返回是否存在。"""
    tid = (thread_id or "").strip()
    if not tid:
        return False
    with EPHEMERAL_LOCK:
        existed = tid in EPHEMERAL_SESSIONS
        EPHEMERAL_SESSIONS.pop(tid, None)
    if existed:
        _LOG.info("ephemeral_clear thread=%s", tid)
    return existed


def _build_ephemeral_docs(clean_files: List[Path]) -> List[Dict[str, Any]]:
    """将清洗文件转换为临时文档块结构。"""
    docs: List[Dict[str, Any]] = []
    for clean_file in clean_files:
        title, texts = _extract_clean_payload(clean_file)
        if not texts:
            docs.append(
                {
                    "title": title,
                    "chunks": ["（该文件未解析到可用文本）"],
                }
            )
            continue
        chunks = chunk_texts(texts, max_chars=EPHEMERAL_CHUNK_CHARS)
        if EPHEMERAL_DOC_MAX_CHUNKS > 0:
            chunks = chunks[:EPHEMERAL_DOC_MAX_CHUNKS]
        if chunks:
            docs.append({"title": title, "chunks": chunks})
    return docs


def _build_ephemeral_docs_from_texts(title: str, texts: List[str], *, doc_id: str | None = None) -> List[Dict[str, Any]]:
    """从文本列表构建临时文档块。"""
    if not texts:
        return []
    chunks = chunk_texts(texts, max_chars=EPHEMERAL_CHUNK_CHARS)
    if EPHEMERAL_DOC_MAX_CHUNKS > 0:
        chunks = chunks[:EPHEMERAL_DOC_MAX_CHUNKS]
    if not chunks:
        return []
    doc = {"title": title or "未命名文件", "chunks": chunks}
    if doc_id:
        doc["doc_id"] = str(doc_id)
    return [doc]


def _build_ephemeral_prompt(thread_id: str | None, user_id: str | None) -> str:
    """拼接会话内上传文件的临时上下文提示。"""
    if not thread_id:
        return ""
    _cleanup_ephemeral_sessions()
    with EPHEMERAL_LOCK:
        session = EPHEMERAL_SESSIONS.get(thread_id)
        if not session:
            return ""
        docs_snapshot = list((session.get("docs") or []))
    chunks: List[str] = []
    titles: List[str] = []
    for doc in docs_snapshot:
        title = doc.get("title") or "未命名文件"
        titles.append(title)
        for chunk in doc.get("chunks", []) or []:
            content = (chunk or "").strip()
            if content:
                chunks.append(f"{title}\n{content}")
    if not chunks:
        return ""
    context = _build_context_from_chunks(chunks, max_context_chars=EPHEMERAL_CONTEXT_CHARS)
    if not context:
        return ""
    file_list = "、".join(dict.fromkeys(titles)) if titles else ""
    header = (
        "以下是本次会话上传文件/图片的解析结果，仅用于本次会话参考。"
        "当用户提到“这个文件/这些文件/这张图/这些图片/这份材料/刚上传的内容”时，请优先使用以下内容。"
        "若上传多个文件，请按文件分别概述，无法对应时提出澄清问题。"
    )
    if file_list:
        header = f"{header}\n本次上传文件列表：{file_list}"
    return f"{header}\n\n{context}"


def _should_use_ephemeral_context(query: str, *, has_context: bool) -> bool:
    """判断是否优先使用临时上传上下文回答。"""
    if not has_context:
        return False
    q = (query or "").strip()
    if not q:
        return False
    if looks_like_doc_query(q):
        return True
    if any(k in q for k in ("刚上传", "上传的", "附件", "文件", "文档", "图片", "材料", "报告", "ppt")):
        return True
    return False


def _fallback_route(decision: str) -> str:
    """为服务层二次调用 LangGraph 提供兜底路由映射。"""
    mapping = {
        "rag": "process",
        "process": "rag",
        "advisor": "rag",
        "chitchat": "rag",
        "clarify": "rag",
        "preference": "rag",
        "ephemeral": "rag",
    }
    return mapping.get(decision, "rag")

# 任务目录结构（pending/processing/done/failed/data）
JOB_ROOT = ARTIFACTS_ROOT / "jobs"
JOB_PENDING = JOB_ROOT / "pending"
JOB_PROCESSING = JOB_ROOT / "processing"
JOB_DONE = JOB_ROOT / "done"
JOB_FAILED = JOB_ROOT / "failed"
JOB_DATA = JOB_ROOT / "data"
for d in [JOB_ROOT, JOB_PENDING, JOB_PROCESSING, JOB_DONE, JOB_FAILED, JOB_DATA]:
    d.mkdir(parents=True, exist_ok=True)

# --------- 后台自动任务 ---------
AUTO_INGEST = os.getenv("AUTO_INGEST_ENABLE", "false").lower() in {"1", "true", "yes", "on"}
AUTO_INGEST_INTERVAL = int(os.getenv("AUTO_INGEST_INTERVAL", "600"))  # 秒
# 默认开启 kuzu 提取，间隔 60s，可通过环境变量调整
# 默认关闭 kuzu_extract，避免与前台抢 Kuzu 锁；需要时手动开启。
AUTO_KUZU = os.getenv("AUTO_KUZU_ENABLE", "false").lower() in {"1", "true", "yes", "on"}
AUTO_KUZU_INTERVAL = int(os.getenv("AUTO_KUZU_INTERVAL", "90"))
AUTO_CHAT_PIPELINE = os.getenv("AUTO_CHAT_PIPELINE_ENABLE", "false").lower() in {"1", "true", "yes", "on"}
AUTO_CHAT_PIPELINE_INTERVAL = int(os.getenv("AUTO_CHAT_PIPELINE_INTERVAL", "600"))
AUTO_WRITE_TASK = os.getenv("AUTO_WRITE_TASK_ENABLE", "true").lower() in {"1", "true", "yes", "on"}
ASYNC_WRITE = os.getenv("EDGE_AGENT_ASYNC_WRITE", "true").strip().lower() in {"1", "true", "yes", "on"}
ASYNC_UPLOAD = os.getenv("EDGE_AGENT_ASYNC_UPLOAD", "true").strip().lower() in {"1", "true", "yes", "on"}
INGEST_KICK_COOLDOWN = float(os.getenv("INGEST_KICK_COOLDOWN", "2") or 2)
INGEST_KICK_LOCK = threading.Lock()
_LAST_INGEST_KICK = 0.0
CHAT_DB_PATH = Path(os.getenv("CHAT_DB_PATH", str(ARTIFACTS_ROOT / "SQLite" / "chat.db")))
CHAT_SNAPSHOT_PATH = Path(os.getenv("CHAT_SNAPSHOT_PATH", str(ARTIFACTS_ROOT / "SQLite" / "chat_snapshot_latest.db")))
CHAT_PIPELINE_CONFIG = Path(os.getenv("CHAT_PIPELINE_CONFIG", str(MEMORY_PROC_ROOT / "configs" / "configs.yaml")))
CHAT_PIPELINE_DB_CONFIG = Path(os.getenv("CHAT_PIPELINE_DB_CONFIG", str(MEMORY_PROC_ROOT / "configs" / "db_config.yaml")))
CHAT_PIPELINE_RABBIT_CONFIG = Path(os.getenv("CHAT_PIPELINE_RABBIT_CONFIG", str(MEMORY_PROC_ROOT / "configs" / "Rabbitmq.yaml")))
CHAT_PIPELINE_STAGE = os.getenv("CHAT_PIPELINE_STAGE", "upload").lower().strip()
CHAT_PIPELINE_UPLOAD_SIZE_MB = float(os.getenv("CHAT_PIPELINE_UPLOAD_SIZE_MB", "0"))
CHAT_PIPELINE_UPLOAD_RETENTION_DAYS = int(os.getenv("CHAT_PIPELINE_UPLOAD_RETENTION_DAYS", "0"))
CHAT_PIPELINE_REQUIRE_IDLE = os.getenv("CHAT_PIPELINE_REQUIRE_IDLE", "true").lower() in {"1", "true", "yes", "on"}
CHAT_PIPELINE_OUT_DIR = os.getenv("CHAT_PIPELINE_OUT_DIR", "")
CHAT_PIPELINE_RESUME = os.getenv("CHAT_PIPELINE_RESUME", "false").lower() in {"1", "true", "yes", "on"}
CHAT_PIPELINE_LOCK = threading.Lock()
CHAT_SNAPSHOT_UNIQUE = os.getenv("CHAT_SNAPSHOT_UNIQUE", "true").lower() in {"1", "true", "yes", "on"}
CHAT_SNAPSHOT_RETRY = int(os.getenv("CHAT_SNAPSHOT_RETRY", "6"))
CHAT_SNAPSHOT_RETRY_SLEEP = float(os.getenv("CHAT_SNAPSHOT_RETRY_SLEEP", "0.6"))
CHAT_SNAPSHOT_LOCK_TIMEOUT = float(os.getenv("CHAT_SNAPSHOT_LOCK_TIMEOUT", "6"))
CHAT_SNAPSHOT_DISABLE_LOCK = os.getenv("CHAT_SNAPSHOT_DISABLE_LOCK", "true").lower() in {"1", "true", "yes", "on"}

def _safe_loop(target, interval: int, name: str):
    """循环执行 target()，异常只记录日志并忽略。"""
    while True:
        try:
            target()
        except Exception as e:
            print(f"[auto_task] {name} error: {e}")
        time.sleep(max(1, interval))


def _run_ingest_once() -> None:
    """单次执行 ingest_worker 的任务扫描与处理。"""
    if not run_ingest:
        return
    with INGEST_KICK_LOCK:
        run_ingest(once=True, idle_exit=30, sleep_interval=2)


def _kick_ingest_async(reason: str = "") -> None:
    """异步触发一次 ingest 流程。"""
    global _LAST_INGEST_KICK
    if not run_ingest:
        return
    now = time.time()
    if INGEST_KICK_COOLDOWN > 0 and (now - _LAST_INGEST_KICK) < INGEST_KICK_COOLDOWN:
        return
    _LAST_INGEST_KICK = now
    t = threading.Thread(target=_run_ingest_once, daemon=True, name="ingest_kick")
    t.start()
    if reason:
        print(f"[auto_task] ingest kick ({reason})")

def _read_yaml_file(path: Path) -> dict:
    """读取 YAML 配置文件并返回字典。"""
    try:
        import yaml
    except Exception:
        return {}
    if not path or not path.exists():
        return {}
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def _resolve_memory_paths(config_path: Path) -> dict:
    """解析 memory_dataprocess 路径配置并归一化到当前用户目录。"""
    args = _read_yaml_file(config_path)
    user_name = Path.home().name
    raw_save = args.get("save_path") or ""
    if raw_save:
        save_root = Path(raw_save.replace("Administrator", user_name))
    elif os.name == "nt":
        save_root = Path.home() / "AppData" / "Local"
    else:
        save_root = Path.home() / ".cache"
    app_name = args.get("app_name") or "EdgeMemory"
    train_rel = args.get("train_data") or r"cache\temp_files\betrain_data"
    lora_rel = args.get("lora_data") or r"cache\memory_data_cache\lora_data"
    clean_rel = args.get("clean_data") or r"cache\memory_data_cache\clean_data"
    tmp_rel = args.get("tmp") or r"cache\temp_files\tmp"
    model_rel = args.get("model_save") or r"cache\model_cache\lora_weights"
    qa_sample = args.get("QA_sample") or "alpaca"
    return {
        "args": args,
        "save_root": save_root,
        "app_name": app_name,
        "train_dir": save_root / app_name / Path(train_rel),
        "lora_dir": save_root / app_name / Path(lora_rel) / qa_sample,
        "clean_dir": save_root / app_name / Path(clean_rel),
        "tmp_dir": save_root / app_name / Path(tmp_rel),
        "weights_dir": save_root / app_name / Path(model_rel),
        "qa_sample": qa_sample,
    }


def _acquire_snapshot_lock(lock_path: Path, timeout_s: float) -> Optional[int]:
    """获取快照锁文件，避免并发备份冲突。"""
    deadline = time.time() + max(0.0, timeout_s)
    while True:
        try:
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
    """释放快照锁文件。"""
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


def _build_snapshot_target(snapshot_path: Path) -> tuple[Path, Optional[Path]]:
    """生成快照目标路径与 latest 指针路径。"""
    if not CHAT_SNAPSHOT_UNIQUE:
        return snapshot_path, None
    token = datetime.datetime.utcnow().strftime("%Y%m%d%H%M%S")
    token = f"{token}_{os.getpid()}_{uuid.uuid4().hex[:6]}"
    unique_path = snapshot_path.with_name(f"{snapshot_path.stem}_{token}{snapshot_path.suffix}")
    return unique_path, snapshot_path


def _snapshot_chat_db(src_path: Path, snapshot_path: Path) -> Optional[Path]:
    """对聊天数据库做快照备份，返回实际生成的快照路径。"""
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = snapshot_path.with_suffix(snapshot_path.suffix + ".lock")
    lock_fd = None
    if not CHAT_SNAPSHOT_DISABLE_LOCK:
        lock_fd = _acquire_snapshot_lock(lock_path, CHAT_SNAPSHOT_LOCK_TIMEOUT)
        if lock_fd is None:
            print("[auto_task] chat_pipeline snapshot error: lock timeout")
            return None

    target_path, latest_path = _build_snapshot_target(snapshot_path)
    last_error: Optional[Exception] = None
    try:
        for attempt in range(max(1, CHAT_SNAPSHOT_RETRY)):
            tmp_path = target_path.with_suffix(target_path.suffix + f".tmp.{uuid.uuid4().hex}")
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
                with sqlite3.connect(str(src_path), timeout=10) as src, sqlite3.connect(str(tmp_path)) as dst:
                    src.backup(dst)
                try:
                    os.replace(tmp_path, target_path)
                except Exception as replace_exc:
                    # 兜底：若目标被占用则保留临时快照。
                    last_error = replace_exc
                    if latest_path and latest_path != tmp_path:
                        try:
                            shutil.copy2(tmp_path, latest_path)
                        except Exception as exc:
                            print(f"[auto_task] chat_pipeline snapshot warn: latest update failed: {exc}")
                    return tmp_path
                if latest_path and latest_path != target_path:
                    try:
                        shutil.copy2(target_path, latest_path)
                    except Exception as exc:
                        print(f"[auto_task] chat_pipeline snapshot warn: latest update failed: {exc}")
                return target_path
            except Exception as exc:
                last_error = exc
                try:
                    if tmp_path.exists():
                        tmp_path.unlink()
                except Exception:
                    pass
                sleep_s = CHAT_SNAPSHOT_RETRY_SLEEP * (1.5 ** attempt)
                time.sleep(sleep_s)
    finally:
        if not CHAT_SNAPSHOT_DISABLE_LOCK:
            _release_snapshot_lock(lock_fd, lock_path)

    if last_error:
        print(f"[auto_task] chat_pipeline snapshot error: {last_error}")
    return None


def _run_chat_pipeline_once() -> None:
    """单次执行聊天数据清洗/上传流水线。"""
    if not CHAT_PIPELINE_LOCK.acquire(blocking=False):
        return
    start_ts = time.time()
    try:
        if not MEMORY_PROC_ROOT.exists():
            print(f"[auto_task] chat_pipeline skipped: memory_proc_root not found {MEMORY_PROC_ROOT}")
            return
        if not CHAT_PIPELINE_CONFIG.exists():
            print(f"[auto_task] chat_pipeline skipped: config not found {CHAT_PIPELINE_CONFIG}")
            return
        if not CHAT_DB_PATH.exists():
            print(f"[auto_task] chat_pipeline skipped: chat db missing {CHAT_DB_PATH}")
            return
        if load_resource_settings and resources_ok_fn:
            resource_cfg = load_resource_settings("CHAT_PIPELINE", default_sleep=1)
            if not resources_ok_fn(resource_cfg["cpu_max"], resource_cfg["gpu_max"], resource_cfg["guard"]):
                print("[auto_task] chat_pipeline skipped: resources busy")
                return
        snapshot_path = _snapshot_chat_db(CHAT_DB_PATH, CHAT_SNAPSHOT_PATH)
        if not snapshot_path:
            return

        paths = _resolve_memory_paths(CHAT_PIPELINE_CONFIG)
        train_dir = paths["train_dir"]
        lora_dir = paths["lora_dir"]
        tmp_dir = paths["tmp_dir"]
        weights_dir = paths["weights_dir"]
        for p in (train_dir, lora_dir, tmp_dir, weights_dir):
            p.mkdir(parents=True, exist_ok=True)

        from utils.chat_inf_get import chat_information
        from utils.llm_agent.vlm import vlms
        from utils.tools import (
            get_old_file_date,
            get_pending_files,
            merge_alpace_file,
            move_files_to_directory,
        )

        if CHAT_PIPELINE_REQUIRE_IDLE:
            try:
                from utils.llm_schedule import is_gpu_idle
                if is_gpu_idle(3):
                    print("[auto_task] chat_pipeline skipped: gpu busy")
                    return
            except Exception as exc:
                print(f"[auto_task] chat_pipeline gpu check failed: {exc}")

        vlm = vlms(
            api_key=os.getenv("LOCAL_LLM_MODEL", ""),
            base_url=os.getenv("LOCAL_LLM_ENDPOINT", ""),
            online=False,
        )
        chat_info = chat_information(str(CHAT_PIPELINE_CONFIG))
        if CHAT_PIPELINE_DB_CONFIG.exists():
            from utils.chat_preprocessor import ChatPreprocessor
            chat_info.process = ChatPreprocessor(str(CHAT_PIPELINE_DB_CONFIG))
        if getattr(chat_info, "process", None):
            chat_info.process.db_paths = [str(snapshot_path)]

        qa_files = chat_info.parper(vlm)
        if isinstance(qa_files, list) and qa_files and qa_files[0] == "gpus used":
            print("[auto_task] chat_pipeline skipped: gpu busy")
            return
        if not qa_files:
            print("[auto_task] chat_pipeline: no new chat data")
            return

        new_data_time = get_old_file_date(train_dir, reverse=True)
        if new_data_time is None:
            new_data_time = datetime.datetime(1970, 1, 1)
        pending_files = get_pending_files(lora_dir, new_data_time)
        if not pending_files:
            print("[auto_task] chat_pipeline: no pending lora files")
            return

        train_lora_name = train_dir / f"{datetime.datetime.now().strftime('%Y%m%d')}_alpaca_lora.json"
        merge_alpace_file(pending_files, str(train_lora_name))
        move_files_to_directory(pending_files, tmp_dir)

        if CHAT_PIPELINE_STAGE and CHAT_PIPELINE_STAGE != "none":
            rabbit_cfg = _read_yaml_file(CHAT_PIPELINE_RABBIT_CONFIG)
            upload_url = rabbit_cfg.get("API_BASE")
            rabbit_url = rabbit_cfg.get("Rabbitmq")
            callback_url = None
            callback_host = rabbit_cfg.get("CALLBACK_HOST")
            callback_port = rabbit_cfg.get("CALLBACK_PORT")
            if callback_host and callback_port:
                callback_url = f"http://{callback_host}:{callback_port}/callback"
            if not upload_url:
                print("[auto_task] chat_pipeline: upload_url missing, skip upload")
                return

            from task.upload import FileUploadStrategy_Train

            out_dir = Path(CHAT_PIPELINE_OUT_DIR).resolve() if CHAT_PIPELINE_OUT_DIR else None
            strategy = FileUploadStrategy_Train(
                monitor_directory=str(train_dir),
                size_threshold_mb=CHAT_PIPELINE_UPLOAD_SIZE_MB,
                retention_days=CHAT_PIPELINE_UPLOAD_RETENTION_DAYS,
                upload_url=upload_url,
                rabbit_url=rabbit_url,
                callback_url=callback_url,
                weights_save_path=str(weights_dir),
                auth_token=None,
            )
            job_id = f"chat-{int(time.time())}"
            strategy.execute_upload_strategy(
                job_id=job_id,
                out_dir=str(out_dir) if out_dir else None,
                resume=CHAT_PIPELINE_RESUME,
                stage=CHAT_PIPELINE_STAGE,
            )

        elapsed = time.time() - start_ts
        print(f"[auto_task] chat_pipeline done in {elapsed:.1f}s")
    except Exception as e:
        print(f"[auto_task] chat_pipeline error: {e}")
    finally:
        CHAT_PIPELINE_LOCK.release()


def _run_finetune_job(job_id: str) -> None:
    """执行一次微调流水线任务并更新任务状态。"""
    out_dir = FINETUNE_RUNS_ROOT / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    _update_finetune_job(job_id, "running", out_dir=str(out_dir))

    if not CHAT_PIPELINE_LOCK.acquire(blocking=False):
        _update_finetune_job(job_id, "blocked", message="chat_pipeline busy")
        return

    start_ts = time.time()
    try:
        if not MEMORY_PROC_ROOT.exists():
            raise RuntimeError(f"memory_proc_root not found: {MEMORY_PROC_ROOT}")
        if not CHAT_PIPELINE_CONFIG.exists():
            raise RuntimeError(f"config not found: {CHAT_PIPELINE_CONFIG}")
        if not CHAT_DB_PATH.exists():
            raise RuntimeError(f"chat db missing: {CHAT_DB_PATH}")
        snapshot_path = _snapshot_chat_db(CHAT_DB_PATH, CHAT_SNAPSHOT_PATH)
        if not snapshot_path:
            raise RuntimeError("chat snapshot failed")

        paths = _resolve_memory_paths(CHAT_PIPELINE_CONFIG)
        train_dir = paths["train_dir"]
        lora_dir = paths["lora_dir"]
        tmp_dir = paths["tmp_dir"]
        weights_dir = paths["weights_dir"]
        for p in (train_dir, lora_dir, tmp_dir, weights_dir):
            p.mkdir(parents=True, exist_ok=True)

        from utils.chat_inf_get import chat_information
        from utils.llm_agent.vlm import vlms
        from utils.tools import (
            get_old_file_date,
            get_pending_files,
            merge_alpace_file,
            move_files_to_directory,
        )

        vlm = vlms(
            api_key=os.getenv("LOCAL_LLM_MODEL", ""),
            base_url=os.getenv("LOCAL_LLM_ENDPOINT", ""),
            online=False,
        )
        chat_info = chat_information(str(CHAT_PIPELINE_CONFIG))
        if CHAT_PIPELINE_DB_CONFIG.exists():
            from utils.chat_preprocessor import ChatPreprocessor

            chat_info.process = ChatPreprocessor(str(CHAT_PIPELINE_DB_CONFIG))
        if getattr(chat_info, "process", None):
            chat_info.process.db_paths = [str(snapshot_path)]

        qa_files = chat_info.parper(vlm)
        if isinstance(qa_files, list) and qa_files and qa_files[0] == "gpus used":
            raise RuntimeError("gpu busy")
        if not qa_files:
            raise RuntimeError("no new chat data")

        new_data_time = get_old_file_date(train_dir, reverse=True)
        if new_data_time is None:
            new_data_time = datetime.datetime(1970, 1, 1)

        clean_dir = paths.get("clean_dir")
        if clean_dir and clean_dir.exists():
            clean_candidates = get_pending_files(clean_dir, new_data_time)
            clean_jsons = [p for p in clean_candidates if p.suffix.lower() == ".json"]
            if clean_jsons:
                from utils.tools import QA_preprocessor

                for clean_file in clean_jsons:
                    try:
                        QA_preprocessor(
                            str(clean_file),
                            vlm,
                            ret_sample=paths.get("qa_sample") or "alpaca",
                            save_floder=str(lora_dir),
                        )
                    except Exception as exc:
                        print(f"[finetune] file QA failed: {clean_file} ({exc})")

        pending_files = get_pending_files(lora_dir, new_data_time)
        if not pending_files:
            raise RuntimeError("no pending lora files")

        train_lora_name = train_dir / f"{datetime.datetime.now().strftime('%Y%m%d')}_alpaca_lora.json"
        merge_alpace_file(pending_files, str(train_lora_name))
        move_files_to_directory(pending_files, tmp_dir)

        rabbit_cfg = _read_yaml_file(CHAT_PIPELINE_RABBIT_CONFIG)
        upload_url = rabbit_cfg.get("API_BASE")
        rabbit_url = rabbit_cfg.get("Rabbitmq")
        callback_host = rabbit_cfg.get("CALLBACK_HOST")
        callback_port = rabbit_cfg.get("CALLBACK_PORT")
        callback_url = _build_callback_url(upload_url, callback_host, callback_port)
        if not callback_url:
            raise RuntimeError("callback_url missing")
        if not upload_url:
            raise RuntimeError("upload_url missing")

        from task.upload import FileUploadStrategy_Train

        strategy = FileUploadStrategy_Train(
            monitor_directory=str(train_dir),
            size_threshold_mb=CHAT_PIPELINE_UPLOAD_SIZE_MB,
            retention_days=CHAT_PIPELINE_UPLOAD_RETENTION_DAYS,
            upload_url=upload_url,
            rabbit_url=rabbit_url,
            callback_url=callback_url,
            weights_save_path=str(weights_dir),
            auth_token=None,
        )
        ok = strategy.execute_upload_strategy(
            job_id=job_id,
            out_dir=str(out_dir),
            resume=False,
            stage="all",
        )
        if not ok:
            raise RuntimeError("finetune pipeline failed")

        run_state = out_dir / "run_state.json"
        gguf_path = ""
        if run_state.exists():
            state = _load_json(run_state)
            gguf_path = str(state.get("gguf_path") or "")
        if not gguf_path:
            lora_root = _resolve_lora_root(PROJECT_ROOT)
            gguf_dir = lora_root / "lora_GGUF"
            if gguf_dir.exists():
                ggufs = list(gguf_dir.glob("*.gguf"))
                if ggufs:
                    gguf_path = str(max(ggufs, key=lambda p: p.stat().st_mtime))
        if gguf_path and Path(gguf_path).exists():
            lora_root = _resolve_lora_root(PROJECT_ROOT)
            active_file = Path(os.getenv("ACTIVE_LORA_FILE", str(lora_root / "active_lora.txt")))
            active_file.parent.mkdir(parents=True, exist_ok=True)
            active_file.write_text(gguf_path, encoding="utf-8")
            _update_finetune_job(job_id, "done", gguf_path=gguf_path)
        else:
            _update_finetune_job(job_id, "done", message="gguf not found after pipeline")

        elapsed = time.time() - start_ts
        _update_finetune_job(job_id, "done", elapsed=elapsed)
    except Exception as exc:
        err_msg = str(exc)
        try:
            import traceback

            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        except Exception:
            pass
        _update_finetune_job(job_id, "failed", error=err_msg)
    finally:
        CHAT_PIPELINE_LOCK.release()

def _start_background_tasks():
    """启动后台常驻任务（ingest/kuzu/清洗/写回/清理）。"""
    if (AUTO_INGEST or ASYNC_UPLOAD) and run_ingest:
        t = threading.Thread(
            target=_safe_loop,
            args=(_run_ingest_once, AUTO_INGEST_INTERVAL, "ingest"),
            daemon=True,
        )
        t.start()
        print(f"[auto_task] ingest enabled, interval {AUTO_INGEST_INTERVAL}s")
    if AUTO_KUZU and run_extract and KUZU_WORKER_MODE in {"v2", "maintenance"}:
        t = threading.Thread(
            target=_safe_loop,
            args=(lambda: run_extract(once=True, batch_size=200, sleep_interval=5), AUTO_KUZU_INTERVAL, "kuzu_extract"),
            daemon=True,
        )
        t.start()
        print(f"[auto_task] kuzu_extract enabled, interval {AUTO_KUZU_INTERVAL}s (mode={KUZU_WORKER_MODE})")
    elif AUTO_KUZU and KUZU_WORKER_MODE not in {"v2", "maintenance"}:
        print(f"[auto_task] kuzu_extract skipped (mode={KUZU_WORKER_MODE})")
    if AUTO_CHAT_PIPELINE:
        t = threading.Thread(
            target=_safe_loop,
            args=(_run_chat_pipeline_once, AUTO_CHAT_PIPELINE_INTERVAL, "chat_pipeline"),
            daemon=True,
        )
        t.start()
        print(f"[auto_task] chat_pipeline enabled, interval {AUTO_CHAT_PIPELINE_INTERVAL}s stage={CHAT_PIPELINE_STAGE}")
    if AUTO_WRITE_TASK and ASYNC_WRITE:
        def _run_write_tasks() -> None:
            try:
                from src.workers.write_tasks_worker import run_loop

                run_loop(once=False)
            except Exception as exc:
                print(f"[auto_task] write_tasks worker failed: {exc}")

        t = threading.Thread(target=_run_write_tasks, daemon=True, name="write_tasks")
        t.start()
        print("[auto_task] write_tasks enabled (chat.db write_tasks -> async writeback)")
    # 定期清理会话级临时上下文，避免泄露
    t = threading.Thread(
        target=_safe_loop,
        args=(lambda: _cleanup_ephemeral_sessions(), EPHEMERAL_CLEAN_INTERVAL, "ephemeral_gc"),
        daemon=True,
    )
    t.start()

def _get_control_state(thread_id: str) -> Dict[str, Any]:
    """读取并清理会话级控制状态（路由记忆）。"""
    now = time.time()
    expired: List[str] = []
    with ACTIVE_TASKS_LOCK:
        for tid, info in ACTIVE_TASKS.items():
            if now - info.get("updated_at", now) > ACTIVE_TASK_TTL:
                expired.append(tid)
        for tid in expired:
            ACTIVE_TASKS.pop(tid, None)
        return ACTIVE_TASKS.get(thread_id, {})

def _set_control_state(thread_id: str, router: str) -> None:
    """写入会话级控制状态。"""
    with ACTIVE_TASKS_LOCK:
        ACTIVE_TASKS[thread_id] = {"router": router, "updated_at": time.time()}

def _clear_control_state(thread_id: str) -> None:
    """清空会话级控制状态。"""
    with ACTIVE_TASKS_LOCK:
        ACTIVE_TASKS.pop(thread_id, None)


def _resolve_lora_root(app_root: Path) -> Path:
    """?? LoRA ??????"""
    for candidate in (
        app_root / "tools" / "mount_lora",
        app_root / "_internal" / "tools" / "mount_lora",
        app_root / "mount_lora",
        app_root / "_internal" / "mount_lora",
    ):
        if candidate.exists():
            return candidate
    return app_root / "tools" / "mount_lora"


def _infer_local_ip(target_host: str, target_port: int = 80) -> str:
    """推断本机出网 IP（用于回调地址拼装）。"""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect((target_host, target_port))
        ip = sock.getsockname()[0]
        sock.close()
        return ip
    except Exception:
        return "127.0.0.1"


def _build_callback_url(upload_url: str | None, callback_host: str | None, callback_port: int | None) -> str | None:
    """构建训练回调 URL（自动推断本机 IP）。"""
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


def _resolve_lora_path(app_root: Path, lora_root: Path, raw_path: str) -> Optional[Path]:
    """解析 LoRA 路径并兼容相对路径。"""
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


def _read_active_lora_path(app_root: Path) -> Optional[Path]:
    """读取 active_lora.txt 并解析为实际文件路径。"""
    lora_root = _resolve_lora_root(app_root)
    active_file = Path(os.getenv("ACTIVE_LORA_FILE", str(lora_root / "active_lora.txt")))
    try:
        if active_file.exists():
            line = active_file.read_text(encoding="utf-8").strip().splitlines()
            if line:
                return _resolve_lora_path(app_root, lora_root, line[0].strip())
    except Exception:
        return None
    return None


def _has_active_lora(app_root: Path) -> bool:
    """判断是否存在可用的 LoRA 适配器。"""
    active = _read_active_lora_path(app_root)
    return bool(active and active.exists())


def _normalize_answer_text(text: str) -> str:
    """归一化答案文本，用于一致性比较。"""
    cleaned = (text or "").strip().lower()
    cleaned = re.sub(r"\s+", "", cleaned)
    cleaned = re.sub(r"[^\w\u4e00-\u9fff]+", "", cleaned)
    return cleaned


def _extract_numbers(text: str) -> tuple[str, ...]:
    """提取文本中的数字片段。"""
    return tuple(re.findall(r"\d+(?:\.\d+)?", text or ""))


def _answers_consistent(answers: List[str], min_ratio: float = 0.55) -> bool:
    """判断多轮答案是否一致（用于多样本一致性筛选）。"""
    cleaned = [a for a in answers if a and a.strip()]
    if len(cleaned) < 2:
        return True
    numbers = [_extract_numbers(a) for a in cleaned]
    if len(set(numbers)) > 1:
        return False
    normalized = [_normalize_answer_text(a) for a in cleaned]
    if any(not n for n in normalized):
        return True
    min_sim = 1.0
    for i in range(len(normalized)):
        for j in range(i + 1, len(normalized)):
            ratio = difflib.SequenceMatcher(None, normalized[i], normalized[j]).ratio()
            min_sim = min(min_sim, ratio)
    return min_sim >= min_ratio


def _select_best_answer(answers: List[str]) -> str:
    """从多候选答案中选择最稳定的结果。"""
    cleaned = [a.strip() for a in answers if a and a.strip()]
    if not cleaned:
        return ""
    normalized = [_normalize_answer_text(a) for a in cleaned]
    counts = Counter(normalized)
    best_norm = max(counts.items(), key=lambda item: (item[1], len(item[0])))[0]
    for ans, norm in zip(cleaned, normalized):
        if norm == best_norm:
            return ans
    return max(cleaned, key=len)


def _cleanup_finetune_jobs(now: float | None = None) -> None:
    """清理过期的微调任务记录。"""
    ts = now or time.time()
    expired: List[str] = []
    with FINETUNE_JOBS_LOCK:
        for jid, info in FINETUNE_JOBS.items():
            if ts - info.get("updated_at", ts) > FINETUNE_JOB_TTL:
                expired.append(jid)
        for jid in expired:
            FINETUNE_JOBS.pop(jid, None)


def _update_finetune_job(job_id: str, status: str, **extra: Any) -> None:
    """更新微调任务状态与附加信息。"""
    with FINETUNE_JOBS_LOCK:
        job = FINETUNE_JOBS.get(job_id, {})
        job.update(extra)
        job.update({"job_id": job_id, "status": status, "updated_at": time.time()})
        FINETUNE_JOBS[job_id] = job


def _get_finetune_job(job_id: str) -> Dict[str, Any]:
    """获取微调任务信息（并清理过期记录）。"""
    _cleanup_finetune_jobs()
    with FINETUNE_JOBS_LOCK:
        return dict(FINETUNE_JOBS.get(job_id, {}))


def _mask(text: str | None) -> str | None:
    """对文本中的敏感信息做脱敏处理。"""
    if not text:
        return text
    masked = re.sub(r"\b\d{11,}\b", "***", text)
    masked = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "***", masked)
    return masked


def _truncate(val: str, max_len: int = 500) -> str:
    """截断文本以便日志输出。"""
    if not val:
        return val
    return val[:max_len]


def _write_trace(log_struct: Dict[str, Any]) -> None:
    """写入结构化 trace 日志。"""
    try:
        log_dir = ARTIFACTS_ROOT / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        line = json.dumps(log_struct, ensure_ascii=False)
        with open(log_dir / "trace.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass
# --------- Pydantic 模型定义 ---------

class ChatMessage(BaseModel):
    """对话消息结构。"""
    role: Literal["user", "assistant", "system"]
    content: str


class ChatRequest(BaseModel):
    """聊天请求体结构。"""
    query: str | None = None
    messages: List[ChatMessage] = []
    user_id: str | None = None
    thread_id: str | None = None
    mode: Literal["rag", "process", "advisor"] | None = None
    intent: Literal["chitchat","fact_qa","task","clarify","recommendation","unknown"] | None = None
    deep_think: bool | None = True
    disable_memory_write: bool | None = None
    review_required: bool | None = None
    review_message: str | None = None
    review_note: str | None = None


class ChatResponse(BaseModel):
    """聊天响应体结构。"""
    answer: str
    router_decision: str | None = None
    retrieved: List[dict] = []
    tokens: dict | None = None


class ReviewRequest(BaseModel):
    """Review apply payload."""
    thread_id: str
    approve: bool = True
    note: str | None = None
    checkpoint_id: str | None = None
    checkpoint_ns: str | None = None
class CompareResponse(BaseModel):
    """对比返回结构（基模/LoRA）。"""
    base_answer: str = ""
    lora_answer: str = ""
    base_error: str | None = None


class EphemeralClearRequest(BaseModel):
    """清理临时上下文请求体。"""
    thread_id: str | None = None
    user_id: str | None = None
    lora_error: str | None = None


class GatewayChatBatchRequest(BaseModel):
    """Gateway batch chat request."""
    queries: List[str]
    user_id: str | None = None
    thread_id: str | None = None
    deep_think: bool | None = True
    mode: Literal["rag", "process", "advisor"] | None = None
    intent: Literal["chitchat","fact_qa","task","clarify","recommendation","unknown"] | None = None
    per_query_thread: bool | None = False
    disable_memory_write: bool | None = None
    review_required: bool | None = None
    review_message: str | None = None
    review_note: str | None = None


class GatewayChatBatchResponse(BaseModel):
    """Gateway batch chat response."""
    thread_id: str
    results: List[ChatResponse]


class OnboardApplyRequest(BaseModel):
    """Onboard apply payload."""
    memory_dataprocess_root: str | None = None
    paths: dict | None = None
    ports: dict | None = None
    models: dict | None = None
    credentials: dict | None = None


class OnboardStatusResponse(BaseModel):
    """Onboard status."""
    app_root: str
    config_path: str | None = None
    memory_dataprocess_root: str
    memory_dataprocess_exists: bool
    credentials_path: str
    credentials_set: bool
    ports: dict
    models: dict
    paths: dict


class CredentialsUpdateRequest(BaseModel):
    """Unified credentials update payload."""
    credentials: dict


class UploadResponse(BaseModel):
    """上传接口响应体。"""
    status: str
    job_id: str
    chunks: int
    doc_id: str
    source_type: str
    title: str
    message: Optional[str] = None


class FinetuneRunResponse(BaseModel):
    """启动微调任务的响应体。"""
    job_id: str
    status: str
    message: Optional[str] = None


class FinetuneStatusResponse(BaseModel):
    """微调任务状态响应体。"""
    job_id: str
    status: str
    updated_at: float | None = None
    detail: Optional[dict] = None


class GraphMemoryCreate(BaseModel):
    """图谱记忆创建请求体。"""
    user_id: str
    text: str
    memory_type: Optional[str] = "note"
    sensitivity: Optional[str] = "normal"
    importance: Optional[float] = 0.5


class GraphMemoryUpdate(BaseModel):
    """图谱记忆更新请求体。"""
    text: Optional[str] = None
    memory_type: Optional[str] = None
    sensitivity: Optional[str] = None
    importance: Optional[float] = None

# --------- 工具函数 ---------
def chunk_texts(raw_texts: List[str], max_chars: int = 800) -> List[str]:
    """将段落切分为不超过 max_chars 的片段，避免上下文过长。"""
    chunks: List[str] = []
    buf = ""
    for text in raw_texts:
        t = (text or "").strip()
        if not t:
            continue
        if len(buf) + len(t) + 1 <= max_chars:
            buf += t + "\n"
        else:
            if buf.strip():
                chunks.append(buf.strip())
            buf = t + "\n"
    if buf.strip():
        chunks.append(buf.strip())
    return chunks


def parse_docx(file_bytes: bytes) -> List[str]:
    """解析 docx 文档为段落文本列表。"""
    doc = DocxDocument(io.BytesIO(file_bytes))
    return [p.text for p in doc.paragraphs if p.text and p.text.strip()]


def parse_pdf(file_bytes: bytes) -> List[str]:
    """解析 PDF 文档为页面文本列表。"""
    reader = PdfReader(io.BytesIO(file_bytes))
    texts: List[str] = []
    for page in reader.pages:
        content = page.extract_text() or ""
        if content.strip():
            texts.append(content)
    return texts


def parse_txt(file_bytes: bytes) -> List[str]:
    """解析 txt 文本。"""
    return [file_bytes.decode("utf-8", errors="ignore")]


def parse_csv(file_bytes: bytes) -> List[str]:
    """解析 CSV 为文本化表格。"""
    df = pd.read_csv(io.BytesIO(file_bytes))
    return [df.to_csv(index=False)]


def parse_excel(file_bytes: bytes) -> List[str]:
    """解析 Excel 并做行列截断以控制长度。"""
    try:
        frames = pd.read_excel(io.BytesIO(file_bytes), sheet_name=None, dtype=str)
    except Exception as e:
        return [f"[EXCEL] parse failed: {e}"]
    max_rows = int(os.getenv("EXCEL_MAX_ROWS", "200") or 200)
    max_cols = int(os.getenv("EXCEL_MAX_COLS", "50") or 50)
    max_chars = int(os.getenv("EXCEL_MAX_CHARS", "12000") or 12000)
    texts: List[str] = []
    for name, df in frames.items():
        view = df
        if max_cols > 0 and view.shape[1] > max_cols:
            view = view.iloc[:, :max_cols]
        if max_rows > 0 and view.shape[0] > max_rows:
            head_n = max(1, max_rows // 2)
            tail_n = max(1, max_rows - head_n)
            head_df = view.iloc[:head_n]
            tail_df = view.iloc[-tail_n:]
            gap_row = {c: "..." for c in view.columns}
            view = pd.concat([head_df, pd.DataFrame([gap_row]), tail_df], ignore_index=True)
        text = view.to_csv(index=False)
        if max_chars > 0 and len(text) > max_chars:
            text = text[:max_chars] + "\n... [truncated]"
        texts.append(f"Sheet: {name}\n" + text)
    return texts


def _pptx_extract_text(xml_bytes: bytes) -> str:
    """从 pptx slide XML 中提取文字。"""
    try:
        root = ET.fromstring(xml_bytes)
    except Exception:
        return ""
    texts: List[str] = []
    for node in root.iter():
        if node.tag.endswith("}t") and node.text:
            texts.append(node.text)
    return "\n".join(texts)


def _pptx_extract_images(file_bytes: bytes, max_images: int) -> List[tuple[str, bytes]]:
    """从 pptx 中提取图片二进制数据。"""
    if max_images <= 0:
        return []
    images: List[tuple[str, bytes]] = []
    try:
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
            for name in sorted(zf.namelist()):
                if not name.startswith("ppt/media/"):
                    continue
                ext = Path(name).suffix.lower()
                if ext not in {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"}:
                    continue
                try:
                    images.append((name, zf.read(name)))
                except Exception:
                    continue
                if len(images) >= max_images:
                    break
    except Exception:
        return images
    return images


def parse_pptx(file_bytes: bytes) -> List[str]:
    """解析 PPTX，优先提取文字，必要时用 VLM 解析图片。"""
    texts: List[str] = []
    with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
        slide_names = [n for n in zf.namelist() if n.startswith("ppt/slides/slide") and n.endswith(".xml")]
        for name in sorted(slide_names):
            try:
                xml_bytes = zf.read(name)
            except Exception:
                continue
            text = _pptx_extract_text(xml_bytes)
            if text.strip():
                texts.append(text.strip())
    if texts:
        return texts
    enable_vlm = os.getenv("EDGE_AGENT_PPTX_VLM", "true").lower() in {"1", "true", "yes", "on"}
    if not enable_vlm:
        return texts
    max_images = int(os.getenv("EDGE_AGENT_PPTX_VLM_MAX_IMAGES", "3") or 3)
    for img_name, img_bytes in _pptx_extract_images(file_bytes, max_images):
        for line in parse_image_with_vlm(img_bytes, img_name):
            if line.strip():
                texts.append(line.strip())
    return texts


def parse_image_placeholder(file_bytes: bytes, file_name: str) -> List[str]:
    """图片解析兜底：仅记录尺寸与模式等元信息。"""
    try:
        img = Image.open(io.BytesIO(file_bytes))
        w, h = img.size
        mode = img.mode
        return [f"[IMAGE] {file_name or ''} 尺寸 {w}x{h} 模式 {mode}。图片内容未识别，已记录元信息。"]
    except Exception as e:
        return [f"[IMAGE] {file_name or ''} 解析失败: {e}"]


def parse_image_with_vlm(file_bytes: bytes, file_name: str) -> List[str]:
    """调用 VLM 解析图片内容并返回文字描述。"""
    try:
        img = load_image_bytes(file_bytes)
        llm = get_base_llm()
        prompt = (
            "你是视觉助手。请用中文简要描述图片内容，列出关键信息（人物/物体/场景/动作）。"
            "如果包含文字，请尽量识别文字并原样输出；如果文字不清楚，也要描述画面，不要只回答“无法识别”。"
        )
        _LOG.info("vlm_parse start file=%s bytes=%s", file_name or "-", len(file_bytes))
        print(f"[vlm_parse] start file={file_name or '-'} bytes={len(file_bytes)}")
        answer = llm.generate(
            [SystemMessage(content=prompt), HumanMessage(content="请解析这张图片。")],
            task="chat",
            images=[img],
            caller="ephemeral_image_vlm",
            queue_timeout=20,
            priority="foreground",
        )
        if (answer or "").strip():
            _LOG.info("vlm_parse ok file=%s chars=%s", file_name or "-", len(answer.strip()))
            print(f"[vlm_parse] ok file={file_name or '-'} chars={len(answer.strip())}")
            return [answer.strip()]
        _LOG.warning("vlm_parse empty file=%s", file_name or "-")
        print(f"[vlm_parse] empty file={file_name or '-'}")
        retry = llm.generate(
            [SystemMessage(content=prompt), HumanMessage(content="请尽量描述图片内容并提取可见文字。")],
            task="chat",
            images=[img],
            caller="ephemeral_image_vlm_retry",
            queue_timeout=30,
            priority="foreground",
        )
        if (retry or "").strip():
            _LOG.info("vlm_parse retry ok file=%s chars=%s", file_name or "-", len(retry.strip()))
            print(f"[vlm_parse] retry ok file={file_name or '-'} chars={len(retry.strip())}")
            return [retry.strip()]
    except Exception as exc:
        _LOG.warning("vlm_parse failed file=%s err=%s", file_name or "-", exc)
        print(f"[vlm_parse] failed file={file_name or '-'} err={exc}")
    return parse_image_placeholder(file_bytes, file_name)


def load_file_bytes(file_name: str, data: bytes) -> List[str]:
    """按文件类型解析上传内容为文本列表。"""
    ext = Path(file_name or "").suffix.lower()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")

    if ext in {".docx"}:
        return parse_docx(data)
    if ext in {".pdf"}:
        return parse_pdf(data)
    if ext in {".txt", ""}:
        return parse_txt(data)
    if ext in {".csv"}:
        return parse_csv(data)
    if ext in {".xls", ".xlsx"}:
        return parse_excel(data)
    if ext in {".pptx"}:
        return parse_pptx(data)
    if ext in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
        return parse_image_with_vlm(data, file_name)

    raise HTTPException(status_code=400, detail=f"Unsupported file type {ext or 'unknown'}")


def load_image_bytes(file_bytes: bytes) -> Image.Image:
    """读取图片字节并转为 PIL Image（RGB）。"""
    try:
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        return img
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read image: {e}")


def _resize_image(img: Image.Image, max_side: int) -> Image.Image:
    """等比缩放图片，限制最长边。"""
    if not max_side or max(img.size) <= max_side:
        return img
    scale = max_side / max(img.size)
    new_size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
    try:
        resample = Image.Resampling.LANCZOS
    except AttributeError:
        resample = Image.LANCZOS
    return img.resize(new_size, resample=resample)


def _lc_messages(payload: ChatRequest) -> List:
    """将 API 请求消息转换为 LangChain 消息对象。"""
    msgs: List = []
    for m in payload.messages or []:
        if m.role == "system":
            msgs.append(SystemMessage(content=m.content))
        elif m.role == "assistant":
            msgs.append(AIMessage(content=m.content))
        else:
            msgs.append(HumanMessage(content=m.content))
    if payload.query and (not payload.messages or payload.messages[-1].content != payload.query):
            msgs.append(HumanMessage(content=payload.query))
    return msgs


def _trim_messages_for_thread(messages: List[BaseMessage]) -> List[BaseMessage]:
    """裁剪消息列表，仅保留最后一个用户消息用于线程续写。"""
    if not messages:
        return messages
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return [msg]
    return messages[-1:]


def _strip_context_messages(messages: List[BaseMessage], user_query: str) -> List[BaseMessage]:
    """按开关裁剪上下文消息，减少提示词长度。"""
    if CHAT_CONTEXT_ENABLED:
        return messages
    sys_msgs = [m for m in messages if isinstance(m, SystemMessage)]
    last_human = None
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            last_human = msg
            break
    if last_human is None and user_query:
        last_human = HumanMessage(content=user_query)
    out: List[BaseMessage] = []
    if sys_msgs:
        out.extend(sys_msgs)
    if last_human is not None:
        out.append(last_human)
    return out


_FG_LIMIT_STEP_HINTS = ("1)", "2)", "3)", "步骤", "计划", "拆解", "方案", "详细", "分点")


def _choose_fg_call_limit(query: str, deep_think: bool) -> int:
    """根据问题复杂度选择前台 LLM 调用上限。"""
    base_limit = LLM_FG_CALL_LIMIT
    if base_limit <= 0:
        return base_limit
    q = (query or "").strip()
    if deep_think:
        return max(base_limit, 4)
    if q:
        multi_step = any(hint in q for hint in _FG_LIMIT_STEP_HINTS)
        long_text = len(q) >= 240
        if multi_step or long_text:
            return max(base_limit, 3)
    return base_limit


async def _llm_generate(llm, messages: List[BaseMessage], **kwargs) -> str:
    """封装 LLM 消息调用（应用任务默认参数）。"""
    if "task" not in kwargs:
        kwargs["task"] = "chat"
    if kwargs.get("task") and kwargs.get("use_task_defaults", True):
        kwargs.pop("max_new_tokens", None)
        kwargs.pop("temperature", None)
        kwargs.pop("top_p", None)
    if "caller" not in kwargs:
        kwargs["caller"] = "server"
    return await run_in_threadpool(llm.generate, messages, **kwargs)


async def _llm_generate_from_text(llm, prompt: str, **kwargs) -> str:
    """封装 LLM 文本调用（应用任务默认参数）。"""
    if "task" not in kwargs:
        kwargs["task"] = "chat"
    if kwargs.get("task") and kwargs.get("use_task_defaults", True):
        kwargs.pop("max_new_tokens", None)
        kwargs.pop("temperature", None)
        kwargs.pop("top_p", None)
    if "caller" not in kwargs:
        kwargs["caller"] = "server"
    return await run_in_threadpool(llm.generate_from_text, prompt, **kwargs)


async def _llm_generate_multi(
    llm,
    messages: List[BaseMessage],
    fallback_prompt: str,
    n: int = 3,
    **kwargs,
) -> List[str]:
    """多次采样生成答案，用于一致性比较。"""
    results: List[str] = []
    for _ in range(n):
        ans = await _llm_generate(llm, messages, **kwargs)
        if not (ans or "").strip():
            ans = await _llm_generate_from_text(llm, fallback_prompt, **kwargs)
        ans = (ans or "").strip()
        if ans:
            results.append(ans)
    return results


_BASE_COMPARE_LLM: BaseLLM | None = None
_BASE_COMPARE_KEY: tuple[str, str, float] | None = None


def _get_base_compare_llm(endpoint: str, model: str, timeout: float) -> BaseLLM:
    """获取用于对比的 BaseLLM 实例（按配置复用）。"""
    global _BASE_COMPARE_LLM, _BASE_COMPARE_KEY
    key = (endpoint, model, timeout)
    if _BASE_COMPARE_LLM is None or _BASE_COMPARE_KEY != key:
        _BASE_COMPARE_LLM = BaseLLM(endpoint=endpoint, model=model, timeout=timeout)
        _BASE_COMPARE_KEY = key
    return _BASE_COMPARE_LLM


def _check_llm_endpoint(endpoint: str, timeout_s: float) -> bool:
    """检测 LLM 端点是否可用。"""
    try:
        resp = requests.get(f"{endpoint}/models", timeout=timeout_s)
        return resp.ok
    except Exception:
        return False


def _build_context_from_chunks(chunks: List[str], max_context_chars: int = 6000) -> str:
    """构建带编号的上下文块，并按 max_context_chars 截断。"""
    context_parts: List[str] = []
    current = 0
    for i, c in enumerate(chunks):
        piece = f"[D{i+1}]\n{c}"
        if current + len(piece) > max_context_chars and context_parts:
            break
        context_parts.append(piece)
        current += len(piece)
    return "\n\n".join(context_parts)


def _short_text(text: str, max_len: int = 28) -> str:
    """短文本截断展示。"""
    t = (text or "").replace("\n", " ").strip()
    if len(t) <= max_len:
        return t or "empty"
    return t[: max_len - 1] + "..."


def _normalize_privacy_level(value: str | None) -> str:
    """标准化隐私等级，并按测试策略强制 normal。"""
    level = (value or "").strip().lower()
    if level in {"public", "normal", "sensitive", "secret"}:
        if os.getenv("EDGE_AGENT_PRIVACY_FORCE_NORMAL", "true").strip().lower() in {"1", "true", "yes", "on"}:
            if level in {"sensitive", "secret"}:
                return "normal"
        return level
    if level in {"private", "high"}:
        level = "secret"
        if os.getenv("EDGE_AGENT_PRIVACY_FORCE_NORMAL", "true").strip().lower() in {"1", "true", "yes", "on"}:
            return "normal"
        return level
    return "normal"


def _extract_json_fragment(text: str) -> dict:
    """从文本中提取 JSON 片段。"""
    raw = (text or "").strip()
    if not raw:
        return {}
    if raw.startswith("```"):
        parts = raw.split("```")
        if len(parts) >= 3:
            raw = "\n".join(parts[1:-1]).strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(raw[start : end + 1])
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def _sanitize_category(value: str) -> str:
    """清洗分类字段，保证简短可用。"""
    if not value:
        return ""
    text = str(value).strip().strip('"').strip("'")
    text = re.sub(r"[\r\n\t]+", " ", text).strip()
    if text.lower().startswith("category"):
        text = text.split(":", 1)[-1].strip()
    if len(text) > 12:
        text = text[:12]
    return text


def _category_needs_llm(value: str) -> bool:
    """判断分类是否需要 LLM 重新判定。"""
    raw = (value or "").strip()
    if not raw:
        return True
    lower = raw.lower()
    if lower in {"other", "misc_other", "unknown", "others"}:
        return True
    return raw in {"其他", "其它"}


def _llm_classify_doc(title: str, summary: str, source_type: str) -> str:
    """调用 LLM 对文件进行分类。"""
    if not LANCE_GRAPH_LLM_CLASSIFY:
        return ""
    try:
        llm = get_base_llm()
        preset = "技术研发/项目方案/会议纪要/合同法务/财务报销/学习课程/计划安排/个人生活/健康医疗/旅行出行/图片说明/证件资料/其他"
        prompt = (
            "你是文件分类助手，只输出一个JSON对象，不要解释。\n"
            "输出格式：{\"category\":\"<2-8字中文>\"}\n"
            "要求：分类要简短明确；优先从预分类中选择；只有确实无法判断才用“其他”。\n"
            f"预分类：{preset}\n"
            f"文件类型: {source_type}\n"
            f"标题: {title}\n"
            f"内容摘要: {(summary or '')[:1200]}"
        )
        raw = llm.generate_from_text(
            prompt,
            priority="background",
            task="route",
            caller="lance_graph_category",
            queue_timeout=8,
        ) or ""
        data = _extract_json_fragment(raw)
        category = _sanitize_category(str(data.get("category") or "")) if data else ""
        if not category:
            category = _sanitize_category(raw)
        return category
    except Exception:
        return ""


def _classify_doc(source: str, title: str, source_type: str) -> str:
    """规则分类已禁用，交给 LLM 统一处理。"""
    return ""


def _extract_tag_value(tags: str, key: str) -> str:
    """从 tags 字符串中提取指定键的值。"""
    s = (tags or "").strip()
    if not s or not key:
        return ""
    if s.startswith("{") and s.endswith("}"):
        try:
            data = json.loads(s)
            if isinstance(data, dict):
                val = data.get(key)
                if isinstance(val, list):
                    return "、".join([str(x).strip() for x in val if str(x).strip()])
                if val is not None:
                    return str(val).strip()
        except Exception:
            pass
    for part in re.split(r"[;|]+", s):
        p = part.strip()
        if not p:
            continue
        if ":" in p:
            k, v = p.split(":", 1)
        elif "=" in p:
            k, v = p.split("=", 1)
        else:
            continue
        if k.strip().lower() == key.lower():
            return v.strip()
    return ""


def _upsert_tag_value(tags: str, key: str, value: str) -> str:
    """更新或追加 tags 中的指定键值。"""
    if not key or not value:
        return tags
    parts = [p.strip() for p in re.split(r"[;|]+", tags or "") if p.strip()]
    out: list[str] = []
    replaced = False
    for part in parts:
        if ":" in part:
            k, _ = part.split(":", 1)
        elif "=" in part:
            k, _ = part.split("=", 1)
        else:
            out.append(part)
            continue
        if k.strip().lower() == key.lower():
            out.append(f"{k.strip()}:{value}")
            replaced = True
        else:
            out.append(part)
    if not replaced:
        out.append(f"{key}:{value}")
    return ";".join([p for p in out if p.strip()])


def _build_keywords(title: str, tags: str, fallback_text: str = "", max_len: int = 28) -> str:
    """
    简单关键词：优先 tags，其次 title 中的可见词；若仍不足用正文兜底，最终截断到 max_len。
    """
    parts: list[str] = []
    if tags:
        raw = re.split(r"[|,;/\s]+", tags)
        for token in raw:
            t = token.strip()
            if not t:
                continue
            if ":" in t:
                t = t.split(":", 1)[-1].strip()
            elif "=" in t:
                t = t.split("=", 1)[-1].strip()
            if t:
                parts.append(t)
    if len(" ".join(parts)) < max_len and title:
        raw = re.split(r"[|,;/\s]+", title)
        for p in raw:
            p = p.strip()
            if p and p not in parts:
                parts.append(p)
            if len(" ".join(parts)) >= max_len:
                break
    if not parts and fallback_text:
        return _short_text(fallback_text, max_len)
    if not parts and title:
        return _short_text(title, max_len)
    kws = " ".join(parts)
    if len(kws) > max_len:
        return kws[: max_len - 1] + "..."
    return kws


def _ensure_kuzu_available() -> None:
    """确保 Kuzu 依赖可用，否则抛出服务不可用。"""
    if get_kuzu_store is None:
        raise HTTPException(status_code=503, detail="KuzuDB not available (missing dependency).")


def _get_kuzu_store(*, read_only: bool = False):
    """获取 Kuzu 存储实例（可读写或只读快照）。"""
    _ensure_kuzu_available()
    if not read_only:
        return get_kuzu_store(KUZU_DB_PATH)
    if get_kuzu_read_store is None:
        return get_kuzu_store(KUZU_DB_PATH)
    store = get_kuzu_read_store()
    if store is None:
        raise HTTPException(status_code=503, detail="Kuzu snapshot not available")
    return store


def _restore_kuzu_snapshot(snapshot_path: str, db_path: str) -> bool:
    """从快照恢复 Kuzu 数据库。"""
    if not snapshot_path:
        return False
    src = Path(snapshot_path)
    if not src.exists():
        _LOG.warning("Kuzu restore snapshot not found: %s", src)
        return False
    dst = Path(db_path)
    try:
        if dst.exists():
            if dst.is_dir():
                shutil.rmtree(dst, ignore_errors=True)
            else:
                dst.unlink()
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
        return True
    except Exception as exc:
        _LOG.warning("Kuzu restore failed: %s", exc)
        return False


def _init_kuzu_runtime() -> None:
    """初始化 Kuzu 运行环境（可选快照恢复）。"""
    if get_kuzu_store is None:
        return
    if KUZU_RESTORE_SNAPSHOT_PATH:
        if disable_reset_on_start is not None:
            disable_reset_on_start()
        restored = _restore_kuzu_snapshot(KUZU_RESTORE_SNAPSHOT_PATH, KUZU_DB_PATH)
        if restored:
            _LOG.info("Kuzu restored from snapshot: %s", KUZU_RESTORE_SNAPSHOT_PATH)
    try:
        get_kuzu_store(KUZU_DB_PATH)
    except Exception as exc:
        _LOG.warning("Kuzu init failed: %s", exc)


def _build_graph_data(user_id: str, limit: int = GRAPH_MAX_MEM, store=None) -> Dict[str, List[Dict[str, Any]]]:
    """构建记忆图谱可视化数据。"""
    uid = _normalize_user_id(user_id)
    limit = max(1, min(limit, 500))
    edge_limit = max(100, limit * 4)
    store = store or _get_kuzu_store()

    nodes: Dict[str, Dict[str, Any]] = {}
    edges: List[Dict[str, str]] = []
    edge_seen: Set[tuple[str, str, str]] = set()
    entity_ids: Set[str] = set()
    event_ids: Set[str] = set()
    assertion_ids: Set[str] = set()
    source_ids: Set[str] = set()

    def add_node(node: Dict[str, Any]) -> None:
        nid = node.get("id")
        if not nid or nid in nodes:
            return
        nodes[nid] = node

    def add_edge(src: str, dst: str, label: str) -> None:
        if not src or not dst:
            return
        key = (src, dst, label or "")
        if key in edge_seen:
            return
        edge_seen.add(key)
        edges.append({"from": src, "to": dst, "label": label})

    user_entity_id = ""
    try:
        rows = store._run(
            "MATCH (e:entities) WHERE e.canonical_key=$p0 RETURN e.entity_id LIMIT 1",
            (f"user:{uid}",),
        ).get_all()
        if rows:
            user_entity_id = rows[0][0]
        else:
            rows = store._run(
                "MATCH (e:entities) WHERE e.name=$p0 RETURN e.entity_id LIMIT 1",
                (uid,),
            ).get_all()
            if rows:
                user_entity_id = rows[0][0]
    except Exception:
        user_entity_id = ""

    def _is_user_entity(entity_id: str) -> bool:
        return bool(user_entity_id and entity_id == user_entity_id)

    def add_entity_node(
        entity_id: str,
        name: str,
        entity_type: str,
        description: str,
        aliases: List[str] | None,
        privacy_level: str,
        updated_at: str | None,
    ) -> None:
        if not entity_id:
            return
        if _is_user_entity(entity_id):
            return
        alias_list = [a for a in (aliases or []) if a]
        title_parts = [f"type:{entity_type or '-'}"]
        if privacy_level:
            title_parts.append(f"privacy:{privacy_level}")
        if description:
            title_parts.append(f"desc:{description}")
        if alias_list:
            title_parts.append(f"aliases:{','.join(alias_list)}")
        if updated_at:
            title_parts.append(f"updated:{updated_at}")
        add_node(
            {
                "id": entity_id,
                "label": _short_text(name or entity_id, 26),
                "group": f"entity:{entity_type or 'other'}",
                "title": " | ".join(title_parts),
                "entity_type": entity_type or "",
                "description": description or "",
                "aliases": alias_list,
                "privacy_level": privacy_level or "",
                "updated_at": updated_at or "",
            }
        )
        entity_ids.add(entity_id)

    def add_event_node(
        event_id: str,
        summary: str,
        event_type: str,
        importance: float | None,
        status: str,
        privacy_level: str,
        start_ts: str | None,
    ) -> None:
        if not event_id:
            return
        imp = float(importance or 0.0)
        title_parts = [f"type:{event_type or '-'}", f"importance:{imp:.2f}"]
        if status:
            title_parts.append(f"status:{status}")
        if privacy_level:
            title_parts.append(f"privacy:{privacy_level}")
        if start_ts:
            title_parts.append(f"time:{start_ts}")
        add_node(
            {
                "id": event_id,
                "label": _short_text(summary or event_id, 26),
                "group": "event",
                "title": " | ".join(title_parts),
                "summary": summary or "",
                "event_type": event_type or "",
                "importance": imp,
                "status": status or "",
                "privacy_level": privacy_level or "",
                "start_ts": start_ts or "",
            }
        )
        event_ids.add(event_id)

    def add_assertion_node(
        assertion_id: str,
        predicate: str,
        object_kind: str,
        object_literal: str,
        confidence: float | None,
        importance: float | None,
        status: str,
        privacy_level: str,
        valid_from: str | None,
        dispute_status: str,
        assertion_key: str | None,
    ) -> None:
        if not assertion_id:
            return
        conf = float(confidence or 0.0)
        imp = float(importance or 0.0)
        obj = object_literal or ""
        label = predicate or assertion_id
        if obj:
            label = f"{predicate}:{_short_text(obj, 20)}"
        title_parts = [
            f"predicate:{predicate}",
            f"object_kind:{object_kind or '-'}",
            f"confidence:{conf:.2f}",
            f"importance:{imp:.2f}",
        ]
        if status:
            title_parts.append(f"status:{status}")
        if privacy_level:
            title_parts.append(f"privacy:{privacy_level}")
        if dispute_status:
            title_parts.append(f"dispute:{dispute_status}")
        if valid_from:
            title_parts.append(f"valid_from:{valid_from}")
        if assertion_key:
            title_parts.append(f"key:{assertion_key}")
        add_node(
            {
                "id": assertion_id,
                "label": _short_text(label, 28),
                "group": "assertion",
                "title": " | ".join(title_parts),
                "predicate": predicate or "",
                "object_kind": object_kind or "",
                "object_literal": object_literal or "",
                "confidence": conf,
                "importance": imp,
                "status": status or "",
                "privacy_level": privacy_level or "",
                "valid_from": valid_from or "",
                "dispute_status": dispute_status or "",
                "assertion_key": assertion_key or "",
            }
        )
        assertion_ids.add(assertion_id)

    def add_source_node(
        source_id: str,
        snippet: str,
        source_type: str,
        ts: str | None,
        privacy_level: str,
        session_id: str,
    ) -> None:
        if not source_id:
            return
        title_parts = [f"type:{source_type or '-'}"]
        if privacy_level:
            title_parts.append(f"privacy:{privacy_level}")
        if ts:
            title_parts.append(f"time:{ts}")
        if session_id:
            title_parts.append(f"session:{session_id}")
        add_node(
            {
                "id": source_id,
                "label": _short_text(snippet or source_type or source_id, 26),
                "group": "source",
                "title": " | ".join(title_parts),
                "snippet": snippet or "",
                "source_type": source_type or "",
                "privacy_level": privacy_level or "",
                "ts": ts or "",
                "session_id": session_id or "",
            }
        )
        source_ids.add(source_id)

    user_node_id = f"user:{uid}"
    add_node({"id": user_node_id, "label": uid, "group": "user", "user_id": uid})

    entity_rows = store._run(
        """
        MATCH (u:users {user_id:$p0})-[:owns_entity]->(e:entities)
        RETURN e.entity_id, e.name, e.entity_type, e.description, e.aliases, e.privacy_level, e.updated_at
        ORDER BY e.updated_at DESC
        LIMIT $p1
        """,
        (uid, limit),
    ).get_all()
    for entity_id, name, entity_type, description, aliases, privacy_level, updated_at in entity_rows:
        if _is_user_entity(entity_id) or (str(name or "").strip() == uid):
            continue
        add_entity_node(entity_id, name, entity_type, description, aliases, privacy_level, updated_at)
        add_edge(user_node_id, entity_id, "owns_entity")

    event_rows = store._run(
        """
        MATCH (u:users {user_id:$p0})-[:owns_event]->(e:events)
        WHERE e.status IS NULL OR e.status='active'
        RETURN e.event_id, e.summary, e.event_type, e.importance, e.status, e.privacy_level, e.start_ts
        ORDER BY e.start_ts DESC
        LIMIT $p1
        """,
        (uid, limit),
    ).get_all()
    for event_id, summary, event_type, importance, status, privacy_level, start_ts in event_rows:
        add_event_node(event_id, summary, event_type, importance, status, privacy_level, start_ts)
        add_edge(user_node_id, event_id, "owns_event")

    assertion_rows = store._run(
        """
        MATCH (u:users {user_id:$p0})-[:owns_assertion]->(a:assertions)
        WHERE (a.status IS NULL OR a.status='active') AND a.valid_to IS NULL
        RETURN a.assertion_id, a.predicate, a.object_kind, a.object_literal, a.confidence, a.importance,
               a.status, a.privacy_level, a.valid_from, a.dispute_status, a.assertion_key
        ORDER BY a.valid_from DESC
        LIMIT $p1
        """,
        (uid, limit),
    ).get_all()
    for (
        assertion_id,
        predicate,
        object_kind,
        object_literal,
        confidence,
        importance,
        status,
        privacy_level,
        valid_from,
        dispute_status,
        assertion_key,
    ) in assertion_rows:
        add_assertion_node(
            assertion_id,
            predicate,
            object_kind,
            object_literal,
            confidence,
            importance,
            status,
            privacy_level,
            valid_from,
            dispute_status,
            assertion_key,
        )
        add_edge(user_node_id, assertion_id, "owns_assertion")

    if event_ids:
        rows = store._run(
            """
            MATCH (e:events)-[r:event_involves]->(n:entities)
            WHERE e.event_id IN $p0
            RETURN e.event_id, n.entity_id, n.name, n.entity_type, n.description, n.aliases, n.privacy_level, n.updated_at, r.role
            LIMIT $p1
            """,
            (list(event_ids), edge_limit),
        ).get_all()
        for event_id, entity_id, name, entity_type, description, aliases, privacy_level, updated_at, role in rows:
            if _is_user_entity(entity_id):
                continue
            add_entity_node(entity_id, name, entity_type, description, aliases, privacy_level, updated_at)
            add_edge(event_id, entity_id, f"involves:{role}" if role else "involves")

        rows = store._run(
            """
            MATCH (e:events)-[:event_about]->(n:entities)
            WHERE e.event_id IN $p0
            RETURN e.event_id, n.entity_id, n.name, n.entity_type, n.description, n.aliases, n.privacy_level, n.updated_at
            LIMIT $p1
            """,
            (list(event_ids), edge_limit),
        ).get_all()
        for event_id, entity_id, name, entity_type, description, aliases, privacy_level, updated_at in rows:
            if _is_user_entity(entity_id):
                continue
            add_entity_node(entity_id, name, entity_type, description, aliases, privacy_level, updated_at)
            add_edge(event_id, entity_id, "about")

        rows = store._run(
            """
            MATCH (e:events)-[:event_evidenced_by]->(s:sources)
            WHERE e.event_id IN $p0
            RETURN e.event_id, s.source_id, s.snippet, s.source_type, s.ts, s.privacy_level, s.session_id
            LIMIT $p1
            """,
            (list(event_ids), edge_limit),
        ).get_all()
        for event_id, source_id, snippet, source_type, ts, privacy_level, session_id in rows:
            add_source_node(source_id, snippet, source_type, ts, privacy_level, session_id)
            add_edge(event_id, source_id, "evidence")

    if assertion_ids:
        rows = store._run(
            """
            MATCH (a:assertions)-[:assertion_about]->(e:entities)
            WHERE a.assertion_id IN $p0
            RETURN a.assertion_id, e.entity_id, e.name, e.entity_type, e.description, e.aliases, e.privacy_level, e.updated_at
            LIMIT $p1
            """,
            (list(assertion_ids), edge_limit),
        ).get_all()
        for assertion_id, entity_id, name, entity_type, description, aliases, privacy_level, updated_at in rows:
            if _is_user_entity(entity_id):
                continue
            add_entity_node(entity_id, name, entity_type, description, aliases, privacy_level, updated_at)
            add_edge(assertion_id, entity_id, "about")

        rows = store._run(
            """
            MATCH (a:assertions)-[:assertion_object_entity]->(e:entities)
            WHERE a.assertion_id IN $p0
            RETURN a.assertion_id, e.entity_id, e.name, e.entity_type, e.description, e.aliases, e.privacy_level, e.updated_at
            LIMIT $p1
            """,
            (list(assertion_ids), edge_limit),
        ).get_all()
        for assertion_id, entity_id, name, entity_type, description, aliases, privacy_level, updated_at in rows:
            if _is_user_entity(entity_id):
                continue
            add_entity_node(entity_id, name, entity_type, description, aliases, privacy_level, updated_at)
            add_edge(assertion_id, entity_id, "object")

        rows = store._run(
            """
            MATCH (a:assertions)-[:assertion_supported_source]->(s:sources)
            WHERE a.assertion_id IN $p0
            RETURN a.assertion_id, s.source_id, s.snippet, s.source_type, s.ts, s.privacy_level, s.session_id
            LIMIT $p1
            """,
            (list(assertion_ids), edge_limit),
        ).get_all()
        for assertion_id, source_id, snippet, source_type, ts, privacy_level, session_id in rows:
            add_source_node(source_id, snippet, source_type, ts, privacy_level, session_id)
            add_edge(assertion_id, source_id, "supported")

        rows = store._run(
            """
            MATCH (a:assertions)-[:assertion_derived_source]->(s:sources)
            WHERE a.assertion_id IN $p0
            RETURN a.assertion_id, s.source_id, s.snippet, s.source_type, s.ts, s.privacy_level, s.session_id
            LIMIT $p1
            """,
            (list(assertion_ids), edge_limit),
        ).get_all()
        for assertion_id, source_id, snippet, source_type, ts, privacy_level, session_id in rows:
            add_source_node(source_id, snippet, source_type, ts, privacy_level, session_id)
            add_edge(assertion_id, source_id, "derived")

        rows = store._run(
            """
            MATCH (a:assertions)-[:assertion_supported_event]->(e:events)
            WHERE a.assertion_id IN $p0
            RETURN a.assertion_id, e.event_id, e.summary, e.event_type, e.importance, e.status, e.privacy_level, e.start_ts
            LIMIT $p1
            """,
            (list(assertion_ids), edge_limit),
        ).get_all()
        for assertion_id, event_id, summary, event_type, importance, status, privacy_level, start_ts in rows:
            add_event_node(event_id, summary, event_type, importance, status, privacy_level, start_ts)
            add_edge(assertion_id, event_id, "supported")

        rows = store._run(
            """
            MATCH (a:assertions)-[:assertion_derived_event]->(e:events)
            WHERE a.assertion_id IN $p0
            RETURN a.assertion_id, e.event_id, e.summary, e.event_type, e.importance, e.status, e.privacy_level, e.start_ts
            LIMIT $p1
            """,
            (list(assertion_ids), edge_limit),
        ).get_all()
        for assertion_id, event_id, summary, event_type, importance, status, privacy_level, start_ts in rows:
            add_event_node(event_id, summary, event_type, importance, status, privacy_level, start_ts)
            add_edge(assertion_id, event_id, "derived")

        rows = store._run(
            """
            MATCH (a:assertions)-[:assertion_replaces]->(b:assertions)
            WHERE a.assertion_id IN $p0
            RETURN a.assertion_id, b.assertion_id, b.predicate, b.object_kind, b.object_literal, b.confidence, b.importance,
                   b.status, b.privacy_level, b.valid_from, b.dispute_status, b.assertion_key
            LIMIT $p1
            """,
            (list(assertion_ids), edge_limit),
        ).get_all()
        for (
            src_id,
            dst_id,
            predicate,
            object_kind,
            object_literal,
            confidence,
            importance,
            status,
            privacy_level,
            valid_from,
            dispute_status,
            assertion_key,
        ) in rows:
            add_assertion_node(
                dst_id,
                predicate,
                object_kind,
                object_literal,
                confidence,
                importance,
                status,
                privacy_level,
                valid_from,
                dispute_status,
                assertion_key,
            )
            add_edge(src_id, dst_id, "replaces")

        rows = store._run(
            """
            MATCH (a:assertions)-[:assertion_conflicts]->(b:assertions)
            WHERE a.assertion_id IN $p0
            RETURN a.assertion_id, b.assertion_id, b.predicate, b.object_kind, b.object_literal, b.confidence, b.importance,
                   b.status, b.privacy_level, b.valid_from, b.dispute_status, b.assertion_key
            LIMIT $p1
            """,
            (list(assertion_ids), edge_limit),
        ).get_all()
        for (
            src_id,
            dst_id,
            predicate,
            object_kind,
            object_literal,
            confidence,
            importance,
            status,
            privacy_level,
            valid_from,
            dispute_status,
            assertion_key,
        ) in rows:
            add_assertion_node(
                dst_id,
                predicate,
                object_kind,
                object_literal,
                confidence,
                importance,
                status,
                privacy_level,
                valid_from,
                dispute_status,
                assertion_key,
            )
            add_edge(src_id, dst_id, "conflicts")

    if entity_ids:
        rows = store._run(
            """
            MATCH (e:entities)-[r:entity_rels]->(n:entities)
            WHERE e.entity_id IN $p0
            RETURN e.entity_id, n.entity_id, n.name, n.entity_type, n.description, n.aliases, n.privacy_level, n.updated_at, r.rel
            LIMIT $p1
            """,
            (list(entity_ids), edge_limit),
        ).get_all()
        for entity_id, target_id, name, entity_type, description, aliases, privacy_level, updated_at, rel in rows:
            add_entity_node(target_id, name, entity_type, description, aliases, privacy_level, updated_at)
            add_edge(entity_id, target_id, rel or "related")

    return {"nodes": list(nodes.values()), "edges": edges}


def _get_local_tz():
    name = os.getenv("EDGE_AGENT_TZ", "Asia/Shanghai").strip() or "Asia/Shanghai"
    if ZoneInfo is not None:
        try:
            return ZoneInfo(name)
        except Exception:
            pass
    return datetime.timezone(datetime.timedelta(hours=8))


def _parse_ts_value(value: Any):
    if isinstance(value, datetime.datetime):
        return value
    if isinstance(value, datetime.date):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ""
        iso = text.replace("T", " ")
        if iso.endswith("Z"):
            iso = iso[:-1] + "+00:00"
        try:
            return datetime.datetime.fromisoformat(iso)
        except Exception:
            pass
        for fmt in (
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d %H:%M",
            "%Y/%m/%d %H:%M:%S",
            "%Y/%m/%d %H:%M",
            "%Y-%m-%d",
            "%Y/%m/%d",
        ):
            try:
                return datetime.datetime.strptime(text, fmt)
            except Exception:
                continue
        return text
    return value


def _format_ts_short(value: Any) -> str:
    if not value:
        return ""
    parsed = _parse_ts_value(value)
    if isinstance(parsed, datetime.datetime):
        dt = parsed
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        dt = dt.astimezone(_get_local_tz())
        return dt.strftime("%Y-%m-%d %H:%M")
    if isinstance(parsed, datetime.date):
        return parsed.strftime("%Y-%m-%d")
    return str(parsed)


def _build_profile_evidence(store, user_id: str, limit: int = 120) -> Dict[str, Any]:
    uid = _normalize_user_id(user_id)
    limit = max(10, min(int(limit or 120), 400))
    max_assert = max(20, limit)
    max_events = max(10, limit // 3)
    max_rels = max(10, limit // 3)
    max_entities = max(10, limit // 3)

    assertions = []
    rows = store._run(
        "MATCH (u:users {user_id:$p0})-[:owns_assertion]->(a:assertions) "
        "OPTIONAL MATCH (a)-[:assertion_about]->(s:entities) "
        "OPTIONAL MATCH (a)-[:assertion_object_entity]->(o:entities) "
        "WHERE a.status IS NULL OR a.status='active' "
        "RETURN a.predicate, a.object_kind, a.object_literal, s.name, o.name, "
        "a.importance, a.confidence, a.privacy_level "
        "ORDER BY a.importance DESC, a.confidence DESC "
        "LIMIT $p1",
        (uid, max_assert),
    ).get_all()
    for r in rows:
        predicate, obj_kind, obj_literal, subject_name, obj_name, imp, conf, privacy = r
        subject = subject_name or "用户"
        if subject == uid:
            subject = "用户"
        if str(obj_kind or "").lower() == "entity":
            obj = obj_name or ""
        else:
            obj = obj_literal or ""
        if predicate and obj:
            assertions.append(
                {
                    "subject": subject,
                    "predicate": predicate,
                    "object": obj,
                    "importance": imp,
                    "confidence": conf,
                    "privacy": privacy,
                }
            )

    events = []
    rows = store._run(
        "MATCH (u:users {user_id:$p0})-[:owns_event]->(e:events) "
        "OPTIONAL MATCH (e)-[:event_about]->(a:entities) "
        "WHERE e.status IS NULL OR e.status='active' "
        "RETURN e.summary, e.start_ts, e.event_type, e.privacy_level, collect(a.name) "
        "ORDER BY e.start_ts DESC "
        "LIMIT $p1",
        (uid, max_events),
    ).get_all()
    for r in rows:
        summary, start_ts, event_type, privacy, about_names = r
        about = [a for a in (about_names or []) if a]
        events.append(
            {
                "summary": summary or "",
                "time": _format_ts_short(start_ts),
                "event_type": event_type or "",
                "about": about,
                "privacy": privacy,
            }
        )

    relations = []
    rows = store._run(
        "MATCH (u:users {user_id:$p0})-[:owns_entity]->(a:entities)-[r:entity_rels]->(b:entities) "
        "RETURN a.name, r.rel, b.name "
        "LIMIT $p1",
        (uid, max_rels),
    ).get_all()
    for r in rows:
        a_name, rel, b_name = r
        if a_name and b_name and rel:
            relations.append({"a": a_name, "rel": rel, "b": b_name})

    entities = []
    rows = store._run(
        "MATCH (u:users {user_id:$p0})-[:owns_entity]->(e:entities) "
        "RETURN e.name, e.entity_type, e.description, e.aliases, e.salience "
        "ORDER BY e.salience DESC "
        "LIMIT $p1",
        (uid, max_entities),
    ).get_all()
    for r in rows:
        name, etype, desc, aliases, _sal = r
        if not name:
            continue
        entities.append(
            {
                "name": name,
                "type": etype or "other",
                "description": desc or "",
                "aliases": aliases or [],
            }
        )

    return {
        "user_id": uid,
        "assertions": assertions,
        "events": events,
        "relations": relations,
        "entities": entities,
    }


def _summarize_profile_prompt(evidence: Dict[str, Any]) -> str:
    uid = evidence.get("user_id") or "\u7528\u6237"
    assertions = evidence.get("assertions") or []
    events = evidence.get("events") or []
    relations = evidence.get("relations") or []
    entities = evidence.get("entities") or []
    style_hints = extract_style_hints_from_assertions(assertions)
    style_policy = build_style_policy("", style_hints)

    lines: list[str] = []
    if assertions:
        lines.append("\u3010\u65ad\u8a00\u3011")
        for a in assertions[:80]:
            subject = a.get("subject") or ""
            predicate = a.get("predicate") or ""
            obj = a.get("object") or ""
            lines.append(f"- {subject} {predicate} {obj}".strip())
    if relations:
        lines.append("\u3010\u5173\u7cfb\u3011")
        for r in relations[:60]:
            lines.append(f"- {r.get('a')} {r.get('rel')} {r.get('b')}")
    if events:
        lines.append("\u3010\u4e8b\u4ef6\u3011")
        for e in events[:40]:
            about = ", ".join([x for x in (e.get("about") or []) if x])
            time_part = f" \u65f6\u95f4={e.get('time')}" if e.get("time") else ""
            about_part = f" \u76f8\u5173={about}" if about else ""
            lines.append(f"- {e.get('summary')}{time_part}{about_part}")
    if entities:
        lines.append("\u3010\u5b9e\u4f53\u3011")
        for ent in entities[:60]:
            desc = ent.get("description") or ""
            if desc:
                lines.append(f"- {ent.get('name')}({ent.get('type')}) {desc}")
            else:
                lines.append(f"- {ent.get('name')}({ent.get('type')})")

    evidence_text = "\n".join(lines) if lines else "\uff08\u6682\u65e0\u53ef\u7528\u8bb0\u5fc6\uff09"
    prompt = (
        "\u4f60\u662f\u7528\u6237\u753b\u50cf\u603b\u7ed3\u52a9\u624b\u3002\u8bf7\u6839\u636e\u3010\u8bb0\u5fc6\u8bc1\u636e\u3011\u751f\u6210\u4e00\u6bb5\u9762\u5411\u4ea7\u54c1\u7684\u7528\u6237\u753b\u50cf\u6458\u8981\u3002\n"
        "\u8981\u6c42\uff1a\n"
        "1) \u53ea\u4f7f\u7528\u8bc1\u636e\u4e2d\u7684\u4fe1\u606f\uff0c\u4e0d\u63a8\u6d4b\u3001\u4e0d\u7f16\u9020\u3002\n"
        "2) \u5fc5\u987b\u8fdb\u884c\u603b\u7ed3\u5f52\u7eb3\uff0c\u5408\u5e76\u540c\u7c7b\u9879\uff0c\u907f\u514d\u9010\u6761\u590d\u8ff0\u6216\u7167\u642c\u539f\u6587\u3002\n"
        "3) \u8f93\u51fa 3-6 \u53e5\u5b8c\u6574\u4e2d\u6587\u53e5\u5b50\uff0c\u8fde\u8d2f\u81ea\u7136\uff1b\u4e0d\u8981\u5217\u8868\u3001\u4e0d\u8981\u6807\u9898\u3001\u4e0d\u8981 JSON/Markdown\u3002\n"
        "4) \u4e0d\u8981\u51fa\u73b0\u5b57\u6bb5\u540d/\u8282\u70b9\u540d/\u8c13\u8bcd\u540d\uff0c\u907f\u514d\u6a21\u677f\u5316\u63aa\u8f9e\u3002\n"
        "5) \u5982\u679c\u6ca1\u6709\u53ef\u7528\u4fe1\u606f\uff0c\u53ea\u8f93\u51fa\uff1a\u6682\u65e0\u53ef\u7528\u8bb0\u5fc6\u7528\u4e8e\u753b\u50cf\u603b\u7ed3\u3002\n"
        f"\u7528\u6237\u6807\u8bc6\uff1a{uid}\n"
        f"\u3010\u8bb0\u5fc6\u8bc1\u636e\u3011\n{evidence_text}\n\n"
        "\u8bf7\u8f93\u51fa\u7528\u6237\u753b\u50cf\u6458\u8981\uff1a"
    )
    if style_policy:
        prompt = prompt + "\n\u3010\u98ce\u683c\u7ea6\u675f\u3011\n" + style_policy + "\n"
    return prompt


def _get_lance_table():
    """获取 LanceDB 表对象。"""
    try:
        store = LanceVectorStore(DEFAULT_TABLE, EMB_DIM, uri=DEFAULT_VECTOR_URI, reset=False)
        return store.table
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to open LanceDB: {e}")


def _build_lance_graph_data(user_id: str, limit: int = LANCE_GRAPH_MAX_DOCS) -> Dict[str, List[Dict[str, Any]]]:
    """构建文件图谱（LanceDB）可视化数据。"""
    uid = _normalize_user_id(user_id)
    limit = max(1, min(limit, 500))
    table = _get_lance_table()

    nodes: Dict[str, Dict[str, Any]] = {}
    edges: List[Dict[str, str]] = []
    edge_seen: Set[tuple[str, str, str]] = set()

    def add_node(node: Dict[str, Any]) -> None:
        nid = node.get("id")
        if not nid or nid in nodes:
            return
        nodes[nid] = node

    def add_edge(src: str, dst: str, label: str) -> None:
        key = (src, dst, label or "")
        if key in edge_seen:
            return
        edge_seen.add(key)
        edges.append({"from": src, "to": dst, "label": label})

    add_node({"id": f"user:{uid}", "label": uid, "group": "user", "user_id": uid})

    cols = ["doc_id", "source", "title", "source_type", "tags", "created_at", "pos", "text"]
    try:
        df = table.to_pandas()
        keep_cols = [c for c in cols if c in df.columns]
        df = df[keep_cols]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read LanceDB: {e}")

    if df is None or df.empty or "doc_id" not in df.columns:
        return {"nodes": list(nodes.values()), "edges": edges}

    df["pos"] = df.get("pos", 0).fillna(0).astype(int)
    df["_created"] = pd.to_datetime(df.get("created_at"), errors="coerce")
    df = df.sort_values("_created", ascending=False)

    recent_doc_ids = (
        df[["doc_id", "_created"]]
        .dropna(subset=["doc_id"])
        .drop_duplicates(subset=["doc_id"])
        .head(limit)["doc_id"]
        .tolist()
    )
    df = df[df["doc_id"].isin(recent_doc_ids)]
    if df.empty:
        return {"nodes": list(nodes.values()), "edges": edges}

    for doc_id, group in df.groupby("doc_id"):
        group = group.sort_values("pos")
        first_row = group.iloc[0]
        source = str(first_row.get("source") or "")
        title = str(first_row.get("title") or source or doc_id)
        source_type = str(first_row.get("source_type") or "")
        created_at = str(first_row.get("created_at") or "")
        tags = str(first_row.get("tags") or "")
        first_chunk_text = ""
        if "text" in group.columns and not group["text"].dropna().empty:
            first_chunk_text = str(group["text"].dropna().astype(str).iloc[0])
        # 尝试从 tags 里读取 category（兼容旧格式）
        category = _extract_tag_value(tags, "category").strip() or ""
        if not category:
            category = _classify_doc(source, title, source_type)
        if _category_needs_llm(category):
            cache_key = f"{doc_id}:{title}:{source_type}"
            cached = _LANCE_GRAPH_CATEGORY_CACHE.get(cache_key)
            if cached:
                category = cached
            else:
                llm_category = _llm_classify_doc(title, first_chunk_text, source_type)
                if llm_category:
                    category = llm_category
                _LANCE_GRAPH_CATEGORY_CACHE[cache_key] = category or "其他"
        if not category:
            category = "其他"
        tags = _upsert_tag_value(tags, "category", category)
        keywords = _build_keywords(title, tags, fallback_text=first_chunk_text, max_len=32)

        type_node_id = f"type:{category}"
        add_node({"id": type_node_id, "label": category, "group": "type", "keywords": category})
        add_edge(f"user:{uid}", type_node_id, "type")

        doc_node_id = f"doc:{doc_id}"
        add_node(
            {
                "id": doc_node_id,
                "label": title or doc_id,
                "group": "doc",
                "title": f"{source or title} | {created_at}",
                "source": source,
                "created_at": created_at,
                "category": category,
                "keywords": keywords,
                "tags": tags,
                "source_type": source_type,
            }
        )
        add_edge(type_node_id, doc_node_id, "file")

        summary_text = first_chunk_text
        if summary_text:
            summary_node_id = f"summary:{doc_id}"
            add_node(
                {
                    "id": summary_node_id,
                    "label": _short_text(summary_text, 40),
                    "group": "summary",
                    "text": summary_text,
                    "doc_id": doc_id,
                    "keywords": _build_keywords("", tags, fallback_text=summary_text, max_len=26),
                }
            )
            add_edge(doc_node_id, summary_node_id, "summary")

    return {"nodes": list(nodes.values()), "edges": edges}


# --------- 接口 ---------
@app.post("/upload", response_model=UploadResponse)
async def upload_file(
    file: UploadFile = File(...),
    user_id: str | None = Form(None),
    thread_id: str | None = Form(None),
):
    """上传 -> 入队（后台清洗/分块/向量化），避免阻塞对话与 UI。"""
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")

    user_id = (user_id or "").strip() or None
    thread_id = (thread_id or "").strip() or None

    upload_id = str(uuid.uuid4())
    title = Path(file.filename or "").stem or upload_id
    source_type = Path(file.filename or "").suffix.lower().lstrip(".") or "unknown"
    created_at = datetime.datetime.now(datetime.timezone.utc).isoformat()

    paths = get_clean_paths()
    initial_dir = paths["initial_dir"]
    safe_name = Path(file.filename or "upload").name
    raw_path = (initial_dir / f"{upload_id}_{safe_name}").resolve()
    initial_root = initial_dir.resolve()
    if os.path.commonpath([str(raw_path), str(initial_root)]) != str(initial_root):
        raise HTTPException(status_code=400, detail="Invalid upload file name.")
    raw_path.write_bytes(data)

    # 异步上传：直接创建 ingest job（避免 clean_pipeline 阻塞）；对 sqlite/db 类型保持原逻辑（需要额外解析）
    if ASYNC_UPLOAD and source_type not in {"db", "sqlite", "sqlite3"}:
        job_id = upload_id
        job_raw = (JOB_DATA / f"{job_id}_{safe_name}").resolve()
        job_root = JOB_DATA.resolve()
        if os.path.commonpath([str(job_raw), str(job_root)]) != str(job_root):
            raise HTTPException(status_code=400, detail="Invalid job data path.")
        job_raw.write_bytes(data)
        job_payload = {
            "job_id": job_id,
            "file_name": safe_name,
            "raw_path": str(job_raw),
            "created_at": created_at,
            "title": title,
            "source_type": source_type,
            "display_name": safe_name,
            "doc_id": job_id,
        }
        job_file = JOB_PENDING / f"{job_id}.json"
        job_file.write_text(json.dumps(job_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        # 触发后台 ingest，异步向量化入库
        _kick_ingest_async("upload")
        if thread_id:
            try:
                ext = Path(file.filename or "").suffix.lower()
                image_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
                ephemeral_docs = []
                if ext in image_exts:
                    enable_image_parse = os.getenv("EDGE_AGENT_ASYNC_IMAGE_PARSE", "true").lower() in {"1", "true", "yes", "on"}
                    prefer_vlm = True
                    _LOG.info(
                        "upload image parse: async=%s file=%s",
                        enable_image_parse,
                        file.filename or safe_name,
                    )
                    if prefer_vlm:
                        try:
                            print(f"[upload_image] vlm_first file={file.filename or safe_name}")
                            # 优先用 VLM 解析图片内容，填充临时上下文
                            vlm_texts = parse_image_with_vlm(data, file.filename or safe_name)
                            if vlm_texts:
                                ephemeral_docs = _build_ephemeral_docs_from_texts(title, vlm_texts, doc_id=job_id)
                        except Exception as e:
                            _LOG.warning("upload image vlm_first failed file=%s err=%s", file.filename or safe_name, e)
                    if not ephemeral_docs and enable_image_parse:
                        try:
                            # 图片解析失败时走清洗链路兜底
                            clean_files = clean_uploaded_file(raw_path, clean_id=upload_id)
                            if clean_files:
                                ephemeral_docs = _build_ephemeral_docs(clean_files)
                        except Exception as e:
                            _LOG.warning("upload image parse failed file=%s err=%s", file.filename or safe_name, e)
                    if not ephemeral_docs:
                        try:
                            _LOG.info("upload image parse fallback: vlm file=%s", file.filename or safe_name)
                            # 兜底再次走 VLM，避免空上下文
                            vlm_texts = parse_image_with_vlm(data, file.filename or safe_name)
                            if vlm_texts:
                                ephemeral_docs = _build_ephemeral_docs_from_texts(title, vlm_texts, doc_id=job_id)
                        except Exception as e:
                            _LOG.warning("upload image parse fallback failed file=%s err=%s", file.filename or safe_name, e)
                    if not ephemeral_docs:
                        _LOG.info("upload image parse fallback placeholder file=%s", file.filename or safe_name)
                        ephemeral_docs = [
                            {
                                "title": title,
                                "chunks": [f"[IMAGE] {file.filename or title}（图片上传，待视觉解析）"],
                                "doc_id": job_id,
                            }
                        ]
                else:
                    if ext == ".pptx":
                        enable_doc_parse = os.getenv("EDGE_AGENT_ASYNC_DOC_PARSE", "true").lower() in {"1", "true", "yes", "on"}
                        if enable_doc_parse:
                            try:
                                # PPTX 走清洗链路生成可检索文本
                                clean_files = clean_uploaded_file(raw_path, clean_id=upload_id)
                                if clean_files:
                                    ephemeral_docs = _build_ephemeral_docs(clean_files)
                            except Exception as e:
                                print(f"[upload] async pptx parse failed: {e}")
                    if not ephemeral_docs:
                        # 文本类文件直接解析为临时上下文
                        raw_texts = load_file_bytes(file.filename or "", data)
                        ephemeral_docs = _build_ephemeral_docs_from_texts(title, raw_texts, doc_id=job_id)
                if ephemeral_docs:
                    _store_ephemeral_docs(thread_id, user_id, ephemeral_docs, doc_ids=[job_id])
            except Exception as e:
                print(f"[upload] ephemeral parse skipped: {e}")
        return UploadResponse(
            status="pending",
            job_id=job_id,
            chunks=0,
            doc_id=job_id,
            source_type=source_type,
            title=title,
            message="已入队，后台处理中…",
        )

    def _clean_and_ingest():
        source_for_clean = raw_path
        if source_type in {"db", "sqlite", "sqlite3"}:
            prefer_upload = os.getenv("CHAT_DB_PREFER_UPLOAD", "false").lower() in {"1", "true", "yes", "on"}
            if not prefer_upload:
                default_chat_db = ARTIFACTS_ROOT / "SQLite" / "chat.db"
                env_chat_db = os.getenv("CHAT_DB_PATH", str(default_chat_db))
                chat_db_path = Path(env_chat_db)
                if chat_db_path.exists():
                    source_for_clean = chat_db_path
        # 同步清洗：生成结构化文本供向量化
        clean_files = clean_uploaded_file(source_for_clean, clean_id=upload_id)
        if not clean_files:
            raise RuntimeError("clean pipeline produced no output")
        print(f"[upload] clean produced {len(clean_files)} file(s) in {paths['clean_dir']}")

        ephemeral_docs = _build_ephemeral_docs(clean_files)

        job_ids = []
        for idx, clean_file in enumerate(clean_files):
            jid = upload_id if idx == 0 else f"{upload_id}-{idx}"
            created = create_job_for_clean(clean_file, job_id=jid, overwrite=True)
            if created:
                job_ids.append(created)
        if job_ids:
            print(f"[upload] created {len(job_ids)} job(s): {', '.join(job_ids)}")

        if run_ingest:
            # 同步入库：确保本次上传可立即检索
            run_ingest(once=True, idle_exit=30, sleep_interval=2)

        chunks = 0
        doc_id = ""
        for jid in job_ids:
            done_file = JOB_DONE / f"{jid}.json"
            if done_file.exists():
                try:
                    payload = json.loads(done_file.read_text(encoding="utf-8"))
                    chunks += int(payload.get("chunks") or 0)
                    if not doc_id:
                        doc_id = payload.get("doc_id") or doc_id
                except Exception:
                    pass
        return job_ids, chunks, doc_id, ephemeral_docs

    try:
        job_ids, chunks, doc_id, ephemeral_docs = await run_in_threadpool(_clean_and_ingest)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Clean/ingest failed: {e}")

    _store_ephemeral_docs(thread_id, user_id, ephemeral_docs, doc_ids=[doc_id] if doc_id else None)

    return UploadResponse(
        status="done" if job_ids else "failed",
        job_id=job_ids[0] if job_ids else upload_id,
        chunks=chunks,
        doc_id=doc_id or "",
        source_type=source_type,
        title=title,
        message="Clean -> chunk -> vectorize completed." if job_ids else "Clean pipeline produced no jobs.",
    )


@app.get("/upload_status/{job_id}")
async def upload_status_api(job_id: str):
    """查询上传任务的处理状态。"""
    for folder, status in [
        (JOB_PENDING, "pending"),
        (JOB_PROCESSING, "processing"),
        (JOB_DONE, "done"),
        (JOB_FAILED, "failed"),
    ]:
        job_file = folder / f"{job_id}.json"
        if job_file.exists():
            data = json.loads(job_file.read_text(encoding="utf-8"))
            data["status"] = status
            return data
    raise HTTPException(status_code=404, detail="job not found")


@app.post("/ephemeral_clear")
async def ephemeral_clear_api(body: EphemeralClearRequest):
    """清理会话的临时上传上下文。"""
    thread_id = (body.thread_id or "").strip()
    if not thread_id:
        return {"ok": False, "cleared": False, "reason": "missing_thread_id"}
    cleared = _clear_ephemeral_session(thread_id)
    return {"ok": True, "cleared": cleared}


@app.post("/finetune/run", response_model=FinetuneRunResponse)
async def finetune_run():
    """触发一次微调任务。"""
    with FINETUNE_JOBS_LOCK:
        for info in FINETUNE_JOBS.values():
            if info.get("status") in {"queued", "running", "blocked"}:
                raise HTTPException(status_code=409, detail="finetune job already running")
    job_id = f"finetune-{int(time.time())}"
    _update_finetune_job(job_id, "queued")
    t = threading.Thread(target=_run_finetune_job, args=(job_id,), daemon=True)
    t.start()
    return FinetuneRunResponse(job_id=job_id, status="queued", message="finetune started")


@app.get("/finetune/status/{job_id}", response_model=FinetuneStatusResponse)
async def finetune_status(job_id: str):
    """查询微调任务状态。"""
    job = _get_finetune_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="finetune job not found")
    detail = None
    run_state_path = FINETUNE_RUNS_ROOT / job_id / "run_state.json"
    if run_state_path.exists():
        detail = _load_json(run_state_path)
    return FinetuneStatusResponse(
        job_id=job_id,
        status=str(job.get("status") or "unknown"),
        updated_at=job.get("updated_at"),
        detail=detail or job,
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest):
    """在线对话：走 LangGraph 路由，支持可选历史消息。"""
    thread_id = body.thread_id or _next_session_id()
    user_id = _normalize_user_id(body.user_id or body.thread_id)
    deep_think = True if body.deep_think is None else bool(body.deep_think)
    disable_memory_write = bool(body.disable_memory_write)
    thread_exists = has_thread(thread_id)
    messages = _lc_messages(body)
    user_query = body.query or (body.messages[-1].content if body.messages else "")
    if not CHAT_CONTEXT_ENABLED and thread_exists:
        delete_thread(thread_id)
        thread_exists = False
    messages = _strip_context_messages(messages, user_query)
    if CHAT_CONTEXT_ENABLED and deep_think and thread_exists:
        messages = _trim_messages_for_thread(messages)
    if not messages:
        raise HTTPException(status_code=400, detail="Missing query or messages")
    ephemeral_prompt_raw = _build_ephemeral_prompt(thread_id, user_id)
    ephemeral_doc_ids_all = _get_ephemeral_doc_ids(thread_id)
    use_ephemeral = _should_use_ephemeral_context(user_query, has_context=bool(ephemeral_prompt_raw))
    ephemeral_prompt = ephemeral_prompt_raw if use_ephemeral else ""
    ephemeral_doc_ids = ephemeral_doc_ids_all if use_ephemeral else []
    if ephemeral_prompt:
        messages.insert(0, SystemMessage(content=ephemeral_prompt))

    if not deep_think:
        lora_active = _has_active_lora(PROJECT_ROOT)
        llm = get_lora_llm() if lora_active else get_base_llm()
        fallback_prompt = f"请直接回答用户问题：{user_query}"
        # 轻模式：直接调用 LLM 返回结果
        answer = await _llm_generate(llm, messages, max_new_tokens=512, temperature=0.6, top_p=0.8)
        if not answer.strip():
            answer = await _llm_generate_from_text(
                llm,
                fallback_prompt,
                max_new_tokens=512,
                temperature=0.6,
                top_p=0.8,
            )
        answer = (answer or "").strip()
        if not answer and lora_active:
            _LOG.warning("lora direct empty, fallback to base")
            base_llm = get_base_llm()
            answer = await _llm_generate(base_llm, messages, max_new_tokens=512, temperature=0.6, top_p=0.8)
            if not answer.strip():
                answer = await _llm_generate_from_text(
                    base_llm,
                    fallback_prompt,
                    max_new_tokens=512,
                    temperature=0.6,
                    top_p=0.8,
                )
            answer = (answer or "").strip()
        final_answer = answer or "抱歉，暂时无法生成回答。"
        _LOG.info("deep_think off: direct_mode=%s", "lora" if lora_active else "base")

        router_decision = "local_llm"
        try:
            if user_query:
                log_message(
                    session_id=thread_id,
                    user_id=user_id,
                    role="user",
                    content=user_query,
                    message_type="text",
                    attachment_doc_ids=ephemeral_doc_ids or None,
                    ref_doc_ids=None,
                    meta={"mode": "local_llm", "lora_active": lora_active},
                )
                if ASYNC_WRITE and not disable_memory_write:
                    enqueue_write_task(
                        "memory_write",
                        {
                            "query": user_query,
                            "user_id": user_id,
                        },
                        priority=10,
                        db_path=CHAT_DB_PATH,
                    )
            log_message(
                session_id=thread_id,
                user_id=user_id,
                role="assistant",
                content=final_answer,
                message_type="text",
                ref_doc_ids=None,
                meta={"router": router_decision, "fallback_used": False},
            )
        except Exception:
            pass
        log_struct = {
            "trace_id": thread_id,
            "query": _mask(_truncate(user_query or "")),
            "dialog_act": "none",
            "active_task_id": thread_id,
            "final_route": {
                "router_decision": router_decision,
                "used_fallback": False,
                "latency_ms": 0,
            },
        }
        _write_trace(log_struct)
        _set_control_state(thread_id, router_decision)
        return ChatResponse(
            answer=final_answer,
            router_decision=router_decision,
            retrieved=[],
            tokens=None,
        )

    initial_state = {
        "messages": messages,
        "raw_query": user_query,
        "user_id": user_id,
        "active_task_id": body.thread_id or "",
    }
    if ephemeral_prompt:
        initial_state["ephemeral_context"] = ephemeral_prompt
    if ephemeral_doc_ids:
        initial_state["attachment_doc_ids"] = ephemeral_doc_ids
    if body.mode:
        initial_state["router_decision"] = body.mode
    if body.intent:
        initial_state["intent"] = body.intent
    if body.review_required:
        initial_state["review_required"] = True
    if body.review_message:
        initial_state["review_message"] = body.review_message
    if body.review_note:
        initial_state["review_note"] = body.review_note
    # 控制对话：默认补充
    initial_state["control_info"] = {"dialog_act": "none"}

    budget_key = None
    limit_token = None
    if LLM_FG_CALL_LIMIT > 0:
        budget_key = f"{thread_id}-{uuid.uuid4().hex}"
        init_llm_call_budget(budget_key, LLM_FG_CALL_LIMIT)
        fg_limit = _choose_fg_call_limit(user_query, deep_think)
        limit_token = set_llm_fg_call_limit(fg_limit)

    start_ts = time.perf_counter()
    try:
        try:
            result = await asyncio.wait_for(
                run_in_threadpool(
                    # 调用 LangGraph 主流程（含路由/RAG/记忆）
                    _invoke_graph_with_budget,
                    initial_state,
                    {"configurable": {"thread_id": thread_id, "user_id": user_id}},
                    budget_key,
                ),
                timeout=CHAT_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            _LOG.warning(
                "chat timeout thread=%s elapsed_s=%s",
                thread_id,
                int(time.perf_counter() - start_ts),
            )
            raise HTTPException(status_code=504, detail="chat timeout")
        except HTTPException:
            raise
        except Exception:
            _LOG.exception("chat invoke failed thread=%s", thread_id)
            raise

        planner_out = result.get("planner", {})
        trace_id = planner_out.get("trace_id")
        legacy_from_planner = planner_out.get("legacy_router_decision")
        dialog_act = (planner_out.get("dialog_act") or "").lower()

        if dialog_act == "continue":
            prior = _get_control_state(thread_id)
            if prior and prior.get("router"):
                initial_state["router_decision"] = prior["router"]
            else:
                _clear_control_state(thread_id)
        elif dialog_act in {"stop", "deny"}:
            _clear_control_state(thread_id)
            try:
                delete_thread(thread_id)
            except Exception:
                pass

        router_decision = result.get("router_decision") or initial_state.get("router_decision") or "rag"
        if legacy_from_planner and not initial_state.get("router_decision"):
            router_decision = legacy_from_planner
        router_fallback = result.get("router_fallback") or _fallback_route(router_decision)
        final_answer = (result.get("final_answer") or "").strip()
        used_fallback = False

        if (not final_answer) and router_fallback and router_fallback != router_decision:
            initial_state["router_decision"] = router_fallback
            try:
                result = await asyncio.wait_for(
                    run_in_threadpool(
                        _invoke_graph_with_budget,
                        initial_state,
                        {"configurable": {"thread_id": f"{thread_id}-fallback", "user_id": user_id}},
                        budget_key,
                    ),
                    timeout=CHAT_FALLBACK_TIMEOUT_S,
                )
                router_decision = result.get("router_decision") or router_fallback
                final_answer = (result.get("final_answer") or "").strip()
                used_fallback = True
            except asyncio.TimeoutError:
                _LOG.warning("chat fallback timeout thread=%s", thread_id)
            except Exception as e:
                _LOG.warning("chat fallback failed: %s", e)
    finally:
        if limit_token is not None:
            reset_llm_fg_call_limit(limit_token)
        if budget_key:
            clear_llm_call_budget(budget_key)
    elapsed = time.perf_counter() - start_ts
    print(f"[chat] route={router_decision} fallback_used={used_fallback} elapsed={elapsed:.3f}s thread={thread_id}")
    _set_control_state(thread_id, router_decision)

    retrieved = []
    for d in result.get("retrieved_docs", [])[:5]:
        meta = getattr(d, "metadata", {}) or {}
        retrieved.append(
            {
                "doc_id": meta.get("doc_id"),
                "title": meta.get("title"),
                "source": meta.get("source"),
                "pos": meta.get("pos"),
                "score": meta.get("score"),
                "preview": (getattr(d, "page_content", "") or "")[:200],
            }
        )

    user_query = body.query or (body.messages[-1].content if body.messages else "")
    log_struct = {
          "trace_id": trace_id or thread_id,
          "query": _mask(_truncate(user_query)),
          "dialog_act": dialog_act,
          "active_task_id": thread_id,
          "planner": {
              "labels": planner_out.get("labels"),
              "confidence": planner_out.get("confidence"),
              "legacy_router_decision": planner_out.get("legacy_router_decision"),
              "need_clarify": planner_out.get("need_clarify"),
              "clarify_mode": planner_out.get("clarify_mode"),
              "error": planner_out.get("error"),
              "relation": planner_out.get("relation"),
          },
        "memory_write": {
            "written_count": len(result.get("memory_write_result", {}).get("written", [])) if isinstance(result.get("memory_write_result"), dict) else 0,
            "skipped_count": len(result.get("memory_write_result", {}).get("skipped", [])) if isinstance(result.get("memory_write_result"), dict) else 0,
            "conflicts_count": len(result.get("memory_write_result", {}).get("conflicts", [])) if isinstance(result.get("memory_write_result"), dict) else 0,
        },
        "memory_read": {
            "injected_count": len(result.get("memory_citations", []) or []),
            "filtered_reasons": result.get("memory_read_filtered"),
            "error": result.get("memory_read_error"),
        },
        "rag_budget": result.get("rag_budget"),
        "merge_budget": result.get("merge_budget"),
        "rag_cand_cache": result.get("rag_cand_cache"),
        "rag_cand_stats": result.get("rag_cand_stats"),
        "rag_schedule_cache": result.get("rag_schedule_cache"),
        "rerank_stats": result.get("rerank_stats"),
        "rag_cache": result.get("rag_cache"),
        "rag_hot": result.get("rag_hot"),
        "final_route": {"router_decision": router_decision, "used_fallback": used_fallback, "latency_ms": int(elapsed * 1000)},
    }

    try:
        if user_query:
            log_message(
                session_id=thread_id,
                user_id=user_id,
                role="user",
                content=user_query,
                message_type="text",
                attachment_doc_ids=ephemeral_doc_ids or None,
                ref_doc_ids=None,
                meta={"intent": initial_state.get("intent")},
            )
            if ASYNC_WRITE and not disable_memory_write:
                subject_scope = result.get("subject_scope")
                subject = result.get("subject")
                if not subject_scope and isinstance(planner_out, dict):
                    llm_parsed = planner_out.get("llm_parsed") or {}
                    if isinstance(llm_parsed, dict):
                        subject_scope = subject_scope or llm_parsed.get("subject_scope")
                        subject = subject or llm_parsed.get("subject")
                is_question = bool(result.get("is_question") or False)
                if not is_question and isinstance(planner_out, dict):
                    llm_parsed = planner_out.get("llm_parsed") or {}
                    if isinstance(llm_parsed, dict):
                        is_question = bool(llm_parsed.get("is_question") or False)
                enqueue_write_task(
                    "memory_write",
                    {
                        "query": user_query,
                        "user_id": user_id,
                        "planner": planner_out or {},
                        "subject_scope": subject_scope,
                        "subject": subject,
                        "subject_confidence": result.get("subject_confidence"),
                        "is_question": is_question,
                    },
                    priority=10,
                    db_path=CHAT_DB_PATH,
                )
        answer_text = result.get("final_answer", "")
        ref_ids = [r.get("doc_id") for r in retrieved if r.get("doc_id")]
        log_message(
            session_id=thread_id,
            user_id=user_id,
            role="assistant",
            content=answer_text,
            message_type="text",
            ref_doc_ids=ref_ids or None,
            meta={"router": router_decision, "fallback_used": used_fallback},
        )
    except Exception:
        log_struct["log_message_error"] = "log_message_failed"
    print(f"[trace] {log_struct}")
    _write_trace(log_struct)

    return ChatResponse(
        answer=final_answer or result.get("final_answer", ""),
        router_decision=router_decision,
        retrieved=retrieved,
        tokens=None,
    )



@app.post("/chat/stream")
async def chat_stream(body: ChatRequest):
    """Stream chat response as SSE (single chunk fallback)."""
    async def _event_gen():
        try:
            resp = await chat(body)
            payload = resp.dict() if hasattr(resp, "dict") else resp
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        except Exception as e:
            err = {"error": str(e)}
            yield f"event: error\ndata: {json.dumps(err, ensure_ascii=False)}\n\n"
    return StreamingResponse(_event_gen(), media_type="text/event-stream")

@app.post("/chat/review")
async def chat_review(body: ReviewRequest):
    """Apply review decision and continue the graph."""
    tid = (body.thread_id or "").strip()
    if not tid:
        raise HTTPException(status_code=400, detail="missing_thread_id")
    payload = get_checkpoint_state(
        tid,
        checkpoint_id=body.checkpoint_id,
        checkpoint_ns=body.checkpoint_ns or "",
    )
    if not payload:
        raise HTTPException(status_code=404, detail="checkpoint_not_found")
    checkpoint = payload.get("checkpoint") or {}
    state = dict(checkpoint.get("channel_values") or {})
    state["review_approved"] = bool(body.approve)
    state["review_required"] = not bool(body.approve)
    if body.note:
        state["review_note"] = body.note
    config = {"configurable": {"thread_id": tid, "user_id": state.get("user_id")}}
    result = await run_in_threadpool(_invoke_graph_with_budget, state, config, None)
    answer = (result.get("final_answer") or "").strip()
    return ChatResponse(answer=answer, router_decision=result.get("router_decision"), retrieved=[])
@app.post("/chat_compare", response_model=CompareResponse)
async def chat_compare(body: ChatRequest):
    """比较本地模型与外部基模的回答差异。"""
    thread_id = body.thread_id or _next_session_id()
    user_id = _normalize_user_id(body.user_id or body.thread_id)
    messages = _lc_messages(body)
    user_query = body.query or (body.messages[-1].content if body.messages else "")
    messages = _strip_context_messages(messages, user_query)
    if not messages:
        raise HTTPException(status_code=400, detail="Missing query or messages")
    ephemeral_prompt_raw = _build_ephemeral_prompt(thread_id, user_id)
    use_ephemeral = _should_use_ephemeral_context(user_query, has_context=bool(ephemeral_prompt_raw))
    ephemeral_prompt = ephemeral_prompt_raw if use_ephemeral else ""
    if ephemeral_prompt:
        messages.insert(0, SystemMessage(content=ephemeral_prompt))

    lora_error = None
    # 本地模型生成（用于与基模对比）
    lora_answer = await _llm_generate(
        get_base_llm(),
        messages,
        max_new_tokens=512,
        temperature=0.6,
        top_p=0.8,
    )
    if not (lora_answer or "").strip():
        lora_answer = await _llm_generate_from_text(
            get_base_llm(),
            f"请直接回答用户问题：{user_query}",
            max_new_tokens=512,
            temperature=0.6,
            top_p=0.8,
        )
    lora_answer = (lora_answer or "").strip()
    if not lora_answer:
        lora_error = "empty_response"

    base_answer = ""
    base_error = None
    if not BASE_LLM_ENDPOINT:
        base_error = "BASE_LLM_ENDPOINT not set"
    elif not _check_llm_endpoint(BASE_LLM_ENDPOINT, BASE_LLM_CHECK_TIMEOUT):
        base_error = f"base endpoint not reachable: {BASE_LLM_ENDPOINT}"
    else:
        base_llm = _get_base_compare_llm(BASE_LLM_ENDPOINT, BASE_LLM_MODEL, BASE_LLM_TIMEOUT)
        # 外部基模生成
        base_answer = await _llm_generate(
            base_llm,
            messages,
            max_new_tokens=512,
            temperature=0.6,
            top_p=0.8,
        )
        if not (base_answer or "").strip():
            base_answer = await _llm_generate_from_text(
                base_llm,
                f"请直接回答用户问题：{user_query}",
                max_new_tokens=512,
                temperature=0.6,
                top_p=0.8,
            )
        base_answer = (base_answer or "").strip()
        if not base_answer:
            base_error = "empty_response"

    return CompareResponse(
        base_answer=base_answer,
        lora_answer=lora_answer,
        base_error=base_error,
        lora_error=lora_error,
    )


@app.post("/chat_ephemeral")
async def chat_ephemeral(query: str = Form(...), file: UploadFile = File(...)):
    """用单个上传文件作为临时上下文回答问题（不入库）。"""
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")

    ext = Path(file.filename or "").suffix.lower()
    image_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    session_id = f"ephemeral-{uuid.uuid4()}"
    user_id = "ephemeral"

    # 图片分支：若可用则使用视觉模型
    if ext in image_exts:
        image = _resize_image(load_image_bytes(data), EPHEMERAL_IMAGE_MAX_SIDE)
        llm = get_base_llm()
        messages = [
            SystemMessage(
                content="你是多模态助手，只能依据图像和问题作答。输出要求：中文、简洁、要点列表。"
            ),
            HumanMessage(content=query),
        ]
        try:
            _LOG.info("ephemeral image vlm: file=%s", file.filename or "image")
            print(f"[ephemeral_vlm] start file={file.filename or 'image'}")
            answer = await _llm_generate(
                llm,
                messages,
                images=[image],
                max_new_tokens=512,
                temperature=0.3,
                top_p=0.8,
            )
            if not answer.strip():
                answer = await _llm_generate_from_text(
                    llm,
                    f"用户问题：{query}\n请仅依据图像回答；如果无法判断，请简短说明原因。",
                    max_new_tokens=256,
                    temperature=0.5,
                )
        except Exception:
            answer = "当前基模不支持图像解析，请用文字描述图片内容。"
        _LOG.info("ephemeral image vlm done: file=%s chars=%s", file.filename or "image", len(answer or ""))
        print(f"[ephemeral_vlm] done file={file.filename or 'image'} chars={len(answer or '')}")
        try:
            log_message(
                session_id=session_id,
                user_id=user_id,
                role="user",
                content=query,
                message_type="image",
                file_path=file.filename,
            )
            log_message(
                session_id=session_id,
                user_id=user_id,
                role="assistant",
                content=answer,
                message_type="text",
                ref_doc_ids=None,
                meta={"mode": "image"},
            )
        except Exception:
            pass
        return {
            "answer": answer,
            "chunks": 0,
            "source": file.filename,
            "mode": "image",
        }

    # 文本类文件
    try:
        raw_texts = load_file_bytes(file.filename or "", data)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse file: {e}")

    chunks = chunk_texts(raw_texts, max_chars=EPHEMERAL_CHUNK_CHARS)
    if not chunks:
        raise HTTPException(status_code=400, detail="No valid text parsed from file")

    context = _build_context_from_chunks(chunks, max_context_chars=EPHEMERAL_CONTEXT_CHARS)
    prompt = (
        "你是严格回答助手，只能依据给定上下文作答。\n"
        "输出要求：中文、要点列表、只陈述事实、不编造；引用证据块编号如 [D1]。\n\n"
        f"[上下文]\n{context}\n\n"
        f"[用户问题]\n{query}\n\n"
        "请给出回答："
    )

    llm = get_base_llm()
    answer = await _llm_generate_from_text(llm, prompt, max_new_tokens=800, temperature=0.5)
    if not answer.strip():
        answer = await _llm_generate_from_text(
            llm,
            f"User question: {query}\nUse the above context to answer; avoid empty output.",
            max_new_tokens=256,
            temperature=0.5,
        )
    try:
        log_message(
            session_id=session_id,
            user_id=user_id,
            role="user",
            content=query,
            message_type="file",
            file_path=file.filename,
        )
        log_message(
            session_id=session_id,
            user_id=user_id,
            role="assistant",
            content=answer,
            message_type="text",
            ref_doc_ids=None,
            meta={"mode": "text", "chunks": len(chunks)},
        )
    except Exception:
        pass
    return {
        "answer": answer,
        "chunks": len(chunks),
        "source": file.filename,
        "mode": "text",
    }


@app.post("/chat_ephemeral_multi")
async def chat_ephemeral_multi(query: str = Form(...), files: List[UploadFile] = File(...)):
    """用多个上传文件作为临时上下文回答问题（不入库）。"""
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")
    if len(files) > EPHEMERAL_MAX_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Too many files. Max allowed: {EPHEMERAL_MAX_FILES}",
        )

    image_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    session_id = f"ephemeral-{uuid.uuid4()}"
    user_id = "ephemeral"

    raw_texts: List[str] = []
    images: List[Image.Image] = []
    sources: List[str] = []
    skipped: List[str] = []

    for file in files:
        data = await file.read()
        if not data:
            skipped.append(f"{file.filename or 'unknown'}: empty file")
            continue
        ext = Path(file.filename or "").suffix.lower()
        if ext in image_exts:
            if len(images) >= EPHEMERAL_MAX_IMAGES:
                skipped.append(f"{file.filename or 'unknown'}: image limit reached")
                continue
            try:
                img = load_image_bytes(data)
                img = _resize_image(img, EPHEMERAL_IMAGE_MAX_SIDE)
                images.append(img)
                sources.append(file.filename or "image")
            except HTTPException as e:
                skipped.append(f"{file.filename or 'unknown'}: {e.detail}")
            continue

        try:
            file_texts = load_file_bytes(file.filename or "", data)
        except HTTPException as e:
            skipped.append(f"{file.filename or 'unknown'}: {e.detail}")
            continue
        except Exception as e:
            skipped.append(f"{file.filename or 'unknown'}: parse error {e}")
            continue

        if not file_texts:
            skipped.append(f"{file.filename or 'unknown'}: no text")
            continue
        raw_texts.append(f"[File: {file.filename}]")
        raw_texts.extend(file_texts)
        sources.append(file.filename or "file")

    chunks: List[str] = []
    context = ""
    if raw_texts:
        chunks = chunk_texts(raw_texts, max_chars=EPHEMERAL_CHUNK_CHARS)
        if chunks:
            context = _build_context_from_chunks(chunks, max_context_chars=EPHEMERAL_CONTEXT_CHARS)

    if not context and not images:
        raise HTTPException(status_code=400, detail="No valid text or images parsed from files")

    llm = get_base_llm()
    answer = ""
    if images:
        _LOG.info("ephemeral multi vlm: images=%s context=%s", len(images), bool(context))
        print(f"[ephemeral_vlm_multi] start images={len(images)} context={bool(context)}")
        if context:
            system_prompt = (
                "你是多模态助手，请结合文本上下文与图像作答。\n"
                "输出要求：中文、要点列表、只陈述事实、不编造；文本证据引用 [D1]。\n"
            )
            user_prompt = f"[上下文]\n{context}\n\n[用户问题]\n{query}\n\n请作答："
        else:
            system_prompt = "你是多模态助手，仅依据图像作答。输出要求：中文、简洁、要点列表。"
            user_prompt = query
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        answer = await _llm_generate(
            llm,
            messages,
            images=images,
            max_new_tokens=800,
            temperature=0.4,
            top_p=0.8,
        )
        if not answer.strip() and context:
            answer = await _llm_generate_from_text(
                llm,
                f"User question: {query}\nAnswer using the context above.",
                max_new_tokens=400,
                temperature=0.5,
            )
        print(f"[ephemeral_vlm_multi] done chars={len(answer or '')}")
    else:
        prompt = (
            "你是严格回答助手，只能依据给定上下文作答。\n"
            "输出要求：中文、要点列表、只陈述事实、不编造；引用证据块编号如 [D1]。\n\n"
            f"[上下文]\n{context}\n\n"
            f"[用户问题]\n{query}\n\n"
            "请给出回答："
        )
        answer = await _llm_generate_from_text(llm, prompt, max_new_tokens=800, temperature=0.5)
        if not answer.strip():
            answer = await _llm_generate_from_text(
                llm,
                f"User question: {query}\nUse the above context to answer; avoid empty output.",
                max_new_tokens=256,
                temperature=0.5,
            )

    try:
        log_message(
            session_id=session_id,
            user_id=user_id,
            role="user",
            content=query,
            message_type="file",
            file_path=";".join(sources),
        )
        log_message(
            session_id=session_id,
            user_id=user_id,
            role="assistant",
            content=answer,
            message_type="text",
            ref_doc_ids=None,
            meta={"mode": "multi", "chunks": len(chunks), "images": len(images)},
        )
    except Exception:
        pass

    return {
        "answer": answer,
        "chunks": len(chunks),
        "sources": sources,
        "images": len(images),
        "skipped": skipped,
        "mode": "multi",
    }


@app.get("/health")
def health():
    """基础健康检查。"""
    return {"status": "ok"}


@app.get("/healthz")
def healthz():
    """详细健康检查（含版本与 PID）。"""
    return {"app": APP_ID, "ok": True, "pid": os.getpid(), "version": APP_VERSION}
@app.get("/api/threads")
def api_threads(limit: int = 50, offset: int = 0):
    """List checkpoint threads."""
    return {"threads": list_threads(limit=limit, offset=offset), "limit": limit, "offset": offset}

@app.get("/api/threads/{thread_id}/checkpoints")
def api_thread_checkpoints(
    thread_id: str,
    limit: int = 20,
    before_id: str | None = None,
    checkpoint_ns: str = "",
):
    """List checkpoints for a thread."""
    tid = (thread_id or "").strip()
    if not tid:
        raise HTTPException(status_code=400, detail="missing_thread_id")
    checkpoints = list_checkpoints(tid, checkpoint_ns=checkpoint_ns, limit=limit, before_id=before_id)
    return {"thread_id": tid, "checkpoints": checkpoints, "limit": limit}

@app.get("/api/threads/{thread_id}/state")
def api_thread_state(
    thread_id: str,
    checkpoint_id: str | None = None,
    checkpoint_ns: str = "",
):
    """Get checkpoint state for a thread."""
    tid = (thread_id or "").strip()
    if not tid:
        raise HTTPException(status_code=400, detail="missing_thread_id")
    payload = get_checkpoint_state(tid, checkpoint_id=checkpoint_id, checkpoint_ns=checkpoint_ns)
    if not payload:
        raise HTTPException(status_code=404, detail="checkpoint_not_found")
    checkpoint = payload.get("checkpoint") or {}
    state = _jsonify_state_value(checkpoint.get("channel_values") or {})
    return {
        "thread_id": tid,
        "checkpoint_id": payload.get("checkpoint_id"),
        "parent_checkpoint_id": payload.get("parent_checkpoint_id"),
        "metadata": payload.get("metadata") or {},
        "state": state,
    }




@app.post("/api/threads/{thread_id}/replay")
async def api_thread_replay(
    thread_id: str,
    checkpoint_id: str | None = None,
    checkpoint_ns: str = "",
):
    """Replay from a checkpoint and return the final answer."""
    tid = (thread_id or "").strip()
    if not tid:
        raise HTTPException(status_code=400, detail="missing_thread_id")
    payload = get_checkpoint_state(tid, checkpoint_id=checkpoint_id, checkpoint_ns=checkpoint_ns)
    if not payload:
        raise HTTPException(status_code=404, detail="checkpoint_not_found")
    checkpoint = payload.get("checkpoint") or {}
    state = dict(checkpoint.get("channel_values") or {})
    config = {"configurable": {"thread_id": tid, "user_id": state.get("user_id")}}
    result = await run_in_threadpool(_invoke_graph_with_budget, state, config, None)
    return {
        "thread_id": tid,
        "checkpoint_id": payload.get("checkpoint_id"),
        "answer": (result.get("final_answer") or "").strip(),
        "router_decision": result.get("router_decision"),
    }
@app.get("/")
async def index():
    """返回主页面。"""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return FileResponse(index_file)


@app.get("/favicon.ico")
async def favicon():
    """返回站点图标。"""
    icon = STATIC_DIR / "favicon.ico"
    if icon.exists():
        return FileResponse(icon)
    return Response(status_code=204)


# 测试 UI 的静态资源
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR, html=True), name="static")


# --------- Kuzu 图接口 ---------
@app.get("/api/graph")
def graph_data(user_id: str = "小智", limit: int = GRAPH_MAX_MEM):
    """获取 Kuzu 记忆图谱数据。"""
    try:
        store = _get_kuzu_store(read_only=True)
        return _build_graph_data(user_id=user_id, limit=limit, store=store)
    except HTTPException:
        raise
    except Exception as e:
        import traceback

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Failed to load graph: {type(e).__name__}: {e}")


@app.get("/api/profile_summary")
def profile_summary(user_id: str = "小智", limit: int = 120):
    """扫描 Kuzu 记忆并生成用户画像提示词。"""
    try:
        store = _get_kuzu_store(read_only=True)
        evidence = _build_profile_evidence(store, user_id=user_id, limit=limit)
        if not (evidence.get("assertions") or evidence.get("events") or evidence.get("relations") or evidence.get("entities")):
            return {"user_id": evidence.get("user_id") or user_id, "summary": "暂无可用记忆用于画像总结。", "stats": {"items": 0}}
        prompt = _summarize_profile_prompt(evidence)
        llm = get_base_llm()
        summary = llm.generate_from_text(
            prompt,
            task="profile_summary",
            caller="profile_summary",
            queue_timeout=30,
            priority="foreground",
        )
        summary = (summary or "").strip()
        if not summary:
            stats = {
                "assertions": len(evidence.get("assertions") or []),
                "events": len(evidence.get("events") or []),
                "relations": len(evidence.get("relations") or []),
                "entities": len(evidence.get("entities") or []),
            }
            return {
                "user_id": evidence.get("user_id") or user_id,
                "summary": "画像生成繁忙，稍后自动重试。",
                "status": "busy",
                "retry_after": 12,
                "stats": stats,
            }
        stats = {
            "assertions": len(evidence.get("assertions") or []),
            "events": len(evidence.get("events") or []),
            "relations": len(evidence.get("relations") or []),
            "entities": len(evidence.get("entities") or []),
        }
        return {"user_id": evidence.get("user_id") or user_id, "summary": summary, "status": "ok", "stats": stats}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"profile summary failed: {type(e).__name__}: {e}")


@app.post("/api/graph/memory")
def create_graph_memory(body: GraphMemoryCreate):
    """通过 API 创建记忆事件。"""
    _ensure_kuzu_available()
    summary = (body.text or "").strip()
    if not summary:
        raise HTTPException(status_code=400, detail="text is required")
    uid = _normalize_user_id(body.user_id)
    event_type = (body.memory_type or "note").strip() or "note"
    privacy_level = _normalize_privacy_level(body.sensitivity)
    importance = float(body.importance or 0.5)
    ts = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    snippet = summary if len(summary) <= 200 else summary[:197] + "..."

    try:
        store = _get_kuzu_store()
        store.upsert_user(uid, privacy_level=privacy_level)
        user_entity_id = store.upsert_entity(
            name=uid,
            entity_type="person",
            canonical_key=f"user:{uid}",
            description="user_self",
            privacy_level=privacy_level,
        )
        store.link_owns_entity(uid, user_entity_id)

        source_id = f"src-{uuid.uuid4().hex[:12]}"
        store.upsert_source(
            source_id,
            ts=ts,
            source_type="graph_ui",
            snippet=snippet,
            session_id="graph_ui",
            hash_value="",
            privacy_level=privacy_level,
        )
        span_id = f"sp-{uuid.uuid4().hex[:12]}"
        store.upsert_evidence_span(span_id, start_offset=0, end_offset=len(snippet), quote_snippet=snippet, strength=1.0)
        store.link_span_source(span_id, source_id)

        event_id = store.upsert_event(
            summary,
            start_ts=ts,
            event_type=event_type,
            importance=importance,
            status="active",
            privacy_level=privacy_level,
        )
        store.link_owns_event(uid, event_id)
        store.link_event_evidence(event_id, source_id)
        store.link_event_involves(event_id, user_entity_id, role="owner")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to write event: {e}")

    return {"id": event_id, "status": "ok"}


@app.put("/api/graph/memory/{mem_id}")
def update_graph_memory(mem_id: str, body: GraphMemoryUpdate):
    """更新指定记忆事件。"""
    _ensure_kuzu_available()
    store = _get_kuzu_store()
    rows = store._run(
        """
        MATCH (e:events {event_id:$p0})
        RETURN e.summary, e.event_type, e.importance, e.privacy_level
        """,
        (mem_id,),
    ).get_all()
    if not rows:
        raise HTTPException(status_code=404, detail="event not found")

    summary, event_type, importance, privacy_level = rows[0]

    if body.text is None:
        new_summary = summary or ""
    else:
        new_summary = (body.text or "").strip() or (summary or "")
    if body.memory_type is None:
        new_event_type = event_type or "note"
    else:
        new_event_type = (body.memory_type or "note").strip() or "note"
    if body.importance is None:
        new_importance = float(importance or 0.0)
    else:
        new_importance = float(body.importance)
    if body.sensitivity is None:
        new_privacy = privacy_level or "normal"
    else:
        new_privacy = _normalize_privacy_level(body.sensitivity)

    store._run(
        """
        MATCH (e:events {event_id:$p0})
        SET e.summary=$p1, e.event_type=$p2, e.importance=$p3, e.privacy_level=$p4
        """,
        (mem_id, new_summary, new_event_type, new_importance, new_privacy),
    )

    return {"id": mem_id, "status": "ok"}


@app.delete("/api/graph/memory/{mem_id}")
def delete_graph_memory(mem_id: str):
    """软删除记忆事件（标记为 forgotten）。"""
    _ensure_kuzu_available()
    store = _get_kuzu_store()
    rows = store._run(
        """
        MATCH (e:events {event_id:$p0})
        RETURN e.event_id
        """,
        (mem_id,),
    ).get_all()
    if not rows:
        raise HTTPException(status_code=404, detail="event not found")
    store._run(
        """
        MATCH (e:events {event_id:$p0})
        SET e.status='forgotten'
        """,
        (mem_id,),
    )
    return {"id": mem_id, "status": "forgotten"}





@app.get("/graph")
def graph_page():
    """返回记忆图谱页面。"""
    graph_file = STATIC_DIR / "graph.html"
    if not graph_file.exists():
        raise HTTPException(status_code=404, detail="graph UI not found")
    return FileResponse(graph_file)


@app.get("/api/lance_graph")
def lance_graph(user_id: str = "小智", limit: int = LANCE_GRAPH_MAX_DOCS):
    """获取文件图谱数据（LanceDB）。"""
    try:
        return _build_lance_graph_data(user_id=user_id, limit=limit)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load lance graph: {e}")


@app.get("/lance_graph")
def lance_graph_page():
    """返回文件图谱页面。"""
    graph_file = STATIC_DIR / "lance_graph.html"
    if not graph_file.exists():
        raise HTTPException(status_code=404, detail="lance graph UI not found")
    return FileResponse(graph_file)


@app.post("/gateway/chat", response_model=ChatResponse)
async def gateway_chat(body: ChatRequest):
    """Gateway wrapper for /chat."""
    return await chat(body)


@app.post("/gateway/chat_multi", response_model=GatewayChatBatchResponse)
async def gateway_chat_multi(body: GatewayChatBatchRequest):
    """Gateway batch chat for multiple queries."""
    if not body.queries:
        raise HTTPException(status_code=400, detail="queries is empty")
    base_thread = body.thread_id or _next_session_id()
    results: List[ChatResponse] = []
    for idx, q in enumerate(body.queries):
        thread_id = base_thread if not body.per_query_thread else f"{base_thread}-{idx + 1}"
        req = ChatRequest(
            query=q,
            messages=[],
            user_id=body.user_id,
            thread_id=thread_id,
            mode=body.mode,
            intent=body.intent,
            deep_think=body.deep_think,
            disable_memory_write=body.disable_memory_write,
        )
        results.append(await chat(req))
    return GatewayChatBatchResponse(thread_id=base_thread, results=results)


@app.post("/gateway/upload_batch")
async def gateway_upload_batch(
    files: List[UploadFile] = File(...),
    user_id: str | None = Form(None),
    thread_id: str | None = Form(None),
):
    """Gateway batch upload wrapper."""
    if not files:
        raise HTTPException(status_code=400, detail="files is empty")
    results = []
    for f in files:
        results.append(await upload_file(f, user_id=user_id, thread_id=thread_id))
    return {"status": "ok", "results": results}


@app.get("/gateway/onboard/status", response_model=OnboardStatusResponse)
def gateway_onboard_status():
    cfg, cfg_path = load_app_config(PROJECT_ROOT)
    mem_root = get_memory_proc_root(PROJECT_ROOT)
    creds = load_credentials(PROJECT_ROOT)
    return OnboardStatusResponse(
        app_root=str(PROJECT_ROOT),
        config_path=str(cfg_path) if cfg_path else None,
        memory_dataprocess_root=str(mem_root),
        memory_dataprocess_exists=mem_root.exists(),
        credentials_path=str(get_credentials_path(PROJECT_ROOT)),
        credentials_set=bool(creds),
        ports=cfg.get("ports") or {},
        models=cfg.get("models") or {},
        paths=cfg.get("paths") or {},
    )


@app.post("/gateway/onboard/apply")
def gateway_onboard_apply(body: OnboardApplyRequest):
    cfg, cfg_path = load_app_config(PROJECT_ROOT)
    updates: dict = {}
    if body.memory_dataprocess_root:
        updates["memory_dataprocess_root"] = body.memory_dataprocess_root
    if body.paths:
        updates["paths"] = body.paths
    if body.ports:
        updates["ports"] = body.ports
    if body.models:
        updates["models"] = body.models
    merged = merge_config(cfg, updates)
    cfg_written = save_app_config(merged, cfg_path)
    if body.credentials:
        merge_credentials(body.credentials, app_root=PROJECT_ROOT)
    try:
        apply_env_defaults(PROJECT_ROOT)
    except Exception:
        pass
    return {"status": "ok", "config_path": str(cfg_written)}


@app.get("/gateway/credentials")
def gateway_credentials():
    data = load_credentials(PROJECT_ROOT)
    masked = {k: bool(v) for k, v in data.items()}
    return {"path": str(get_credentials_path(PROJECT_ROOT)), "keys": masked}


@app.post("/gateway/credentials")
def gateway_credentials_update(body: CredentialsUpdateRequest):
    merge_credentials(body.credentials, app_root=PROJECT_ROOT)
    try:
        apply_env_defaults(PROJECT_ROOT)
    except Exception:
        pass
    return {"status": "ok"}
