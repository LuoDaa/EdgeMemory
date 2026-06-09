from __future__ import annotations



"""
上传/解析 worker：监控 artifacts/jobs/pending，将任务移入 processing，处理完成后写入 done/failed。

用法：
    python src/workers/ingest_worker.py          # 持续轮询
    python src/workers/ingest_worker.py --once   # 只处理一次 pending 任务
"""



import argparse

import datetime

import io

import json

import os

import sys

import time

import uuid

import zipfile

import xml.etree.ElementTree as ET

from pathlib import Path

from typing import List, Optional

from difflib import SequenceMatcher

import re

import socket
from urllib.parse import urlparse



from langchain_core.messages import HumanMessage, SystemMessage



try:

    from src.utils.app_paths import get_app_root, get_src_root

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

PROJECT_ROOT = get_app_root()

SRC_ROOT = get_src_root(PROJECT_ROOT)

for p in (PROJECT_ROOT, SRC_ROOT):

    if str(p) not in sys.path:

        sys.path.append(str(p))



import pandas as pd

from docx import Document as DocxDocument

from pypdf import PdfReader

from PIL import Image

import requests

from src.llm.local_llm import get_base_llm

from src.rag.retriever import Retriever

from src.memory.kuzu_contract import DEFAULT_PRIVACY_LEVEL

from src.utils.resource_guard import load_settings, resources_ok
from src.utils.subprocess_utils import popen_hidden



JOB_ROOT = PROJECT_ROOT / "artifacts" / "jobs"

JOB_PENDING = JOB_ROOT / "pending"

JOB_PROCESSING = JOB_ROOT / "processing"

JOB_DONE = JOB_ROOT / "done"

JOB_FAILED = JOB_ROOT / "failed"

for d in [JOB_PENDING, JOB_PROCESSING, JOB_DONE, JOB_FAILED]:

    d.mkdir(parents=True, exist_ok=True)



EMBED_RETRY_MAX = int(os.getenv("EMBED_RETRY_MAX", "3"))

EMBED_RETRY_DELAY = int(os.getenv("EMBED_RETRY_DELAY", "30"))

INGEST_WRITE_UPLOAD_EVENT = os.getenv("INGEST_WRITE_UPLOAD_EVENT", "true").lower() in {"1", "true", "yes", "on"}

EMB_PREFLIGHT_TIMEOUT = int(os.getenv("INGEST_EMB_PREFLIGHT_TIMEOUT", "60"))

EMB_PREFLIGHT_INTERVAL = float(os.getenv("INGEST_EMB_PREFLIGHT_INTERVAL", "2.0"))

EMB_ENDPOINT = os.getenv("LLAMA_EMB_ENDPOINT", "http://127.0.0.1:8081/v1").rstrip("/")

EMB_MODEL = os.getenv("LLAMA_EMB_MODEL", "bge-small-zh-v1.5")

EMB_PREFLIGHT_PER_JOB = os.getenv("INGEST_EMB_PREFLIGHT_PER_JOB", "true").lower() in {"1", "true", "yes", "on"}
INGEST_EMB_AUTOSTART = os.getenv("INGEST_EMB_AUTOSTART", "true").lower() in {"1", "true", "yes", "on"}

INGEST_IMAGE_VLM = os.getenv("INGEST_IMAGE_VLM", "true").lower() in {"1", "true", "yes", "on"}

INGEST_IMAGE_VLM_MAX_SIDE = int(os.getenv("INGEST_IMAGE_VLM_MAX_SIDE", "1024") or 1024)

INGEST_SHORT_DOC_MAX_CHARS = int(os.getenv("INGEST_SHORT_DOC_MAX_CHARS", "500") or 500)
INGEST_CHUNK_MAX_CHARS = int(os.getenv("INGEST_CHUNK_MAX_CHARS", "400") or 400)
INGEST_CHUNK_OVERLAP = int(os.getenv("INGEST_CHUNK_OVERLAP", "30") or 30)
INGEST_SUMMARY_ONLY_IF_LONG = os.getenv("INGEST_SUMMARY_ONLY_IF_LONG", "true").lower() in {"1", "true", "yes", "on"}

LANCE_UPDATE_MODE = os.getenv("LANCE_UPDATE_MODE", "exact").strip().lower()

LANCE_UPDATE_FUZZY_THRESHOLD = float(os.getenv("LANCE_UPDATE_FUZZY_THRESHOLD", "0.9") or 0.9)





def _wait_embeddings_ready(endpoint: str, model: str, timeout_s: int) -> bool:

    if not endpoint:

        return False

    deadline = time.time() + max(5, int(timeout_s))

    payload = {"model": model, "input": ["ping"]}

    last_err = ""

    while time.time() < deadline:

        try:

            resp = requests.post(f"{endpoint.rstrip('/')}/embeddings", json=payload, timeout=6)

            if resp.ok:

                data = resp.json()

                if isinstance(data, dict) and data.get("data"):

                    return True

                if isinstance(data, list) and data:
                    first = data[0]
                    if isinstance(first, dict) and first.get("embedding") is not None:
                        return True
                    if isinstance(first, list):
                        return True

            last_err = (resp.text or "")[:200]

        except Exception as exc:

            last_err = str(exc)[:200]

        if last_err:

            print(f"[ingest_worker] embedding preflight not ready: {last_err}")

        time.sleep(max(0.5, EMB_PREFLIGHT_INTERVAL))

    return False







def _parse_endpoint(endpoint: str) -> tuple[str, int, str]:

    raw = (endpoint or "").strip()

    if not raw:

        return "127.0.0.1", 8081, ""

    parsed = urlparse(raw if "://" in raw else f"http://{raw}")

    host = parsed.hostname or "127.0.0.1"

    port = int(parsed.port or 8081)

    base = f"{parsed.scheme or 'http'}://{host}:{port}"

    return host, port, base



def _port_open(host: str, port: int, timeout_s: float = 0.5) -> bool:

    try:

        with socket.create_connection((host, port), timeout=timeout_s):

            return True

    except Exception:

        return False



def _resolve_llama_exe() -> Optional[Path]:

    app_root = PROJECT_ROOT

    candidates = [

        app_root / "llama-server.exe",

        app_root / "llama-server",

        app_root / "_internal" / "llama-server.exe",

        app_root / "_internal" / "llama-server",

        app_root / "_internal" / "llama-b7342-bin-win-cuda-12.4-x64" / "llama-server.exe",

    ]

    for cand in candidates:

        try:

            if cand.exists():

                return cand

        except Exception:

            continue

    try:

        for p in (app_root / "_internal").rglob("llama-server.exe"):

            return p

    except Exception:

        pass

    return None



def _resolve_emb_model_path() -> Optional[Path]:

    env_path = os.getenv("LLAMA_EMB_MODEL_PATH", "").strip() or os.getenv("EMB_MODEL_PATH", "").strip()

    if env_path:

        p = Path(env_path)

        if p.exists():

            return p

    app_root = PROJECT_ROOT

    candidates = [

        app_root / "models" / "bge-small-zh-v1.5-gguf" / "bge-small-zh-v1.5-q4_k_m.gguf",

        app_root / "_internal" / "models" / "bge-small-zh-v1.5-gguf" / "bge-small-zh-v1.5-q4_k_m.gguf",

    ]

    for cand in candidates:

        try:

            if cand.exists():

                return cand

        except Exception:

            continue

    return None



def _start_embeddings_server() -> bool:

    host, port, base = _parse_endpoint(EMB_ENDPOINT)

    if _port_open(host, port):

        return True

    llama_exe = _resolve_llama_exe()

    model_path = _resolve_emb_model_path()

    if not llama_exe or not model_path:

        print("[ingest_worker] embedding autostart skipped: missing llama-server or model path")

        return False

    emb_ctx = os.getenv("EMB_SERVER_CTX", os.getenv("EMB_CTX", "512")).strip() or "512"

    emb_threads = os.getenv("EMB_THREADS", "8").strip() or "8"

    emb_batch = os.getenv("EMB_SERVER_BATCH_SIZE", "2048").strip() or "2048"

    emb_ubatch = os.getenv("EMB_SERVER_UBATCH_SIZE", "512").strip() or "512"

    emb_pooling = os.getenv("EMB_POOLING", "mean").strip() or "mean"

    cmd = [

        str(llama_exe),

        "-m",

        str(model_path),

        "--host",

        host,

        "--port",

        str(port),

        "--alias",

        EMB_MODEL,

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

    try:

        popen_hidden(cmd, cwd=str(llama_exe.parent))

        time.sleep(0.5)

    except Exception as exc:

        print(f"[ingest_worker] embedding autostart failed: {exc}")

        return False

    return _wait_embeddings_ready(base, EMB_MODEL, EMB_PREFLIGHT_TIMEOUT)



def _ensure_embeddings_ready(endpoint: str, model: str, timeout_s: int) -> bool:

    if _wait_embeddings_ready(endpoint, model, timeout_s):

        return True

    if not INGEST_EMB_AUTOSTART:

        return False

    return _start_embeddings_server()



def chunk_texts(raw_texts: List[str], max_chars: int = 500, overlap: int = 80) -> List[str]:

    """

    递归字符切片 + 10~15% 重叠，提升端侧检索命中精度。

    """

    chunks: List[str] = []

    for text in raw_texts:

        t = (text or "").strip()

        if not t:

            continue

        start = 0

        n = len(t)

        step = max_chars - overlap if max_chars > overlap else max_chars

        while start < n:

            end = min(n, start + max_chars)

            chunk = t[start:end]

            if chunk.strip():

                chunks.append(chunk.strip())

            if end == n:

                break

            start += step

    return chunks





def _extract_json(text: str) -> dict:

    raw = (text or "").strip()

    if not raw:

        return {}

    if raw.startswith("```"):

        parts = raw.split("```")

        if len(parts) >= 3:

            raw = "\n".join(parts[1:-1]).strip()

    try:

        parsed = json.loads(raw)

        return parsed if isinstance(parsed, dict) else {}

    except Exception:

        pass

    for start in range(len(raw)):

        head = raw[start]

        if head not in "{[":

            continue

        close = "}" if head == "{" else "]"

        depth = 0

        in_str = False

        escape = False

        for i in range(start, len(raw)):

            ch = raw[i]

            if in_str:

                if escape:

                    escape = False

                elif ch == "\\":

                    escape = True

                elif ch == '"':

                    in_str = False

                continue

            if ch == '"':

                in_str = True

                continue

            if ch == head:

                depth += 1

            elif ch == close:

                depth -= 1

                if depth == 0:

                    candidate = raw[start : i + 1]

                    try:

                        parsed = json.loads(candidate)

                        return parsed if isinstance(parsed, dict) else {}

                    except Exception:

                        break

    return {}





def _infer_file_kind(source_type: str, file_name: str) -> tuple[str, str]:

    ext = (source_type or Path(file_name or "").suffix.lower().lstrip(".")).lower()

    if ext in {"ppt", "pptx"}:

        return "ppt", "PPT"

    if ext in {"doc", "docx"}:

        return "word", "WORD"

    if ext in {"xls", "xlsx", "csv"}:

        return "sheet", "表格"

    if ext in {"jpg", "jpeg", "png", "webp", "bmp"}:

        return "image", "图片"

    if ext in {"pdf"}:

        return "pdf", "PDF"

    if ext in {"txt"}:

        return "text", "文本"

    return "other", "其他"





def _normalize_privacy_level(value: Optional[str]) -> str:

    val = (value or "").strip().lower()

    if val in {"public", "normal", "sensitive", "secret"}:

        if os.getenv("EDGE_AGENT_PRIVACY_FORCE_NORMAL", "true").strip().lower() in {"1", "true", "yes", "on"}:
            if val in {"sensitive", "secret"}:
                return "normal"
        return val

    return DEFAULT_PRIVACY_LEVEL





def _normalize_ts(value: Optional[str]) -> str:

    raw = (value or "").strip()

    if not raw:

        return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    try:

        dt = datetime.datetime.fromisoformat(raw.replace("Z", "+00:00"))

    except Exception:

        try:

            dt = datetime.datetime.strptime(raw, "%Y-%m-%d %H:%M:%S")

        except Exception:

            return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    if dt.tzinfo is None:

        dt = dt.replace(tzinfo=datetime.timezone.utc)

    dt = dt.astimezone(datetime.timezone.utc)

    return dt.strftime("%Y-%m-%d %H:%M:%S")





def parse_docx(file_bytes: bytes) -> List[str]:

    doc = DocxDocument(io.BytesIO(file_bytes))

    return [p.text for p in doc.paragraphs if p.text and p.text.strip()]





def parse_pdf(file_bytes: bytes) -> List[str]:

    reader = PdfReader(io.BytesIO(file_bytes))

    texts: List[str] = []

    for page in reader.pages:

        content = page.extract_text() or ""

        if content.strip():

            texts.append(content)

    return texts





def parse_txt(file_bytes: bytes) -> List[str]:

    return [file_bytes.decode("utf-8", errors="ignore")]





def parse_csv(file_bytes: bytes) -> List[str]:

    df = pd.read_csv(io.BytesIO(file_bytes))

    return [df.to_csv(index=False)]





def parse_excel(file_bytes: bytes) -> List[str]:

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





def _resize_image(img: Image.Image, max_side: int) -> Image.Image:

    if not max_side or max(img.size) <= max_side:

        return img

    scale = max_side / max(img.size)

    new_size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))

    try:

        resample = Image.Resampling.LANCZOS

    except AttributeError:

        resample = Image.LANCZOS

    return img.resize(new_size, resample=resample)





def parse_image_with_vlm(file_bytes: bytes, file_name: str) -> List[str]:

    if not INGEST_IMAGE_VLM:

        print("[ingest_worker] image vlm forced on (env disabled)")

    try:

        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")

        img = _resize_image(img, INGEST_IMAGE_VLM_MAX_SIDE)

        llm = get_base_llm()

        prompt = (
            "你是视觉助手。请用中文简要描述图片内容，列出关键信息（人物/物体/场景/动作）。\n"
            "如果包含文字，请尽量识别文字并原样输出；如果文字不清楚，也要描述画面，不要只回答“无法识别”。"
        )

        answer = llm.generate(

            [SystemMessage(content=prompt), HumanMessage(content="请解析这张图片。")],

            task="chat",

            images=[img],

            caller="ingest_image_vlm",

            queue_timeout=20,

            priority="background",

        )

        if (answer or "").strip():

            print(f"[ingest_worker] image vlm ok file={file_name or '-'} chars={len(answer.strip())}")

            return [answer.strip()]

        print(f"[ingest_worker] image vlm empty file={file_name or '-'}")

        retry = llm.generate(

            [SystemMessage(content=prompt), HumanMessage(content="请尽量描述图片内容并提取可见文字。" )],

            task="chat",

            images=[img],

            caller="ingest_image_vlm_retry",

            queue_timeout=30,

            priority="foreground",

        )

        if (retry or "").strip():

            print(f"[ingest_worker] image vlm retry ok file={file_name or '-'} chars={len(retry.strip())}")

            return [retry.strip()]

    except Exception as e:

        print(f"[ingest_worker] image vlm failed file={file_name or '-'} err={e}")

    return []





def parse_image(file_bytes: bytes, file_name: str) -> List[str]:

    """基础图片解析：不做 OCR，仅记录尺寸/模式，作为占位文本入库。"""

    try:

        vlm_texts = parse_image_with_vlm(file_bytes, file_name)

        if vlm_texts:

            return vlm_texts

        img = Image.open(io.BytesIO(file_bytes))

        w, h = img.size

        mode = img.mode

        return [f"[IMAGE] {file_name or ''} 尺寸 {w}x{h} 模式 {mode}。图片内容未识别，已记录元信息。"]

    except Exception as e:

        raise ValueError(f"无法读取图片: {e}")





def _normalize_source_name(name: str) -> str:

    base = Path(name or "").stem

    if not base:

        return ""

    return re.sub(r"[^\w\d]+", "", base.lower())





def _parse_iso_dt(ts: str) -> Optional[datetime.datetime]:

    s = (ts or "").strip()

    if not s:

        return None

    s = s.replace("Z", "+00:00")

    if " " in s and "T" not in s:

        s = s.replace(" ", "T", 1)

    try:

        dt = datetime.datetime.fromisoformat(s)

    except Exception:

        return None

    if dt.tzinfo is None:

        dt = dt.replace(tzinfo=datetime.timezone.utc)

    return dt.astimezone(datetime.timezone.utc)





def _is_retry_ready(job: dict) -> bool:

    next_at = job.get("next_embed_at") or job.get("next_run_at") or ""

    if not next_at:

        return True

    dt = _parse_iso_dt(str(next_at))

    if dt is None:

        return True

    now = datetime.datetime.now(datetime.timezone.utc)

    return now >= dt





def _embed_attempts_exceeded(job: dict) -> bool:

    max_attempts = int(job.get("embed_max_attempts") or EMBED_RETRY_MAX)

    attempts = int(job.get("embed_attempts") or 0)

    return max_attempts > 0 and attempts >= max_attempts





def _schedule_embed_retry(job: dict, reason: str = "", *, count_attempt: bool = True) -> dict:

    attempts = int(job.get("embed_attempts") or 0)

    if count_attempt:

        attempts += 1

        job["embed_attempts"] = attempts

    if "embed_max_attempts" not in job:

        job["embed_max_attempts"] = EMBED_RETRY_MAX

    job["needs_embed"] = True

    job["status"] = "needs_embed"

    if reason:

        job["embed_error"] = reason

    if EMBED_RETRY_DELAY > 0:

        next_at = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=EMBED_RETRY_DELAY)

        job["next_embed_at"] = next_at.isoformat()

    else:

        job.pop("next_embed_at", None)

    return job





def _prune_old_versions(retriever: Retriever, source_label: str, created_at: str) -> None:

    if not source_label:

        return

    if LANCE_UPDATE_MODE in {"off", "keep", "keep_all", "none"}:

        return

    target = _normalize_source_name(source_label)

    if not target:

        return

    new_dt = _parse_iso_dt(created_at)

    if new_dt is None:

        return

    rows = retriever.store.list_rows(columns=["doc_id", "source", "created_at"])

    if not rows:

        return

    stale_doc_ids = set()

    for row in rows:

        row_source = str(row.get("source") or "")

        if not row_source:

            continue

        row_norm = _normalize_source_name(row_source)

        if not row_norm:

            continue

        if LANCE_UPDATE_MODE in {"fuzzy", "similar"}:

            if SequenceMatcher(None, target, row_norm).ratio() < LANCE_UPDATE_FUZZY_THRESHOLD:

                continue

        elif row_norm != target:

            continue

        row_dt = _parse_iso_dt(str(row.get("created_at") or ""))

        if row_dt is not None and row_dt >= new_dt:

            continue

        doc_id = row.get("doc_id")

        if doc_id:

            stale_doc_ids.add(doc_id)

    for stale_id in stale_doc_ids:

        retriever.store.delete_by_doc_id(str(stale_id))





def load_file_bytes(file_name: str, data: bytes) -> List[str]:

    ext = Path(file_name or "").suffix.lower()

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

    if ext in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:

        return parse_image(data, file_name)

    raise ValueError(f"Unsupported file type {ext or 'unknown'}")





def gen_summary_and_keywords(full_text: str, title: str) -> tuple[str, str]:

    """调用 LLM 生成不超过 80 字摘要与 3-6 个关键词（逗号分隔），失败返回空串。"""

    try:

        llm = get_base_llm()

        prompt_sum = f"请用不超过80字总结以下文本的核心内容：\n\n{full_text[:4000]}"

        summary = llm.generate_from_text(

            prompt_sum,

            priority="background",

            task="summarize",

            caller="ingest_worker",

        ) or ""

        prompt_kw = f"请为以下文本提取3-6个中文关键词，用逗号分隔：\n\n{full_text[:4000]}"

        keywords = llm.generate_from_text(

            prompt_kw,

            priority="background",

            task="summarize",

            caller="ingest_worker",

        ) or ""

        return summary.strip(), keywords.strip()

    except Exception as e:

        print(f"[ingest_worker] LLM summary/keywords failed: {e}")

        return "", ""



 

def gen_category(full_text: str, title: str, *, file_kind: str, source_type: str) -> tuple[str, List[str]]:

    """
    调用 LLM 生成中文分类与主题词，不做硬性枚举。
    """

    try:

        llm = get_base_llm()

        
        prompt = (
            "你是文件分类助手，请基于标题与内容给出【中文分类】与【主题词】。\n"
            "输出 JSON：{\"category\":\"<2-8字>\",\"topics\":[\"词1\",\"词2\",...]}\n"
            "要求：\n"
            "1) category 用简短中文概括，例如：技术报告/会议纪要/方案/合同/简历/教程/图片说明/财务/规划/随记/其他。\n"
            "2) topics 3-8 个词，尽量从正文中抽取。\n"
            "3) 不确定时 category=其他。\n"
            f"文件类型提示：{file_kind}（扩展名:{source_type}）\n"
            f"标题: {title}\n内容: {full_text[:2000]}"
        )
        raw = llm.generate_from_text(

            prompt,

            priority="background",

            task="route",

            caller="ingest_worker",

        ) or ""

        data = _extract_json(raw)

        category = str(data.get("category") or "").strip()

        if not category:

            category = "其他"

        topics_val = data.get("topics") or []

        topics: List[str] = []

        if isinstance(topics_val, list):

            topics = [str(x).strip() for x in topics_val if str(x).strip()]

        elif isinstance(topics_val, str):

            topics = [t.strip() for t in re.split(r"[，,；;\s]+", topics_val) if t.strip()]

        if not topics and raw.strip() and not data:

            topics = [t.strip() for t in re.split(r"[，,；;\s]+", raw) if t.strip()][:6]

        if len(category) > 12:

            category = category[:12]

        topics = topics[:8]

        return category, topics

    except Exception as e:

        print(f"[ingest_worker] LLM category failed: {e}")

        return "其他", []





def process_job(job_path: Path, retriever: Retriever):

    """单个任务处理：解析文档 -> 分块 -> 嵌入 -> 写入向量库。"""

    job = json.loads(job_path.read_text(encoding="utf-8"))

    file_name = job.get("file_name") or ""

    raw_path = Path(job.get("raw_path", ""))

    parse_name = raw_path.name or file_name

    created_at = job.get("created_at") or datetime.datetime.now(datetime.timezone.utc).isoformat()

    title = job.get("title") or Path(file_name).stem

    source_type = job.get("source_type") or Path(parse_name).suffix.lower().lstrip(".") or "unknown"

    file_kind, file_kind_cn = _infer_file_kind(source_type, file_name)



    if not raw_path.exists():

        raise FileNotFoundError(f"raw file not found: {raw_path}")

    data = raw_path.read_bytes()

    raw_texts = load_file_bytes(parse_name, data)

    full_text = "\n".join(raw_texts)

    # 短文档不切块；长文档按字符切块，避免单块过大触发 embedding 500
    short_doc = len(full_text) <= INGEST_SHORT_DOC_MAX_CHARS
    if short_doc:
        chunks = [full_text.strip()] if full_text.strip() else []
    else:
        chunks = chunk_texts([full_text], max_chars=INGEST_CHUNK_MAX_CHARS, overlap=INGEST_CHUNK_OVERLAP)

    if not chunks:

        raise ValueError("no valid text parsed")



    # 摘要、关键词
    summary_text, keywords_text = gen_summary_and_keywords(full_text, title)

    category, topics = gen_category(full_text, title, file_kind=file_kind, source_type=source_type)

    if not summary_text:

        summary_text = chunks[0] if chunks else full_text[:200]

    if not keywords_text:

        keywords_text = title

    topic_text = ";".join(topics) if topics else ""

    tags_parts = [

        f"category:{category}",

        f"file_kind:{file_kind}",

        f"file_kind_cn:{file_kind_cn}",

        f"file_type:{source_type}",

    ]

    if keywords_text:

        tags_parts.append(f"keywords:{keywords_text}")

    if topic_text:

        tags_parts.append(f"topics:{topic_text}")

    tags = ";".join(tags_parts)



    # 在首位放入摘要块，其余为正文（短文档默认不插摘要）
    prefix = f"[{file_kind_cn}/{file_kind}] {title}"
    if INGEST_SUMMARY_ONLY_IF_LONG and short_doc:
        chunks = [f"{prefix}\n{c}" for c in chunks]
    else:
        chunks = [f"{prefix}\n{summary_text}"] + [f"{prefix}\n{c}" for c in chunks]



    source_label = job.get("source_name") or job.get("display_name")

    if not source_label:

        if source_type == "clean_json":

            source_label = title

        else:

            source_label = file_name or title



    doc_id = job.get("doc_id") or job.get("job_id") or str(uuid.uuid4())

    metadatas = []

    for idx in range(len(chunks)):

        metadatas.append(

            {

                "doc_id": doc_id,

                "source": source_label,

                "source_type": source_type,

                "tags": tags,

                "created_at": created_at,

                "title": title,

                "pos": idx,

            }

        )



    try:

        _prune_old_versions(retriever, source_label, created_at)

    except Exception as e:

        print(f"[ingest_worker] prune old versions skipped: {e}")



    if EMB_PREFLIGHT_PER_JOB:

        if not _ensure_embeddings_ready(EMB_ENDPOINT, EMB_MODEL, EMB_PREFLIGHT_TIMEOUT):

            return _schedule_embed_retry(job, reason="embedding_unavailable", count_attempt=True)


    success = retriever.build_index(chunks, metadatas=metadatas)


    if not success:

        job["doc_id"] = doc_id

        job["chunks"] = len(chunks)

        last_err = getattr(retriever, "last_emb_error", None)

        if isinstance(last_err, dict):

            kind = str(last_err.get("kind") or "")

            if kind in {"exception", "server_error", "not_ready"}:

                return _schedule_embed_retry(job, reason=str(last_err.get("reason") or "embedding_unavailable"), count_attempt=True)

        return _schedule_embed_retry(job, reason="embedding_failed", count_attempt=True)

    retriever.save()

    try:

        from src.db.chat_logger import bump_kv_int



        chat_db_path = Path(os.getenv("CHAT_DB_PATH", str(PROJECT_ROOT / "artifacts" / "SQLite" / "chat.db")))

        bump_kv_int("rag_rev", db_path=chat_db_path)

    except Exception:

        pass

    job["doc_id"] = doc_id

    job["chunks"] = len(chunks)

    job["status"] = "done"

    job.pop("needs_embed", None)

    job.pop("next_embed_at", None)

    job.pop("embed_error", None)

    return job





def _write_upload_event(job: dict, retriever: Retriever) -> None:

    if not INGEST_WRITE_UPLOAD_EVENT:

        return

    try:

        from src.memory.kuzu_memory import get_kuzu_store

    except Exception:

        return

    try:

        store = get_kuzu_store(os.getenv("KUZU_PATH", "artifacts/kuzu_memory.db"))

    except Exception:

        return



    doc_id = str(job.get("doc_id") or "").strip()

    if not doc_id:

        return

    title = str(job.get("title") or "") or str(job.get("file_name") or "") or doc_id

    created_at = _normalize_ts(str(job.get("created_at") or "").strip())

    source_type = str(job.get("source_type") or "").strip()

    source_label = str(job.get("source_name") or job.get("display_name") or job.get("source") or "").strip()

    user_id = str(job.get("user_id") or "").strip() or os.getenv("DEFAULT_USER_ID", "小智")

    privacy_level = _normalize_privacy_level(

        str(job.get("privacy_level") or job.get("sensitivity") or "")

    )



    event_id = f"upl-{doc_id}"

    event_summary = f"上传文件《{title}》"

    try:

        emb = retriever._embed_texts([event_summary])

        emb_list = emb[0].tolist() if getattr(emb, "size", 0) else []

    except Exception:

        emb_list = []



    snippet = event_summary

    if source_label:

        snippet = f"{snippet} source:{source_label}"

    snippet = f"{snippet} doc_id:{doc_id}"

    source_id = f"src-upl-{doc_id}"

    span_id = f"sp-upl-{doc_id}"

    try:

        store.upsert_user(user_id, privacy_level=privacy_level)

    except Exception:

        pass

    try:

        store.upsert_source(

            source_id,

            ts=created_at,

            source_type=source_type or "file_upload",

            snippet=snippet,

            session_id=str(job.get("job_id") or doc_id),

            hash_value=doc_id,

            privacy_level=privacy_level,

        )

        store.upsert_evidence_span(

            span_id,

            start_offset=0,

            end_offset=len(snippet),

            quote_snippet=snippet,

            strength=0.9,

        )

        store.link_span_source(span_id, source_id)

    except Exception:

        return



    user_entity_id = ""

    try:

        user_entity_id = store.upsert_entity(

            name=user_id,

            entity_type="person",

            canonical_key=f"user:{user_id}",

            description="user_self",

            privacy_level=privacy_level,

        )

        store.link_owns_entity(user_id, user_entity_id)

    except Exception:

        user_entity_id = ""



    doc_entity_id = ""

    try:

        doc_entity_id = store.upsert_entity(

            name=title,

            entity_type="item",

            canonical_key=f"doc:{doc_id}",

            description=source_label or "",

            privacy_level=privacy_level,

        )

        store.link_owns_entity(user_id, doc_entity_id)

    except Exception:

        doc_entity_id = ""



    try:

        event_id = store.upsert_event(

            event_summary,

            event_id=event_id,

            start_ts=created_at,

            end_ts=None,

            event_type="note",

            importance=0.5,

            status="active",

            privacy_level=privacy_level,

            embedding=emb_list,

        )

        store.link_owns_event(user_id, event_id)

        store.link_event_evidence(event_id, source_id)

        if user_entity_id:

            store.link_event_involves(event_id, user_entity_id, role="owner")

        if doc_entity_id:

            store.link_event_about(event_id, doc_entity_id)

    except Exception:

        return



    # 失效候选缓存，让新上传的资源事件能被即时检索到

    try:

        from src.db.chat_logger import bump_kv_int



        chat_db_path = Path(os.getenv("CHAT_DB_PATH", str(PROJECT_ROOT / "artifacts" / "SQLite" / "chat.db")))

        bump_kv_int("memory_rev", db_path=chat_db_path)

    except Exception:

        pass





def run_ingest(once: bool = True, idle_exit: int = 60, sleep_interval: int = 2):

    """可供代码调用的入口，避免 argparse；参数同 main."""

    retriever = Retriever(index_dir="artifacts/lance_db", emb_priority="foreground")

    if not _ensure_embeddings_ready(EMB_ENDPOINT, EMB_MODEL, EMB_PREFLIGHT_TIMEOUT):

        print("[ingest_worker] embedding preflight failed; waiting before ingest")

    idle_seconds = 0

    resource_cfg = load_settings("INGEST", default_sleep=max(1, sleep_interval))

    last_resource_log = 0.0



    while True:

        if not resources_ok(resource_cfg["cpu_max"], resource_cfg["gpu_max"], resource_cfg["guard"]):

            now = time.time()

            if now - last_resource_log > 30:

                print("[ingest_worker] resources busy, waiting...")

                last_resource_log = now

            time.sleep(resource_cfg["sleep"])

            continue

        pending = list(JOB_PENDING.glob("*.json"))

        if not pending:

            if once:

                break

            time.sleep(sleep_interval)

            idle_seconds += sleep_interval

            if idle_exit and idle_seconds >= idle_exit:

                print(f"[ingest_worker] idle for {idle_seconds}s, auto exit.")

                break

            continue



        handled_any = False

        for job_file in pending:

            job_preview = None

            try:

                job_preview = json.loads(job_file.read_text(encoding="utf-8"))

            except Exception:

                job_preview = None

            if job_preview:

                if not _is_retry_ready(job_preview):

                    continue

                if job_preview.get("needs_embed") and _embed_attempts_exceeded(job_preview):

                    failed_file = JOB_FAILED / job_file.name

                    job_preview["status"] = "failed"

                    job_preview["error"] = job_preview.get("embed_error") or "embedding retry attempts exceeded"

                    job_file.unlink(missing_ok=True)

                    failed_file.write_text(json.dumps(job_preview, ensure_ascii=False), encoding="utf-8")

                    print(f"[ingest_worker] job {job_file.stem} failed: embedding retry attempts exceeded")

                    handled_any = True

                    continue

            processing_file = JOB_PROCESSING / job_file.name

            done_file = JOB_DONE / job_file.name

            failed_file = JOB_FAILED / job_file.name

            try:

                job_file.replace(processing_file)

                result = process_job(processing_file, retriever)

                processing_file.unlink(missing_ok=True)

                if result.get("needs_embed"):

                    if _embed_attempts_exceeded(result):

                        result["status"] = "failed"

                        result["error"] = result.get("embed_error") or "embedding retry attempts exceeded"

                        failed_file.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")

                        print(f"[ingest_worker] job {job_file.stem} failed: embedding retry attempts exceeded")

                    else:

                        retry_file = JOB_PENDING / job_file.name

                        retry_file.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")

                        print(f"[ingest_worker] job {result.get('job_id')} needs_embed, retry scheduled")

                    handled_any = True

                    continue

                done_file.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")

                print(f"[ingest_worker] job {result.get('job_id')} done, chunks={result.get('chunks')}")

                try:

                    _write_upload_event(result, retriever)

                except Exception:

                    pass

                handled_any = True

            except Exception as e:

                processing_file.unlink(missing_ok=True)

                failed_file.write_text(json.dumps({"error": str(e)}, ensure_ascii=False), encoding="utf-8")

                print(f"[ingest_worker] job {job_file.stem} failed: {e}")

                handled_any = True

        if once:

            # Drain any new pending jobs created during this run.

            if handled_any:

                continue

            break

        if handled_any:

            idle_seconds = 0

        else:

            time.sleep(sleep_interval)

            idle_seconds += sleep_interval

            if idle_exit and idle_seconds >= idle_exit:

                print(f"[ingest_worker] idle for {idle_seconds}s, auto exit.")

                break





def main():

    parser = argparse.ArgumentParser(description="后台向量 worker")

    parser.add_argument("--once", action="store_true", help="处理一次 pending 即退出")

    parser.add_argument("--idle-exit", type=int, default=60, help="无任务持续秒数后自动退出（默认60秒，0表示不自动退出）")

    parser.add_argument("--sleep-interval", type=int, default=2, help="无任务时的轮询间隔秒")

    args = parser.parse_args()

    run_ingest(once=args.once, idle_exit=args.idle_exit, sleep_interval=args.sleep_interval)





if __name__ == "__main__":

    try:

        main()

    finally:

        try:

            import torch



            if torch.cuda.is_available():

                torch.cuda.empty_cache()

        except Exception:

            pass







