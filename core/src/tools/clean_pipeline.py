from __future__ import annotations

import datetime
import json
import logging
import os
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import List

try:
    from src.utils.app_paths import get_app_root, get_memory_proc_root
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
MEMORY_PROC_ROOT = get_memory_proc_root(PROJECT_ROOT)
BELLA_DOMIFY_ROOT = MEMORY_PROC_ROOT / "bella_domify"
DEFAULT_CONFIG_PATH = MEMORY_PROC_ROOT / "configs" / "configs.yaml"
DEFAULT_DB_CONFIG_PATH = MEMORY_PROC_ROOT / "configs" / "db_config.yaml"
DEFAULT_WELO_ROOT = PROJECT_ROOT / "EdgeMemory(2)"
_LOG = logging.getLogger("edge_agent.clean_pipeline")

DOC_EXTS = {".txt", ".docx", ".pdf", ".xls", ".xlsx", ".pptx", ".csv"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CHAT_EXTS = {".db", ".sqlite", ".sqlite3"}


def _load_yaml(path: Path) -> dict:
    try:
        import yaml
    except Exception:
        return {}
    if not path.exists():
        return {}
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def _resolve_save_path(raw_path: str | None) -> Path:
    if raw_path:
        user_name = Path.home().name
        return Path(raw_path.replace("Administrator", user_name))
    if os.name == "nt":
        return Path.home() / "AppData" / "Local"
    return Path.home() / ".cache"


def get_clean_paths(config_path: Path = DEFAULT_CONFIG_PATH) -> dict:
    args = _load_yaml(config_path)
    if args:
        save_path = _resolve_save_path(args.get("save_path"))
        app_name = args.get("app_name") or "EdgeMemory"
    elif DEFAULT_WELO_ROOT.exists():
        save_path = PROJECT_ROOT
        app_name = DEFAULT_WELO_ROOT.name
    else:
        save_path = _resolve_save_path(None)
        app_name = "EdgeMemory"
    initial_rel = args.get("initial_data") or r"cache\memory_data_cache\initial_data"
    clean_rel = args.get("clean_data") or r"cache\memory_data_cache\clean_data"

    initial_dir = save_path / app_name / Path(initial_rel)
    clean_dir = save_path / app_name / Path(clean_rel)
    initial_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)
    return {
        "save_path": save_path,
        "app_name": app_name,
        "initial_dir": initial_dir,
        "clean_dir": clean_dir,
    }


def _write_clean_json(clean_dir: Path, input_name: str, information, *, clean_id: str | None = None) -> Path:
    clean_dir.mkdir(parents=True, exist_ok=True)
    if clean_id:
        file_name = f"{clean_id}.json"
    else:
        stamp = time.strftime("%Y%m%d", time.localtime())
        file_name = f"{stamp}_{uuid.uuid4().hex}.json"
    payload = {"input_name": input_name, "information": information, "relevance": 0.5}
    out_path = clean_dir / file_name
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return out_path


def _ensure_memory_proc_path() -> None:
    for p in (MEMORY_PROC_ROOT, BELLA_DOMIFY_ROOT):
        if str(p) not in os.sys.path:
            os.sys.path.append(str(p))
    langextract_root = MEMORY_PROC_ROOT / "langextract"
    if langextract_root.exists() and str(langextract_root) not in os.sys.path:
        os.sys.path.append(str(langextract_root))


def _clean_doc(file_path: Path, clean_dir: Path, *, clean_id: str | None = None) -> List[Path]:
    _ensure_memory_proc_path()
    from utils.word_preprocessor import read_word_file

    _, text_blocks = read_word_file(str(file_path))
    if not text_blocks:
        return []
    input_name = file_path.stem or "document"
    clean_file = _write_clean_json(clean_dir, input_name, text_blocks, clean_id=clean_id)
    return [clean_file]


def _clean_image(file_path: Path, clean_dir: Path, *, clean_id: str | None = None) -> List[Path]:
    last_error: Exception | None = None

    def _clean_with_local_vlm() -> str:
        try:
            from PIL import Image
            from langchain_core.messages import HumanMessage, SystemMessage
            from src.llm.local_llm import get_base_llm
        except Exception:
            return ""

        try:
            with Image.open(file_path) as img:
                if img.mode != "RGB":
                    img = img.convert("RGB")
                llm = get_base_llm()
                prompt = (
                    "你是视觉助手。请用中文简要描述图片内容，列出关键事实。"
                    "如果图片含文字，请尽量识别并提取文字。"
                )
                _LOG.info("clean_image vlm start file=%s", file_path.name)
                answer = llm.generate(
                    [SystemMessage(content=prompt), HumanMessage(content="请解析这张图片。")],
                    task="chat",
                    images=[img],
                    caller="clean_pipeline_vlm",
                    queue_timeout=10,
                    priority="foreground",
                )
                answer = (answer or "").strip()
                if answer:
                    _LOG.info("clean_image vlm ok file=%s chars=%s", file_path.name, len(answer))
                return answer
        except Exception:
            return ""

    use_vlm_first = os.getenv("CLEAN_IMAGE_VLM_FIRST", "true").lower() in {"1", "true", "yes", "on"}
    if use_vlm_first:
        text = _clean_with_local_vlm()
        if text:
            _LOG.info("clean_image vlm_first ok file=%s", file_path.name)
            clean_file = _write_clean_json(clean_dir, file_path.stem or "image", text, clean_id=clean_id)
            return [clean_file]
        _LOG.info("clean_image vlm_first empty file=%s", file_path.name)

    try:
        _ensure_memory_proc_path()
        from utils.imgs_preprocessor import (
            is_text_image,
            preprocessor_with_ppocr,
            preprocessor_with_vlm,
            read_jpg_jpeg_png,
            read_ttf,
        )

        file_str = str(file_path)
        if file_path.suffix.lower() in {".tif", ".tiff"}:
            image_np = read_ttf(file_str)
        else:
            image_np = read_jpg_jpeg_png(file_str)

        if is_text_image(file_str):
            clean_file = preprocessor_with_ppocr(image_np)
        else:
            clean_file = preprocessor_with_vlm(file_str)

        if clean_file:
            _LOG.info("clean_image preprocessor ok file=%s", file_path.name)
            return [Path(clean_file)]
    except Exception as exc:
        last_error = exc

    text = _clean_with_local_vlm()
    if not text:
        hint = "image parse failed"
        if last_error:
            hint = f"{hint}: {last_error}"
        text = hint
        _LOG.warning("clean_image fallback empty file=%s", file_path.name)
    else:
        _LOG.info("clean_image fallback vlm ok file=%s", file_path.name)
    clean_file = _write_clean_json(clean_dir, file_path.stem or "image", text, clean_id=clean_id)
    return [clean_file]


def _sharegpt_to_text(data) -> str:
    if not isinstance(data, list):
        return ""
    lines: List[str] = []
    for item in data:
        conv = item.get("conversations") if isinstance(item, dict) else None
        if not conv:
            continue
        lines.append("[session]")
        for msg in conv:
            role = msg.get("from") or "unknown"
            value = msg.get("value") or ""
            if value:
                lines.append(f"{role}: {value.strip()}")
    return "\n".join(lines).strip()


def _clean_chat_db(
    file_path: Path,
    clean_dir: Path,
    *,
    clean_id: str | None = None,
    db_config_path: Path = DEFAULT_DB_CONFIG_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> List[Path]:
    _ensure_memory_proc_path()
    from utils.chat_preprocessor import ChatPreprocessor
    from utils.chat_inf_get import chat_information
    from utils.llm_agent.vlm import vlms

    snapshot_token = clean_id or uuid.uuid4().hex
    snapshot_token = re.sub(r"[^A-Za-z0-9_-]", "_", snapshot_token) or uuid.uuid4().hex
    snapshot_path = file_path.with_name(f"chat_Snapshot_{snapshot_token}.db")
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        src = sqlite3.connect(str(file_path), timeout=10)
        dst = sqlite3.connect(str(snapshot_path))
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
    except Exception as e:
        raise RuntimeError(f"failed to create chat snapshot: {e}")

    processor = ChatPreprocessor(str(db_config_path))
    processor.db_paths = [str(snapshot_path)]
    backfill_minutes = int(os.getenv("CHAT_DB_BACKFILL_MINUTES", "30"))
    if processor.new_createtm and backfill_minutes > 0:
        processor.new_createtm = processor.new_createtm - datetime.timedelta(minutes=backfill_minutes)

    sharegpt_files = processor.prepare()
    if not sharegpt_files:
        return []

    from src.utils.credentials import get_credential

    chat_info = chat_information(str(config_path))
    api_key = get_credential(
        "openai_api_key",
        env_keys=["OPENAI_API_KEY", "OPEN_AI_APIKEY"],
    )
    base_url = get_credential(
        "openai_base_url",
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        env_keys=["OPENAI_BASE_URL", "OPEN_AI_BASE_URL"],
    )
    model = vlms(api_key=api_key, base_url=base_url, online=False)

    clean_files: List[Path] = []
    for sp in sharegpt_files:
        sp_path = Path(sp)
        try:
            clean_path = chat_info.preprocessor_with_vlm(str(sp_path), model)
            if clean_path:
                clean_files.append(Path(clean_path))
        finally:
            try:
                sp_path.unlink(missing_ok=True)
            except Exception:
                pass

    return clean_files


def clean_uploaded_file(
    file_path: Path,
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    clean_id: str | None = None,
) -> List[Path]:
    paths = get_clean_paths(config_path)
    clean_dir = paths["clean_dir"]
    ext = file_path.suffix.lower()

    if ext in DOC_EXTS:
        return _clean_doc(file_path, clean_dir, clean_id=clean_id)
    if ext in IMG_EXTS:
        return _clean_image(file_path, clean_dir, clean_id=clean_id)
    if ext in CHAT_EXTS:
        return _clean_chat_db(file_path, clean_dir, clean_id=clean_id, config_path=config_path)
    raise ValueError(f"Unsupported file type for clean pipeline: {ext or 'unknown'}")
