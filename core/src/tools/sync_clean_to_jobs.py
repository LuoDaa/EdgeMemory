from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable, List

try:
    from src.utils.app_paths import get_app_root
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

PROJECT_ROOT = get_app_root()
JOB_ROOT = PROJECT_ROOT / "artifacts" / "jobs"
JOB_PENDING = JOB_ROOT / "pending"
JOB_DATA = JOB_ROOT / "data"
LOCAL_WELO_ROOT = PROJECT_ROOT / "EdgeMemory(2)"


def _default_clean_dir() -> Path:
    if LOCAL_WELO_ROOT.exists():
        return LOCAL_WELO_ROOT / "cache" / "memory_data_cache" / "clean_data"
    home = Path.home()
    if os.name == "nt":
        return home / "AppData" / "Local" / "EdgeMemory(2)" / "cache" / "memory_data_cache" / "clean_data"
    return home / ".cache" / "EdgeMemory(2)" / "clean_data"


def _ensure_dirs() -> None:
    for d in [JOB_ROOT, JOB_PENDING, JOB_DATA]:
        d.mkdir(parents=True, exist_ok=True)


def _iter_clean_files(clean_dir: Path) -> Iterable[Path]:
    for p in sorted(clean_dir.glob("*.json")):
        if p.is_file():
            yield p


def _job_id_for(clean_file: Path) -> str:
    key = f"{clean_file.resolve()}::{clean_file.stat().st_mtime}"
    return "clean-" + hashlib.md5(key.encode("utf-8")).hexdigest()[:12]


def _load_clean(clean_file: Path) -> dict:
    try:
        content = clean_file.read_text(encoding="utf-8").strip()
        if not content:
            return None
        return json.loads(content)
    except Exception as e:
        print(f"[skip] failed to read {clean_file}: {e}")
        return None


def _extract_title_and_text(data, clean_file: Path) -> tuple[str | None, str | None]:
    """
    Normalize various clean_data shapes into (title, text).
    Supports:
    - dict with information/input_name (preferred)
    - list of dict/str (concat)
    - raw string
    """
    if isinstance(data, dict):
        text = (
            data.get("information")
            or data.get("info")
            or data.get("content")
            or data.get("text")
            or ""
        )
        if isinstance(text, list):
            text = "\n\n".join(str(t).strip() for t in text if str(t).strip())
        else:
            text = str(text)
        title = (data.get("input_name") or data.get("title") or clean_file.stem).strip() or clean_file.stem
        return title, text.strip()

    if isinstance(data, list):
        texts: List[str] = []
        titles: List[str] = []
        for item in data:
            if isinstance(item, dict):
                maybe_text = item.get("information") or item.get("info") or item.get("content") or item.get("text")
                if maybe_text:
                    if isinstance(maybe_text, list):
                        texts.append("\n\n".join(str(t).strip() for t in maybe_text if str(t).strip()))
                    else:
                        texts.append(str(maybe_text))
                maybe_title = item.get("input_name") or item.get("title")
                if maybe_title:
                    titles.append(str(maybe_title))
            elif isinstance(item, str):
                texts.append(item)
        combined = "\n\n".join(t.strip() for t in texts if t and str(t).strip())
        title = (titles[0] if titles else clean_file.stem) or clean_file.stem
        return title.strip(), combined.strip()

    if isinstance(data, str):
        return clean_file.stem, data.strip()

    return None, None


def _write_raw_text(job_id: str, text: str) -> Path:
    raw_path = JOB_DATA / f"{job_id}.txt"
    raw_path.write_text(text, encoding="utf-8")
    return raw_path


def _build_job_payload(job_id: str, clean_file: Path, title: str, raw_path: Path) -> dict:
    return {
        "job_id": job_id,
        "file_name": clean_file.name,
        "raw_path": str(raw_path),
        "title": title,
        "source_type": "clean_json",
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def create_jobs(clean_dir: Path, overwrite: bool = False, limit: int | None = None) -> List[str]:
    _ensure_dirs()
    created: List[str] = []
    for clean_file in _iter_clean_files(clean_dir):
        job_id = _job_id_for(clean_file)
        job_file = JOB_PENDING / f"{job_id}.json"
        if job_file.exists() and not overwrite:
            continue

        data = _load_clean(clean_file)
        if not data:
            continue
        title, info = _extract_title_and_text(data, clean_file)
        if not info:
            continue
        title = title or clean_file.stem

        raw_path = _write_raw_text(job_id, info)
        payload = _build_job_payload(job_id, clean_file, title, raw_path)
        job_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        created.append(job_id)

        if limit is not None and len(created) >= limit:
            break
    return created


def create_job_for_clean(clean_file: Path, *, job_id: str | None = None, overwrite: bool = False) -> str | None:
    _ensure_dirs()
    if not clean_file.exists():
        return None
    data = _load_clean(clean_file)
    if not data:
        return None
    title, info = _extract_title_and_text(data, clean_file)
    if not info:
        return None

    job_id = job_id or _job_id_for(clean_file)
    job_file = JOB_PENDING / f"{job_id}.json"
    if job_file.exists() and not overwrite:
        return None

    raw_path = _write_raw_text(job_id, info)
    payload = _build_job_payload(job_id, clean_file, title or clean_file.stem, raw_path)
    job_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[sync_clean_to_jobs] job created: {job_id} from {clean_file.name}")
    return job_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert clean_data JSON into ingest jobs for LanceDB.")
    parser.add_argument(
        "--clean-dir",
        type=Path,
        default=_default_clean_dir(),
        help="Directory containing clean_data JSON files (default: EdgeMemory(2) or AppData Local EdgeMemory(2) clean_data).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Rebuild existing pending jobs if present.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of files to convert.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    clean_dir: Path = args.clean_dir
    if not clean_dir.exists():
        raise SystemExit(f"clean_dir not found: {clean_dir}")

    created = create_jobs(clean_dir, overwrite=args.overwrite, limit=args.limit)
    if not created:
        print("No new jobs created.")
    else:
        print(f"Created {len(created)} job(s): {', '.join(created)}")


if __name__ == "__main__":
    main()
