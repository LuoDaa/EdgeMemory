from __future__ import annotations

"""
独立的 FastAPI 服务：接收 LoRA 适配器包，落盘并调用 merge_lora.py 自动合并。

运行示例：
uvicorn merge_tools.merge_api:app --host 0.0.0.0 --port 9000

流程：
- POST /upload_lora   上传 zip（包含 adapter_model.safetensors/adapter_config.json 等），可选指定 base/out_name
- GET  /status/{job}  查询合并状态
目录：
- 上传解包到 merge_lora/{job_id}/
- 合并结果输出到 merge_v1/{out_name}
"""

import io
import os
import shutil
import subprocess
import sys
import threading
import uuid
import zipfile
from pathlib import Path
from typing import Dict

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parent.parent
UPLOAD_ROOT = ROOT / "merge_lora"
OUTPUT_ROOT = ROOT / "merge_v1"
MERGE_SCRIPT = ROOT / "merge_tools" / "merge_lora.py"
DEFAULT_BASE = "models/Qwen3-VL-4B-Instruct"
UPLOAD_HTML = ROOT / "merge_tools" / "upload.html"

for d in [UPLOAD_ROOT, OUTPUT_ROOT]:
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="LoRA Merge Service", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 简单内存状态表；如需持久化可落盘
JOBS: Dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def _update_job(job_id: str, **kwargs):
    with JOBS_LOCK:
        job = JOBS.setdefault(job_id, {})
        job.update(kwargs)


def _extract_zip(data: bytes, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(dest)


def _validate_lora_dir(lora_dir: Path):
    need = ["adapter_config.json", "adapter_model.safetensors"]
    missing = [f for f in need if not (lora_dir / f).exists()]
    if missing:
        raise ValueError(f"missing files: {', '.join(missing)}")


def _run_merge(job_id: str, base: str, lora_dir: Path, out_dir: Path):
    cmd = [
        sys.executable,
        str(MERGE_SCRIPT),
        "--base",
        base,
        "--lora",
        str(lora_dir),
        "--out",
        str(out_dir),
    ]
    try:
        _update_job(job_id, status="processing", cmd=" ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            _update_job(
                job_id,
                status="failed",
                stdout=result.stdout,
                stderr=result.stderr,
                returncode=result.returncode,
            )
            return
        _update_job(
            job_id,
            status="done",
            stdout=result.stdout,
            stderr=result.stderr,
            returncode=result.returncode,
            merged_path=str(out_dir),
        )
    except Exception as e:
        _update_job(job_id, status="failed", error=str(e))


@app.post("/upload_lora")
async def upload_lora(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    base_model: str = DEFAULT_BASE,
    out_name: str | None = None,
):
    if not file.filename.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="请上传 zip 包")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="空文件")

    job_id = uuid.uuid4().hex[:12]
    lora_dir = UPLOAD_ROOT / job_id
    out_dir = OUTPUT_ROOT / (out_name or f"merged_{job_id}")

    try:
        _extract_zip(data, lora_dir)
        _validate_lora_dir(lora_dir)
    except Exception as e:
        # 清理失败的解包
        if lora_dir.exists():
            shutil.rmtree(lora_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"解包/校验失败: {e}")

    _update_job(
        job_id,
        status="pending",
        base_model=base_model,
        lora_dir=str(lora_dir),
        out_dir=str(out_dir),
        filename=file.filename,
    )

    background_tasks.add_task(_run_merge, job_id, base_model, lora_dir, out_dir)
    return {"job_id": job_id, "status": "pending", "out_dir": str(out_dir)}


@app.get("/status/{job_id}")
def status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job not found")
    return job


@app.get("/")
def root():
    return {"service": "lora-merge", "version": "0.1.0"}


@app.get("/upload")
def upload_page():
    if not UPLOAD_HTML.exists():
        raise HTTPException(status_code=404, detail="upload.html not found")
    return FileResponse(UPLOAD_HTML)
