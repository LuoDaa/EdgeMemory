#!/usr/bin/env python
import argparse
import os
import re
import subprocess
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.yaml"
DEFAULT_OUTPUT_DIR = ROOT / "lora_GGUF"
DEFAULT_ACTIVE_FILE = ROOT / "active_lora.txt"


def _load_config() -> dict:
    if not CONFIG_PATH.exists():
        return {}
    try:
        import yaml
    except Exception:
        return {}
    try:
        return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def _find_lora_dir(root: Path) -> Path:
    if (root / "adapter_model.safetensors").exists():
        return root
    matches = sorted(root.rglob("adapter_model.safetensors"))
    if not matches:
        raise FileNotFoundError(f"adapter_model.safetensors not found under: {root}")
    return matches[0].parent


def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return cleaned or "lora"


def _resolve_convert_script(cfg: dict, override: str | None) -> Path:
    if override:
        p = Path(override)
        return p if p.is_absolute() else (ROOT / p)
    convert_script = cfg.get("convert_script") or ""
    if convert_script:
        p = Path(convert_script)
        return p if p.is_absolute() else (ROOT / p)
    llama_cpp_dir = cfg.get("llama_cpp_dir") or os.getenv("LLAMA_CPP_DIR") or ""
    if llama_cpp_dir:
        p = Path(llama_cpp_dir)
        return (p / "convert_lora_to_gguf.py") if p.is_absolute() else (ROOT / p / "convert_lora_to_gguf.py")
    return Path("")


def _resolve_base_model(cfg: dict, override: str | None) -> str:
    return override or cfg.get("base_model") or os.getenv("LORA_BASE_MODEL") or ""


def _resolve_output_dir(cfg: dict, override: str | None) -> Path:
    if override:
        p = Path(override)
        return p if p.is_absolute() else (ROOT / p)
    out_dir = cfg.get("output_dir") or ""
    if out_dir:
        p = Path(out_dir)
        return p if p.is_absolute() else (ROOT / p)
    return DEFAULT_OUTPUT_DIR


def _resolve_active_file(cfg: dict, override: str | None) -> Path:
    if override:
        p = Path(override)
        return p if p.is_absolute() else (ROOT / p)
    active_file = cfg.get("active_lora_file") or ""
    if active_file:
        p = Path(active_file)
        return p if p.is_absolute() else (ROOT / p)
    return DEFAULT_ACTIVE_FILE


def _build_base_args(base_model: str) -> list[str]:
    base_path = Path(base_model)
    if base_path.exists():
        if base_path.is_dir():
            return ["--base", str(base_path)]
        raise ValueError(
            "base_model points to a file. Use a Hugging Face model ID or a directory with config.json."
        )
    return ["--base-model-id", base_model]


def _is_python_exe(path: str) -> bool:
    name = Path(path).name.lower()
    return name.startswith("python")


def _run_convert_inline(convert_script: Path, args: list[str]) -> None:
    argv_backup = list(sys.argv)
    try:
        sys.argv = [str(convert_script)] + args
        runpy.run_path(str(convert_script), run_name="__main__")
    finally:
        sys.argv = argv_backup


def convert_lora_to_gguf(
    lora_root: Path,
    base_model: str,
    convert_script: Path,
    output_dir: Path,
    output_name: str | None = None,
) -> Path:
    if not convert_script.exists():
        raise FileNotFoundError(f"convert script not found: {convert_script}")
    if not base_model:
        raise ValueError("base_model is required (set in config.yaml or pass --base-model)")

    lora_dir = _find_lora_dir(lora_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_name = output_name or lora_root.name
    safe = _safe_name(raw_name)
    out_path = output_dir / f"{safe}.gguf"
    if out_path.exists():
        out_path = output_dir / f"{safe}_{int(time.time())}.gguf"

    base_args = _build_base_args(base_model)
    cmd_args = ["--outfile", str(out_path), *base_args, str(lora_dir)]
    if _is_python_exe(sys.executable):
        cmd = [sys.executable, str(convert_script), *cmd_args]
        print("[lora] convert cmd:", " ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"convert failed (code {result.returncode})\\nstdout:\\n{result.stdout}\\nstderr:\\n{result.stderr}"
            )
        if result.stdout:
            print(result.stdout.strip())
        if result.stderr:
            print(result.stderr.strip())
    else:
        print("[lora] convert inline:", " ".join([str(convert_script)] + cmd_args))
        _run_convert_inline(convert_script, cmd_args)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert PEFT LoRA to llama.cpp GGUF.")
    parser.add_argument("--lora-dir", required=True, help="LoRA output directory (contains adapter_model.safetensors)")
    parser.add_argument("--name", help="Output GGUF name (without extension)")
    parser.add_argument("--convert-script", help="Path to llama.cpp convert-lora-to-gguf.py")
    parser.add_argument("--base-model", help="Base model path or HF ID")
    parser.add_argument("--output-dir", help="GGUF output directory")
    parser.add_argument("--activate", action="store_true", help="Update active_lora.txt to this GGUF")
    parser.add_argument("--active-file", help="Override active_lora.txt path")
    args = parser.parse_args()

    cfg = _load_config()
    lora_root = Path(args.lora_dir).resolve()
    convert_script = _resolve_convert_script(cfg, args.convert_script)
    base_model = _resolve_base_model(cfg, args.base_model)
    output_dir = _resolve_output_dir(cfg, args.output_dir)
    active_file = _resolve_active_file(cfg, args.active_file)

    gguf_path = convert_lora_to_gguf(
        lora_root=lora_root,
        base_model=base_model,
        convert_script=convert_script,
        output_dir=output_dir,
        output_name=args.name,
    )

    print(f"[lora] GGUF saved: {gguf_path}")
    if args.activate:
        active_file.parent.mkdir(parents=True, exist_ok=True)
        value = str(gguf_path)
        try:
            value = str(gguf_path.resolve().relative_to(ROOT.parent))
        except Exception:
            pass
        active_file.write_text(value, encoding="utf-8")
        print(f"[lora] active_lora updated: {active_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
