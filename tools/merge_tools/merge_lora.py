from __future__ import annotations

"""
离线合并 LoRA 适配器到基座模型的小工具。

示例：
python tools/merge_lora.py --lora model_result_23_1765517987 --out merged_qwen3_vl_4b_lora23
"""

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForVision2Seq,
    AutoTokenizer,
)
import shutil


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base model")
    parser.add_argument(
        "--base",
        default="models/Qwen3-VL-4B-Instruct",
        help="基座模型路径或 HF/ModelScope ID，必须与 LoRA 训练时的 base 一致。",
    )
    parser.add_argument(
        "--lora",
        default="model_result_23_1765517987",
        help="LoRA 目录（包含 adapter_model.safetensors 和 adapter_config.json）。",
    )
    parser.add_argument(
        "--out",
        default="merged_qwen3_vl_4b_lora23",
        help="合并后全量权重输出目录。",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32", "auto"],
        help="加载/合并时使用的 torch dtype。",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help='加载设备映射（如 "auto"、"cpu"、"cuda"）。',
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="若模型需要自定义代码，则开启 trust_remote_code。",
    )
    parser.add_argument(
        "--tokenizer-from",
        default=None,
        help="分词器来源，默认使用 LoRA 目录；若指定则用该路径/ID。",
    )
    return parser.parse_args()


def _get_dtype(dtype_str: str):
    if dtype_str == "auto":
        return None
    if dtype_str == "float16":
        return torch.float16
    if dtype_str == "float32":
        return torch.float32
    return torch.bfloat16


def _load_base_model(model_id: str, dtype, device_map: str, trust_remote_code: bool):
    """
    Qwen3-VL 是多模态，需要用 AutoModelForVision2Seq；失败时再回退到 AutoModelForCausalLM。
    """
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    try:
        print(f"[merge] 尝试 Vision2Seq 加载: {cfg.__class__.__name__}")
        return AutoModelForVision2Seq.from_pretrained(
            model_id,
            dtype=dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
        )
    except Exception as e:
        print(f"[merge] Vision2Seq 加载失败，回退到 CausalLM: {e}")
        return AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
        )


def main():
    args = parse_args()
    lora_dir = Path(args.lora)
    if not lora_dir.exists():
        raise SystemExit(f"LoRA path not found: {lora_dir}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch_dtype = _get_dtype(args.dtype)
    print(f"[merge] 加载基座: {args.base}")
    base_model = _load_base_model(
        args.base,
        dtype=torch_dtype,
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
    )

    print(f"[merge] 加载 LoRA 适配器: {lora_dir}")
    model = PeftModel.from_pretrained(base_model, lora_dir)

    print("[merge] 合并权重中（可能耗时）...")
    model = model.merge_and_unload()

    print(f"[merge] 保存合并后模型到: {out_dir}")
    model.save_pretrained(out_dir)

    tok_src = args.tokenizer_from or str(lora_dir)
    print(f"[merge] 保存分词器，来源: {tok_src}")
    tok = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=args.trust_remote_code)
    tok.save_pretrained(out_dir)

    # 额外复制视觉相关的预处理配置，便于合并目录直接加载 AutoProcessor
    extra_files = [
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "added_tokens.json",
    ]
    for fname in extra_files:
        src = lora_dir / fname
        dst = out_dir / fname
        if src.exists() and not dst.exists():
            try:
                shutil.copy(src, dst)
                print(f"[merge] 复制处理器文件: {src.name}")
            except Exception as e:
                print(f"[merge] 复制 {src.name} 失败: {e}")

    print("[merge] 完成。")


if __name__ == "__main__":
    main()
