from __future__ import annotations

import argparse
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoModelForVision2Seq, AutoTokenizer

try:
    from peft import PeftModel
except ImportError as e:  # pragma: no cover
    print("peft is required to load LoRA adapters. Install it and retry.", file=sys.stderr)
    raise e


# 可选 NVML 监控 GPU 利用率；不可用时自动降级。
class GpuMonitor:
    """采样 GPU 利用率与显存占用。"""
    def __init__(self, interval_s: float = 0.1):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._samples: List[tuple[int, int]] = []
        self._available = False
        try:
            import pynvml

            self.nvml = pynvml
            self.nvml.nvmlInit()
            self.handle = self.nvml.nvmlDeviceGetHandleByIndex(0)
            self._available = True
        except Exception:
            self._available = False

    def start(self):
        """启动采样线程。"""
        if not self._available:
            return

        def loop():
            while not self._stop.is_set():
                util = self.nvml.nvmlDeviceGetUtilizationRates(self.handle)
                self._samples.append((util.gpu, util.memory))
                time.sleep(self.interval_s)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self):
        """停止采样线程。"""
        if not self._available:
            return
        self._stop.set()
        if self._thread:
            self._thread.join()

    def summary(self):
        """汇总采样结果。"""
        if not self._available or not self._samples:
            return None
        gpu_utils = [g for g, _ in self._samples]
        mem_utils = [m for _, m in self._samples]
        return {
            "gpu_util_max": max(gpu_utils),
            "gpu_util_avg": sum(gpu_utils) / len(gpu_utils),
            "mem_util_max": max(mem_utils),
        }


@dataclass
class BenchResult:
    """单次基准测试结果。"""
    label: str
    latency_s: float
    peak_mem_gb: Optional[float]
    gpu_stats: Optional[dict]
    devices: Tuple[str, ...]


def _dtype_from_str(dtype_str: str):
    """解析 dtype 参数。"""
    if dtype_str == "auto":
        return None
    if dtype_str == "float16":
        return torch.float16
    if dtype_str == "float32":
        return torch.float32
    if dtype_str == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {dtype_str}")


def run_generate(model, tok, prompt: str, max_new_tokens: int) -> BenchResult:
    """执行一次生成并统计延迟与显存。"""
    device = next(model.parameters()).device
    inputs = tok(prompt, return_tensors="pt").to(device)

    has_cuda = torch.cuda.is_available() and device.type == "cuda"

    monitor = GpuMonitor() if has_cuda else None
    if has_cuda:
        torch.cuda.reset_peak_memory_stats()
        monitor.start()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        _ = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    if has_cuda:
        torch.cuda.synchronize()
    latency = time.perf_counter() - t0
    if monitor:
        monitor.stop()

    peak_mem_gb = torch.cuda.max_memory_allocated() / 1e9 if has_cuda else None
    return BenchResult(
        label="",
        latency_s=latency,
        peak_mem_gb=peak_mem_gb,
        gpu_stats=monitor.summary() if monitor else None,
        devices=tuple(sorted(set(str(p.device) for p in model.parameters()))),
    )


def print_result(label: str, res: BenchResult):
    """格式化输出基准结果。"""
    gpu = res.gpu_stats
    peak_mem = f"{res.peak_mem_gb:.2f} GB" if res.peak_mem_gb is not None else "n/a"
    print(f"[{label}] latency: {res.latency_s:.3f}s | peak_mem: {peak_mem}", end="")
    if gpu:
        print(
            f" | gpu_util_max: {gpu['gpu_util_max']}% | gpu_util_avg: {gpu['gpu_util_avg']:.1f}% | mem_util_max: {gpu['mem_util_max']}%"
        )
    else:
        print(" | gpu_util: n/a (pynvml not available or running on CPU)")


def load_lora(base: str, lora_dir: str, dtype, device_map: str):
    """加载基模 + LoRA 适配器。"""
    base_model = _load_base_model(base, dtype=dtype, device_map=device_map)
    tok = AutoTokenizer.from_pretrained(lora_dir)
    model = PeftModel.from_pretrained(base_model, lora_dir)
    return model, tok


def load_merged(merged_dir: str, dtype, device_map: str):
    """加载合并后的完整模型。"""
    model = _load_base_model(merged_dir, dtype=dtype, device_map=device_map)
    tok = AutoTokenizer.from_pretrained(merged_dir)
    return model, tok


def _scan_devices(model) -> Tuple[bool, Tuple[str, ...]]:
    """统计模型参数所在设备。"""
    devices = tuple(sorted(set(str(p.device) for p in model.parameters())))
    all_cuda = all(d.startswith("cuda") for d in devices)
    return all_cuda, devices


def _load_base_model(model_id: str, dtype, device_map: str):
    """优先按 Vision2Seq 加载，多模态失败时回退到 CausalLM。"""
    try:
        return AutoModelForVision2Seq.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
    except Exception:
        return AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
        )


def main():
    """命令行基准测试入口。"""
    parser = argparse.ArgumentParser(description="Benchmark LoRA (mounted) vs merged model for latency/memory/GPU util.")
    parser.add_argument("--base", default="models/Qwen3-VL-4B-Instruct", help="Base model path/ID.")
    parser.add_argument("--lora", required=True, help="LoRA directory (adapter_model.safetensors present).")
    parser.add_argument("--merged", required=True, help="Merged full model directory.")
    parser.add_argument("--prompt", default="用简短一句话描述大语言模型 LoRA 的作用。", help="Prompt text.")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Generation length.")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Torch dtype for loading.",
    )
    parser.add_argument("--device-map", default="auto", help='Device map for transformers (e.g., "auto", "cuda", "cpu").')
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Fail fast if any parameters are on CPU/meta (helps avoid silent offload when comparing inference).",
    )
    args = parser.parse_args()

    dtype = _dtype_from_str(args.dtype)

    has_cuda = torch.cuda.is_available()
    if not has_cuda and args.device_map != "cpu":
        print("CUDA not available, forcing device_map=cpu.", file=sys.stderr)
        args.device_map = "cpu"
    if args.device_map == "cpu" and dtype in (torch.float16, torch.bfloat16):
        print("Half/bfloat16 on CPU is not supported well; switching dtype to float32.", file=sys.stderr)
        dtype = torch.float32

    print("== warmup and benchmark: LoRA (mounted) ==")
    lora_model, lora_tok = load_lora(args.base, args.lora, dtype, args.device_map)
    lora_all_cuda, lora_devices = _scan_devices(lora_model)
    if args.require_gpu and not lora_all_cuda:
        raise SystemExit(f"LoRA model has non-CUDA params: {lora_devices}. Try --device-map cuda and lower --max-new-tokens if OOM.")
    _ = run_generate(lora_model, lora_tok, args.prompt, args.max_new_tokens)  # 预热
    lora_res = run_generate(lora_model, lora_tok, args.prompt, args.max_new_tokens)
    print_result("LoRA", lora_res)
    if not lora_all_cuda:
        print(f"Note: LoRA params devices: {lora_devices}")

    print("\n== warmup and benchmark: merged model ==")
    merged_model, merged_tok = load_merged(args.merged, dtype, args.device_map)
    merged_all_cuda, merged_devices = _scan_devices(merged_model)
    if args.require_gpu and not merged_all_cuda:
        raise SystemExit(f"Merged model has non-CUDA params: {merged_devices}. Try --device-map cuda and lower --max-new-tokens if OOM.")
    _ = run_generate(merged_model, merged_tok, args.prompt, args.max_new_tokens)  # 预热
    merged_res = run_generate(merged_model, merged_tok, args.prompt, args.max_new_tokens)
    print_result("Merged", merged_res)
    if not merged_all_cuda:
        print(f"Note: merged params devices: {merged_devices}")

    print("\nTip: GPU utilization shows only if running on CUDA with pynvml installed; install via `pip install pynvml` if needed.")


if __name__ == "__main__":
    main()
