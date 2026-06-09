#!/usr/bin/env python
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = ROOT / "lora_GGUF"
DEFAULT_ACTIVE_FILE = ROOT / "active_lora.txt"


def _list_gguf(output_dir: Path) -> list[Path]:
    return sorted(output_dir.glob("*.gguf"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Select active GGUF LoRA for llama.cpp.")
    parser.add_argument("--name", help="GGUF filename (e.g. my_lora.gguf)")
    parser.add_argument("--path", help="Full path to GGUF file")
    parser.add_argument("--output-dir", help="GGUF output directory")
    parser.add_argument("--active-file", help="Path to active_lora.txt")
    parser.add_argument("--list", action="store_true", help="List GGUF files and exit")
    parser.add_argument("--disable", action="store_true", help="Disable LoRA (clear active_lora.txt)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else DEFAULT_OUTPUT_DIR
    active_file = Path(args.active_file) if args.active_file else DEFAULT_ACTIVE_FILE

    if args.list:
        files = _list_gguf(output_dir)
        if not files:
            print(f"No GGUF files found in {output_dir}")
            return 1
        for f in files:
            print(f.name)
        return 0

    if args.disable:
        if args.name or args.path:
            print("Use either --disable or --name/--path, not both.")
            return 1
        active_file.parent.mkdir(parents=True, exist_ok=True)
        active_file.write_text("", encoding="utf-8")
        print("LoRA disabled (active_lora.txt cleared).")
        print("Restart llama.cpp server to apply this change.")
        return 0

    if not args.name and not args.path:
        print("Provide --name or --path, or use --list.")
        return 1

    if args.path:
        target = Path(args.path).resolve()
    else:
        target = (output_dir / args.name).resolve()

    if not target.exists():
        print(f"GGUF not found: {target}")
        return 1

    active_file.parent.mkdir(parents=True, exist_ok=True)
    active_file.write_text(str(target), encoding="utf-8")
    print(f"Active LoRA set to: {target}")
    print("Restart llama.cpp server to apply this LoRA.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
