# LoRA GGUF Conversion + Manual Switch

This folder contains scripts to convert PEFT LoRA outputs to llama.cpp GGUF and manually switch the active adapter.

## Setup
1) Edit `mount_lora/config.yaml`:
   - `convert_script`: path to `convert_lora_to_gguf.py`
   - `base_model`: base model path or HF ID used for LoRA training

2) (Optional) Create `mount_lora/lora_GGUF/` to store converted adapters.

## Convert LoRA to GGUF
```bash
python mount_lora/process_lora.py --lora-dir "path\\to\\lora_output"
```

This writes `*.gguf` into `mount_lora/lora_GGUF/` (name is derived from the LoRA folder).

## Manual Switch (Stable)
```bash
python mount_lora/switch_lora.py --list
python mount_lora/switch_lora.py --name my_lora.gguf
```

This updates `mount_lora/active_lora.txt`. Restart your llama.cpp server to apply the new LoRA.
