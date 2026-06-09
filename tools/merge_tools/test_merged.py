# test_merged.py
# 使用合并后的模型对本地图片进行视觉问答（正确插入图像占位符）
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "merge_v1/merged_qwen3_vl_4b_lora23"
# 处理器源（包含分词/模板/预处理配置），可用合并目录
PROCESSOR_SRC = "merge_v1/merged_qwen3_vl_4b_lora23"
IMAGE_PATH = Path(__file__).resolve().parents[1] / "data" / "t1.jpg"

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

model = AutoModelForImageTextToText.from_pretrained(
    MODEL, device_map="auto", dtype=dtype, trust_remote_code=True
)
processor = AutoProcessor.from_pretrained(
    PROCESSOR_SRC, trust_remote_code=True, fix_mistral_regex=True
)

image = Image.open(IMAGE_PATH).convert("RGB")
prompt = "请简要描述这张图片。"

# 构造多模态对话，插入图片占位符
messages = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image"},
        ],
    }
]
chat_text = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)

inputs = processor(text=chat_text, images=[image], return_tensors="pt")
inputs = {k: v.to(model.device) for k, v in inputs.items()}

with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=128,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
    )

print(processor.batch_decode(out, skip_special_tokens=True)[0])
