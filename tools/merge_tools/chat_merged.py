# 简易命令行对话脚本，使用合并后的 Qwen3-VL-4B 文本能力
# 输入 q 退出
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "merge_v1\merged_e3f8654f0b23"
PROCESSOR_SRC = "merge_v1\merged_e3f8654f0b23"

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

print(f"[chat] loading model from {MODEL} (device={device}, dtype={dtype})")
model = AutoModelForImageTextToText.from_pretrained(
    MODEL, device_map="auto" if device != "cpu" else {"": device}, dtype=dtype, trust_remote_code=True
)
processor = AutoProcessor.from_pretrained(PROCESSOR_SRC, trust_remote_code=True, fix_mistral_regex=True)


def chat_once(text: str) -> str:
    # 构造单轮对话
    messages = [{"role": "user", "content": [{"type": "text", "text": text}]}]
    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=chat_text, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
        )
    return processor.batch_decode(out, skip_special_tokens=True)[0].strip()


if __name__ == "__main__":
    print("输入内容回车获取回复，输入 q 退出。")
    try:
        while True:
            q = input("\nQ> ").strip()
            if q.lower() == "q":
                break
            if not q:
                continue
            ans = chat_once(q)
            print(f"A> {ans}")
    except KeyboardInterrupt:
        pass
