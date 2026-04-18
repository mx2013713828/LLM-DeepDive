from unsloth import FastLanguageModel
import torch

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "Models/Qwen2.5-3B-SFT-Merged",
    max_seq_length = 512,
    load_in_4bit = True,
)

model.load_adapter("Labs/Alignment/outputs/qwen2.5-grpo-lora/checkpoint-30")
FastLanguageModel.for_inference(model)

prompt = "请将以下信息转化为 JSON 格式：姓名张三，年龄 25。"
inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=64)
print(tokenizer.batch_decode(outputs)[0])
