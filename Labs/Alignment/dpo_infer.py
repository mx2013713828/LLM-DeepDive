import os
# 解决网络连通性问题
os.environ['UNSLOTH_USE_MODELSCOPE'] = '1'
# 也可以加上镜像源双保险：os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from unsloth import FastLanguageModel
import torch

# 使用合并了 SFT 的模型作为基座
model_name = "Models/Qwen2.5-3B-SFT-Merged"
dpo_lora_path = "Labs/Alignment/outputs/qwen2.5-dpo-lora"

print("🚀 正在加载本地基座模型...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = 2048,
    load_in_4bit = True,
    local_files_only = True, # 🌟 优化点1：彻底终结去 Hugging Face 网上乱找引发的 Timeout 警告
)

print("🧩 正在挂载 DPO LoRA 适配器...")
model.load_adapter(dpo_lora_path)
FastLanguageModel.for_inference(model)

# 规范化构建对话消息体
prompt = "保持健康的三个提示。"
messages = [
    # 强烈建议加上 System 提示词，这会让 Qwen2.5 的表现稳定得多
    {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
    {"role": "user", "content": prompt}
]

print("💬 正在拼接 ChatML 对话模板...")
inputs = tokenizer.apply_chat_template(
    messages,
    tokenize = True,              # 让它直接输出 token ID
    add_generation_prompt = True, # 🚨 修复点1：你之前拼成了 promt，少了个 p！这导致模型不知道自己该以 assistant 身份作答
    return_tensors = "pt",
    return_dict = True,           # 🚨 修复点2：这里必须是布尔值 True，不能带引号写成字符串 "True"！
).to("cuda")

print("🧠 模型思考中...")
# 传入字典解包 **inputs，它会自动包含 input_ids 和 attention_mask
outputs = model.generate(**inputs, max_new_tokens=256)

# 🌟 优化点2：极其优雅的解码方式（只截取模型新生成的部分）
# 因为 outputs 包含了你原本的输入（也就是带有大量 <|im_start|> 的 prompt），我们要把它切掉
input_length = inputs.input_ids.shape[1]     # 获取输入 prompt 的长度
generated_tokens = outputs[0][input_length:] # 利用 Python 切片，切掉前半部分

print("\n========= 🤖 Qwen2.5 (SFT+DPO) 回答 =========")
# skip_special_tokens=True 会自动过滤掉结尾的 <|im_end|>，让输出无比清爽
print(tokenizer.decode(generated_tokens, skip_special_tokens=True))
print("=============================================\n")
