import os
os.environ["UNSLOTH_USE_MODELSCOPE"] = '1'
from unsloth import FastLanguageModel
import torch
import os

# ==================== 1. 配置路径 ====================
model_name = "Models/Qwen2.5-3B-Instruct"
lora_path = "Labs/Fine-tuning/outputs/qwen2.5-3b-alpaca-lora"
merged_save_path = "Models/Qwen2.5-3B-SFT-Merged"

# ==================== 2. 加载模型与 LoRA ====================
print(f"正在加载基座+loar: {model_name} #加载模型时，不需要先加载基座，直接加载适配器会自动加载基座模型...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = lora_path,
    max_seq_length = 2048,
    load_in_4bit = False,
)

#print(f"正在挂载 LoRA 适配器: {lora_path} ...")
#model.load_adapter(lora_path)

# ==================== 3. 执行合并并保存 ====================
# 注意：save_method = "merged_16bit" 会导出 float16 的完整权重
# 这最适合作为 DPO 的 Reference 模型
print("正在执行权重合并并导出为 16bit 完整模型...")
model.save_pretrained_merged(merged_save_path, tokenizer, save_method = "merged_16bit")

print(f"🎉 合并完成！新基座已就绪: {merged_save_path}")
