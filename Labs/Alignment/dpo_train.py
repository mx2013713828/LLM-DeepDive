import os
os.environ['UNSLOTH_USE_MODELSCOPE'] = '1'
from unsloth import FastLanguageModel
import torch
from trl import DPOTrainer, DPOConfig
from datasets import load_dataset

# ==================== 1. 配置路径 ====================
model_name = "Models/Qwen2.5-3B-SFT-Merged"
dataset_path = "Datasets/dpo_test.json"
output_dir = "Labs/Alignment/outputs/qwen2.5-dpo-lora"

# ==================== 2. 加载模型 (Policy) ====================
print(f"正在加载合并后的 SFT 模型: {model_name} ...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = 2048,
    load_in_4bit = True,
)

# 挂载 DPO 专用 LoRA
model = FastLanguageModel.get_peft_model(
    model,
    r = 64, 
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 64,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
)

# ==================== 3. 加载数据集 ====================
dataset = load_dataset("json", data_files=dataset_path, split="train")

# ==================== 4. 配置 DPOTrainer ====================
# 使用 DPOConfig 替代原来的 TrainingArguments 以增强兼容性
dpo_trainer = DPOTrainer(
    model = model,
    ref_model = None, 
    args = DPOConfig(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 2,
        max_steps = 20, 
        learning_rate = 5e-5,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.0,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = output_dir,
        report_to = "none",
        # 显式关闭可能导致报错的自动初始化
        model_init_kwargs = None, 
    ),
    train_dataset = dataset,
    tokenizer = tokenizer,
    beta = 0.1,
)

# ==================== 5. 开始训练 ====================
print("🚀 DPO 训练开始（修复兼容性问题后）...")
dpo_trainer.train()

# ==================== 6. 保存 DPO LoRA ====================
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)
print(f"✅ 训练完成！DPO LoRA 已保存至: {output_dir}")
