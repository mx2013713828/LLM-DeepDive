"""
LLM DeepDive: Phase 1 - Meme LoRA Training
目标: 针对“热梗/发疯文学”数据集进行微调，训练出一个具有鲜明人格的 LoRA。
数据集: zh-meme-sft-8k (messages 格式)
"""

import os
import torch
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth import is_bfloat16_supported

# ==================== 1. 配置参数 ====================
model_name = "Models/Qwen2.5-3B-Instruct" 
dataset_path = "Datasets/zh-meme-sft-8k/train.jsonl"
output_dir = "Labs/Fine-tuning/outputs/qwen2.5-3b-meme-lora"

max_seq_length = 2048
load_in_4bit = True

# ==================== 2. 加载模型与分词器 ====================
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = max_seq_length,
    load_in_4bit = load_in_4bit,
)

# ==================== 3. 配置 LoRA 参数 ====================
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
)

# ==================== 4. 数据预处理 ====================
# 使用 Unsloth 提供的工具函数来应用标准的 Chat 模板
from unsloth import get_chat_template

tokenizer = get_chat_template(
    tokenizer,
    chat_template = "qwen-2.5", # 指定使用 Qwen2.5 的模板
)

def formatting_prompts_func(examples):
    messages = examples["messages"]
    texts = [tokenizer.apply_chat_template(msg, tokenize = False, add_generation_prompt = False) for msg in messages]
    return { "text" : texts, }

# 加载 jsonl 数据
dataset = load_dataset("json", data_files=dataset_path, split="train")

# 应用格式化
dataset = dataset.map(formatting_prompts_func, batched = True,)

# ==================== 5. 设置训练参数 ====================
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    dataset_num_proc = 4,
    packing = False,
    args = TrainingArguments(
        per_device_train_batch_size = 4,
        gradient_accumulation_steps = 4,
        warmup_steps = 50,
        num_train_epochs = 1, # 热梗风格强烈，1个 epoch 足够
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 10,
        save_steps = 200,
        save_total_limit = 2,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "cosine",
        seed = 3407,
        output_dir = output_dir,
    ),
)

# ==================== 6. 开始训练 ====================
trainer_stats = trainer.train()

# ==================== 7. 保存结果 ====================
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

print(f"训练完成！Meme LoRA 权重已保存至: {output_dir}")
