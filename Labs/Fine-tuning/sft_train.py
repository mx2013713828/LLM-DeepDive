"""
LLM DeepDive: Phase 1 - SFT + LoRA (Alpaca-zh)
目标: 掌握 Unsloth 框架下的 LoRA 微调流程，跑通第一个 SFT 实验。
环境: RTX 3090 (24GB), Python 3.10, Unsloth
"""

import os
import torch
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth import is_bfloat16_supported

# ==================== 1. 配置参数 ====================
model_name = "Models/Qwen2.5-3B-Instruct"  # 本地模型路径
dataset_path = "Datasets/alpaca_gpt4_data_zh/alpaca_gpt4_data_zh.json"
output_dir = "Labs/Fine-tuning/outputs/qwen2.5-3b-alpaca-lora"

max_seq_length = 2048 # 支持 RoPE Scaling，可根据需要调整
load_in_4bit = True   # 使用 4bit 量化减少显存占用 (3090 必选)

# ==================== 2. 加载模型与分词器 ====================
# Unsloth 封装了高效的加载方式
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = max_seq_length,
    load_in_4bit = load_in_4bit,
    # device_map = "auto", # Unsloth 默认会自动处理
)

# ==================== 3. 配置 LoRA 参数 ====================
# 这里是 PEFT 的核心，我们只训练这些新增的低秩矩阵
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,               # LoRA 的秩 (Rank)，通常 8, 16, 32, 64。越高表达能力越强但显存占用越多。
    target_modules = [    # 针对哪些层进行微调，Qwen2.5 推荐覆盖所有线性层
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha = 16,      # LoRA 的缩放因子，通常与 r 相等或为 r 的 2 倍。
    lora_dropout = 0,     # Dropout 设为 0 以获得最快的训练速度。
    bias = "none",        # 偏置项，通常设为 none。
    use_gradient_checkpointing = "unsloth", # 节省显存的关键：梯度检查点
    random_state = 3407,
    use_rslora = False,   # 是否使用 Rank-Stabilized LoRA
    loftq_config = None,  # 是否使用 LoftQ
)

# ==================== 4. 数据预处理 ====================
# Qwen2.5 使用 ChatML 格式。我们需要将 Alpaca 的 (instruction, input, output) 转换为对话格式。
alpaca_prompt = """以下是描述任务的指令，配有提供进一步上下文的输入。编写一条适当完成该请求的回复。

### 指令:
{}

### 输入:
{}

### 回复:
{}"""

EOS_TOKEN = tokenizer.eos_token # 必须添加 EOS_TOKEN，否则模型会不停地胡言乱语

def formatting_prompts_func(examples):
    instructions = examples["instruction"]
    inputs       = examples["input"]
    outputs      = examples["output"]
    texts = []
    for instruction, input, output in zip(instructions, inputs, outputs):
        # 按照 Alpaca 模板拼接字符串
        text = alpaca_prompt.format(instruction, input, output) + EOS_TOKEN
        texts.append(text)
    return { "text" : texts, }

# 加载本地 JSON 数据集
dataset = load_dataset("json", data_files=dataset_path, split="train")

# 按照计划，我们不再限制 2000 条，改用全量数据训练
# dataset = dataset.select(range(2000))

# 应用格式化函数
dataset = dataset.map(formatting_prompts_func, batched = True,)

# ==================== 5. 设置训练参数 ====================
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    dataset_num_proc = 4, # 增加进程数提高效率
    packing = False,
    args = TrainingArguments(
        per_device_train_batch_size = 4, # 3090 显存够，可以设为 4
        gradient_accumulation_steps = 4, # 累计梯度，等效 batch_size = 16
        warmup_steps = 100,
        num_train_epochs = 1,          # 跑完整的一个 epoch
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 10,
        save_steps = 500,              # 每 500 步保存一次
        save_total_limit = 2,          # 最多保留 2 个 checkpoint
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "cosine",  # 采用余弦衰减
        seed = 3407,
        output_dir = output_dir,
    ),
)

# ==================== 6. 开始训练 ====================
trainer_stats = trainer.train()

# ==================== 7. 保存结果 ====================
# 注意：这里保存的是 LoRA Adapter，而不是完整模型
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

print(f"训练完成！LoRA 权重已保存至: {output_dir}")
