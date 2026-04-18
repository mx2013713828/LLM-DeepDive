"""
LLM DeepDive: Phase 3 - GRPO Training (Robust Version)
目标: 使用更鲁棒的奖励函数和系统提示词开启自我进化
环境: RTX 3090 (24GB), Unsloth + TRL
"""

from unsloth import FastLanguageModel, PatchFastRL
PatchFastRL("grpo", "unsloth") 

import torch
from trl import GRPOTrainer, GRPOConfig
from datasets import Dataset
import json
import re

# ==================== 1. 配置路径 ====================
model_name = "Models/Qwen2.5-3B-SFT-Merged"
output_dir = "Labs/Alignment/outputs/qwen2.5-grpo-lora"

# ==================== 2. 加载模型 ====================
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = 512, 
    load_in_4bit = True,
)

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

# ==================== 3. 定义鲁棒的奖励函数 ====================

def extract_json_from_text(text):
    """
    使用正则尝试提取文本中的 JSON 部分
    """
    # 尝试匹配 ```json ... ``` 或 直接匹配 { ... }
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        return match.group(0)
    return text

def json_format_reward(completions, **kwargs):
    """
    更宽容的奖励函数
    """
    rewards = []
    for content in completions:
        json_str = extract_json_from_text(content)
        try:
            json.loads(json_str)
            rewards.append(1.0) # 只要能提取并解析成功，给 1 分
        except:
            rewards.append(0.0)
    return rewards

def no_text_reward(completions, **kwargs):
    """
    惩罚废话奖励：如果除了 JSON 还有太多额外文字，给低分
    """
    rewards = []
    for content in completions:
        # 如果长度太长，说明废话多
        if len(content) < 100:
            rewards.append(0.5)
        else:
            rewards.append(0.0)
    return rewards

# ==================== 4. 准备带 System Prompt 的数据 ====================
SYSTEM_PROMPT = "你是一个高效的格式转换助手。请直接输出 JSON 格式，不要包含任何多余的解释说明。"

def make_data():
    prompts = [
        "姓名张三，年龄 25。",
        "今天天气晴朗，温度 20度，城市北京。",
        "输出一个包含 'answer' 字段的 JSON，内容是：你好世界。",
        "书名《西游记》，作者吴承恩。",
    ]
    # 在 GRPO 中，我们将系统提示词拼在 Prompt 前面
    return [{"prompt": f"{SYSTEM_PROMPT}\n\n将以下内容转为 JSON：{p}"} for p in prompts]

train_dataset = Dataset.from_list(make_data())

# ==================== 5. 配置 GRPOTrainer ====================
training_args = GRPOConfig(
    learning_rate = 1e-5, # 稍微调大一点学习率，加快冷启动
    optim = "adamw_8bit", 
    max_steps = 40,      # 增加步数
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 4,
    num_generations = 4, 
    max_prompt_length = 256,
    max_completion_length = 128,
    beta = 0.04,
    output_dir = output_dir,
    report_to = "none",
    logging_steps = 1,
)

trainer = GRPOTrainer(
    model = model,
    reward_funcs = [json_format_reward, no_text_reward],
    args = training_args,
    train_dataset = train_dataset,
)

# ==================== 6. 开始进化 ====================
print("🚀 GRPO 自我进化训练启动 (V3 鲁棒版)...")
trainer.train()

model.save_pretrained(output_dir)
print(f"✅ 进化完成！GRPO LoRA 已保存至: {output_dir}")
