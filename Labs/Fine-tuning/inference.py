"""
LLM DeepDive: Phase 1 - LoRA Inference
目标: 验证 SFT 训练效果，测试 LoRA Adapter 是否生效。
"""
import os
os.environ['UNSLOTH_USE_MODELSCOPE'] = '1'
from unsloth import FastLanguageModel
import torch

# ==================== 1. 配置路径 ====================
model_name = "Models/Qwen2.5-3B-SFT-Merged"
lora_path = "Labs/Fine-tuning/outputs/qwen2.5-3b-alpaca-lora"

# ==================== 2. 加载模型与分词器 ====================
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = 2048,
    load_in_4bit = True,
)

# 默认加载训练好的 LoRA
model = FastLanguageModel.for_inference(model) # 优化推理速度
model.load_adapter(lora_path)

# ==================== 3. 测试函数 ====================
def generate_response(instruction, input_text=""):
    alpaca_prompt = """以下是描述任务的指令，配有提供进一步上下文的输入。编写一条适当完成该请求的回复。

### 指令:
{}

### 输入:
{}

### 回复:
{}"""
    
    # 按照训练时的模板进行拼接，不填“回复”部分
    prompt = alpaca_prompt.format(instruction, input_text, "")
    
    inputs = tokenizer([prompt], return_tensors = "pt").to("cuda")
    
    # 生成
    outputs = model.generate(
        **inputs, 
        max_new_tokens = 128,
        use_cache = True,
        # temperature = 0.7,
        # top_p = 0.9,
    )
    
    # 解码并提取回复部分
    full_text = tokenizer.batch_decode(outputs)[0]
    response = full_text.split("### 回复:")[1].replace(tokenizer.eos_token, "").strip()
    return response

# ==================== 4. 开始测试 ====================
test_cases = [
    ("请解释一下什么是大语言模型的微调？", ""),
    ("给这个食谱增加一个步骤：", "1. 洗净土豆 2. 切片"),
    ("用简单的语言描述量子纠缠。", ""),
]

print("--- LoRA 模型测试开始 ---")
for inst, inp in test_cases:
    print(f"\n[指令]: {inst}")
    if inp: print(f"[输入]: {inp}")
    res = generate_response(inst, inp)
    print(f"[模型回复]:\n{res}")
    print("-" * 30)
