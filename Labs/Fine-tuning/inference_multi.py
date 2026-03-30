"""
LLM DeepDive: Phase 1 - Multi-LoRA Dynamic Switching
目标: 在同一个脚本中动态切换 Alpaca LoRA 和 Meme LoRA，观察人格转变。
"""

from unsloth import FastLanguageModel
import torch

# ==================== 1. 配置路径 ====================
model_name = "Models/Qwen2.5-3B-Instruct"
alpaca_lora = "Labs/Fine-tuning/outputs/qwen2.5-3b-alpaca-lora"
meme_lora = "Labs/Fine-tuning/outputs/qwen2.5-3b-meme-lora"

# ==================== 2. 加载基座模型 ====================
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = 2048,
    load_in_4bit = True,
)
FastLanguageModel.for_inference(model)

# ==================== 2.1 加载LoRA 卡带 ====================
model.load_adapter(alpaca_lora, adapter_name="alpaca")
model.load_adapter(meme_lora, adapter_name="meme")

# ==================== 3. 推理函数 ====================
def ask_model(instruction, adapter_name="Base"):
    # 统一使用 ChatML 模板
    messages = [{"role": "user", "content": instruction}]
    input_ids = tokenizer.apply_chat_template(
        messages, 
        add_generation_prompt = True, 
        return_tensors = "pt"
    ).to("cuda")

    outputs = model.generate(
        input_ids, 
        max_new_tokens = 128, 
        use_cache = True,
        temperature = 0.5, # 增加一点随机性
        top_p = 0.9,
        pad_token_id = tokenizer.pad_token_id
    )
    
    full_text = tokenizer.batch_decode(outputs)[0]
    # 提取 assistant 的回复
    response = full_text.split("<|im_start|>assistant\n")[-1].replace("<|im_end|>", "").strip()
    return response

# ==================== 4. 动态测试循环 ====================
test_prompts = [
    "下周要同时交5份小组作业，我该怎么办？",
    "你觉得现在的年轻人为什么喜欢躺平？",
    "有人说我穿衣服很土，你怎么看？",
]

print("🚀 多 LoRA 动态人格切换测试启动\n")

for prompt in test_prompts:
    print(f"【问题】: {prompt}")
    
    # --- 测试 1: Alpaca (正经助手) ---
    model.set_adapter("alpaca")
    print(f" 🟢 [Alpaca 助手]: {ask_model(prompt)}")
    
    # --- 测试 2: Meme (发疯网友) ---
    model.set_adapter("meme")
    print(f" 🔴 [Meme 网友]: {ask_model(prompt)}")
    
    print("-" * 50)
    #model.disable_adapters() # 回归基座状态
