# 📅 LLM 纯代码炼丹 20 天硬核计划 (V2.1 - Learn-Core 驱动)

## 🎯 学习目标: 职业面试级别 (精通 DPO/GRPO 原理与落地)
## 📊 预期深度: 细节魔鬼 (公式推导 + 源码逻辑 + 显存优化)
## ⏳ 时间投入: 每天 2 小时，每周 5 天

---

## 🟢 阶段一：SFT + LoRA —— 赋予模型“新知识”与“新灵魂” (3/27 - 3/31)
**核心目标**：掌握 PEFT (LoRA) 核心原理，熟练使用 Unsloth 加速训练，理解数据流处理。

- **T1-T3 (3/27-3/29): 基础跑通与 Alpaca 指令遵循**
  - **任务**：阅读 LoRA 论文，编写 `sft_train.py`。
  - **数据集**：`alpaca-gpt4-data-zh` (2000条)。
  - **产出**：第一个通用对话助手 LoRA 权重。
- **T4-T5 (3/30-3/31): 动态人格切换 (Meme LoRA)**
  - **任务**：针对 `zh-meme-sft-8k` 进行训练。
  - **数据集**：Meme 数据集。
  - **产出**：编写 `inference.py`，实现 LoRA 权重的动态加载与合并，对比 Alpaca vs Meme。

- **已完成**: 通用对话助手与 Meme 网友人格双重微调，掌握 LoRA 动态切换。

## 🟡 阶段二：DPO + LoRA —— 解决“不听话”的偏好对齐 (4/01 - 4/07)
**核心目标**: 理解 DPO 损失函数，掌握数据构造，消除基座偏好。

### T6: DPO 核心理论与公式推导 (面试重灾区)
- **导学资料**:
  - [论文]: [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)
  - [重点概念]: Bradley-Terry 模型, KL 散度约束, Log-Ratio 差值。
- **子任务**:
  - [ ] 推导 DPO 如何从 RLHF 的目标函数简化为不含 Reward Model 的形式。
  - [ ] 理解 $\beta$ (Beta) 参数对 KL 散度约束的影响。
- **通关标准 (Feynman Gate)**: 能够通俗解释 DPO 如何避开 Reward Model。

### T7: 数据工程：Pairwise (三元组) 构造
- **导学资料**:
  - [格式]: `{prompt, chosen, rejected}`。
- **子任务**:
  - [ ] 编写脚本构造三元组数据。

### T8: 权重合并与模型重铸
- **子任务**:
  - [ ] 使用 Unsloth 将阶段一的 Alpaca LoRA 永久合并入基座。

### T9: DPO 训练实战 (`dpo_train.py`)
- **子任务**:
  - [ ] 配置 `DPOTrainer`，利用 3090 的显存开启 4-bit DPO。

---
## 🔴 阶段三：GRPO + LoRA —— 智能体的自我进化 (4/08 - 4/15)
**核心目标**：探索 RL (强化学习) 在 LLM 中的应用，掌握 DeepSeek R1 核心算法 GRPO，实现基于规则的自我迭代。

- **T13-T15 (4/08-4/10): 强化学习基础与算法解析**
  - **任务**：理解 Policy Gradient, PPO 与 GRPO 的异同。
- **T16-T20 (4/11-4/15): 规则奖励函数设计与 GRPO 训练**
  - **任务**：设计 JSON 解析器奖励函数。编写 `grpo_train.py`。
  - **产出**：一个具备高成功率 Tool-Call 能力的 Agent 模型。

---
*注：每个阶段开始前，Agent 必须确认用户已掌握上阶段内容，不得跳步。*

