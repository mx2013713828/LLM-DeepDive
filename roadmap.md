# 🗺️ LLM 学习路线图与进度追踪

| 日期 | 阶段 | 任务描述 | 状态 | 笔记/成果 |
| :--- | :--- | :--- | :--- | :--- |
| 03-27 | 阶段一 | 环境检查、数据/模型路径确认 | ✅ 已完成 | 环境 Python 3.10, 3090-24G, Unsloth |
| 03-27 | 阶段一 | SFT 基础：Alpaca-zh 训练脚本编写 | ✅ 已完成 | 全量训练 1 Epoch，Loss 显著下降，推理逻辑完美 |
| 03-28 | 阶段一 | LoRA 论文阅读与数学推导 | ✅ 已完成 | 掌握了低秩分解、推理合并及 alpha 缩放逻辑 |
| 03-29 | 阶段一 | 动态人格切换 (Meme LoRA) | ✅ 已完成代码编写 | 已创建 `sft_train_meme.py` |
| 03-30 | 阶段一 | 双重 LoRA 动态加载与切换实验 | ✅ 已完成 | 已实现 `inference_multi.py` 并对比效果 |
| 03-30 | 阶段一 | Meme-LoRA 训练与推理对比 | ✅ 已完成 | 成功捕捉到模型的人格转变 |
| 04-01 | 阶段二 | DPO 理论学习与基座模型合并 | ⏳ 待开始 | 准备进入偏好对齐阶段 |
| ... | ... | ... | ... | ... |

## 🎓 论文阅读清单
- [ ] **LoRA**: Low-Rank Adaptation of Large Language Models
- [ ] **DPO**: Direct Preference Optimization
- [ ] **GRPO**: Group Relative Policy Optimization (DeepSeek-V3/R1 Tech Report)

## 🏆 学习成果确认记录
- [2026-03-27] 项目初始化，确立 20 天硬核计划。
