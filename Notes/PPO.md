# PPO 算法详解及在 LLM 训练中的应用

## 一、PPO 是什么

PPO（Proximal Policy Optimization，近端策略优化）是 OpenAI 于 2017 年提出的强化学习算法。它是 **TRPO（Trust Region Policy Optimization）** 的简化版，核心思想是：**在更新策略时，既要让策略改进，又不能让新旧策略差异太大**。

---

## 二、PPO 核心公式详解

### 1. 策略梯度基础

传统策略梯度（Policy Gradient）的目标函数：

$$L^{PG}(\theta) = \hat{\mathbb{E}}_t \left[ \log \pi_\theta(a_t|s_t) \cdot \hat{A}_t \right]$$

**各元素含义：**
- $\theta$：策略网络的参数
- $\pi_\theta(a_t|s_t)$：策略网络，表示在状态 $s_t$ 下选择动作 $a_t$ 的概率
- $\hat{A}_t$：**优势函数（Advantage）**，表示当前动作比平均动作好多少
- $\hat{\mathbb{E}}_t$：对时间步 $t$ 的期望/平均

---

### 2. PPO-Clip 目标函数（最常用版本）

$$\boxed{L^{CLIP}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t \right) \right]}$$

**关键元素拆解：**

#### 2.1 概率比率 $r_t(\theta)$

$$r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$$

- **分子** $\pi_\theta(a_t|s_t)$：**新策略**在当前状态下选择动作的概率
- **分母** $\pi_{\theta_{old}}(a_t|s_t)$：**旧策略**（收集数据时的策略）选择动作的概率
- **含义**：衡量新策略相对于旧策略，选择该动作的概率变化了多少倍
  - $r_t(\theta) > 1$：新策略更倾向于选这个动作
  - $r_t(\theta) < 1$：新策略更不可能选这个动作

#### 2.2 Clip 操作

$$\text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)$$

- **$\epsilon$**：超参数，通常设为 0.1 或 0.2
- **作用**：将概率比率限制在 $[1-\epsilon, 1+\epsilon]$ 范围内
  - 如果 $r_t(\theta) < 1-\epsilon$，取 $1-\epsilon$
  - 如果 $r_t(\theta) > 1+\epsilon$，取 $1+\epsilon$
  - 否则保持 $r_t(\theta)$ 不变

#### 2.3 min 操作

$$\min\left( r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t \right)$$

这是 PPO 的核心设计！它选择 **未裁剪值** 和 **裁剪值** 中较小（或更保守）的那个：

| 情况 | $\hat{A}_t > 0$（动作好） | $\hat{A}_t < 0$（动作差） |
|------|-------------------------|-------------------------|
| 新策略概率比太大 | *用 clipped 值限制增长* | 用未裁剪值（惩罚更狠） |
| 新策略概率比太小 | 用未裁剪值（继续鼓励） | *用 clipped 值限制减小* |

**核心思想**：对于好的动作，不要过度鼓励；对于差的动作，不要过度惩罚。保持策略更新的"保守性"。

---

### 3. 完整 PPO 损失函数

实际训练时，PPO 通常包含三个部分：

$$\boxed{L^{PPO}(\theta) = L^{CLIP}(\theta) - c_1 L^{VF}(\theta) + c_2 S[\pi_\theta](s_t)}$$

| 项 | 公式 | 含义 |
|----|------|------|
| $L^{CLIP}(\theta)$ | 上面讲的 | **策略损失**：让好的动作更可能被选 |
| $L^{VF}(\theta)$ | $(V_\theta(s_t) - V_t^{target})^2$ | **价值函数损失**：让状态价值估计更准确 |
| $S[\pi_\theta](s_t)$ | @1 | **熵奖励**：鼓励探索，防止策略过早收敛 |
| $c_1, c_2$ | 超参数 | 控制各项的权重 |

@1: $-\sum_a \pi_\theta(a|s)\log\pi_\theta(a|s)$ 

---

### 4. 优势函数 $\hat{A}_t$ 的计算

PPO 常用 **GAE（Generalized Advantage Estimation）** 计算优势：

$$\hat{A}_t^{GAE(\gamma, \lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}^V$$

其中：
- $\delta_t^V = r_t + \gamma V(s_{t+1}) - V(s_t)$：TD 残差
- $\gamma$：折扣因子（未来奖励的衰减率）
- $\lambda$：GAE 参数，控制偏差-方差权衡（0 = 高偏差低方差，1 = 低偏差高方差）

---

## 三、PPO 在 LLM 训练中的应用（RLHF）

### 1. RLHF 流程回顾

```
Step 1: SFT（监督微调）    →  基础对话模型
Step 2: 训练奖励模型(RM)   →  学会打分
Step 3: PPO 强化学习      →  用 RM 的反馈优化模型
```

### 2. LLM 场景下的 PPO 改造

在 LLM 中，概念对应关系：

| 强化学习概念 | LLM 对应 |
|-------------|---------|
| 状态 $s_t$ | 当前 token 之前的上下文（prompt + 已生成的 token） |
| 动作 $a_t$ | 要生成的下一个 token |
| 策略 $\pi_\theta$ | 语言模型（输出 token 概率分布） |
| 环境 | 无，是单步决策 |
| 奖励 $R$ | 奖励模型对生成完整句子的打分 |
| 回合（Episode） | 生成一个完整回答 |

### 3. 具体公式适配

#### 3.1 策略比率

$$r_t(\theta) = \frac{\pi_\theta^{RL}(y|x)}{\pi^{SFT}(y|x)}$$

- $\pi_\theta^{RL}(y|x)$：当前 RL 模型生成回答 $y$ 的概率
- $\pi^{SFT}(y|x)$：SFT 模型（参考模型）生成回答 $y$ 的概率
- **为什么要除以 SFT 概率？** 防止 RL 模型偏离原始语言模型太远，保持语言能力的"锚点"

#### 3.2 RLHF 的 PPO 目标函数

$$L_{RLHF}^{CLIP} = \hat{\mathbb{E}}_{(x,y)\sim D_{RL}} \left[ \min\left( r(\theta)A^{RM}(x,y), \text{clip}(r(\theta), 1-\epsilon, 1+\epsilon)A^{RM}(x,y) \right) \right]$$

**关键变化：**
- 优势函数 $A^{RM}(x,y)$ 通常直接用奖励模型的分数（有时减去基线）
- 通常还会加 **KL 散度惩罚**：

$$L_{total} = L_{RLHF}^{CLIP} - \beta \cdot \mathbb{KL}[\pi^{SFT} || \pi_\theta^{RL}]$$

KL 惩罚确保 RL 模型不会离 SFT 模型太远，保持语言流畅性。

### 4. InstructGPT/ChatGPT 的实现细节

InstructGPT 论文中的实际目标：

$$\text{objective} = \mathbb{E}_{(x,y)\sim D_{\pi_\theta^{RL}}} \left[ R(x,y) \right] - \beta \cdot \mathbb{KL}[\pi^{SFT}(y|x) || \pi_\theta^{RL}(y|x)]$$

其中 $R(x,y)$ 是奖励模型的输出。

PPO 用于优化这个目标，同时用 Clip 机制控制每步更新的幅度。

---

## 四、PPO vs 其他算法

| 特性 | PPO | TRPO | DQN | A3C |
|------|-----|------|-----|-----|
| 策略类型 | 随机策略 | 随机策略 | 确定性 | 随机策略 |
| 单步计算复杂度 | $O(1)$ | $O(n^3)$（共轭梯度） | $O(1)$ | $O(1)$ |
| 样本效率 | 中 | 高 | 高 | 低 |
| 实现难度 | 简单 | 复杂 | 简单 | 简单 |
| 连续动作 | ✅ | ✅ | ❌ | ✅ |
| 离散动作 | ✅ | ✅ | ✅ | ✅ |

**PPO 的优势：**
1. 实现简单（几行代码的改动）
2. 超参数不敏感
3. 样本效率可接受
4. 适合大规模并行（LLM 训练必需）

---

## 五、总结

PPO 的核心是 **Clip 机制**：

$$\min\left( r_t\hat{A}_t, \text{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat{A}_t \right)$$

- $r_t$：新旧策略的概率比
- $\epsilon$：限制更新幅度的超参数
- $\min$：取保守值，防止过度优化
- $\hat{A}_t$：优势函数，告诉算法动作好坏

在 LLM 中，PPO 让模型在 **保持语言流畅性**（通过 KL 惩罚锚定 SFT 模型）的前提下，学习 **生成高奖励的回答**（符合人类偏好）。

这也是 ChatGPT 等模型"对齐"人类价值观的关键技术之一。