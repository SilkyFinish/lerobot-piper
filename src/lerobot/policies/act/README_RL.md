# 将ACT用于强化学习

本文件说明如何将ACT（Action Chunking Transformer）用于强化学习，特别是如何获得动作分布和对数概率。

## 核心问题

ACT原本是为模仿学习设计的，它直接输出动作序列，没有显式的概率分布。要将ACT用于强化学习，需要：

1. **获得动作分布**：能够从策略中采样动作（而不是确定性地输出）
2. **计算对数概率**：能够计算 `log π(a|s)`，这对于策略梯度算法（如PPO、SAC等）是必需的

## 解决方案

我们提供了 `modeling_act_rl.py`，它扩展了ACT以支持强化学习：

### 主要特性

1. **添加动作标准差头**：在ACT的输出层添加一个标准差头，用于构造动作分布
2. **支持latent采样**：在推理时也可以从VAE的latent分布中采样（如果`use_vae=True`）
3. **提供`sample_action_with_log_prob`方法**：返回动作、对数概率和均值

### 使用方法

```python
from lerobot.policies.act.modeling_act_rl import ACTPolicyForRL
from lerobot.policies.act.configuration_act import ACTConfig

# 创建配置
config = ACTConfig(
    # ... 你的配置 ...
)

# 创建支持RL的策略
policy = ACTPolicyForRL(
    config=config,
    use_action_std=True,  # 使用可学习的标准差头
    std_init=0.1,  # 标准差初始值
    sample_latent_in_inference=False,  # 推理时是否采样latent
)

# 训练时：采样动作并获取对数概率
actions, log_probs, means = policy.sample_action_with_log_prob(batch)
# actions: (B, chunk_size, action_dim)
# log_probs: (B, chunk_size) - 每个时间步的动作对数概率
# means: (B, chunk_size, action_dim) - 动作均值

# 推理时：使用确定性动作
action = policy.select_action(batch)  # 返回第一个动作 (B, action_dim)
```

### 实现细节

#### 1. 动作分布构造

对于每个时间步 `t` 和每个动作维度 `d`，我们使用独立的高斯分布：

```python
mean_td = means[:, t, d]  # 动作均值
std_td = stds[:, t, d]    # 动作标准差
dist = Normal(mean_td, std_td)
action_td = dist.rsample()  # 重参数化采样
log_prob_td = dist.log_prob(action_td)  # 对数概率
```

所有维度的对数概率求和：
```python
log_prob_t = sum(log_prob_td for d in range(action_dim))
```

#### 2. 与SAC的对比

SAC的Actor网络输出：
- 动作均值（mean）
- 动作标准差（log_std）

ACT的扩展版本也输出：
- 动作均值（通过原有的`action_head`）
- 动作标准差（通过新的`action_std_head`）

这样可以在每个时间步构造动作分布。

#### 3. VAE Latent采样（可选）

如果`use_vae=True`，ACT在训练时会从VAE的latent分布中采样。在推理时：
- `sample_latent=False`（默认）：使用零latent（确定性）
- `sample_latent=True`：从标准正态分布采样latent（随机性）

## 与强化学习算法的集成

### PPO示例

```python
# 在PPO的训练循环中
for epoch in range(num_epochs):
    # 采样轨迹
    for step in range(steps_per_epoch):
        # 使用ACT采样动作
        actions, log_probs_old, _ = policy.sample_action_with_log_prob(
            observations,
            sample_latent=True  # 训练时采样
        )
        
        # 执行动作，获得奖励
        rewards = env.step(actions[:, 0, :])  # 使用chunk的第一个动作
        
        # 存储到buffer
        buffer.store(observations, actions, rewards, log_probs_old)
    
    # PPO更新
    for _ in range(ppo_epochs):
        # 重新计算当前策略的对数概率
        _, log_probs_new, _ = policy.sample_action_with_log_prob(
            buffer.observations,
            sample_latent=True
        )
        
        # 计算重要性采样比率
        ratio = torch.exp(log_probs_new - buffer.log_probs_old)
        
        # PPO损失...
```

### SAC示例

如果要让ACT的分布更像SAC（每个时间步是独立的动作），可以：

```python
# 在SAC的训练循环中
# 只使用第一个时间步的动作
actions_chunk, log_probs_chunk, means_chunk = policy.sample_action_with_log_prob(
    observations,
    sample_latent=True
)
actions = actions_chunk[:, 0, :]  # (B, action_dim)
log_probs = log_probs_chunk[:, 0]  # (B,)

# 然后像正常的SAC一样训练
# ...
```

## 注意事项

1. **动作chunking**：ACT输出的是动作序列（chunk），而不是单个动作。如果用于需要单步动作的RL算法（如SAC），需要使用chunk的第一个动作。

2. **对数概率**：当前实现为每个时间步计算对数概率。如果只需要单步动作，使用第一个时间步的对数概率。

3. **训练稳定性**：标准差头需要合适的初始化。默认使用`std_init=0.1`，这通常能提供良好的训练稳定性。

4. **与原始ACT的兼容性**：`ACTPolicyForRL`继承自`ACTPolicy`，保持向后兼容。可以直接替换原有的策略类。

## 未来改进

1. **支持Tanh变换**：如果需要将动作限制在[-1, 1]范围内，可以添加Tanh变换（类似SAC）
2. **更灵活的分布类型**：支持其他分布类型（如Beta分布）
3. **多变量正态分布**：考虑使用真正的多变量正态分布（考虑动作维度之间的相关性）

## 参考资料

- ACT原始论文：Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware
- SAC实现：`src/lerobot/policies/sac/modeling_sac.py`
- ACT原始实现：`src/lerobot/policies/act/modeling_act.py`

