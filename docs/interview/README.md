# 面试准备文档

## 文档结构

本目录包含两类文档：

### 第一类：认知学习（便于理解项目）

| 文档 | 内容 | 适用场景 |
|------|------|----------|
| [01-项目概览.md](./01-项目概览.md) | 一句话介绍、核心问题、技术栈、关键指标 | 快速了解项目 |
| [02-技术深度.md](./02-技术深度.md) | 环境、Verifier、Reward、SFT、RL、评估的详细设计 | 深入技术细节 |

### 第二类：开发回顾（便于追溯过程）

| 文档 | 内容 | 适用场景 |
|------|------|----------|
| [03-调试过程.md](./03-调试过程.md) | 8 小时调试的时间线、发现的 5 个 bug、经验教训 | 展示问题解决能力 |
| [04-面试问答.md](./04-面试问答.md) | 常见面试问题及回答 | 准备面试回答 |

## 使用建议

### 快速准备（1 小时）

1. 阅读 [01-项目概览.md](./01-项目概览.md)，了解项目概况
2. 阅读 [04-面试问答.md](./04-面试问答.md)，准备常见问题回答

### 深入准备（2-3 小时）

1. 阅读 [02-技术深度.md](./02-技术深度.md)，理解技术细节
2. 阅读 [03-调试过程.md](./03-调试过程.md)，准备调试经验分享
3. 阅读 [04-面试问答.md](./04-面试问答.md)，准备所有问题回答

## 项目亮点

1. **完整 Benchmark**：stateful environment + verifier + reward + baselines
2. **SFT+RL 训练**：端到端的训练流程
3. **详细评估**：bucket 评估 + baseline 对比 + ablation 实验
4. **调试经验**：8 小时调试发现 5 个相互关联的 bug

## 可能的追问

### Q: 为什么 RL 没效果？

**A**: SFT 已达天花板（99.2%），RL 提升空间有限。另外，RL 训练只有 50 步，可能不够。

### Q: Baselines 为什么 score 更高？

**A**: Baselines 使用更保守的策略（只 reroute，不使用 delay/compensation），效率更高。SFT 模型使用更多样化的 action，增加了成本但提高了覆盖率。

### Q: 最大的困难是什么？

**A**: 8 小时调试 verifier bug。最初看到 95% 的失败案例都是 `action_budget_exceeded`，就认为是模型能力问题，尝试了各种 prompt 优化、数据优化、RL 训练，都没有效果。最后才发现是 verifier 的 bug：`len(trace) > max_actions` 把 `finalize_plan` 也算进去了。

### Q: 学到了什么？

**A**: 3 个教训：
1. **先检查基础设施，再怀疑模型**：看到失败率高，应该先验证 verifier 逻辑
2. **Bug 会相互掩盖**：verifier bug 导致 reward 错误，让人误以为是模型问题
3. **需要逐步验证**：应该按 环境 → verifier → reward → 数据 → 模型 的顺序验证

### Q: 如果再做一次，你会怎么做？

**A**: 我会：
1. 先写单元测试验证 verifier 逻辑
2. 用简单的测试用例验证环境行为
3. 确认基础设施正确后再训练模型
4. 记录每一步的预期和实际结果，及时发现异常

## 项目数据速查

| 指标 | 值 |
|------|-----|
| 模型 | Qwen3-1.7B-Instruct + LoRA |
| SFT 数据 | 3600 条 |
| 测试场景 | 600 个（4 个 bucket） |
| SFT Feasible | 99.2% |
| SFT Mean Score | -0.98 |
| GRPO Feasible | 99.2% |
| GRPO Mean Score | -0.98 |
| Baseline Score | -0.10 (myopic), -0.13 (priority_aware) |
| 训练时间 | SFT ~70 分钟, RL ~90 分钟 |
| 硬件 | 单卡 RTX 4090 D (24GB) |
| 代码量 | 51 Python 文件, ~1800 行核心代码 |
| 测试覆盖 | 49/49 通过 |

## 关键代码片段

### 环境：finalize_plan 不计入 budget

```python
# environment.py
if action_type != "finalize_plan":
    self.action_count += 1
```

### Verifier：只计非 finalize_plan 的 action

```python
# verifier.py
non_finalize_count = sum(1 for step in trace if step["type"] != "finalize_plan")
if non_finalize_count > max_actions:
    failure_reasons.append("action_budget_exceeded")
```

### Reward：三层评估

```python
# reward.py
final_score = -(
    ((1.0 - service_score) * 4.0)    # SLA 惩罚
    + (unresolved_count * 24.0)       # unfixable 惩罚
    + (1.0 - efficiency_score)        # 效率损失
)
```

### GRPO：DAPO filtering

```python
# 17_train_rl_grpo.py
# 如果所有 rollout 结果相同，跳过这个 prompt
base_scores = [s.get("base_score", -100) for s in shaping_details]
feasible_count = sum(1 for s in base_scores if s > -100)
infeasible_count = sum(1 for s in base_scores if s <= -100)

if feasible_count == 0 or infeasible_count == 0:
    # All same outcome → skip this prompt
    filtered_prompts += 1
    continue
```

## 调试时间线

| 时间 | 阶段 | 发现 |
|------|------|------|
| 0-2h | 初始训练 | SFT 训练完成，评估发现 95% 失败 |
| 2-4h | 尝试 prompt 优化 | 修改 prompt 强调 budget constraint，无效 |
| 4-6h | 尝试数据优化 | 添加 budget_aware 和 truncated traces，无效 |
| 6-7h | 尝试 RL 训练 | GRPO 训练 50 步，结果与 SFT 相同 |
| 7-8h | 深入分析 | 发现 verifier bug，修复后问题解决 |

## 5 个相互关联的 Bug

1. **Verifier bug**：`len(trace) > max_actions` 把 `finalize_plan` 也算进去了
2. **Environment 设计问题**：预算耗尽时拒绝 action 但不关闭 episode
3. **Batch decode bug**：left-padding 的 decoder-only 模型，batch decode 时取错 token
4. **Scenario 设计问题**：`max_actions` 可能小于 `order_count`
5. **Consequence Consistency bug**：auto-finalize 时增加 `invalid_action_count`，但 replay 时不一致

## Failure Taxonomy

| 类别 | 数量 | 说明 |
|------|------|------|
| unknown | 101 | 可行案例，score 良好 |
| over_optimizing_cost | 18 | 可行但成本较高 |
| incomplete_coverage | 1 | sla_crisis-029 |
| state_inconsistency | 1 | sla_crisis-029 |
| hallucinated_lane_id | 1 | sla_crisis-029 |
