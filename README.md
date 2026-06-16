# CrossBorder-Fulfillment-RL

基于 LLM 的跨境物流履约规划 RL 训练 Benchmark。

## 项目简介

本项目构建了一个 stateful（有状态）的多订单跨境物流履约重规划 Benchmark，用于训练 LLM 代理在真实状态变更环境下做出全局最优决策。

### 核心问题

**输入**：8-20 个受干扰的跨境订单（库存不足、航线拥堵、海关延迟等）

**输出**：一组修正 action（重新路由、重新分配库存、延迟、补偿等）

**约束**：有限的 action budget（12-20 个 action）

**目标**：综合优化 SLA、成本、补偿和库存健康

### 为什么选择这个场景？

跨境物流有几个特点适合做 RL 研究：

1. **有状态**：每次 action 都会改变环境状态（库存、航线容量、预算等）
2. **多目标**：需要平衡 SLA、成本、补偿、库存健康等多个目标
3. **硬约束**：不能出现负库存、预算溢出等违反物理约束的情况
4. **全局决策**：需要在所有订单之间做权衡，而不是逐个订单独立决策

## 核心特性

- **有状态环境**：inventory、lane、budget、customs 等真实状态变更
- **6 种 Action**：reroute_shipment、reallocate_inventory、split_order、delay_promise、offer_compensation、finalize_plan
- **4 部分 Verifier**：legality、completion、consequence_consistency、business_quality
- **3 层 Reward**：feasibility gate → service gate → efficiency score
- **4 类 Scenario**：low_disruption、inventory_stress、multi_constraint_conflict、sla_crisis
- **Bucket 评估**：按场景类型分组分析性能

## 算法设计

### 1. 环境设计（Environment）

#### 状态空间

```python
state = {
    "orders": {...},           # 订单状态（destination, assigned_warehouse, terminal_disposition）
    "inventory": {...},        # 库存（warehouse_id → sku_id → units）
    "inventory_health": {...}, # 安全库存
    "lanes": {...},            # 航线（capacity, base_cost, transit_days）
    "customs": {...},          # 海关（inspection_risk, avg_clearance_delay_days）
    "budget": {...},           # 预算（compensation_remaining, expedite_remaining）
    "metrics": {...},          # 累计指标（fulfillment_cost, compensation_cost, inventory_penalty）
    "trace": [],               # action 历史
    "episode_closed": False,   # episode 是否结束
}
```

#### Action 空间

| Action | 参数 | 效果 |
|--------|------|------|
| `reroute_shipment` | order_id, lane_id | 重新路由到新航线，消耗 lane capacity |
| `reallocate_inventory` | order_id, warehouse_id | 重新分配到新仓库，消耗库存 |
| `split_order` | order_id, split_template_id | 拆分订单（two-warehouse 或 backorder） |
| `delay_promise` | order_id, delay_tier | 延迟交付（+1/+2/+3/+5 天），标记 SLA breach |
| `offer_compensation` | order_id, compensation_tier | 提供补偿（none/coupon/free_shipping/partial/full_refund） |
| `finalize_plan` | 无 | 关闭 episode |

#### 关键设计：finalize_plan 不计入 budget

```python
# environment.py
if action_type != "finalize_plan":
    self.action_count += 1
```

**原因**：`finalize_plan` 是 episode 的结束标志，不是真正的状态变更 action。如果计入 budget，模型会因为担心超限而不敢执行必要的 action。

#### 关键设计：Auto-finalize

```python
# environment.py
if action_type != "finalize_plan" and self.action_count >= self.max_actions:
    self.done = True
    self.state["episode_closed"] = True
    self.state["trace"].append({"type": "finalize_plan"})
    return {"state": deepcopy(self.state), "done": True, "accepted": False, "error": "action_budget_exceeded"}
```

**原因**：当 budget 耗尽时，环境自动关闭 episode，而不是让模型继续生成无效 action。这避免了 `action_budget_exceeded` 错误。

### 2. Verifier 设计

#### 四部分 Verifier

```python
# verifier.py
def verify_episode(initial_state, trace, final_state, max_actions):
    legality = _verify_legality(trace, final_state, max_actions)
    completion = _verify_completion(trace, final_state)
    consistency = _verify_consequence_consistency(initial_state, trace, final_state, max_actions)
    business = _verify_business_quality(final_state)
    return {"legality": legality, "completion": completion, 
            "consequence_consistency": consistency, "business_quality": business}
```

#### Legality 检查

- 负库存检查
- 预算溢出检查
- **Action budget 检查**（只计非 finalize_plan 的 action）

```python
# verifier.py
non_finalize_count = sum(1 for step in trace if step["type"] != "finalize_plan")
if non_finalize_count > max_actions:
    failure_reasons.append("action_budget_exceeded")
```

#### Completion 检查

- 所有订单必须有 `terminal_disposition`
- trace 必须以 `finalize_plan` 结尾
- `episode_closed` 必须为 `True`

#### Consequence Consistency 检查

重放 trace，比较 replay 后的状态与 final_state：

```python
# verifier.py
replay_env = FulfillmentEnv(initial_state=deepcopy(initial_state), max_actions=max_actions)
replay_env.reset()
for step in trace:
    result = replay_env.step(step)
    if not result["accepted"] and step["type"] != "finalize_plan":
        failure_reasons.append(f"rejected_action:{result['error']}")
        break
if not _states_match(replay_env.state, final_state):
    failure_reasons.append("trace_replay_mismatch")
```

#### Business Quality 检查

- 检查 `acknowledged_unfixable` 是否合理（不能 recoverable 的订单才能标记为 unfixable）
- 检查 episode 是否关闭

### 3. Reward 设计

#### 三层 Reward

```python
# reward.py
def compute_plan_score(verifier_result, final_state, scales, base_penalty, ...):
    # Layer 1: Feasibility Gate
    feasibility_passed = (legality.passed and completion.passed 
                         and consequence_consistency.passed and business_quality.passed)
    if not feasibility_passed:
        return {"final_score": -100.0}  # 不可行直接返回 -100
    
    # Layer 2: Service Gate
    service_penalty = sum(base_penalty * (1 + priority_weight) for order in breached_orders)
    service_score = 1.0 - min(service_penalty / scales["service_scale"], 1.0)
    
    # Layer 3: Efficiency Score
    efficiency = normalize_efficiency(cost, compensation, inventory_penalty, scales)
    efficiency_score = 1.0 - (efficiency["cost"] * 0.45 + efficiency["compensation"] * 0.20 
                              + efficiency["inventory"] * 0.35)
    
    # 最终 score
    final_score = -((1 - service_score) * 4.0 + unresolved_count * 24.0 + (1 - efficiency_score))
    return {"final_score": final_score}
```

#### Reward 归一化

使用 dev set 的 baseline rollout 计算归一化参数：

```python
scales = {
    "service_scale": max(service_penalties),  # dev set 最大 service penalty
    "cost_scale": max(costs),                 # dev set 最大 cost
    "compensation_scale": max(compensations), # dev set 最大 compensation
    "inventory_scale": max(inventory_penalties), # dev set 最大 inventory penalty
}
```

### 4. SFT 数据生成

#### 数据来源

| 来源 | 占比 | 说明 |
|------|------|------|
| myopic | 11% | 贪心策略（选最便宜的 lane） |
| priority_aware | 11% | 优先级策略（高优先级先处理） |
| diverse | 33% | 随机选择 valid lane |
| adversarial | 11% | 对抗性策略（delay 高优先级，compensation 低优先级） |
| budget_aware | 22% | 预算感知策略（提前停止） |
| truncated | 11% | 截断 trace（模拟提前终止） |

#### Prompt 设计

```
Repair this fulfillment plan. Generate a JSON array of actions.

Max actions: 20 (CRITICAL: do NOT exceed this limit)
Orders (16):
  - O-000 dest=COUNTRY-06 lanes=['LANE-0009', 'LANE-0054', 'LANE-0078']
  ...

CRITICAL RULES:
1. reroute_shipment: lane_id MUST be from the order's lanes list. NEVER invent a lane_id.
2. reallocate_inventory: warehouse_id MUST be a valid warehouse.
3. Each order needs exactly ONE terminal action (reroute, reallocate, split, delay, or compensate).
4. BUDGET: Generate exactly Max actions non-finalize actions, then end with finalize_plan.
5. Always end with {"type":"finalize_plan"}.
6. Valid action types: reroute_shipment, reallocate_inventory, split_order, delay_promise, offer_compensation, finalize_plan.
```

### 5. RL 训练（GRPO）

#### GRPO 算法

```python
def grpo_step(model, ref_model, tokenizer, prompts, scenarios, ...):
    for prompt, scenario in zip(prompts, scenarios):
        # 1. 生成 K 个 rollout
        responses = generate_rollouts(model, tokenizer, prompt, n=rollout_k)
        
        # 2. 计算 reward
        rewards = [compute_reward(r, scenario) for r in responses]
        
        # 3. DAPO 过滤：如果所有 rollout 结果相同，跳过
        if all_same_outcome(rewards):
            continue
        
        # 4. 计算 advantage（相对 baseline）
        advantages = [r - baseline.get_baseline() for r in rewards]
        
        # 5. 计算 loss（PPO clip）
        for response, advantage in zip(responses, advantages):
            log_prob = compute_log_prob(model, response)
            ref_log_prob = compute_log_prob(ref_model, response)
            ratio = exp(log_prob - ref_log_prob)
            clipped_ratio = clamp(ratio, 1 - epsilon, 1 + epsilon)
            loss = -min(ratio * advantage, clipped_ratio * advantage)
```

#### DAPO Filtering

DAPO (Direct Alignment from Preferences with Filtering) 的核心思想：

- 如果所有 rollout 都成功或都失败，这个 prompt 对训练没有帮助
- 只保留有 mixed outcome 的 prompt（既有成功也有失败）
- 这提高了训练效率

## 评估结果

### 主要结果

| 模型 | Feasible | Mean Score | 说明 |
|------|----------|------------|------|
| Myopic Baseline | 100% | -0.10 | 贪心策略，选最便宜的 lane |
| Priority-Aware Baseline | 100% | -0.13 | 优先级策略，高优先级先处理 |
| SFT (Qwen3-1.7B) | 99.2% | -0.98 | SFT 训练 3 epochs |
| SFT+RL (GRPO) | 99.2% | -0.98 | GRPO 训练 50 步 |

### Bucket 分布

| Bucket | SFT Mean Score | GRPO Mean Score |
|--------|----------------|-----------------|
| inventory_stress | -0.11 | -0.11 |
| low_disruption | -0.15 | -0.15 |
| multi_constraint_conflict | -0.09 | -0.09 |
| sla_crisis | -0.25 | -0.25 |

### 关键发现

- **SFT 已达天花板**：99.2% feasible，RL 无法进一步提升
- **Baselines 更保守**：使用更少的 action 类型，效率更高（-0.10 vs -0.98）
- **SFT 模型更多样化**：使用 delay、compensation 等 action，增加了成本但提高了覆盖率

### Failure Taxonomy

| 类别 | 数量 | 说明 |
|------|------|------|
| unknown | 101 | 可行案例，score 良好 |
| over_optimizing_cost | 18 | 可行但成本较高 |
| incomplete_coverage | 1 | sla_crisis-029 |
| state_inconsistency | 1 | sla_crisis-029 |
| hallucinated_lane_id | 1 | sla_crisis-029 |

## 快速开始

### 环境要求

- Python 3.10+
- PyTorch 2.0+
- transformers、peft、datasets
- 单卡 GPU（建议 24GB 显存）

### 安装

```bash
pip install -r requirements.txt
pip install -e .
```

### 数据生成

```bash
python scripts/01_build_world.py
python scripts/02_generate_scenarios.py
python scripts/03_run_baselines.py
python scripts/04_compute_reward_scales.py
python scripts/05_build_sft_data.py
```

### SFT 训练

```bash
python scripts/06_train_sft.py
```

### RL 训练

```bash
# 使用 shaped reward（默认）
python scripts/17_train_rl_grpo.py --steps 50

# 使用 pure reward（spec-compliant）
python scripts/17_train_rl_grpo.py --steps 50 --pure-reward
```

### 评估

```bash
python scripts/18_eval_fast.py --samples 30
python scripts/19_eval_baselines.py --samples 30
```

### 分析

```bash
python scripts/20_run_ablations.py
python scripts/21_analyze_failures.py
python scripts/22_demo_examples.py
```

## 项目结构

```
crossborder_fulfillment_rl/
├── configs/                    # YAML 配置文件
├── data/                       # 生成的数据
│   └── processed/
│       ├── worlds/             # 基础世界定义
│       ├── scenarios/          # 训练/测试场景
│       ├── baseline_rollouts/  # Baseline 轨迹
│       ├── reward_scales/      # Reward 归一化参数
│       └── sft/                # SFT 训练数据
├── scripts/                    # 训练和评估脚本
│   ├── 01_build_world.py       # 生成基础世界
│   ├── 02_generate_scenarios.py# 生成场景
│   ├── 03_run_baselines.py     # 运行 Baseline
│   ├── 04_compute_reward_scales.py # 计算 Reward 参数
│   ├── 05_build_sft_data.py    # 构建 SFT 数据
│   ├── 06_train_sft.py         # SFT 训练
│   ├── 17_train_rl_grpo.py     # RL 训练 (GRPO)
│   ├── 18_eval_fast.py         # 快速评估
│   ├── 19_eval_baselines.py    # Baseline 评估
│   ├── 20_run_ablations.py     # Ablation 实验
│   ├── 21_analyze_failures.py  # Failure taxonomy
│   └── 22_demo_examples.py     # Demo examples
├── src/crossborder_fulfillment_rl/
│   ├── environment.py          # 有状态环境
│   ├── verifier.py             # 4 部分 Verifier
│   ├── reward.py               # 3 层 Reward
│   ├── baselines.py            # Baseline 策略
│   ├── evaluation.py           # Bucket 评估
│   ├── scenario_builder.py     # 场景生成
│   ├── sft_dataset.py          # SFT 数据构建
│   └── tools.py                # 只读工具
└── tests/                      # 单元测试（49 个）
```

## 工程细节

### 1. finalize_plan 不计入 budget

**问题**：如果 `finalize_plan` 计入 budget，模型会因为担心超限而不敢执行必要的 action。

**解决**：在 environment 和 verifier 中都排除 `finalize_plan`。

```python
# environment.py
if action_type != "finalize_plan":
    self.action_count += 1

# verifier.py
non_finalize_count = sum(1 for step in trace if step["type"] != "finalize_plan")
```

### 2. Auto-finalize

**问题**：当 budget 耗尽时，环境拒绝 action 但不关闭 episode，模型不知道何时停止。

**解决**：环境自动关闭 episode。

```python
if action_type != "finalize_plan" and self.action_count >= self.max_actions:
    self.done = True
    self.state["episode_closed"] = True
    self.state["trace"].append({"type": "finalize_plan"})
```

### 3. Batch decode

**问题**：left-padding 的 decoder-only 模型，batch decode 时取错 token。

**解决**：跳过 input tokens。

```python
input_len = inputs["input_ids"].shape[1]
response_tokens = outputs[i][input_len:]
```

### 4. max_actions >= order_count

**问题**：`max_actions` 可能小于 `order_count`，导致部分订单无法处理。

**解决**：确保 `max_actions >= order_count`。

```python
max_actions = max(order_count, rng.randint(12, 20))
```

## 已知限制

- SFT 模型已达到天花板（99.2% feasible），RL 无法进一步提升
- Baselines 使用更保守的策略，效率 score 更高（-0.10 vs -0.98）
- 存在 1 个失败案例（0.8%），原因是模型偶尔 hallucinate lane_id

## 许可证

本项目仅供学习和研究使用。
