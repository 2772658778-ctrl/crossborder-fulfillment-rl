# SFT 深度分析报告

## 1. 项目认知摘要

跨境履约优化 RL 项目：给定包含订单、库存、物流通道的场景，训练 LLM 生成 JSON 修复动作（reroute_shipment、reallocate_inventory 等）。核心约束：`reroute_shipment` 的 `lane_id` 必须匹配订单的 `destination`。Baseline（myopic 启发式）得分 -30.32，SFT + 后处理 -30.08，纯 SFT -100.0。

## 2. SFT 结果分析

### 维度 1：Prompt 改进是否生效？

**结论：训练 prompt 已改进，但评估 prompt 完全不同！**

| 对比项 | 训练 prompt (sft_dataset.py) | 评估 prompt (12_final_eval.py) |
|--------|------|------|
| `available_lanes` 每订单 | ✅ 有 | ❌ 无 |
| `IMPORTANT RULES` | ✅ 有 | ❌ 无 |
| 格式 | `订单ID (dest=XX, available_lanes=[...])` | `订单ID (status=XX, sla=XX, dest=XX)` |

**训练 prompt 示例：**
```
- inventory_stress-000-O-000 (dest=COUNTRY-06, available_lanes=['LANE-0009', 'LANE-0054', 'LANE-0078'])
```

**评估 prompt 示例：**
```
- inventory_stress-002-O-000 (status=unknown, sla=N/A, dest=COUNTRY-02)
```

**这是最严重的问题。** 模型在训练时学会了从 `available_lanes` 列表中选 lane_id，但评估时完全没有这个信息。模型被迫"猜测"有效 lane_id，导致大量无效动作。

### 维度 2：评估方法是否有问题？

**结论：评估本身合理，但 `fix_lane_ids` 后处理掩盖了模型的真实缺陷。**

- `fix_lane_ids` 的逻辑：如果模型生成的 lane_id 无效，根据 order 的 destination 找第一个匹配的 lane 替换
- 这意味着即使模型生成完全错误的 lane_id，后处理也能修复
- `score=-30.08` 是 SFT + 后处理的结果，不是纯 SFT 的能力

**评估流程中的其他问题：**
1. 评估脚本自动补 `finalize_plan`（如果模型没生成）——掩盖了模型不生成结束动作的问题
2. `max_new_tokens=2048` 对于平均 306 token 的训练响应足够，但模型只生成 5-6 个动作（训练平均 13.7 个）

### 维度 3：模型是否真正学会？

**结论：模型没有真正学会，存在 3 个关键失败模式。**

| 失败模式 | 表现 | 影响 |
|----------|------|------|
| **生成太少动作** | 训练 avg 13.7 个，模型生成 5-6 个 | 6/20 场景 action_budget_exceeded |
| **不生成 finalize_plan** | 0/20 输出包含 finalize_plan | 依赖评估脚本自动补 |
| **生成额外字段** | 部分输出添加 `dest` 字段（训练数据没有） | 格式不一致 |

**Bad case 分析（6/20 场景得分 -100.0）：**
- 全部 6 个 bad case 都有 `action_budget_exceeded`（模型生成的动作数超过 max_actions）
- 全部 6 个都有 `missing_finalize_plan`
- 全部 6 个都有 `trace_replay_mismatch`
- 4/6 有 `missing_terminal_disposition`

### 维度 4：数据质量是否有问题？

**结论：数据质量本身没问题，但存在覆盖度和多样性缺陷。**

**数据质量检查：**
- ✅ 所有 response 的 lane_id 都在 available_lanes 中（10276 个 reroute_shipment，0 个不匹配）
- ✅ 所有 response 都以 finalize_plan 结尾（820/820 = 100%）
- ✅ action 字段名全部使用 `type`（不是 `action`）

**数据覆盖度问题：**
- 训练数据只有 15 个唯一 lane_id（来自 myopic baseline 的选择）
- 训练场景有 54 个唯一 lane_id
- 测试场景有 80 个唯一 lane_id（26 个从未在训练中出现）
- 训练数据只使用了 27% 的可用 lane_id（15/54）

**数据多样性问题：**
- 所有训练数据来自 myopic baseline（贪心策略）
- 每个场景只选"最优"lane，不探索其他有效 lane
- 模型只见过每个 destination 的 1-2 个 lane，不是全部有效 lane

## 3. 根因排序

| 排序 | 根因 | 严重度 | 说明 |
|------|------|--------|------|
| **1** | **训练/评估 prompt 不匹配** | 🔴 致命 | 评估 prompt 缺少 available_lanes，模型无法知道哪些 lane 有效 |
| **2** | **模型生成动作数不足** | 🟠 严重 | 训练 avg 13.7 个，模型只生成 5-6 个 |
| **3** | **训练数据 lane 覆盖不足** | 🟡 中等 | 只用了 15/54 个 lane，模型没见过大部分有效 lane |
| **4** | **模型不生成 finalize_plan** | 🟡 中等 | 评估脚本自动补，但说明模型没学会完整流程 |

## 4. 改进建议

### 立即可做（修复评估）

**4.1 统一评估 prompt 与训练 prompt**

修改 `scripts/12_final_eval.py` 的 `generate_response` 函数，在评估 prompt 中添加 `available_lanes` 和 `IMPORTANT RULES`：

```python
# 在构建 order_summary 时，添加 available_lanes
dest_to_lanes = {}
for lane_id, lane in lanes.items():
    dest = lane.get("destination")
    if dest:
        dest_to_lanes.setdefault(dest, []).append(lane_id)

order_summary = []
for order_id, order in list(orders.items())[:20]:
    destination = order.get("destination", "N/A")
    available_lanes = dest_to_lanes.get(destination, [])
    order_summary.append(f"  - {order_id} (dest={destination}, available_lanes={available_lanes})")
```

同时添加 `IMPORTANT RULES` 部分。

### 短期改进（提升模型能力）

**4.2 增加训练数据的 lane 多样性**

- 对每个场景，不只用 myopic baseline 选的 lane，而是为每个 order 随机选一个有效 lane
- 确保训练数据覆盖所有 54 个训练 lane_id（而不是只有 15 个）

**4.3 增加动作数量的训练信号**

- 当前训练数据 avg 13.7 个动作，但模型只生成 5-6 个
- 可以在 prompt 中明确说明："You must generate exactly N actions (one per order) plus finalize_plan"

**4.4 数据增强：增加 adversarial 数据**

- 当前 820 条数据中只有 20 条 adversarial
- 增加更多边界情况：max_actions < orders、多种 lane 选择等

### 中期改进（RL 阶段）

**4.5 用 RL 微调 SFT 模型**

- SFT 只能模仿 baseline，RL 可以探索更好的策略
- 当前 RL 训练在单 GPU 上受阻（OOM），需要优化

## 5. 验证实验建议

```bash
# 实验 1：统一 prompt 后重新评估（预期：纯 SFT score 从 -100 提升到 -40 以内）
python scripts/12_final_eval.py --num-samples 20

# 实验 2：增加数据多样性后重新训练
python scripts/05_build_sft_data.py  # 需要修改以增加 lane 多样性
python scripts/06_train_sft.py
python scripts/12_final_eval.py --num-samples 20

# 实验 3：检查模型在统一 prompt 下的动作数量
# 在 eval 中打印模型生成的动作数量，确认是否达到 13+ 个
```
