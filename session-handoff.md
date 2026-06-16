# Session Handoff

## Current Objective

- Goal: 分析失败案例，改进 SFT 数据
- Current status: SFT 模型达到 65.8% 可行率，34.2% 失败主要因 action_budget_exceeded

## 已完成的工作（2026-06-15 ~ 2026-06-16）

### SFT 修复 ✅
- 重新生成数据：2800 条，28.6% adversarial
- 修复 prompt 格式：强化 available_lanes 约束
- 修复 `_format_scenario_context` bug（scenario 对象用 `state` 而非 `initial_state`）
- 重新训练：Qwen3-1.7B + LoRA，3 epochs，loss 0.66 → 0.034

### SFT 评估结果 ✅
| 指标 | 值 |
|------|-----|
| Parse rate | 100% |
| Zero invalid lanes | 100% |
| Feasible | 65.8% |
| Mean score | -34.26 |

### RL 训练尝试 ✅（无改善）
1. **verl + vllm**: OOM，确认单 GPU 不可行
2. **trl RLOOTrainer**: 版本兼容问题
3. **手写 GRPO (v1)**: advantage=0，无学习
4. **手写 GRPO (v2) + DAPO**: 30 步训练，结果与 SFT 相同

### 失败案例分析 ✅
| 失败原因 | 数量 | 占比 |
|---------|------|------|
| action_budget_exceeded | 40 | 97.6% |
| missing_terminal_disposition | 32 | 78.0% |
| trace_replay_mismatch | 9 | 22.0% |

**关键发现**: 模型生成 14-19 个 actions，但 max_actions 通常是 12-20。模型不知道何时停止。

## 当前状态

### 模型状态
| Checkpoint | 说明 |
|------------|------|
| outputs/checkpoints/sft-1.7b | SFT 模型（当前最佳） |
| outputs/checkpoints/rl-1.7b-grpo | RL 模型（与 SFT 相同） |

### 评估结果
| 方法 | Mean Score | Feasible |
|------|-----------|----------|
| SFT (Qwen3-1.7B) | -34.26 | 65.8% |
| RL (DAPO) | -34.26 | 65.8% |
| Baseline (myopic) | -30.32 | N/A |

### Bucket 分析
| Bucket | Mean Score | Legality |
|--------|-----------|----------|
| inventory_stress | -30.08 | 70.00% |
| low_disruption | -36.75 | 63.33% |
| multi_constraint_conflict | -43.37 | 56.67% |
| sla_crisis | -26.85 | 76.67% |

## 下一步建议

### 优先级 1: 分析 action_budget_exceeded
- 检查模型生成的 actions 数量分布
- 分析为什么模型生成太多 actions
- 可能的修复：
  - 在 prompt 中明确 max_actions 限制
  - 在 SFT 数据中添加 "提前终止" 的示例
  - 修改 reward 函数，对超出 budget 的 actions 给负奖励

### 优先级 2: 改进 SFT 数据
- 添加更多 "适时终止" 的示例
- 确保每个 order 都有 terminal_disposition
- 减少不必要的 actions

### 优先级 3: 更多 RL 训练
- 如果 SFT 数据改进后仍有问题，尝试 100-200 步 RL 训练
- 增大学习率到 1e-5

## 文件状态

| 文件/目录 | 状态 | 说明 |
|-----------|------|------|
| data/processed/sft/train.jsonl | ✅ | 2800 条，28.6% adversarial |
| outputs/checkpoints/sft-1.7b | ✅ | SFT 模型 |
| outputs/checkpoints/rl-1.7b-grpo | ✅ | RL 模型（与 SFT 相同） |
| outputs/evaluation/sft_1.7b_eval.json | ✅ | SFT 评估结果 |
| outputs/evaluation/rl_1.7b_dapo_eval.json | ✅ | RL 评估结果 |

## Disk Configuration

| Disk | Mount | Size | Used | Available |
|------|-------|------|------|-----------|
| System | / | 30GB | ~15GB | ~14GB |
| Data | ./data | 130GB | ~29GB | ~102GB |

## Next Session Startup

1. Read `AGENTS.md`
2. Read `feature_list.json` 和 `progress.md`
3. Run `python scripts/verify_repo.py`
4. 分析 action_budget_exceeded 问题
5. 改进 SFT 数据
