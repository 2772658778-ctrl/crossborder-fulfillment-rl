# Next Session Prompt

## 任务：系统性调整，解决核心问题

### 背景
CrossBorder-Fulfillment-RL 项目已经花了 8+ 小时，核心问题（action_budget_exceeded）仍未解决。需要系统性调整，而不是完全重构。

**工作目录**: `./crossborder_fulfillment_rl`  
**Python**: `python`  
**GPU**: NVIDIA GeForce RTX 4090 D (24GB)  
**环境变量**: `export LD_LIBRARY_PATH=/path/to/conda/lib:$LD_LIBRARY_PATH`、`export HF_HUB_OFFLINE=1`  
**Spec/Plan**: `./docs/superpowers/specs/2026-06-12-crossborder-fulfillment-rl-design.md` 和 `./docs/superpowers/plans/2026-06-12-crossborder-fulfillment-rl-implementation-plan.md`

### 当前状态（已完成）

| 组件 | 状态 | 说明 |
|------|------|------|
| Phase 1 (Benchmark Loop) | ✅ 完成 | world, scenarios, tools, environment, verifier, reward, baselines, evaluation |
| SFT 数据 | ✅ 3600 条 | myopic 11%, priority 11%, diverse 33%, adversarial 11%, budget_aware 22%, truncated 11% |
| SFT 训练 | ✅ Qwen3-1.7B | LoRA (r=16, alpha=32), loss 0.65→0.030, checkpoint: outputs/checkpoints/sft-1.7b |
| RL 训练 | ⚠️ 部分完成 | 手写 GRPO + DAPO + reward shaping, 50 步, 结果与 SFT 相同 |
| 评估 | ✅ 完成 | 4 个 bucket 全部评估, 120 samples |

### 核心问题

**action_budget_exceeded 占 95.1% 的失败案例**

- 失败案例平均 **17.1 actions**（范围 12-21）
- 成功案例平均 **12.5 actions**（范围 9-20）
- max_actions 通常是 12-20
- 模型不知道何时停止，尝试处理所有 orders

**已尝试但无效的方法**:
1. 修改 prompt（强调 BUDGET CONSTRAINT）→ 无效
2. 添加 budget_aware traces（22%）→ 无效
3. 添加 truncated traces（11%）→ 待验证
4. GRPO 训练（50 步）→ 无效

### 评估结果

| 指标 | SFT | GRPO |
|------|-----|------|
| Parse rate | 100% | 100% |
| Zero invalid lanes | 100% | 100% |
| Feasible | 65.8% | 65.8% |
| Mean score | -34.26 | -34.27 |
| action_budget_exceeded | 40 | 39 |

### 关键代码文件

| 文件 | 说明 |
|------|------|
| `src/crossborder_fulfillment_rl/environment.py` | FulfillmentEnv, 6 actions, rejection semantics |
| `src/crossborder_fulfillment_rl/verifier.py` | legality, completion, consequence_consistency, business_quality |
| `src/crossborder_fulfillment_rl/reward.py` | 三层 reward (feasibility/service/efficiency) |
| `src/crossborder_fulfillment_rl/sft_dataset.py` | SFT 数据生成, _build_prompt, _format_scenario_context |
| `src/crossborder_fulfillment_rl/evaluation.py` | bucket_scenario, summarize_episode_scores |
| `scripts/05_build_sft_data.py` | SFT 数据生成脚本 |
| `scripts/06_train_sft.py` | SFT 训练脚本 |
| `scripts/15_eval_sft_model.py` | 评估脚本（逐个样本推理） |
| `scripts/17_train_rl_grpo.py` | GRPO 训练脚本（DAPO + reward shaping） |

### 已知问题

1. **评估脚本太慢**: 120 样本需要 ~1 小时，因为逐个样本推理。批量推理因 left-padding 问题失败。
2. **verl GRPO OOM**: 单 24GB GPU 上 verl+vllm 放不下。已切换到手写 GRPO。
3. **trl 版本不兼容**: trl 0.11.4 + transformers 4.51.3 有兼容性问题。
4. **accelerate 版本问题**: 需要 accelerate==1.0.0（不是 1.14.0）。

### 你的任务

1. **修改环境设计**
   - 当 `action_count >= max_actions` 时，自动 `finalize_plan`
   - 这不是"绕过问题"，而是"合理的环境设计"
   - 修改 `environment.py` 的 `step` 方法

2. **优化评估速度**
   - 修复批量推理（left-padding 问题）
   - 目标：评估时间从 1 小时降到 15 分钟
   - 参考 `scripts/18_eval_fast.py`（有 left-padding bug）

3. **重新评估 SFT 模型**
   - 用修改后的环境评估
   - 检查 action_budget_exceeded 是否消除
   - 检查 score 是否提升

4. **记录所有尝试**
   - 避免重复之前的问题
   - 高效推进

### 输出格式

```
环境修改
修改内容: ...
验证结果: ...

评估优化
优化内容: ...
时间对比: ...

SFT 评估结果
action_budget_exceeded: ...
score: ...

结论: ...

下一步建议: ...
```

### 约束

- 不要完全重构
- 聚焦在核心问题
- 记录所有尝试
- 时间限制：2 小时
- **GPU 运算用 tmux 持久化**: `tmux new-session -d -s NAME "command"`
- **每次 GPU 运算前检查显存**: `nvidia-smi | grep -E "MiB|%" | head -3`

### 关键提醒

- 不需要完全重构。代码结构是合理的，问题是环境设计和数据问题。
- 系统性调整比完全重构更高效。聚焦在核心问题，避免重复之前的问题。
- **当前 SFT 训练 v3 正在 tmux `sft` 中运行**（3600 条数据，含 truncated traces）。如果已完成，直接评估；如果失败，检查原因。
- **Spec 要求**: RL 算法用 verl+GRPO，模型用 Qwen3-1.7B（开发）或 Qwen3-4B（主），训练路线 SFT→RL-1→RL-2。
