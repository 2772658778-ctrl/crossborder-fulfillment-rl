# Server Setup Guide

## 概述

本文档说明如何将 crossborder_fulfillment_rl 项目部署到 Linux GPU 服务器进行训练。

## 前置条件

- Linux 服务器（推荐 Ubuntu 20.04+）
- NVIDIA GPU（24GB+ 显存，如 RTX 4090D）
- CUDA 11.8+
- Python 3.10+
- conda 或 miniconda

## 部署步骤

### 1. 传输项目

```bash
# 从本地 Windows 传输到服务器
scp -r D:\RL_learning\crossborder_fulfillment_rl user@server:/path/to/

# 或使用 rsync（推荐，支持增量传输）
rsync -avz --progress D:\RL_learning\crossborder_fulfillment_rl/ user@server:/path/to/crossborder_fulfillment_rl/
```

### 2. 创建 conda 环境

```bash
ssh user@server
cd /path/to/crossborder_fulfillment_rl

# 创建环境
conda create -n crossborder-rl python=3.10 -y
conda activate crossborder-rl

# 安装依赖
pip install -r requirements.txt
pip install -e .
```

### 3. 生成数据产物

```bash
# 按顺序运行脚本
python scripts/01_build_world.py
python scripts/02_generate_scenarios.py
python scripts/03_run_baselines.py
python scripts/04_compute_reward_scales.py
python scripts/05_build_sft_data.py
python scripts/07_export_rl_data.py
```

### 4. 运行验证

```bash
# 运行 preflight 检查
python scripts/preflight_check.py

# 运行完整测试
python scripts/verify_repo.py
```

### 5. 开始训练

```bash
# SFT 训练（使用 1.7B 模型进行 smoke 测试）
python scripts/06_train_sft.py

# RL 训练（使用 verl）
python scripts/08_train_rl_verl.py
```

## 训练配置

### SFT 配置

配置文件：`configs/sft.yaml`

- 模型：Qwen/Qwen3-1.7B-Instruct（smoke）或 Qwen/Qwen3-4B-Instruct（正式）
- 训练轮数：3
- 批次大小：1
- 梯度累积：4
- 学习率：2e-4

### RL 配置

配置文件：`configs/rl_verl.yaml`

- 模型：Qwen/Qwen3-1.7B-Instruct（smoke）或 Qwen/Qwen3-4B-Instruct（正式）
- 算法：GRPO
- 最大 prompt 长度：2048
- 最大 response 长度：256
- 训练批次大小：4
- rollout_n：4
- 最大步数：800

## 数据产物说明

| 路径 | 说明 | 生成脚本 |
|---|---|---|
| `data/processed/worlds/world.json` | 基础世界定义 | 01_build_world.py |
| `data/processed/scenarios/*.jsonl` | 场景数据（train/dev/test） | 02_generate_scenarios.py |
| `data/processed/baseline_rollouts/*.jsonl` | Baseline 轨迹 | 03_run_baselines.py |
| `data/processed/reward_scales/dev_scales.json` | 奖励尺度 | 04_compute_reward_scales.py |
| `data/processed/sft/train.jsonl` | SFT 训练数据 | 05_build_sft_data.py |
| `data/processed/rl/*.parquet` | RL 训练数据 | 07_export_rl_data.py |

## 常见问题

### OOM（内存不足）

- 减小 `train_batch_size` 或 `rollout_n`
- 使用更小的模型（1.7B 而不是 4B）
- 使用 gradient checkpointing

### verl 安装问题

```bash
# 从源码安装 verl
pip install git+https://github.com/verl-project/verl.git
```

### 数据生成失败

检查场景数据的 max_actions 是否足够大，确保 baseline 可以处理所有订单。
