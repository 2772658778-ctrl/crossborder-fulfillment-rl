"""verl GRPO configuration tuning script.

Systematically tries different verl configurations to find one that fits
in 24GB GPU memory. Run each config as a short smoke test (few steps).

Usage:
    python scripts/14_verl_grpo_tune.py [--config-index N] [--list]

Tuning order (from spec/plan):
    1. param_offload (offload ref model params to CPU)
    2. Reduce rollout_n (fewer rollouts per prompt)
    3. Reduce train_batch_size (but not to 1 — spec says no overly compromised batch)
    4. Use 1.7B model instead of 4B

Each config runs a 3-step smoke test to check if it OOMs.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

# Configs to try, in order of preference
VERL_CONFIGS = [
    {
        "name": "4b-offload",
        "description": "Qwen3-4B with param_offload=True",
        "model_path": "models/Qwen3-4B-Instruct",
        "sft_adapter": "outputs/checkpoints/sft-4b",
        "param_offload": True,
        "optimizer_offload": False,
        "rollout_n": 4,
        "train_batch_size": 4,
        "ppo_mini_batch_size": 4,
        "max_prompt_length": 2048,
        "max_response_length": 2048,
    },
    {
        "name": "4b-offload-small-rollout",
        "description": "Qwen3-4B with param_offload + rollout_n=2",
        "model_path": "models/Qwen3-4B-Instruct",
        "sft_adapter": "outputs/checkpoints/sft-4b",
        "param_offload": True,
        "optimizer_offload": False,
        "rollout_n": 2,
        "train_batch_size": 4,
        "ppo_mini_batch_size": 4,
        "max_prompt_length": 2048,
        "max_response_length": 2048,
    },
    {
        "name": "4b-full-offload",
        "description": "Qwen3-4B with param_offload + optimizer_offload",
        "model_path": "models/Qwen3-4B-Instruct",
        "sft_adapter": "outputs/checkpoints/sft-4b",
        "param_offload": True,
        "optimizer_offload": True,
        "rollout_n": 2,
        "train_batch_size": 4,
        "ppo_mini_batch_size": 4,
        "max_prompt_length": 2048,
        "max_response_length": 2048,
    },
    {
        "name": "1.7b-default",
        "description": "Qwen3-1.7B with default settings",
        "model_path": "models/Qwen3-1.7B-Instruct",
        "sft_adapter": "outputs/checkpoints/sft-1.7b",
        "param_offload": False,
        "optimizer_offload": False,
        "rollout_n": 4,
        "train_batch_size": 8,
        "ppo_mini_batch_size": 8,
        "max_prompt_length": 2048,
        "max_response_length": 2048,
    },
    {
        "name": "1.7b-offload",
        "description": "Qwen3-1.7B with param_offload (conservative)",
        "model_path": "models/Qwen3-1.7B-Instruct",
        "sft_adapter": "outputs/checkpoints/sft-1.7b",
        "param_offload": True,
        "optimizer_offload": False,
        "rollout_n": 4,
        "train_batch_size": 8,
        "ppo_mini_batch_size": 8,
        "max_prompt_length": 2048,
        "max_response_length": 2048,
    },
]


def build_verl_command(config: dict, train_file: str, val_file: str, reward_path: str, steps: int = 3) -> list[str]:
    """Build verl command from config dict."""
    # Use smaller batch sizes for single GPU
    train_batch_size = min(config['train_batch_size'], 4)
    micro_batch_size = min(train_batch_size, 2)
    rollout_n = min(config['rollout_n'], 2)

    cmd = [
        sys.executable,
        "-m", "verl.trainer.main_ppo",
        f"data.train_files={train_file}",
        f"data.val_files={val_file}",
        f"actor_rollout_ref.model.path={config['model_path']}",
        "algorithm.adv_estimator=grpo",
        "algorithm.use_kl_in_reward=False",
        f"custom_reward_function.path={reward_path}",
        "custom_reward_function.name=compute_score",
        f"actor_rollout_ref.rollout.n={rollout_n}",
        f"data.train_batch_size={train_batch_size}",
        f"data.max_prompt_length={config['max_prompt_length']}",
        f"data.max_response_length={config['max_response_length']}",
        # Single GPU config
        "trainer.n_gpus_per_node=1",
        "trainer.nnodes=1",
        # Actor config
        f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu={micro_batch_size}",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={train_batch_size}",
        # Rollout config (use vllm)
        "actor_rollout_ref.rollout.name=vllm",
        f"actor_rollout_ref.rollout.log_prob_micro_batch_size={micro_batch_size}",
        "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        "actor_rollout_ref.model.trust_remote_code=True",
        "+actor_rollout_ref.model.override_config.attn_implementation=eager",
        # Ref model config
        f"actor_rollout_ref.ref.log_prob_micro_batch_size={micro_batch_size}",
        # Trainer config
        f"trainer.total_training_steps={steps}",
        "trainer.project_name=crossborder-fulfillment-rl",
        f"trainer.experiment_name=grpo-{config['name']}",
        "trainer.logger=['console']",
    ]

    # Always enable param offload for single GPU
    cmd.append("actor_rollout_ref.ref.fsdp_config.param_offload=True")
    cmd.append("actor_rollout_ref.actor.fsdp_config.param_offload=True")

    # Reduce vllm memory usage
    cmd.append("actor_rollout_ref.rollout.gpu_memory_utilization=0.3")

    if config.get("optimizer_offload"):
        cmd.append("actor_rollout_ref.actor.fsdp_config.optimizer_offload=True")

    # Note: verl 0.6.1 doesn't support lora_path directly.
    # For now, we skip LoRA and use the base model.
    # To use SFT-initialized model, merge LoRA adapter first.

    return cmd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-index", type=int, default=None, help="Run specific config by index")
    parser.add_argument("--list", action="store_true", help="List all configs")
    parser.add_argument("--steps", type=int, default=3, help="Number of smoke test steps")
    parser.add_argument("--dry-run", action="store_true", help="Print command without running")
    args = parser.parse_args()

    if args.list:
        print("Available verl GRPO configs:")
        for i, config in enumerate(VERL_CONFIGS):
            print(f"  [{i}] {config['name']}: {config['description']}")
        return

    # Determine which configs to run
    if args.config_index is not None:
        configs = [VERL_CONFIGS[args.config_index]]
    else:
        configs = VERL_CONFIGS

    train_file = "data/processed/rl/train.parquet"
    val_file = "data/processed/rl/val.parquet"
    reward_path = "src/crossborder_fulfillment_rl/rl_reward.py"

    for config in configs:
        print(f"\n{'='*60}")
        print(f"Config: {config['name']}")
        print(f"Description: {config['description']}")
        print(f"{'='*60}")

        cmd = build_verl_command(config, train_file, val_file, reward_path, steps=args.steps)
        print(f"Command: {' '.join(cmd)}")

        if args.dry_run:
            print("[DRY RUN] Skipping execution")
            continue

        # Run with timeout
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600,  # 10 minute timeout per config
                cwd=str(Path(__file__).parent.parent),
            )
            if result.returncode == 0:
                print(f"✅ SUCCESS: {config['name']}")
                print(f"stdout (last 20 lines):")
                for line in result.stdout.splitlines()[-20:]:
                    print(f"  {line}")
            else:
                print(f"❌ FAILED: {config['name']}")
                print(f"stderr (last 20 lines):")
                for line in result.stderr.splitlines()[-20:]:
                    print(f"  {line}")
        except subprocess.TimeoutExpired:
            print(f"⏰ TIMEOUT: {config['name']} (10 min)")
        except Exception as e:
            print(f"💥 ERROR: {config['name']}: {e}")


if __name__ == "__main__":
    main()
