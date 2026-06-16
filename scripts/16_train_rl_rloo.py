"""RL training using trl RLOO (REINFORCE Leave-One-Out) algorithm.

RLOO is equivalent to GRPO in practice: both generate multiple rollouts
per prompt and compute advantages relative to the group mean.

Usage:
    python scripts/16_train_rl_rloo.py [--smoke] [--steps N]
"""

import argparse
import json
import re
import sys
import os
from pathlib import Path
from copy import deepcopy

import torch
from torch import nn
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, LoraConfig, get_peft_model
from trl import RLOOConfig, RLOOTrainer

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
os.environ["PYTHONUNBUFFERED"] = "1"

from crossborder_fulfillment_rl.rl_reward import compute_score


class RewardModelWrapper(nn.Module):
    """Wrapper that uses our custom reward function as a 'reward model'.

    The RLOOTrainer expects a model that takes input_ids and returns rewards.
    This wrapper decodes the input_ids, runs our compute_score function,
    and returns the rewards as a tensor.
    """

    def __init__(self, tokenizer):
        super().__init__()
        self.tokenizer = tokenizer
        self.dummy = nn.Linear(1, 1)  # Dummy parameter for compatibility

    def forward(self, input_ids, attention_mask=None, **kwargs):
        """Compute rewards for generated sequences."""
        rewards = []
        for i in range(input_ids.shape[0]):
            text = self.tokenizer.decode(input_ids[i], skip_special_tokens=True)
            text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)
            try:
                score = compute_score({"response": text})
            except Exception:
                score = -100.0
            rewards.append(score)
        return torch.tensor(rewards, dtype=torch.float32, device=input_ids.device)


def load_rl_data(data_path: str) -> Dataset:
    """Load RL training data from parquet."""
    import pandas as pd
    df = pd.read_parquet(data_path)
    # Convert to format expected by trainer
    records = []
    for _, row in df.iterrows():
        records.append({
            "prompt": row.get("prompt", ""),
            "scenario_id": row.get("scenario_id", ""),
            "initial_state": row.get("initial_state", "{}"),
            "max_actions": row.get("max_actions", 20),
            "base_penalty": row.get("base_penalty", 10.0),
        })
    return Dataset.from_list(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Quick smoke test (3 steps)")
    parser.add_argument("--steps", type=int, default=100, help="Number of training steps")
    parser.add_argument("--model-path", default="models/Qwen3-1.7B-Instruct")
    parser.add_argument("--sft-adapter", default="outputs/checkpoints/sft-1.7b")
    parser.add_argument("--train-data", default="data/processed/rl/train.parquet")
    parser.add_argument("--output-dir", default="outputs/checkpoints/rl-1.7b-rloo")
    parser.add_argument("--batch-size", type=int, default=4, help="Per device batch size")
    parser.add_argument("--rloo-k", type=int, default=2, help="Number of rollouts per prompt")
    parser.add_argument("--lr", type=float, default=1e-6, help="Learning rate")
    args = parser.parse_args()

    if args.smoke:
        args.steps = 3

    print(f"=== RL Training (RLOO/GRPO) ===")
    print(f"Model: {args.model_path}")
    print(f"SFT Adapter: {args.sft_adapter}")
    print(f"Train Data: {args.train_data}")
    print(f"Output: {args.output_dir}")
    print(f"Steps: {args.steps}")
    print(f"Batch size: {args.batch_size}")
    print(f"RLOO K: {args.rloo_k}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load policy model (with SFT LoRA adapter)
    print("\nLoading policy model...")
    policy = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if Path(args.sft_adapter).exists():
        policy = PeftModel.from_pretrained(policy, args.sft_adapter, is_trainable=True)
        print(f"  Loaded trainable LoRA adapter from {args.sft_adapter}")
    else:
        # Apply fresh LoRA
        lora_config = LoraConfig(
            r=16, lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        )
        policy = get_peft_model(policy, lora_config)
        print("  Applied fresh LoRA")
    policy.print_trainable_parameters()

    # Load reference model (frozen copy)
    print("Loading reference model...")
    ref_policy = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if Path(args.sft_adapter).exists():
        ref_policy = PeftModel.from_pretrained(ref_policy, args.sft_adapter)
    ref_policy.eval()
    for param in ref_policy.parameters():
        param.requires_grad = False

    # Create reward model wrapper
    print("Creating reward model...")
    reward_model = RewardModelWrapper(tokenizer)

    # Load training data
    print("Loading training data...")
    train_dataset = load_rl_data(args.train_data)
    print(f"  Loaded {len(train_dataset)} samples")

    # Configure training
    config = RLOOConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=2,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        max_steps=args.steps,
        logging_steps=1,
        save_strategy="no",
        bf16=True,
        gradient_checkpointing=True,
        rloo_k=args.rloo_k,
        whiten_rewards=True,
        report_to="none",
        remove_unused_columns=False,
    )

    # Create trainer
    print("\nCreating RLOO trainer...")
    trainer = RLOOTrainer(
        config=config,
        tokenizer=tokenizer,
        policy=policy,
        ref_policy=ref_policy,
        reward_model=reward_model,
        train_dataset=train_dataset,
    )

    # Train
    print("\n--- Training ---")
    trainer.train()

    # Save
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.policy.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"\nCheckpoint saved to {output_dir}")

    print("\n=== Done ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
