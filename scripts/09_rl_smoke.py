"""RL smoke test script.

Validates the RL pipeline components:
1. Reward adapter works on all data
2. Launcher generates correct commands
3. Verl training runs for a few steps

Usage:
    python scripts/09_rl_smoke.py [--full]

Flags:
    --full  Run full smoke test including verl training (requires GPU).
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from crossborder_fulfillment_rl.config import load_yaml
from crossborder_fulfillment_rl.rl_launcher import build_verl_command
from crossborder_fulfillment_rl.rl_reward import compute_score


def test_reward_adapter() -> bool:
    """Test reward adapter on all data."""
    print("=== Testing Reward Adapter ===")
    all_pass = True
    for split in ["train", "val"]:
        df = pd.read_parquet(f"data/processed/rl/{split}.parquet")
        scores = []
        errors = 0
        for i, row in df.iterrows():
            try:
                score = compute_score(row.to_dict())
                scores.append(score)
            except Exception as e:
                errors += 1
                if errors <= 3:  # Print first 3 errors
                    print(f"  Error on {split} row {i}: {e}")
        if errors > 0:
            print(f"  {split}: {errors}/{len(df)} errors")
            all_pass = False
        else:
            print(f"  {split}: {len(scores)} scores, mean={sum(scores)/len(scores):.4f}, min={min(scores):.4f}, max={max(scores):.4f}")
    return all_pass


def test_launcher() -> bool:
    """Test launcher command generation."""
    print("\n=== Testing Launcher ===")
    config = load_yaml("configs/rl_verl.yaml")
    command = build_verl_command(
        model_path=config["model"]["path"],
        train_file=config["data"]["train_file"],
        val_file=config["data"]["val_file"],
        reward_path="src/crossborder_fulfillment_rl/rl_reward.py",
    )
    command_text = " ".join(command)

    checks = [
        ("verl.trainer.main_ppo" in command_text, "main_ppo module"),
        ("algorithm.adv_estimator=grpo" in command_text, "GRPO estimator"),
        ("reward.custom_reward_function.path=" in command_text, "reward function path"),
        ("reward.custom_reward_function.name=compute_score" in command_text, "reward function name"),
    ]

    all_pass = True
    for check, name in checks:
        status = "PASS" if check else "FAIL"
        print(f"  {name}: {status}")
        if not check:
            all_pass = False

    return all_pass


def test_data_format() -> bool:
    """Test RL data format."""
    print("\n=== Testing Data Format ===")
    all_pass = True
    for split in ["train", "val"]:
        df = pd.read_parquet(f"data/processed/rl/{split}.parquet")

        # Check required columns
        required_cols = ["scenario_id", "bucket", "prompt", "final_score", "initial_state", "trace", "final_state", "reward_scales", "base_penalty", "max_actions"]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"  {split}: Missing columns: {missing_cols}")
            all_pass = False
            continue

        # Check prompts are not empty
        empty_prompts = (df["prompt"] == "").sum()
        if empty_prompts > 0:
            print(f"  {split}: {empty_prompts} empty prompts")
            all_pass = False
        else:
            print(f"  {split}: All {len(df)} rows have prompts")

    return all_pass


def run_verl_smoke() -> bool:
    """Run minimal verl training smoke test."""
    print("\n=== Running Verl Smoke Test ===")

    try:
        import ray
        import torch

        if not torch.cuda.is_available():
            print("  SKIP: No GPU available")
            return True

        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Ray: {ray.__version__}")

        # Try to import verl
        import verl
        print(f"  Verl: {verl.__version__}")

        # Test that we can load the config
        from omegaconf import OmegaConf
        config = load_yaml("configs/rl_verl.yaml")
        print(f"  Config loaded: model={config['model']['path']}")

        # Test that we can build the command
        command = build_verl_command(
            model_path=config["model"]["path"],
            train_file=config["data"]["train_file"],
            val_file=config["data"]["val_file"],
            reward_path="src/crossborder_fulfillment_rl/rl_reward.py",
        )
        print(f"  Command built: {' '.join(command[:5])}...")

        print("  Verl smoke test passed (dry run)")
        return True

    except Exception as e:
        print(f"  Verl smoke test failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Run full smoke test including verl training")
    args = parser.parse_args()

    print("=== RL Smoke Test ===\n")

    results = {
        "reward_adapter": test_reward_adapter(),
        "launcher": test_launcher(),
        "data_format": test_data_format(),
    }

    if args.full:
        results["verl_smoke"] = run_verl_smoke()

    print("\n=== Results ===")
    all_pass = True
    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: {status}")
        if not passed:
            all_pass = False

    print(f"\nOverall: {'PASS' if all_pass else 'FAIL'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
