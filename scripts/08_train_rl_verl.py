"""RL training script using verl GRPO.

Usage:
    python scripts/08_train_rl_verl.py [--smoke]

Flags:
    --smoke  Run a short smoke test (validate components only, no actual training).
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from crossborder_fulfillment_rl.config import load_yaml
from crossborder_fulfillment_rl.rl_launcher import build_verl_command
from crossborder_fulfillment_rl.rl_reward import compute_score


def validate_reward_adapter(data_dir: str) -> dict:
    """Validate reward adapter on all RL data splits."""
    results = {}
    for split in ["train", "val"]:
        parquet_path = Path(data_dir) / f"{split}.parquet"
        if not parquet_path.exists():
            results[split] = {"status": "missing", "error": f"{parquet_path} not found"}
            continue

        df = pd.read_parquet(parquet_path)
        scores = []
        errors = []
        for i, row in df.iterrows():
            try:
                score = compute_score(row.to_dict())
                scores.append(score)
            except Exception as e:
                errors.append(f"Row {i}: {e}")

        results[split] = {
            "status": "ok" if not errors else "partial",
            "total": len(df),
            "scored": len(scores),
            "errors": len(errors),
            "mean_score": sum(scores) / len(scores) if scores else 0.0,
            "min_score": min(scores) if scores else 0.0,
            "max_score": max(scores) if scores else 0.0,
        }

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run smoke test (validate components only)")
    args = parser.parse_args()

    config = load_yaml("configs/rl_verl.yaml")
    model_path = config["model"]["path"]
    train_file = config["data"]["train_file"]
    val_file = config["data"]["val_file"]
    reward_path = "src/crossborder_fulfillment_rl/rl_reward.py"
    data_dir = "data/processed/rl"

    print("=== RL Training Pipeline Validation ===")
    print(f"Model: {model_path}")
    print(f"Train: {train_file}")
    print(f"Val: {val_file}")

    # Step 1: Validate reward adapter
    print("\n--- Step 1: Reward Adapter Validation ---")
    reward_results = validate_reward_adapter(data_dir)
    all_ok = True
    for split, result in reward_results.items():
        if result["status"] == "ok":
            print(f"  {split}: {result['scored']}/{result['total']} scored, "
                  f"mean={result['mean_score']:.4f}, min={result['min_score']:.4f}, max={result['max_score']:.4f}")
        else:
            print(f"  {split}: {result['status']} - {result.get('error', '')}")
            all_ok = False

    if not all_ok:
        print("ERROR: Reward adapter validation failed")
        return 1

    # Step 2: Validate launcher command
    print("\n--- Step 2: Launcher Command Validation ---")
    command = build_verl_command(
        model_path=model_path,
        train_file=train_file,
        val_file=val_file,
        reward_path=reward_path,
    )
    print(f"  Command: {' '.join(command)}")

    # Validate command structure
    assert "python" in command[0], "Command should start with python"
    assert "verl.trainer.main_ppo" in command[1], "Should use verl.trainer.main_ppo"
    assert f"data.train_files={train_file}" in command, "Should specify train files"
    assert f"data.val_files={val_file}" in command, "Should specify val files"
    assert f"actor_rollout_ref.model.path={model_path}" in command, "Should specify model path"
    assert "algorithm.adv_estimator=grpo" in command, "Should use GRPO"
    assert f"reward.custom_reward_function.path={reward_path}" in command, "Should specify reward path"
    assert "reward.custom_reward_function.name=compute_score" in command, "Should specify reward function"
    print("  Command structure: VALID")

    # Step 3: Check model exists
    print("\n--- Step 3: Model Validation ---")
    model_dir = Path(model_path)
    if model_dir.exists():
        print(f"  Model directory: {model_path} EXISTS")
        config_file = model_dir / "config.json"
        if config_file.exists():
            print("  config.json: EXISTS")
        else:
            print("  WARNING: config.json not found")
    else:
        print(f"  WARNING: Model directory {model_path} not found")

    # Step 4: Check data files
    print("\n--- Step 4: Data Validation ---")
    for split in ["train", "val", "replay_train"]:
        parquet_path = Path(data_dir) / f"{split}.parquet"
        if parquet_path.exists():
            df = pd.read_parquet(parquet_path)
            print(f"  {split}.parquet: {len(df)} rows")
        else:
            print(f"  {split}.parquet: MISSING")

    # Summary
    print("\n=== RL Pipeline Validation Summary ===")
    print(f"  Reward adapter: {'PASS' if all_ok else 'FAIL'}")
    print(f"  Launcher command: PASS")
    print(f"  Model: {'EXISTS' if model_dir.exists() else 'MISSING'}")
    print(f"  Data: train={Path(train_file).exists()}, val={Path(val_file).exists()}")

    if args.smoke:
        print("\n  SMOKE TEST: PASS (components validated, no actual training)")
        return 0
    else:
        print("\n  NOTE: Actual training requires GPU server with Ray setup.")
        print("  Run with --smoke to validate components only.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
