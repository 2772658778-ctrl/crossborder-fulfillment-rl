import json
from pathlib import Path

import pandas as pd

from crossborder_fulfillment_rl.config import load_yaml
from crossborder_fulfillment_rl.rl_dataset import build_rl_records, rescore_rollouts, select_replay_slice


if __name__ == "__main__":
    reward_config = load_yaml("configs/reward.yaml")
    train_raw_rows = [
        json.loads(line)
        for line in Path("data/processed/baseline_rollouts/train_baselines_raw.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    val_raw_rows = [
        json.loads(line)
        for line in Path("data/processed/baseline_rollouts/dev_baselines_raw.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    scales = json.loads(Path("data/processed/reward_scales/dev_scales.json").read_text(encoding="utf-8"))
    train_rows = rescore_rollouts(
        train_raw_rows,
        scales=scales,
        base_penalty=reward_config["base_penalty"],
        service_tradeoff_weight=reward_config["service_tradeoff_weight"],
        unresolved_tradeoff_weight=reward_config["unresolved_tradeoff_weight"],
    )
    val_rows = rescore_rollouts(
        val_raw_rows,
        scales=scales,
        base_penalty=reward_config["base_penalty"],
        service_tradeoff_weight=reward_config["service_tradeoff_weight"],
        unresolved_tradeoff_weight=reward_config["unresolved_tradeoff_weight"],
    )
    replay_rows = select_replay_slice(train_rows, hard_case_cap=0.5)
    out_dir = Path("data/processed/rl")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(build_rl_records(train_rows)).to_parquet(out_dir / "train.parquet", index=False)
    pd.DataFrame(build_rl_records(val_rows)).to_parquet(out_dir / "val.parquet", index=False)
    pd.DataFrame(build_rl_records(replay_rows)).to_parquet(out_dir / "replay_train.parquet", index=False)
    print(f"RL data exported: {len(train_rows)} train, {len(val_rows)} val, {len(replay_rows)} replay")
