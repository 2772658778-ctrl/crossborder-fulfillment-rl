import json
from pathlib import Path

from crossborder_fulfillment_rl.baselines import run_myopic_baseline, run_priority_aware_baseline
from crossborder_fulfillment_rl.config import load_yaml


if __name__ == "__main__":
    reward_config = load_yaml("configs/reward.yaml")
    outputs_by_split = {}
    for split_name in ["train", "dev", "test"]:
        episodes = [
            json.loads(line)
            for line in Path(f"data/processed/scenarios/{split_name}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        outputs_by_split[split_name] = [
            {
                "baseline": "myopic",
                **run_myopic_baseline(
                    episode,
                    scales={
                        "service_scale": 1.0,
                        "cost_scale": 1.0,
                        "compensation_scale": 1.0,
                        "inventory_scale": 1.0,
                        "base_penalty": reward_config["base_penalty"],
                        "efficiency_weights": reward_config["efficiency_weights"],
                        "service_tradeoff_weight": reward_config["service_tradeoff_weight"],
                        "unresolved_tradeoff_weight": reward_config["unresolved_tradeoff_weight"],
                    },
                    base_penalty=reward_config["base_penalty"],
                    efficiency_weights=reward_config["efficiency_weights"],
                    service_tradeoff_weight=reward_config["service_tradeoff_weight"],
                ),
            }
            for episode in episodes
        ] + [
            {
                "baseline": "priority_aware",
                **run_priority_aware_baseline(
                    episode,
                    scales={
                        "service_scale": 1.0,
                        "cost_scale": 1.0,
                        "compensation_scale": 1.0,
                        "inventory_scale": 1.0,
                        "base_penalty": reward_config["base_penalty"],
                        "efficiency_weights": reward_config["efficiency_weights"],
                        "service_tradeoff_weight": reward_config["service_tradeoff_weight"],
                        "unresolved_tradeoff_weight": reward_config["unresolved_tradeoff_weight"],
                    },
                    base_penalty=reward_config["base_penalty"],
                    efficiency_weights=reward_config["efficiency_weights"],
                    service_tradeoff_weight=reward_config["service_tradeoff_weight"],
                ),
            }
            for episode in episodes
        ]
    out_dir = Path("data/processed/baseline_rollouts")
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in outputs_by_split.items():
        target = out_dir / f"{split_name}_baselines_raw.jsonl"
        target.write_text("\n".join(json.dumps(row, ensure_ascii=True) for row in rows) + "\n", encoding="utf-8")
        print(f"  {split_name}: {len(rows)} rollouts -> {target}")
