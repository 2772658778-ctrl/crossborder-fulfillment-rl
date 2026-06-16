import json
from pathlib import Path

from crossborder_fulfillment_rl.config import load_yaml
from crossborder_fulfillment_rl.reward import compute_dev_scales_from_rollouts


if __name__ == "__main__":
    config = load_yaml("configs/reward.yaml")
    dev_path = Path(config["dev_baseline_rollout_path"])
    rows = [
        json.loads(line)
        for line in dev_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    payload = compute_dev_scales_from_rollouts(
        rows,
        base_penalty=config["base_penalty"],
        efficiency_weights=config["efficiency_weights"],
    )
    out = Path("data/processed/reward_scales/dev_scales.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")
    print(f"Reward scales computed: {out}")
