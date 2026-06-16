import json
from pathlib import Path

from crossborder_fulfillment_rl.adversarial_templates import MANUAL_ADVERSARIAL_TEMPLATES
from crossborder_fulfillment_rl.config import load_yaml
from crossborder_fulfillment_rl.scenario_builder import build_batch_scenario, split_by_family_and_slice


if __name__ == "__main__":
    config = load_yaml("configs/scenario.yaml")
    world = json.loads(Path("data/processed/worlds/world.json").read_text(encoding="utf-8"))
    records = []
    seed = config["seed"]
    families = {payload["family"] for payload in MANUAL_ADVERSARIAL_TEMPLATES.values()}
    for family_index, family in enumerate(sorted(families)):
        for item_index in range(config["scenario_count_per_family"]):
            world_slice_id = ["slice-a", "slice-b", "slice-c"][item_index % 3]
            records.append(
                build_batch_scenario(
                    world=world,
                    scenario_id=f"{family}-{item_index:03d}",
                    family=family,
                    world_slice_id=world_slice_id,
                    seed=seed + family_index * 100 + item_index,
                    orders_per_batch_min=config["orders_per_batch_min"],
                    orders_per_batch_max=config["orders_per_batch_max"],
                    events_per_batch_min=config["events_per_batch_min"],
                    events_per_batch_max=config["events_per_batch_max"],
                )
            )
    split = split_by_family_and_slice(
        records,
        train_families=set(config["train_families"]),
        dev_families=set(config["dev_families"]),
        held_out_world_slices=set(config["held_out_world_slices"]),
    )
    out_dir = Path("data/processed/scenarios")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in split.items():
        path = out_dir / f"{name}.jsonl"
        path.write_text("\n".join(json.dumps(row, ensure_ascii=True) for row in rows) + "\n", encoding="utf-8")
        print(f"  {name}: {len(rows)} scenarios -> {path}")
