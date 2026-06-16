import json
from pathlib import Path

from crossborder_fulfillment_rl.sft_dataset import (
    build_diverse_sft_records,
    build_sft_records,
    validate_sft_records,
)


if __name__ == "__main__":
    # Load all baseline rows
    raw_rows = [
        json.loads(line)
        for line in Path("data/processed/baseline_rollouts/train_baselines_raw.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    # Add source field
    baseline_rows = []
    for row in raw_rows:
        row["source"] = row.get("source", row.get("baseline", "unknown"))
        baseline_rows.append(row)

    # Load training scenarios for diverse trace generation
    scenarios = [
        json.loads(line)
        for line in Path("data/processed/scenarios/train.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    print(f"Loaded {len(scenarios)} training scenarios")

    # Build diverse SFT records (baseline + diverse + adversarial + budget-aware)
    records = build_diverse_sft_records(
        baseline_rows=baseline_rows,
        adversarial_rows=[],  # No hardcoded adversarial - generate from real scenarios
        scenarios=scenarios,
        variants_per_scenario=3,
        adversarial_fraction=0.25,
        budget_aware_fraction=0.25,
        seed=42,
    )

    # Validate lane_id consistency
    validation = validate_sft_records(records)
    print(f"\nValidation results:")
    print(f"  Total records: {validation['total']}")
    print(f"  Valid records: {validation['valid']}")
    print(f"  Invalid records: {validation['invalid']}")
    print(f"  Valid rate: {validation['valid_rate']:.2%}")
    if validation['invalid_records']:
        print(f"  Sample invalid: {validation['invalid_records'][:3]}")

    # Source distribution
    from collections import Counter
    sources = Counter(r.get("source", "unknown") for r in records)
    print(f"\nSource distribution:")
    for source, count in sorted(sources.items(), key=lambda x: -x[1]):
        print(f"  {source}: {count} ({count/len(records):.1%})")

    # Save
    out = Path("data/processed/sft/train.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "\n".join(json.dumps(row, ensure_ascii=True) for row in records) + "\n",
        encoding="utf-8",
    )
    print(f"\nSFT data built: {len(records)} records -> {out}")

    # Verify
    with open(out) as f:
        first = json.loads(f.readline())
    print(f"First record prompt length: {len(first['messages'][0]['content'])} chars")
    print(f"First record prompt preview:")
    print(first["messages"][0]["content"][:500])
