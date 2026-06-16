"""Evaluate baseline strategies on test set for comparison.

Usage:
    python scripts/19_eval_baselines.py [--samples 30]
"""

import argparse
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)

from crossborder_fulfillment_rl.baselines import run_myopic_baseline, run_priority_aware_baseline
from crossborder_fulfillment_rl.config import load_yaml
from crossborder_fulfillment_rl.evaluation import bucket_scenario, summarize_episode_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=30, help="Samples per bucket")
    args = parser.parse_args()

    # Load test scenarios
    test_scenarios = [json.loads(l) for l in open("data/processed/scenarios/test.jsonl") if l.strip()]

    # Load reward config and dev scales
    reward_config = load_yaml("configs/reward.yaml")
    scales = json.loads(Path("data/processed/reward_scales/dev_scales.json").read_text())

    # Sample from each bucket
    buckets = {}
    for s in test_scenarios:
        bucket = bucket_scenario(s)
        buckets.setdefault(bucket, []).append(s)

    print(f"Test scenarios by bucket:")
    for bucket, scenarios in sorted(buckets.items()):
        print(f"  {bucket}: {len(scenarios)}")

    # Evaluate myopic baseline
    print(f"\n=== Myopic Baseline ===")
    myopic_results = []
    for bucket, scenarios in sorted(buckets.items()):
        sample = scenarios[:args.samples]
        for scenario in sample:
            try:
                result = run_myopic_baseline(
                    scenario,
                    scales=scales,
                    base_penalty=reward_config["base_penalty"],
                    efficiency_weights=reward_config["efficiency_weights"],
                    service_tradeoff_weight=reward_config["service_tradeoff_weight"],
                )
                result["bucket"] = bucket_scenario(scenario)
                myopic_results.append(result)
            except Exception as e:
                print(f"  Error: {scenario['scenario_id']}: {e}")

    myopic_summary = summarize_episode_scores(myopic_results)
    print(f"Total: {len(myopic_results)}")
    print(f"Mean score: {myopic_summary['mean_final_score']:.4f}")
    print(f"Bucket breakdown:")
    for bucket, metrics in sorted(myopic_summary.get("bucket_metrics", {}).items()):
        print(f"  {bucket}: count={metrics['episode_count']} mean_score={metrics['mean_final_score']:.4f}")

    # Evaluate priority_aware baseline
    print(f"\n=== Priority-Aware Baseline ===")
    priority_results = []
    for bucket, scenarios in sorted(buckets.items()):
        sample = scenarios[:args.samples]
        for scenario in sample:
            try:
                result = run_priority_aware_baseline(
                    scenario,
                    scales=scales,
                    base_penalty=reward_config["base_penalty"],
                    efficiency_weights=reward_config["efficiency_weights"],
                    service_tradeoff_weight=reward_config["service_tradeoff_weight"],
                )
                result["bucket"] = bucket_scenario(scenario)
                priority_results.append(result)
            except Exception as e:
                print(f"  Error: {scenario['scenario_id']}: {e}")

    priority_summary = summarize_episode_scores(priority_results)
    print(f"Total: {len(priority_results)}")
    print(f"Mean score: {priority_summary['mean_final_score']:.4f}")
    print(f"Bucket breakdown:")
    for bucket, metrics in sorted(priority_summary.get("bucket_metrics", {}).items()):
        print(f"  {bucket}: count={metrics['episode_count']} mean_score={metrics['mean_final_score']:.4f}")

    # Save results
    output = {
        "myopic": {
            "summary": myopic_summary,
            "results": myopic_results,
        },
        "priority_aware": {
            "summary": priority_summary,
            "results": priority_results,
        },
    }
    out_path = Path("outputs/evaluation/baseline_comparison.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=True, indent=2), encoding="utf-8")
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
