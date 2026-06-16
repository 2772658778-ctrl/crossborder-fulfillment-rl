"""Analyze failure taxonomy as required by spec section 19.

Failure categories:
1. Saving SLA by over-damaging inventory health
2. Over-optimizing cost while failing recoverable orders
3. Exploiting delay or compensation as a shortcut

Usage:
    python scripts/21_analyze_failures.py [--eval-file PATH]
"""

import argparse
import json
import sys
from pathlib import Path
from collections import Counter, defaultdict

sys.stdout.reconfigure(line_buffering=True)

from crossborder_fulfillment_rl.evaluation import bucket_scenario


def classify_failure(result):
    """Classify a failure into taxonomy categories."""
    failures = result.get("verifier_failures", [])
    rejection_reasons = result.get("rejection_reasons", [])
    reward = result.get("reward_breakdown", {})

    categories = []

    # Category 1: Infeasibility failures
    if result.get("final_score", -100) <= -100:
        if "action_budget_exceeded" in failures:
            categories.append("budget_exceeded")
        if "missing_terminal_disposition" in failures:
            categories.append("incomplete_coverage")
        if "trace_replay_mismatch" in failures:
            categories.append("state_inconsistency")
        if "negative_inventory" in failures:
            categories.append("inventory_violation")
        if "budget_overflow" in failures:
            categories.append("budget_overflow")

    # Category 2: Efficiency failures (feasible but low score)
    elif result.get("final_score", -100) > -100:
        efficiency = reward.get("efficiency", {})
        service_score = reward.get("service_score", 1.0)

        # Over-damaging inventory
        if efficiency.get("inventory", 0) > 0.5:
            categories.append("over_damaging_inventory")

        # Over-optimizing cost
        if efficiency.get("cost", 0) > 0.5:
            categories.append("over_optimizing_cost")

        # Exploiting compensation
        if efficiency.get("compensation", 0) > 0.5:
            categories.append("exploiting_compensation")

        # SLA breaches
        if service_score < 0.8:
            categories.append("sla_breach")

    # Category 3: Action-level failures
    if "lane_destination_mismatch" in rejection_reasons:
        categories.append("hallucinated_lane_id")
    if "unknown_lane" in rejection_reasons:
        categories.append("invalid_lane_id")
    if "insufficient_inventory" in rejection_reasons:
        categories.append("insufficient_inventory")

    if not categories:
        categories.append("unknown")

    return categories


def analyze_failures(eval_file):
    """Analyze failures from evaluation results."""
    data = json.loads(Path(eval_file).read_text())
    results = data.get("results", [])

    print(f"=== Failure Taxonomy Analysis ===")
    print(f"Total results: {len(results)}")

    # Classify all results
    all_categories = []
    category_results = defaultdict(list)

    for result in results:
        categories = classify_failure(result)
        all_categories.extend(categories)
        for cat in categories:
            category_results[cat].append(result)

    # Count categories
    category_counts = Counter(all_categories)

    print(f"\n=== Failure Categories ===")
    for category, count in category_counts.most_common():
        print(f"  {category}: {count}")

    # Detailed analysis for each category
    print(f"\n=== Detailed Analysis ===")

    for category, count in category_counts.most_common(5):
        print(f"\n--- {category} ({count} cases) ---")

        cat_results = category_results[category]

        # Bucket distribution
        buckets = Counter(r.get("bucket", "unknown") for r in cat_results)
        print(f"  Buckets: {dict(buckets)}")

        # Score distribution
        scores = [r.get("final_score", -100) for r in cat_results]
        print(f"  Score range: {min(scores):.2f} to {max(scores):.2f}")
        print(f"  Mean score: {sum(scores)/len(scores):.2f}")

        # Action count distribution
        action_counts = [r.get("action_count", 0) for r in cat_results]
        print(f"  Action count range: {min(action_counts)} to {max(action_counts)}")

        # Sample cases
        print(f"  Sample cases:")
        for r in cat_results[:3]:
            print(f"    - {r.get('scenario_id', 'unknown')}: score={r.get('final_score', -100):.2f}")

    # Trajectory-level case studies
    print(f"\n=== Trajectory-Level Case Studies ===")

    # Case study 1: Over-damaging inventory
    over_damage = category_results.get("over_damaging_inventory", [])
    if over_damage:
        case = over_damage[0]
        print(f"\nCase: Over-damaging inventory")
        print(f"  Scenario: {case.get('scenario_id', 'unknown')}")
        print(f"  Score: {case.get('final_score', -100):.2f}")
        print(f"  Efficiency: {case.get('reward_breakdown', {}).get('efficiency', {})}")

    # Case study 2: SLA breach
    sla_breach = category_results.get("sla_breach", [])
    if sla_breach:
        case = sla_breach[0]
        print(f"\nCase: SLA breach")
        print(f"  Scenario: {case.get('scenario_id', 'unknown')}")
        print(f"  Score: {case.get('final_score', -100):.2f}")
        print(f"  Service score: {case.get('reward_breakdown', {}).get('service_score', 1.0):.2f}")

    # Case study 3: Hallucinated lane ID
    hallucinated = category_results.get("hallucinated_lane_id", [])
    if hallucinated:
        case = hallucinated[0]
        print(f"\nCase: Hallucinated lane ID")
        print(f"  Scenario: {case.get('scenario_id', 'unknown')}")
        print(f"  Rejection reasons: {case.get('rejection_reasons', [])}")

    return category_counts, category_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-file", default="outputs/evaluation/sft_1.7b_v2_eval.json")
    args = parser.parse_args()

    print(f"Analyzing failures from: {args.eval_file}")

    category_counts, category_results = analyze_failures(args.eval_file)

    # Save taxonomy
    taxonomy = {
        "total_failures": sum(category_counts.values()),
        "categories": dict(category_counts),
        "case_studies": {},
    }

    # Add case studies
    for category in ["over_damaging_inventory", "sla_breach", "hallucinated_lane_id"]:
        cases = category_results.get(category, [])
        if cases:
            case = cases[0]
            taxonomy["case_studies"][category] = {
                "scenario_id": case.get("scenario_id", "unknown"),
                "score": case.get("final_score", -100),
                "details": case.get("reward_breakdown", {}),
            }

    out_path = Path("outputs/evaluation/failure_taxonomy.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(taxonomy, ensure_ascii=True, indent=2), encoding="utf-8")
    print(f"\nTaxonomy saved to {out_path}")


if __name__ == "__main__":
    main()
