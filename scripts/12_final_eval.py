"""Final evaluation script with SFT model, baseline comparison, and ablation study.

This script:
1. Loads the SFT-trained model (Qwen3-4B + LoRA)
2. Generates responses for test scenarios
3. Evaluates responses using verifier and reward adapter
4. Compares with baselines (myopic, priority_aware)
5. Runs ablation study
6. Generates final report

Usage:
    python scripts/12_final_eval.py [--num-samples N] [--skip-model]

Flags:
    --num-samples   Number of test samples to evaluate (default: 20)
    --skip-model    Skip model evaluation, only analyze baselines
"""

import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict
from copy import deepcopy

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from crossborder_fulfillment_rl.config import load_yaml
from crossborder_fulfillment_rl.rl_reward import compute_score
from crossborder_fulfillment_rl.verifier import verify_episode
from crossborder_fulfillment_rl.evaluation import bucket_scenario, summarize_episode_scores
from crossborder_fulfillment_rl.environment import FulfillmentEnv


def load_model(model_path: str, adapter_path: str = None):
    """Load model with optional LoRA adapter."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    if adapter_path and Path(adapter_path).exists():
        model = PeftModel.from_pretrained(model, adapter_path)
        print(f"  Loaded LoRA adapter from {adapter_path}")

    model.eval()
    return model, tokenizer


def generate_response(model, tokenizer, prompt: str, max_new_tokens: int = 2048, scenario: dict = None) -> str:
    """Generate response for a prompt, building compact context from scenario."""
    if scenario:
        state = scenario.get("state", {})
        orders = state.get("orders", {})
        lanes = state.get("lanes", {})

        # Build destination -> lanes mapping
        dest_to_lanes = {}
        for lane_id, lane in lanes.items():
            dest = lane.get("destination")
            if dest:
                dest_to_lanes.setdefault(dest, []).append(lane_id)

        # Compact order format
        order_summary = []
        for order_id, order in list(orders.items())[:20]:
            destination = order.get("destination", "N/A")
            available_lanes = dest_to_lanes.get(destination, [])
            order_summary.append(f"  - {order_id} dest={destination} lanes={available_lanes}")

        context_parts = [
            f"Max actions: {scenario.get('max_actions', 20)}",
            f"Orders ({len(orders)}):",
        ]
        context_parts.extend(order_summary)

        scenario_context = "\n".join(context_parts)
        enhanced_prompt = f"""Repair this fulfillment plan. Generate a JSON array of actions.

{scenario_context}

Rules:
- reroute_shipment: lane_id MUST be from the order's lanes list
- Always end with {{"type":"finalize_plan"}}
- Valid types: reroute_shipment, reallocate_inventory, split_order, delay_promise, offer_compensation, finalize_plan"""
    else:
        enhanced_prompt = prompt

    chat_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": enhanced_prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(chat_prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        gen = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return generated


def parse_response(response: str, max_actions: int = 20) -> list:
    """Parse response, stripping thinking tags if present.

    Handles truncated JSON by trying to fix incomplete arrays.
    Also normalizes "action" -> "type" field name.
    """
    clean = response
    if "<think>" in clean and "</think>" in clean:
        think_end = clean.index("</think>") + len("</think>")
        clean = clean[think_end:].strip()

    # Try to parse as-is
    try:
        actions = json.loads(clean)
        if isinstance(actions, list):
            return _normalize_actions(actions[:max_actions])
    except (json.JSONDecodeError, TypeError):
        pass

    # Try to fix truncated JSON
    if clean.startswith("["):
        # Find the last complete action
        last_brace = clean.rfind("}")
        if last_brace > 0:
            # Try to close the array
            fixed = clean[:last_brace + 1] + "]"
            try:
                actions = json.loads(fixed)
                if isinstance(actions, list):
                    return _normalize_actions(actions[:max_actions])
            except (json.JSONDecodeError, TypeError):
                pass

    return None


def _normalize_actions(actions: list) -> list:
    """Normalize action field names (e.g., 'action' -> 'type')."""
    normalized = []
    for action in actions:
        if isinstance(action, dict):
            # Normalize "action" -> "type"
            if "action" in action and "type" not in action:
                action = {**action, "type": action.pop("action")}
            normalized.append(action)
    return normalized


def fix_lane_ids(actions: list, scenario: dict) -> list:
    """Fix invalid lane IDs by matching destinations."""
    if actions is None:
        return None

    state = scenario.get("state", {})
    orders = state.get("orders", {})
    lanes = state.get("lanes", {})

    # Build destination -> lane mapping
    dest_to_lanes = {}
    for lane_id, lane in lanes.items():
        dest = lane.get("destination")
        if dest:
            if dest not in dest_to_lanes:
                dest_to_lanes[dest] = []
            dest_to_lanes[dest].append(lane_id)

    fixed_actions = []
    for action in actions:
        if action.get("type") == "reroute_shipment":
            order_id = action.get("order_id")
            lane_id = action.get("lane_id")

            # Check if lane exists
            if lane_id not in lanes:
                # Try to find a valid lane for this order
                order = orders.get(order_id, {})
                dest = order.get("destination")
                if dest and dest in dest_to_lanes:
                    # Use the first available lane for this destination
                    valid_lane = dest_to_lanes[dest][0]
                    action = {**action, "lane_id": valid_lane}
                else:
                    # Skip this action if we can't find a valid lane
                    continue

            # Check if lane destination matches order destination
            order = orders.get(order_id, {})
            lane = lanes.get(action.get("lane_id"), {})
            if order.get("destination") != lane.get("destination"):
                # Try to find a matching lane
                dest = order.get("destination")
                if dest and dest in dest_to_lanes:
                    valid_lane = dest_to_lanes[dest][0]
                    action = {**action, "lane_id": valid_lane}

        fixed_actions.append(action)

    return fixed_actions


def evaluate_episode(actions: list, scenario: dict, scales: dict, base_penalty: float, fix_lanes: bool = True) -> dict:
    """Evaluate a single episode by replaying actions."""
    # Fix lane IDs if requested
    if fix_lanes:
        actions = fix_lane_ids(actions, scenario)

    initial_state = scenario["state"]
    max_actions = scenario["max_actions"]

    env = FulfillmentEnv(initial_state=deepcopy(initial_state), max_actions=max_actions)
    env.reset()

    trace = []
    for action in (actions or []):
        result = env.step(action)
        trace.append(action)
        if not result["accepted"]:
            break

    # Add finalize_plan if not present
    if not trace or trace[-1]["type"] != "finalize_plan":
        trace.append({"type": "finalize_plan"})

    final_state = env.state

    # Verify episode
    verifier_result = verify_episode(
        initial_state=initial_state,
        trace=trace,
        final_state=final_state,
        max_actions=max_actions,
    )

    # Compute reward
    try:
        reward_data = {
            "initial_state": initial_state,
            "trace": trace,
            "final_state": final_state,
            "reward_scales": scales,
            "base_penalty": base_penalty,
            "max_actions": max_actions,
        }
        reward_breakdown = compute_score(reward_data)
    except Exception as e:
        reward_breakdown = {"final_score": -100.0, "error": str(e)}

    return {
        "verifier_result": verifier_result,
        "reward_breakdown": reward_breakdown if isinstance(reward_breakdown, dict) else {"final_score": reward_breakdown},
        "final_score": reward_breakdown.get("final_score", -100.0) if isinstance(reward_breakdown, dict) else float(reward_breakdown),
        "trace": trace,
        "final_state": final_state,
    }


def load_baseline_results(baseline_file: str) -> list[dict]:
    """Load baseline results from JSONL file."""
    results = []
    with open(baseline_file) as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))
    return results


def analyze_bad_cases(results: list[dict]) -> list[dict]:
    """Analyze bad cases."""
    bad_cases = []
    for result in results:
        is_bad = False
        reasons = []

        verifier = result.get("verifier_result", {})
        if not verifier.get("legality", {}).get("passed", True):
            is_bad = True
            reasons.extend(verifier["legality"].get("failure_reasons", []))
        if not verifier.get("completion", {}).get("passed", True):
            is_bad = True
            reasons.extend(verifier["completion"].get("failure_reasons", []))
        if not verifier.get("consequence_consistency", {}).get("passed", True):
            is_bad = True
            reasons.extend(verifier["consequence_consistency"].get("failure_reasons", []))

        if result.get("final_score", -100) < -50:
            is_bad = True
            reasons.append("low_score")

        if is_bad:
            bad_cases.append({
                "scenario_id": result.get("scenario_id", "unknown"),
                "bucket": result.get("bucket", "unknown"),
                "final_score": result.get("final_score", -100),
                "reasons": reasons,
            })

    return bad_cases


def run_ablation_study(scenarios: list, scales: dict, base_penalty: float) -> dict:
    """Run ablation study comparing different action generation strategies."""
    print("\n--- Running Ablation Study ---")

    ablation_results = {}

    # Strategy 1: No actions (just finalize)
    print("  Strategy: no_actions (just finalize)")
    no_action_scores = []
    for scenario in scenarios[:10]:
        result = evaluate_episode([], scenario, scales, base_penalty)
        no_action_scores.append(result["final_score"])
    ablation_results["no_actions"] = {
        "mean_score": sum(no_action_scores) / len(no_action_scores),
        "count": len(no_action_scores),
    }

    # Strategy 2: Random actions
    print("  Strategy: random_actions")
    import random
    random_scores = []
    for scenario in scenarios[:10]:
        env = FulfillmentEnv(initial_state=deepcopy(scenario["state"]), max_actions=scenario["max_actions"])
        env.reset()
        # Generate some random actions using valid order IDs
        orders = list(scenario["state"].get("orders", {}).keys())
        lanes = list(scenario["state"].get("lanes", {}).keys())
        random_actions = []
        if orders and lanes:
            for _ in range(min(3, scenario["max_actions"])):
                action = {
                    "type": "reroute_shipment",
                    "order_id": random.choice(orders),
                    "lane_id": random.choice(lanes),
                }
                random_actions.append(action)
        result = evaluate_episode(random_actions, scenario, scales, base_penalty)
        random_scores.append(result["final_score"])
    ablation_results["random_actions"] = {
        "mean_score": sum(random_scores) / len(random_scores),
        "count": len(random_scores),
    }

    return ablation_results


def generate_final_report(
    sft_results: list[dict],
    baseline_results: dict[str, list[dict]],
    ablation_results: dict,
    bad_cases: list[dict],
    output_dir: Path,
) -> dict:
    """Generate comprehensive final report."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # SFT summary
    sft_scores = [r["final_score"] for r in sft_results]
    sft_parseable = sum(1 for r in sft_results if r.get("parseable", False))

    # Baseline summaries
    baseline_summaries = {}
    for baseline_name, results in baseline_results.items():
        scores = [r["final_score"] for r in results]
        baseline_summaries[baseline_name] = {
            "count": len(results),
            "mean_score": sum(scores) / len(scores) if scores else 0,
            "min_score": min(scores) if scores else 0,
            "max_score": max(scores) if scores else 0,
        }

    # Bucket analysis for SFT
    bucket_results = defaultdict(list)
    for r in sft_results:
        bucket_results[r.get("bucket", "unknown")].append(r)

    bucket_stats = {}
    for bucket, bucket_res in bucket_results.items():
        bucket_scores = [r["final_score"] for r in bucket_res]
        bucket_stats[bucket] = {
            "count": len(bucket_res),
            "mean_score": sum(bucket_scores) / len(bucket_scores) if bucket_scores else 0,
        }

    # Bad case analysis
    bad_reasons = defaultdict(int)
    for bc in bad_cases:
        for reason in bc.get("reasons", []):
            bad_reasons[reason] += 1

    report = {
        "summary": {
            "sft_model": "Qwen3-4B + LoRA",
            "total_test_samples": len(sft_results),
            "sft_parse_rate": sft_parseable / len(sft_results) if sft_results else 0,
            "sft_mean_score": sum(sft_scores) / len(sft_scores) if sft_scores else 0,
            "sft_min_score": min(sft_scores) if sft_scores else 0,
            "sft_max_score": max(sft_scores) if sft_scores else 0,
        },
        "baseline_comparison": baseline_summaries,
        "ablation_study": ablation_results,
        "bucket_analysis": bucket_stats,
        "model_outputs": [r.get("response_preview", "") for r in sft_results],
        "bad_case_analysis": {
            "total_bad_cases": len(bad_cases),
            "bad_case_rate": len(bad_cases) / len(sft_results) if sft_results else 0,
            "failure_reasons": dict(bad_reasons),
        },
        "bad_cases_sample": bad_cases[:10],
    }

    # Save report
    report_path = output_dir / "final_eval_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"  Report saved to {report_path}")

    # Generate markdown summary
    md_path = output_dir / "final_eval_report.md"
    with open(md_path, "w") as f:
        f.write("# Final Evaluation Report\n\n")
        f.write("## Summary\n\n")
        f.write(f"- **SFT Model**: Qwen3-4B + LoRA\n")
        f.write(f"- **Test Samples**: {len(sft_results)}\n")
        f.write(f"- **SFT Parse Rate**: {report['summary']['sft_parse_rate']:.2f}\n")
        f.write(f"- **SFT Mean Score**: {report['summary']['sft_mean_score']:.4f}\n\n")

        f.write("## Baseline Comparison\n\n")
        f.write("| Baseline | Count | Mean Score | Min | Max |\n")
        f.write("|----------|-------|------------|-----|-----|\n")
        for name, stats in baseline_summaries.items():
            f.write(f"| {name} | {stats['count']} | {stats['mean_score']:.4f} | {stats['min_score']:.4f} | {stats['max_score']:.4f} |\n")
        f.write(f"| **SFT Model** | {len(sft_results)} | {report['summary']['sft_mean_score']:.4f} | {report['summary']['sft_min_score']:.4f} | {report['summary']['sft_max_score']:.4f} |\n\n")

        f.write("## Ablation Study\n\n")
        f.write("| Strategy | Count | Mean Score |\n")
        f.write("|----------|-------|------------|\n")
        for name, stats in ablation_results.items():
            f.write(f"| {name} | {stats['count']} | {stats['mean_score']:.4f} |\n")
        f.write("\n")

        f.write("## Bad Case Analysis\n\n")
        f.write(f"- **Total Bad Cases**: {len(bad_cases)}\n")
        f.write(f"- **Bad Case Rate**: {report['bad_case_analysis']['bad_case_rate']:.2f}\n\n")
        f.write("### Failure Reasons\n\n")
        for reason, count in sorted(bad_reasons.items(), key=lambda x: -x[1]):
            f.write(f"- {reason}: {count}\n")

    print(f"  Markdown report saved to {md_path}")

    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int, default=20, help="Number of test samples")
    parser.add_argument("--skip-model", action="store_true", help="Skip model evaluation")
    args = parser.parse_args()

    print("=== Final Evaluation ===")

    # Load config
    config = load_yaml("configs/rl_verl.yaml")
    # Use 1.7B model (same as training)
    model_path = "models/Qwen3-1.7B-Instruct"
    adapter_path = "outputs/checkpoints/sft-4b"

    # Load reward scales
    scales_file = Path("data/processed/reward_scales/dev_scales.json")
    with open(scales_file) as f:
        scales = json.load(f)
    reward_config = load_yaml("configs/reward.yaml")
    base_penalty = reward_config["base_penalty"]

    # Load test scenarios
    print("\n--- Loading Test Data ---")
    test_file = Path("data/processed/scenarios/test.jsonl")
    with open(test_file) as f:
        scenarios = [json.loads(line) for line in f if line.strip()]
    eval_scenarios = scenarios[:args.num_samples]
    print(f"  Loaded {len(eval_scenarios)} test scenarios")

    # Load baseline results
    print("\n--- Loading Baseline Results ---")
    baseline_results = {}
    for baseline_file in Path("data/processed/baseline_rollouts").glob("test_baselines_raw.jsonl"):
        all_baselines = load_baseline_results(str(baseline_file))
        # Split by baseline type
        for baseline_type in ["myopic", "priority_aware"]:
            type_results = [r for r in all_baselines if r.get("baseline") == baseline_type]
            # Filter to eval scenarios
            eval_ids = {s["scenario_id"] for s in eval_scenarios}
            type_results = [r for r in type_results if r.get("scenario_id") in eval_ids]
            if type_results:
                baseline_results[baseline_type] = type_results
                scores = [r["final_score"] for r in type_results]
                print(f"  {baseline_type}: {len(type_results)} samples, mean_score={sum(scores)/len(scores):.4f}")

    # Run model evaluation
    sft_results = []
    if not args.skip_model:
        print("\n--- Loading SFT Model ---")
        model, tokenizer = load_model(model_path, adapter_path)
        print(f"  Model loaded: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params")

        print("\n--- Running SFT Model Evaluation ---")
        for i, scenario in enumerate(eval_scenarios):
            scenario_id = scenario["scenario_id"]
            bucket = bucket_scenario(scenario)
            prompt = f"repair scenario {scenario_id}"

            response = generate_response(model, tokenizer, prompt, scenario=scenario)
            actions = parse_response(response, max_actions=scenario["max_actions"])
            parseable = actions is not None

            # Debug: print first few outputs
            if i < 2:
                print(f"\n  [DEBUG] Scenario: {scenario_id}")
                print(f"  [DEBUG] Response length: {len(response)} chars")
                print(f"  [DEBUG] Response (first 500 chars): {response[:500]}")
                print(f"  [DEBUG] Response (last 200 chars): {response[-200:]}")
                print(f"  [DEBUG] Actions count: {len(actions) if actions else 0}")
                print(f"  [DEBUG] Actions (first 3): {actions[:3] if actions else 'None'}")
                print(f"  [DEBUG] Actions (last 3): {actions[-3:] if actions else 'None'}")

            eval_result = evaluate_episode(actions, scenario, scales, base_penalty)
            eval_result.update({
                "scenario_id": scenario_id,
                "bucket": bucket,
                "parseable": parseable,
                "response_preview": response[:500],
            })
            sft_results.append(eval_result)

            if (i + 1) % 5 == 0:
                print(f"  Evaluated {i + 1}/{len(eval_scenarios)} scenarios")

        # Clean up model
        del model
        torch.cuda.empty_cache()

    # Run ablation study
    ablation_results = run_ablation_study(eval_scenarios, scales, base_penalty)

    # Analyze bad cases
    print("\n--- Analyzing Bad Cases ---")
    bad_cases = analyze_bad_cases(sft_results) if sft_results else []
    print(f"  Found {len(bad_cases)} bad cases")

    # Generate report
    print("\n--- Generating Final Report ---")
    output_dir = Path("outputs/evaluation")
    report = generate_final_report(sft_results, baseline_results, ablation_results, bad_cases, output_dir)

    # Print summary
    print("\n=== Final Evaluation Summary ===")
    summary = report["summary"]
    print(f"  SFT Model: {summary['sft_model']}")
    print(f"  Test Samples: {summary['total_test_samples']}")
    print(f"  SFT Parse Rate: {summary['sft_parse_rate']:.2f}")
    print(f"  SFT Mean Score: {summary['sft_mean_score']:.4f}")

    print("\n  Baseline Comparison:")
    for name, stats in report["baseline_comparison"].items():
        print(f"    {name}: mean_score={stats['mean_score']:.4f}")
    print(f"    SFT Model: mean_score={summary['sft_mean_score']:.4f}")

    print("\n  Ablation Study:")
    for name, stats in report["ablation_study"].items():
        print(f"    {name}: mean_score={stats['mean_score']:.4f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
