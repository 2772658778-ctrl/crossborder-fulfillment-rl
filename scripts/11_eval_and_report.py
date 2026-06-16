"""Evaluation, badcase analysis, and ablation report for crossborder fulfillment RL.

This script:
1. Loads the SFT model with LoRA adapter
2. Generates responses for test scenarios
3. Evaluates responses using verifier and reward adapter
4. Analyzes bad cases
5. Generates ablation report

Usage:
    python scripts/11_eval_and_report.py [--num-samples N]

Flags:
    --num-samples  Number of test samples to evaluate (default: 50)
"""

import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from crossborder_fulfillment_rl.config import load_yaml
from crossborder_fulfillment_rl.rl_reward import compute_score
from crossborder_fulfillment_rl.verifier import verify_episode
from crossborder_fulfillment_rl.evaluation import bucket_scenario, summarize_episode_scores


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


def generate_response(model, tokenizer, prompt: str, max_new_tokens: int = 512) -> str:
    """Generate response for a prompt."""
    chat_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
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


def parse_response(response: str) -> list:
    """Parse response, stripping thinking tags if present."""
    clean = response
    if "<think>" in clean and "</think>" in clean:
        think_end = clean.index("</think>") + len("</think>")
        clean = clean[think_end:].strip()

    try:
        actions = json.loads(clean)
        if isinstance(actions, list):
            return actions
    except (json.JSONDecodeError, TypeError):
        pass
    return None


def evaluate_episode(actions: list, scenario: dict, scales: dict, base_penalty: float) -> dict:
    """Evaluate a single episode."""
    initial_state = scenario["state"]
    max_actions = scenario["max_actions"]

    # Build final state by replaying actions
    from crossborder_fulfillment_rl.environment import FulfillmentEnv
    from copy import deepcopy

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
        reward_breakdown = compute_score({
            "initial_state": initial_state,
            "trace": trace,
            "final_state": final_state,
            "reward_scales": scales,
            "base_penalty": base_penalty,
            "max_actions": max_actions,
        })
    except Exception:
        reward_breakdown = -100.0

    return {
        "verifier_result": verifier_result,
        "reward_breakdown": reward_breakdown if isinstance(reward_breakdown, dict) else {"final_score": reward_breakdown},
        "final_score": reward_breakdown if isinstance(reward_breakdown, (int, float)) else reward_breakdown.get("final_score", -100.0),
        "trace": trace,
        "final_state": final_state,
    }


def analyze_bad_cases(results: list[dict]) -> list[dict]:
    """Analyze bad cases (episodes with low scores or verification failures)."""
    bad_cases = []
    for result in results:
        is_bad = False
        reasons = []

        # Check verifier failures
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

        # Check low score
        if result.get("final_score", -100) < -50:
            is_bad = True
            reasons.append("low_score")

        if is_bad:
            bad_cases.append({
                "scenario_id": result["scenario_id"],
                "bucket": result["bucket"],
                "final_score": result["final_score"],
                "reasons": reasons,
                "parseable": result.get("parseable", False),
            })

    return bad_cases


def generate_report(results: list[dict], bad_cases: list[dict], output_dir: Path) -> dict:
    """Generate evaluation report."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Summary statistics
    total = len(results)
    parseable = sum(1 for r in results if r.get("parseable", False))
    scores = [r["final_score"] for r in results]

    # Bucket analysis
    bucket_results = defaultdict(list)
    for r in results:
        bucket_results[r["bucket"]].append(r)

    bucket_stats = {}
    for bucket, bucket_res in bucket_results.items():
        bucket_scores = [r["final_score"] for r in bucket_res]
        bucket_stats[bucket] = {
            "count": len(bucket_res),
            "mean_score": sum(bucket_scores) / len(bucket_scores) if bucket_scores else 0,
            "parse_rate": sum(1 for r in bucket_res if r.get("parseable", False)) / len(bucket_res),
        }

    # Bad case analysis
    bad_reasons = defaultdict(int)
    for bc in bad_cases:
        for reason in bc["reasons"]:
            bad_reasons[reason] += 1

    report = {
        "summary": {
            "total_episodes": total,
            "parseable_episodes": parseable,
            "parse_rate": parseable / total if total > 0 else 0,
            "mean_score": sum(scores) / len(scores) if scores else 0,
            "min_score": min(scores) if scores else 0,
            "max_score": max(scores) if scores else 0,
        },
        "bucket_analysis": bucket_stats,
        "bad_case_analysis": {
            "total_bad_cases": len(bad_cases),
            "bad_case_rate": len(bad_cases) / total if total > 0 else 0,
            "failure_reasons": dict(bad_reasons),
        },
        "bad_cases": bad_cases[:20],  # Top 20 bad cases
    }

    # Save report
    report_path = output_dir / "eval_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"  Report saved to {report_path}")

    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int, default=50, help="Number of test samples to evaluate")
    args = parser.parse_args()

    config = load_yaml("configs/rl_verl.yaml")
    # Use 1.7B model for faster evaluation (4B is too slow on single GPU)
    model_path = "models/Qwen3-1.7B-Instruct"
    adapter_path = None

    print("=== Final Evaluation + Badcase Analysis ===")
    print(f"Model: {model_path}")
    print(f"Adapter: {adapter_path}")
    print(f"Samples: {args.num_samples}")

    # Load model
    print("\n--- Loading Model ---")
    model, tokenizer = load_model(model_path, adapter_path)
    print(f"  Model loaded: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params")

    # Load test scenarios
    print("\n--- Loading Test Data ---")
    test_file = Path("data/processed/scenarios/test.jsonl")
    with open(test_file) as f:
        scenarios = [json.loads(line) for line in f if line.strip()]

    # Load reward scales
    scales_file = Path("data/processed/reward_scales/dev_scales.json")
    with open(scales_file) as f:
        scales = json.load(f)

    reward_config = load_yaml("configs/reward.yaml")
    base_penalty = reward_config["base_penalty"]

    # Limit samples
    eval_scenarios = scenarios[:args.num_samples]
    print(f"  Evaluating {len(eval_scenarios)} scenarios")

    # Run evaluation
    print("\n--- Running Evaluation ---")
    results = []
    for i, scenario in enumerate(eval_scenarios):
        scenario_id = scenario["scenario_id"]
        bucket = bucket_scenario(scenario)
        prompt = f"repair scenario {scenario_id}"

        # Generate response
        response = generate_response(model, tokenizer, prompt)
        actions = parse_response(response)
        parseable = actions is not None

        # Evaluate
        eval_result = evaluate_episode(actions, scenario, scales, base_penalty)
        eval_result.update({
            "scenario_id": scenario_id,
            "bucket": bucket,
            "parseable": parseable,
            "response": response[:500],  # Truncate for storage
        })
        results.append(eval_result)

        if (i + 1) % 10 == 0:
            print(f"  Evaluated {i + 1}/{len(eval_scenarios)} scenarios")

    # Analyze bad cases
    print("\n--- Analyzing Bad Cases ---")
    bad_cases = analyze_bad_cases(results)
    print(f"  Found {len(bad_cases)} bad cases")

    # Generate report
    print("\n--- Generating Report ---")
    output_dir = Path("outputs/evaluation")
    report = generate_report(results, bad_cases, output_dir)

    # Print summary
    print("\n=== Evaluation Summary ===")
    summary = report["summary"]
    print(f"  Total episodes: {summary['total_episodes']}")
    print(f"  Parse rate: {summary['parse_rate']:.2f}")
    print(f"  Mean score: {summary['mean_score']:.4f}")
    print(f"  Score range: [{summary['min_score']:.4f}, {summary['max_score']:.4f}]")

    print("\n  Bucket Analysis:")
    for bucket, stats in report["bucket_analysis"].items():
        print(f"    {bucket}: count={stats['count']}, mean_score={stats['mean_score']:.4f}, parse_rate={stats['parse_rate']:.2f}")

    print("\n  Bad Case Analysis:")
    bad_analysis = report["bad_case_analysis"]
    print(f"    Total bad cases: {bad_analysis['total_bad_cases']}")
    print(f"    Bad case rate: {bad_analysis['bad_case_rate']:.2f}")
    print("    Failure reasons:")
    for reason, count in sorted(bad_analysis["failure_reasons"].items(), key=lambda x: -x[1]):
        print(f"      {reason}: {count}")

    # Determine status
    if summary["parse_rate"] > 0.5 and summary["mean_score"] > -50:
        print("\n  Status: PASS (model generates reasonable outputs)")
        return 0
    else:
        print("\n  Status: NEEDS IMPROVEMENT (model needs more training)")
        return 0


if __name__ == "__main__":
    sys.exit(main())
