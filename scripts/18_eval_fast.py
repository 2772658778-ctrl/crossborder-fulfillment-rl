"""Fast evaluation script with batch inference.

Key optimizations:
1. Batch inference (process multiple samples at once)
2. Reduced max_new_tokens (1024 instead of 2048)
3. Efficient tokenization

Usage:
    python scripts/18_eval_fast.py [--batch-size 8] [--samples 30]
"""

import argparse
import json
import re
import sys
import os
from pathlib import Path
from copy import deepcopy

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
os.environ["PYTHONUNBUFFERED"] = "1"

from crossborder_fulfillment_rl.evaluation import bucket_scenario, summarize_episode_scores
from crossborder_fulfillment_rl.environment import FulfillmentEnv
from crossborder_fulfillment_rl.reward import compute_plan_score
from crossborder_fulfillment_rl.sft_dataset import _build_prompt, _format_scenario_context
from crossborder_fulfillment_rl.verifier import verify_episode


def load_model(model_path: str, adapter_path: str = None):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # Required for decoder-only models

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


def generate_batch(model, tokenizer, prompts: list[str], max_new_tokens: int = 1024) -> list[str]:
    """Generate responses for a batch of prompts."""
    # Tokenize all prompts
    texts = []
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        texts.append(text)

    # Pad to same length (left-padding for decoder-only models)
    inputs = tokenizer(texts, return_tensors="pt", truncation=True, max_length=2048, padding=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.pad_token_id,
        )

    # Decode responses — skip input tokens (pad + prompt)
    # Left-padded output layout: [pad | prompt | generated]
    # inputs["input_ids"].shape[1] = padded input length (pad + prompt)
    input_len = inputs["input_ids"].shape[1]
    responses = []
    for i in range(outputs.shape[0]):
        response_tokens = outputs[i][input_len:]
        response = tokenizer.decode(response_tokens, skip_special_tokens=True)
        response = re.sub(r"<think>.*?</think>\s*", "", response, flags=re.DOTALL)
        responses.append(response.strip())

    return responses


def parse_actions(response: str) -> list[dict]:
    """Extract JSON array of actions from model response."""
    match = re.search(r'\[.*\]', response, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return []


def evaluate_batch(scenarios: list[dict], responses: list[str], scales: dict, base_penalty: float) -> list[dict]:
    """Evaluate a batch of scenarios with their responses."""
    results = []

    for scenario, response in zip(scenarios, responses):
        # Parse actions
        actions = parse_actions(response)

        # Check lane_id validity
        scenario_context = _format_scenario_context(scenario)
        prompt = _build_prompt(scenario_context)
        prompt_lanes = set(re.findall(r"LANE-\d+", prompt))
        response_lanes = {a.get("lane_id") for a in actions if a.get("lane_id")}
        invalid_lanes = response_lanes - prompt_lanes

        # Run environment
        state = scenario.get("state", {})
        max_actions = scenario.get("max_actions", 20)

        env = FulfillmentEnv(initial_state=deepcopy(state), max_actions=max_actions)
        env.reset()

        accepted_count = 0
        rejected_count = 0
        rejection_reasons = []

        for action in actions:
            if not isinstance(action, dict) or "type" not in action:
                rejected_count += 1
                rejection_reasons.append("malformed_action")
                continue
            try:
                result = env.step(action)
                if result["accepted"]:
                    accepted_count += 1
                else:
                    rejected_count += 1
                    rejection_reasons.append(result.get("error", "unknown"))
                if result.get("done"):
                    break
            except (KeyError, TypeError, ValueError) as e:
                rejected_count += 1
                rejection_reasons.append(str(e)[:50])
                continue

        # Ensure episode is closed
        if not env.state.get("episode_closed"):
            env.step({"type": "finalize_plan"})

        # Verify and score
        verifier_result = verify_episode(
            initial_state=state,
            trace=list(env.state["trace"]),
            final_state=env.state,
            max_actions=max_actions,
        )

        reward_breakdown = compute_plan_score(
            verifier_result=verifier_result,
            final_state=env.state,
            scales=scales,
            base_penalty=base_penalty,
            efficiency_weights=scales.get("efficiency_weights", {"cost": 0.45, "compensation": 0.20, "inventory": 0.35}),
            service_tradeoff_weight=scales.get("service_tradeoff_weight", 4.0),
            unresolved_tradeoff_weight=scales.get("unresolved_tradeoff_weight", 24.0),
        )

        # Collect verifier failures
        verifier_failures = []
        for gate in ["legality", "completion", "consequence_consistency", "business_quality"]:
            if not verifier_result.get(gate, {}).get("passed", True):
                verifier_failures.extend(verifier_result[gate].get("failure_reasons", [gate]))

        results.append({
            "scenario_id": scenario["scenario_id"],
            "bucket": bucket_scenario(scenario),
            "parseable": len(actions) > 0,
            "action_count": len(actions),
            "accepted_count": accepted_count,
            "rejected_count": rejected_count,
            "rejection_reasons": list(set(rejection_reasons))[:5],
            "invalid_lane_count": len(invalid_lanes),
            "invalid_lanes": sorted(invalid_lanes)[:5],
            "finalize_present": any(a.get("type") == "finalize_plan" for a in actions),
            "verifier_result": verifier_result,
            "verifier_failures": verifier_failures,
            "reward_breakdown": reward_breakdown,
            "final_score": reward_breakdown["final_score"],
            "response_preview": response[:300],
        })

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="models/Qwen3-1.7B-Instruct")
    parser.add_argument("--adapter-path", default="outputs/checkpoints/sft-1.7b")
    parser.add_argument("--samples", type=int, default=30, help="Test samples per bucket")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for inference")
    parser.add_argument("--max-new-tokens", type=int, default=1024, help="Max tokens to generate")
    parser.add_argument("--output", default="outputs/evaluation/sft_1.7b_fast_eval.json")
    args = parser.parse_args()

    print(f"=== Fast Evaluation ===")
    print(f"Model: {args.model_path}")
    print(f"Adapter: {args.adapter_path}")
    print(f"Batch size: {args.batch_size}")
    print(f"Max new tokens: {args.max_new_tokens}")

    # Load model
    model, tokenizer = load_model(args.model_path, args.adapter_path)

    # Load test scenarios
    test_scenarios = [json.loads(l) for l in open("data/processed/scenarios/test.jsonl") if l.strip()]

    # Load reward scales
    scales = json.loads(Path("data/processed/reward_scales/dev_scales.json").read_text())
    base_penalty = 10.0

    # Sample from each bucket
    buckets = {}
    for s in test_scenarios:
        bucket = bucket_scenario(s)
        buckets.setdefault(bucket, []).append(s)

    print(f"\nTest scenarios by bucket:")
    for bucket, scenarios in sorted(buckets.items()):
        print(f"  {bucket}: {len(scenarios)}")

    # Evaluate with batch inference
    all_results = []
    total_samples = 0

    for bucket, scenarios in sorted(buckets.items()):
        sample = scenarios[:args.samples]
        print(f"\nEvaluating {bucket}: {len(sample)} samples...")

        # Process in batches
        for batch_start in range(0, len(sample), args.batch_size):
            batch_end = min(batch_start + args.batch_size, len(sample))
            batch_scenarios = sample[batch_start:batch_end]

            # Build prompts
            prompts = []
            for scenario in batch_scenarios:
                scenario_context = _format_scenario_context(scenario)
                prompts.append(_build_prompt(scenario_context))

            # Generate responses in batch
            responses = generate_batch(model, tokenizer, prompts, max_new_tokens=args.max_new_tokens)

            # Evaluate batch
            batch_results = evaluate_batch(batch_scenarios, responses, scales, base_penalty)
            all_results.extend(batch_results)

            total_samples += len(batch_scenarios)
            print(f"  [{total_samples}/{len(sample) * len(buckets)}] batch done")

    # Summary
    print(f"\n{'='*60}")
    print("EVALUATION SUMMARY")
    print(f"{'='*60}")

    total = len(all_results)
    parseable = sum(1 for r in all_results if r["parseable"])
    zero_invalid_lanes = sum(1 for r in all_results if r["invalid_lane_count"] == 0)
    has_finalize = sum(1 for r in all_results if r["finalize_present"])
    feasible = sum(1 for r in all_results if r["final_score"] > -100.0)

    print(f"Total samples: {total}")
    print(f"Parse rate: {parseable}/{total} ({parseable/total:.1%})")
    print(f"Zero invalid lanes: {zero_invalid_lanes}/{total} ({zero_invalid_lanes/total:.1%})")
    print(f"Has finalize_plan: {has_finalize}/{total} ({has_finalize/total:.1%})")
    print(f"Feasible (score > -100): {feasible}/{total} ({feasible/total:.1%})")
    print(f"Mean score: {sum(r['final_score'] for r in all_results)/total:.4f}")

    # Bucket breakdown
    print(f"\nBucket breakdown:")
    summary = summarize_episode_scores(all_results)
    for bucket, metrics in sorted(summary.get("bucket_metrics", {}).items()):
        print(f"  {bucket}: count={metrics['episode_count']} "
              f"mean_score={metrics['mean_final_score']:.4f} "
              f"legality_pass_rate={metrics['legality_pass_rate']:.2%}")

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({
        "summary": {
            "model": args.model_path,
            "adapter": args.adapter_path,
            "total_samples": total,
            "parse_rate": round(parseable / total, 4),
            "zero_invalid_lane_rate": round(zero_invalid_lanes / total, 4),
            "finalize_rate": round(has_finalize / total, 4),
            "mean_score": round(sum(r["final_score"] for r in all_results) / total, 4),
        },
        "bucket_summary": summary,
        "results": all_results,
    }, ensure_ascii=True, indent=2), encoding="utf-8")
    print(f"\nResults saved to {output_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
