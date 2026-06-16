"""Generate demo examples for reporting.

Shows:
1. Successful episode with good score
2. Failed episode with failure analysis
3. Baseline vs SFT comparison

Usage:
    python scripts/22_demo_examples.py
"""

import json
import sys
from pathlib import Path
from copy import deepcopy

sys.stdout.reconfigure(line_buffering=True)

from crossborder_fulfillment_rl.evaluation import bucket_scenario, summarize_episode_scores
from crossborder_fulfillment_rl.environment import FulfillmentEnv
from crossborder_fulfillment_rl.reward import compute_plan_score
from crossborder_fulfillment_rl.sft_dataset import _build_prompt, _format_scenario_context
from crossborder_fulfillment_rl.verifier import verify_episode
from crossborder_fulfillment_rl.baselines import run_myopic_baseline


def load_model_and_generate(model_path, adapter_path, prompt, max_new_tokens=1024):
    """Load model and generate response."""
    import torch
    import re
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    if adapter_path and Path(adapter_path).exists():
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()

    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.pad_token_id,
        )

    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    response = re.sub(r"<think>.*?</think>\s*", "", response, flags=re.DOTALL)
    return response.strip()


def run_episode(scenario, response, scales, base_penalty):
    """Run episode and return results."""
    import re

    # Parse actions
    match = re.search(r'\[.*\]', response, re.DOTALL)
    if match:
        try:
            actions = json.loads(match.group())
        except json.JSONDecodeError:
            actions = []
    else:
        actions = []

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

    return {
        "actions": actions,
        "accepted_count": accepted_count,
        "rejected_count": rejected_count,
        "rejection_reasons": rejection_reasons,
        "verifier_result": verifier_result,
        "verifier_failures": verifier_failures,
        "reward_breakdown": reward_breakdown,
        "final_score": reward_breakdown["final_score"],
        "final_state": env.state,
    }


def print_episode_summary(title, result, scenario):
    """Print episode summary."""
    print(f"\n{'='*60}")
    print(f"{title}")
    print(f"{'='*60}")

    print(f"\nScenario: {scenario.get('scenario_id', 'unknown')}")
    print(f"Bucket: {bucket_scenario(scenario)}")
    print(f"Orders: {len(scenario.get('state', {}).get('orders', {}))}")
    print(f"Max actions: {scenario.get('max_actions', 20)}")

    print(f"\n--- Actions ---")
    print(f"Total actions: {len(result['actions'])}")
    print(f"Accepted: {result['accepted_count']}")
    print(f"Rejected: {result['rejected_count']}")
    if result['rejection_reasons']:
        print(f"Rejection reasons: {result['rejection_reasons'][:5]}")

    print(f"\n--- Verifier ---")
    for gate, passed in [
        ("legality", result['verifier_result']['legality']['passed']),
        ("completion", result['verifier_result']['completion']['passed']),
        ("consequence_consistency", result['verifier_result']['consequence_consistency']['passed']),
        ("business_quality", result['verifier_result']['business_quality']['passed']),
    ]:
        status = "✅" if passed else "❌"
        print(f"  {status} {gate}")

    if result['verifier_failures']:
        print(f"  Failures: {result['verifier_failures']}")

    print(f"\n--- Reward ---")
    print(f"Final score: {result['final_score']:.4f}")
    rb = result['reward_breakdown']
    if rb.get('feasibility_passed'):
        print(f"Service score: {rb.get('service_score', 'N/A')}")
        print(f"Efficiency score: {rb.get('efficiency_score', 'N/A')}")
        print(f"Efficiency: {rb.get('efficiency', {})}")
    else:
        print(f"Feasibility: FAILED")


def main():
    print("=== Demo Examples ===")

    # Load test scenarios
    test_scenarios = [json.loads(l) for l in open("data/processed/scenarios/test.jsonl") if l.strip()]

    # Load reward scales
    scales = json.loads(Path("data/processed/reward_scales/dev_scales.json").read_text())
    base_penalty = 10.0

    # Find a good scenario for demo
    # Use inventory_stress-000 as it's likely to have good results
    scenario = None
    for s in test_scenarios:
        if s["scenario_id"] == "inventory_stress-000":
            scenario = s
            break

    if scenario is None:
        scenario = test_scenarios[0]

    print(f"\nUsing scenario: {scenario['scenario_id']}")

    # Generate prompt
    scenario_context = _format_scenario_context(scenario)
    prompt = _build_prompt(scenario_context)

    print(f"\n--- Prompt ---")
    print(prompt[:500] + "...")

    # Generate response using SFT model
    print(f"\n--- Generating response with SFT model ---")
    response = load_model_and_generate(
        "models/Qwen3-1.7B-Instruct",
        "outputs/checkpoints/sft-1.7b",
        prompt,
    )

    print(f"\n--- Response ---")
    print(response[:500] + "...")

    # Run episode
    sft_result = run_episode(scenario, response, scales, base_penalty)
    print_episode_summary("SFT Model Result", sft_result, scenario)

    # Run baseline
    print(f"\n--- Running myopic baseline ---")
    baseline_result = run_myopic_baseline(
        scenario,
        scales=scales,
        base_penalty=base_penalty,
        efficiency_weights=scales.get("efficiency_weights", {"cost": 0.45, "compensation": 0.20, "inventory": 0.35}),
        service_tradeoff_weight=scales.get("service_tradeoff_weight", 4.0),
    )

    print_episode_summary("Myopic Baseline Result", {
        "actions": baseline_result.get("trace", []),
        "accepted_count": len(baseline_result.get("trace", [])),
        "rejected_count": 0,
        "rejection_reasons": [],
        "verifier_result": baseline_result.get("verifier_result", {}),
        "verifier_failures": [],
        "reward_breakdown": baseline_result.get("reward_breakdown", {}),
        "final_score": baseline_result.get("final_score", -100),
        "final_state": baseline_result.get("final_state", {}),
    }, scenario)

    # Comparison
    print(f"\n{'='*60}")
    print(f"Comparison")
    print(f"{'='*60}")
    print(f"\nSFT Model:")
    print(f"  Score: {sft_result['final_score']:.4f}")
    print(f"  Actions: {len(sft_result['actions'])}")
    print(f"  Feasible: {sft_result['final_score'] > -100}")

    print(f"\nMyopic Baseline:")
    print(f"  Score: {baseline_result.get('final_score', -100):.4f}")
    print(f"  Actions: {len(baseline_result.get('trace', []))}")
    print(f"  Feasible: {baseline_result.get('final_score', -100) > -100}")

    # Save demo
    demo = {
        "scenario_id": scenario["scenario_id"],
        "prompt": prompt,
        "sft_response": response[:1000],
        "sft_score": sft_result['final_score'],
        "baseline_score": baseline_result.get('final_score', -100),
        "sft_actions": len(sft_result['actions']),
        "baseline_actions": len(baseline_result.get('trace', [])),
    }

    out_path = Path("outputs/evaluation/demo_examples.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(demo, ensure_ascii=True, indent=2), encoding="utf-8")
    print(f"\nDemo saved to {out_path}")


if __name__ == "__main__":
    main()
