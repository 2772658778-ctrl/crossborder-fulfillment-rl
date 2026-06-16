"""Post-processing script to fix invalid lane IDs in model output.

This script:
1. Takes the model's generated actions
2. Fixes invalid lane IDs by matching destinations
3. Evaluates the fixed actions

Usage:
    python scripts/13_fix_lane_ids.py [--num-samples N]
"""

import argparse
import json
import sys
from pathlib import Path
from copy import deepcopy

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from crossborder_fulfillment_rl.config import load_yaml
from crossborder_fulfillment_rl.rl_reward import compute_score
from crossborder_fulfillment_rl.environment import FulfillmentEnv
from crossborder_fulfillment_rl.verifier import verify_episode
from crossborder_fulfillment_rl.evaluation import bucket_scenario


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


def build_prompt(tokenizer, scenario: dict) -> str:
    """Build prompt with scenario details."""
    state = scenario.get("state", {})
    orders = state.get("orders", {})
    lanes = state.get("lanes", {})
    inventory = state.get("inventory", {})

    order_summary = []
    for order_id, order in list(orders.items())[:20]:
        destination = order.get("destination", "N/A")
        order_summary.append(f"  - {order_id} (dest={destination})")

    lane_summary = []
    for lane_id, lane in list(lanes.items())[:15]:
        capacity = lane.get("capacity", 0)
        destination = lane.get("destination", "N/A")
        lane_summary.append(f"  - {lane_id} (capacity={capacity}, dest={destination})")

    inv_summary = []
    for wh_id, stock in list(inventory.items())[:10]:
        total = sum(stock.values()) if isinstance(stock, dict) else 0
        inv_summary.append(f"  - {wh_id} (total_stock={total})")

    context_parts = [
        f"Scenario: {scenario.get('scenario_id', 'unknown')}",
        f"Max actions: {scenario.get('max_actions', 20)}",
        f"Base penalty: {scenario.get('base_penalty', 10.0)}",
    ]
    if order_summary:
        context_parts.append(f"Orders ({len(orders)} total):")
        context_parts.extend(order_summary)
    if lane_summary:
        context_parts.append(f"Lanes ({len(lanes)} total):")
        context_parts.extend(lane_summary)
    if inv_summary:
        context_parts.append(f"Inventory ({len(inventory)} warehouses):")
        context_parts.extend(inv_summary)

    scenario_context = "\n".join(context_parts)
    prompt = f"""You are a cross-border fulfillment optimizer. Given the following scenario, generate a list of actions to repair the fulfillment plan.

{scenario_context}

Respond with a JSON array of actions. Each action should have a "type" field and relevant parameters.
Valid action types: reroute_shipment, reallocate_inventory, split_order, delay_promise, offer_compensation, finalize_plan.
Always end with a finalize_plan action."""

    return prompt


def generate_response(model, tokenizer, prompt: str, max_new_tokens: int = 2048) -> str:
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


def parse_response(response: str, max_actions: int = 20) -> list:
    """Parse response, stripping thinking tags if present."""
    clean = response
    if "<think>" in clean and "</think>" in clean:
        think_end = clean.index("</think>") + len("</think>")
        clean = clean[think_end:].strip()

    # Try to parse as-is
    try:
        actions = json.loads(clean)
        if isinstance(actions, list):
            return actions[:max_actions]
    except (json.JSONDecodeError, TypeError):
        pass

    # Try to fix truncated JSON
    if clean.startswith("["):
        last_brace = clean.rfind("}")
        if last_brace > 0:
            fixed = clean[:last_brace + 1] + "]"
            try:
                actions = json.loads(fixed)
                if isinstance(actions, list):
                    return actions[:max_actions]
            except (json.JSONDecodeError, TypeError):
                pass

    return None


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


def evaluate_episode(actions: list, scenario: dict, scales: dict, base_penalty: float) -> dict:
    """Evaluate actions and return reward."""
    if actions is None:
        return {"final_score": -100.0, "verifier_result": None}

    initial_state = scenario["state"]
    max_actions = scenario["max_actions"]

    env = FulfillmentEnv(initial_state=deepcopy(initial_state), max_actions=max_actions)
    env.reset()

    trace = []
    for action in actions:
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
        return {
            "final_score": float(reward_breakdown.get("final_score", -100.0)) if isinstance(reward_breakdown, dict) else float(reward_breakdown),
            "verifier_result": verifier_result,
        }
    except Exception as e:
        return {"final_score": -100.0, "verifier_result": None, "error": str(e)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int, default=10, help="Number of test samples")
    args = parser.parse_args()

    print("=== Lane ID Fix Evaluation ===")

    # Load model
    print("\n--- Loading Model ---")
    model_path = "models/Qwen3-1.7B-Instruct"
    adapter_path = "outputs/checkpoints/sft-4b"
    model, tokenizer = load_model(model_path, adapter_path)
    print(f"  Model loaded: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params")

    # Load test scenarios
    print("\n--- Loading Test Data ---")
    with open("data/processed/scenarios/test.jsonl") as f:
        scenarios = [json.loads(line) for line in f if line.strip()]
    eval_scenarios = scenarios[:args.num_samples]
    print(f"  Loaded {len(eval_scenarios)} test scenarios")

    # Load reward scales
    scales_file = Path("data/processed/reward_scales/dev_scales.json")
    with open(scales_file) as f:
        scales = json.load(f)
    reward_config = load_yaml("configs/reward.yaml")
    base_penalty = reward_config["base_penalty"]

    # Run evaluation
    print("\n--- Running Evaluation ---")
    results = []
    for i, scenario in enumerate(eval_scenarios):
        scenario_id = scenario["scenario_id"]
        prompt = build_prompt(tokenizer, scenario)

        # Generate response
        response = generate_response(model, tokenizer, prompt)
        actions = parse_response(response)

        # Fix lane IDs
        fixed_actions = fix_lane_ids(actions, scenario)

        # Evaluate original actions
        original_result = evaluate_episode(actions, scenario, scales, base_penalty)

        # Evaluate fixed actions
        fixed_result = evaluate_episode(fixed_actions, scenario, scales, base_penalty)

        results.append({
            "scenario_id": scenario_id,
            "original_score": original_result["final_score"],
            "fixed_score": fixed_result["final_score"],
            "original_parseable": actions is not None,
            "fixed_parseable": fixed_actions is not None,
        })

        if (i + 1) % 5 == 0:
            print(f"  Evaluated {i + 1}/{len(eval_scenarios)} scenarios")

    # Summary
    print("\n=== Evaluation Summary ===")
    original_scores = [r["original_score"] for r in results]
    fixed_scores = [r["fixed_score"] for r in results]
    original_parseable = sum(1 for r in results if r["original_parseable"])
    fixed_parseable = sum(1 for r in results if r["fixed_parseable"])

    print(f"  Total samples: {len(results)}")
    print(f"  Original parse rate: {original_parseable}/{len(results)} = {original_parseable/len(results):.2f}")
    print(f"  Fixed parse rate: {fixed_parseable}/{len(results)} = {fixed_parseable/len(results):.2f}")
    print(f"  Original mean score: {sum(original_scores)/len(original_scores):.4f}")
    print(f"  Fixed mean score: {sum(fixed_scores)/len(fixed_scores):.4f}")

    # Show improvement
    improvements = sum(1 for r in results if r["fixed_score"] > r["original_score"])
    print(f"  Improvements: {improvements}/{len(results)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
