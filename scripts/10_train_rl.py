"""RL training script for crossborder fulfillment.

This script implements REINFORCE-style policy gradient:
1. Load the SFT model (with LoRA adapter)
2. Generate responses for RL prompts
3. Evaluate responses using the reward adapter
4. Compute policy gradient loss and update model
5. Save checkpoint

Usage:
    python scripts/10_train_rl.py [--smoke] [--steps N]

Flags:
    --smoke  Run a short smoke test (3 steps).
    --steps  Number of training steps (default: 20).
"""

import argparse
import json
import sys
from pathlib import Path
from copy import deepcopy

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, get_peft_model, LoraConfig

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True)

from crossborder_fulfillment_rl.config import load_yaml
from crossborder_fulfillment_rl.rl_reward import compute_score
from crossborder_fulfillment_rl.environment import FulfillmentEnv
from crossborder_fulfillment_rl.verifier import verify_episode


def load_model(model_path: str, adapter_path: str = None, trainable: bool = False):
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
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=trainable)
        print(f"  Loaded LoRA adapter from {adapter_path} (trainable={trainable})")
    elif trainable:
        # Apply fresh LoRA for training
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        print("  Applied fresh LoRA for training")

    if trainable:
        model.train()
    else:
        model.eval()
    return model, tokenizer


def build_prompt(tokenizer, scenario: dict) -> str:
    """Build compact prompt with scenario details (matching sft_dataset.py format)."""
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
    prompt = f"""Repair this fulfillment plan. Generate a JSON array of actions.

{scenario_context}

Rules:
- reroute_shipment: lane_id MUST be from the order's lanes list
- Always end with {{"type":"finalize_plan"}}
- Valid types: reroute_shipment, reallocate_inventory, split_order, delay_promise, offer_compensation, finalize_plan"""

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
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return generated


def compute_log_probs(model, tokenizer, prompt: str, response: str, max_resp_tokens: int = 128) -> torch.Tensor:
    """Compute log probabilities for a response given a prompt (with gradients).

    Truncates response to max_resp_tokens to reduce memory usage.
    Uses mixed precision to further reduce memory.
    """
    # Truncate response to reduce memory
    resp_tokens = tokenizer(response, return_tensors="pt")
    if resp_tokens["input_ids"].shape[1] > max_resp_tokens:
        response = tokenizer.decode(resp_tokens["input_ids"][0, :max_resp_tokens], skip_special_tokens=True)

    full_text = prompt + response
    inputs = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
    prompt_inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
    prompt_len = prompt_inputs["input_ids"].shape[1]

    # Use mixed precision for forward pass
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        outputs = model(**inputs)
        logits = outputs.logits

    # Shift logits and labels for next-token prediction
    shift_logits = logits[:, :-1, :].float()  # Cast to float for log_softmax
    shift_labels = inputs["input_ids"][:, 1:]

    # Only compute loss for the response part
    response_logits = shift_logits[:, prompt_len-1:]
    response_labels = shift_labels[:, prompt_len-1:]

    # Compute log probabilities
    log_probs = F.log_softmax(response_logits, dim=-1)
    token_log_probs = log_probs.gather(2, response_labels.unsqueeze(-1)).squeeze(-1)

    # Clean up to save memory
    del outputs, logits, shift_logits, shift_labels, response_logits, response_labels, log_probs, inputs, prompt_inputs
    torch.cuda.empty_cache()

    return token_log_probs.mean()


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


def evaluate_episode(actions: list, scenario: dict, scales: dict, base_penalty: float) -> float:
    """Evaluate actions and return reward."""
    if actions is None:
        return -100.0

    initial_state = scenario["state"]
    max_actions = scenario["max_actions"]

    env = FulfillmentEnv(initial_state=deepcopy(initial_state), max_actions=max_actions)
    env.reset()

    trace = []
    for action in actions:
        try:
            result = env.step(action)
            trace.append(action)
            if not result["accepted"]:
                break
        except (KeyError, TypeError, ValueError):
            # Skip invalid actions (wrong order_id format, etc.)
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
        return float(reward_breakdown.get("final_score", -100.0)) if isinstance(reward_breakdown, dict) else float(reward_breakdown)
    except Exception:
        return -100.0


def run_rl_training(model, tokenizer, scenarios: list, scales: dict, base_penalty: float,
                    num_steps: int, batch_size: int = 4, learning_rate: float = 1e-5):
    """Run REINFORCE-style policy gradient training with gradient accumulation.

    Uses gradient accumulation to simulate larger batch sizes without extra memory.
    Each step: do batch_size forward+backward passes, accumulate gradients, then update.
    """
    print(f"\n--- RL Training ({num_steps} steps, effective_batch={batch_size}, grad_accum) ---")

    # Optimizer for LoRA parameters only
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    all_rewards = []
    all_parseable = []

    for step in range(num_steps):
        batch_start = (step * batch_size) % len(scenarios)
        batch = scenarios[batch_start:batch_start + batch_size]

        step_rewards = []
        step_parseable = 0
        accumulated_loss = 0.0
        accum_count = 0

        # Gradient accumulation: do one sample at a time
        optimizer.zero_grad()
        for scenario in batch:
            prompt = build_prompt(tokenizer, scenario)

            # Generate response (no grad)
            torch.cuda.empty_cache()
            response = generate_response(model, tokenizer, prompt)
            actions = parse_response(response)
            reward = evaluate_episode(actions, scenario, scales, base_penalty)
            torch.cuda.empty_cache()

            # Normalize reward (baseline = moving average)
            baseline = sum(all_rewards[-50:]) / len(all_rewards[-50:]) if all_rewards else -50.0
            advantage = reward - baseline

            # Compute log probs and accumulate gradient
            if actions is not None:
                try:
                    log_prob = compute_log_probs(model, tokenizer, prompt, response)
                    policy_loss = -log_prob * advantage / batch_size  # scale by batch_size
                    policy_loss.backward()
                    accumulated_loss += policy_loss.item()
                    accum_count += 1
                except RuntimeError as e:
                    if 'out of memory' in str(e):
                        torch.cuda.empty_cache()
                    else:
                        pass

            step_rewards.append(reward)
            if actions is not None:
                step_parseable += 1

        # Update model after accumulating all gradients
        if accum_count > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            torch.cuda.empty_cache()

        avg_reward = sum(step_rewards) / len(step_rewards)
        parse_rate = step_parseable / len(step_rewards)
        all_rewards.extend(step_rewards)
        all_parseable.append(parse_rate)

        print(f"  Step {step + 1}/{num_steps}: avg_reward={avg_reward:.4f}, parse_rate={parse_rate:.2f}")

    total_avg = sum(all_rewards) / len(all_rewards) if all_rewards else 0.0
    total_parse = sum(all_parseable) / len(all_parseable) if all_parseable else 0.0
    print(f"\n  Training complete: avg_reward={total_avg:.4f}, avg_parse_rate={total_parse:.2f}")
    print(f"  Total samples: {len(all_rewards)}")
    return total_avg, total_parse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run smoke test (3 steps)")
    parser.add_argument("--steps", type=int, default=20, help="Number of training steps")
    parser.add_argument("--model", type=str, default="models/Qwen2.5-0.5B-Instruct",
                        help="Base model path")
    parser.add_argument("--sft-adapter", type=str, default=None,
                        help="SFT adapter path (None = fresh LoRA)")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--output", type=str, default="outputs/checkpoints/rl-0.5b",
                        help="Output checkpoint dir")
    args = parser.parse_args()

    model_path = args.model
    adapter_path = args.sft_adapter
    num_steps = 3 if args.smoke else args.steps

    print("=== RL Training (REINFORCE Policy Gradient) ===")
    print(f"Model: {model_path}")
    print(f"SFT Adapter: {adapter_path or 'None (fresh LoRA)'}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Steps: {num_steps}")

    # Load model with trainable LoRA
    print("\n--- Loading Model ---")
    model, tokenizer = load_model(model_path, adapter_path, trainable=True)
    print(f"  Model loaded: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params")
    print(f"  Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f}M")

    # Load scenarios and reward scales
    print("\n--- Loading Data ---")
    with open("data/processed/scenarios/train.jsonl") as f:
        scenarios = [json.loads(line) for line in f if line.strip()]
    print(f"  Loaded {len(scenarios)} training scenarios")

    scales_file = Path("data/processed/reward_scales/dev_scales.json")
    with open(scales_file) as f:
        scales = json.load(f)
    reward_config = load_yaml("configs/reward.yaml")
    base_penalty = reward_config["base_penalty"]

    # Run RL training
    avg_reward, parse_rate = run_rl_training(
        model, tokenizer, scenarios, scales, base_penalty,
        num_steps=num_steps, batch_size=args.batch_size, learning_rate=args.lr,
    )

    # Save checkpoint
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"\n  Checkpoint saved to {output_dir}")

    # Summary
    print("\n=== RL Training Summary ===")
    print(f"  Average reward: {avg_reward:.4f}")
    print(f"  Parse rate: {parse_rate:.2f}")
    print(f"  Steps completed: {num_steps}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
