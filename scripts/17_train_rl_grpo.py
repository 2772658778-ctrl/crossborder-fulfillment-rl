"""RL training using REINFORCE with GRPO-style group advantage.

Implements the core GRPO algorithm:
1. Generate K rollouts per prompt
2. Compute rewards for each rollout
3. Compute advantages relative to group mean
4. Update policy using clipped surrogate objective

Usage:
    python scripts/17_train_rl_grpo.py [--smoke] [--steps N]
"""

import argparse
import json
import re
import sys
import os
from pathlib import Path
from copy import deepcopy

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, LoraConfig, get_peft_model

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
os.environ["PYTHONUNBUFFERED"] = "1"

from crossborder_fulfillment_rl.rl_reward import compute_score
from crossborder_fulfillment_rl.environment import FulfillmentEnv
from crossborder_fulfillment_rl.verifier import verify_episode
from crossborder_fulfillment_rl.reward import compute_plan_score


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
        lora_config = LoraConfig(
            r=16, lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)

    # Enable gradient checkpointing for memory efficiency
    if trainable:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()

    model.print_trainable_parameters()
    return model, tokenizer


def generate_rollouts(model, tokenizer, prompt: str, n: int = 4, max_new_tokens: int = 1024, temperature: float = 0.7) -> list[str]:
    """Generate N rollouts for a prompt in a single batched call.

    Uses num_return_sequences for efficient batched generation.
    """
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            num_return_sequences=n,
            pad_token_id=tokenizer.pad_token_id,
        )

    # Decode all sequences (skip the prompt tokens)
    prompt_len = inputs["input_ids"].shape[1]
    responses = []
    for i in range(outputs.shape[0]):
        response = tokenizer.decode(outputs[i][prompt_len:], skip_special_tokens=True)
        response = re.sub(r"<think>.*?</think>\s*", "", response, flags=re.DOTALL)
        responses.append(response.strip())
    return responses


def compute_reward_pure(response: str, scenario: dict, scales: dict, base_penalty: float) -> tuple[float, dict]:
    """Compute pure end-state reward (spec-compliant).

    Follows spec section 7.4: "Reward should be driven primarily by end-state business outcomes."
    No soft process penalties - only verifier + reward based on final state.

    Returns:
        (total_reward, reward_details) tuple
    """
    details = {"base_score": -100.0}

    # Parse actions from response
    match = re.search(r'\[.*\]', response, re.DOTALL)
    if not match:
        return -100.0, details

    try:
        actions = json.loads(match.group())
    except json.JSONDecodeError:
        return -100.0, details

    # Run environment
    state = scenario.get("state", {})
    max_actions = scenario.get("max_actions", 20)

    env = FulfillmentEnv(initial_state=deepcopy(state), max_actions=max_actions)
    env.reset()

    for action in actions:
        if not isinstance(action, dict) or "type" not in action:
            continue
        try:
            result = env.step(action)
            if result.get("done"):
                break
        except (KeyError, TypeError, ValueError):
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

    details["base_score"] = reward_breakdown["final_score"]
    return reward_breakdown["final_score"], details


def compute_reward_with_shaping(response: str, scenario: dict, scales: dict, base_penalty: float) -> tuple[float, dict]:
    """Compute reward with shaping components for intermediate signals.

    Note: This includes soft process penalties (parse_success, has_finalize, etc.)
    which may not comply with spec section 7.4. Use compute_reward_pure for spec-compliant training.

    Returns:
        (total_reward, shaping_details) tuple
    """
    shaping = {
        "parse_success": 0.0,
        "has_finalize": 0.0,
        "terminal_disposition": 0.0,
        "no_sla_breach": 0.0,
        "base_score": -100.0,
    }

    # Parse actions from response
    match = re.search(r'\[.*\]', response, re.DOTALL)
    if not match:
        return -100.0, shaping  # Unparseable

    try:
        actions = json.loads(match.group())
    except json.JSONDecodeError:
        return -100.0, shaping

    # Shaping 1: Parse success
    shaping["parse_success"] = 10.0

    # Shaping 2: Has finalize_plan
    if any(isinstance(a, dict) and a.get("type") == "finalize_plan" for a in actions):
        shaping["has_finalize"] = 20.0

    # Run environment
    state = scenario.get("state", {})
    max_actions = scenario.get("max_actions", 20)

    env = FulfillmentEnv(initial_state=deepcopy(state), max_actions=max_actions)
    env.reset()

    for action in actions:
        if not isinstance(action, dict) or "type" not in action:
            continue
        try:
            result = env.step(action)
            if result.get("done"):
                break
        except (KeyError, TypeError, ValueError):
            continue

    # Ensure episode is closed
    if not env.state.get("episode_closed"):
        env.step({"type": "finalize_plan"})

    # Shaping 3: Terminal disposition count
    orders = env.state.get("orders", {})
    terminal_count = sum(1 for o in orders.values() if o.get("terminal_disposition"))
    total_orders = len(orders)
    if total_orders > 0:
        shaping["terminal_disposition"] = 30.0 * (terminal_count / total_orders)

    # Shaping 4: No SLA breach bonus
    sla_breached = sum(1 for o in orders.values() if o.get("sla_breached"))
    if sla_breached == 0 and total_orders > 0:
        shaping["no_sla_breach"] = 40.0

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

    shaping["base_score"] = reward_breakdown["final_score"]

    # Total reward = base score + shaping bonuses
    # For infeasible episodes, only apply parse/terminal shaping (not full -100)
    if reward_breakdown["final_score"] <= -100.0:
        # Infeasible: give partial credit for parse + terminal
        total = shaping["parse_success"] + shaping["has_finalize"] + shaping["terminal_disposition"]
    else:
        # Feasible: add shaping to base score
        total = reward_breakdown["final_score"] + shaping["no_sla_breach"]

    return total, shaping


def compute_log_prob(model, tokenizer, prompt: str, response: str, no_grad: bool = False) -> torch.Tensor:
    """Compute log probability of response given prompt."""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full_text = text + response

    inputs = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=4096)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    prompt_inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=4096)
    prompt_len = prompt_inputs["input_ids"].shape[1]

    ctx = torch.no_grad() if no_grad else torch.enable_grad()
    with ctx:
        outputs = model(**inputs)
        logits = outputs.logits

    # Shift for causal LM
    shift_logits = logits[:, :-1, :]
    shift_labels = inputs["input_ids"][:, 1:]

    # Only compute loss on response tokens
    response_logits = shift_logits[:, prompt_len - 1:]
    response_labels = shift_labels[:, prompt_len - 1:]

    log_probs = F.log_softmax(response_logits, dim=-1)
    token_log_probs = log_probs.gather(2, response_labels.unsqueeze(2)).squeeze(2)

    # Mask padding
    mask = (response_labels != tokenizer.pad_token_id).float()
    total_log_prob = (token_log_probs * mask).sum()

    return total_log_prob


class RewardBaseline:
    """Running baseline for advantage estimation."""
    def __init__(self, window_size: int = 50):
        self.window_size = window_size
        self.rewards = []

    def update(self, reward: float):
        self.rewards.append(reward)
        if len(self.rewards) > self.window_size:
            self.rewards.pop(0)

    def get_baseline(self) -> float:
        if not self.rewards:
            return -100.0
        return sum(self.rewards) / len(self.rewards)


def grpo_step(model, ref_model, tokenizer, prompts: list[str], scenarios: list[dict],
              scales: dict, base_penalty: float, rollout_k: int = 4,
              clip_epsilon: float = 0.2, kl_coef: float = 0.05,
              baseline: RewardBaseline = None, reward_fn=None) -> dict:
    """One GRPO step with DAPO filtering.

    DAPO: Filter out prompts where all rollouts have same outcome.
    Only train on prompts with mixed success/failure.
    """
    if reward_fn is None:
        reward_fn = compute_reward_with_shaping
    model.train()
    all_loss = []
    all_rewards = []
    all_advantages = []
    all_kl = []
    all_shaping = []

    total_prompts = 0
    filtered_prompts = 0
    effective_prompts = 0

    for prompt_idx, (prompt, scenario) in enumerate(zip(prompts, scenarios)):
        total_prompts += 1

        # Generate K rollouts in ONE batched call
        responses = generate_rollouts(model, tokenizer, prompt, n=rollout_k)
        rewards = []
        shaping_details = []
        for r in responses:
            reward, shaping = reward_fn(r, scenario, scales, base_penalty)
            rewards.append(reward)
            shaping_details.append(shaping)
            all_shaping.append(shaping)

        all_rewards.extend(rewards)

        # DAPO FILTER: Check if this prompt has mixed outcomes
        # Use base_score from shaping to determine feasibility (not shaped score)
        base_scores = [s.get("base_score", -100) for s in shaping_details]
        feasible_count = sum(1 for s in base_scores if s > -100)
        infeasible_count = sum(1 for s in base_scores if s <= -100)

        if feasible_count == 0 or infeasible_count == 0:
            # All same outcome → skip this prompt (DAPO filtering)
            filtered_prompts += 1
            # Still update baseline
            for r in rewards:
                baseline.update(r)
            continue

        effective_prompts += 1

        # Compute advantages using global baseline
        baseline_reward = baseline.get_baseline()
        advantages = [r - baseline_reward for r in rewards]
        all_advantages.extend(advantages)

        # Update baseline
        for r in rewards:
            baseline.update(r)

        # Debug
        print(f"  Prompt {prompt_idx}: rewards={[f'{r:.1f}' for r in rewards]}, "
              f"baseline={baseline_reward:.1f}, "
              f"advantages={[f'{a:.1f}' for a in advantages]}, "
              f"feasible={feasible_count}/{rollout_k}")

        # Compute loss for each rollout
        for response, advantage in zip(responses, advantages):
            log_prob = compute_log_prob(model, tokenizer, prompt, response, no_grad=False)
            ref_log_prob = compute_log_prob(ref_model, tokenizer, prompt, response, no_grad=True)

            kl = log_prob - ref_log_prob.detach()
            all_kl.append(kl.item())

            ratio = torch.exp(log_prob - ref_log_prob.detach())
            clipped_ratio = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon)
            advantage_tensor = torch.tensor(advantage, dtype=torch.float32, device=log_prob.device)
            loss = -torch.min(ratio * advantage_tensor, clipped_ratio * advantage_tensor) + kl_coef * kl

            all_loss.append(loss)

    # DAPO stats
    print(f"  DAPO: {total_prompts} total, {filtered_prompts} filtered, {effective_prompts} effective")

    if not all_loss:
        return {"loss": 0.0, "mean_reward": -100.0, "mean_advantage": 0.0, "mean_kl": 0.0,
                "dapo_stats": {"total": total_prompts, "filtered": filtered_prompts, "effective": effective_prompts},
                "shaping": all_shaping}

    total_loss = torch.stack(all_loss).mean()
    total_loss.backward()

    # Aggregate shaping stats
    avg_shaping = {}
    if all_shaping:
        for key in all_shaping[0]:
            avg_shaping[key] = sum(s[key] for s in all_shaping) / len(all_shaping)

    return {
        "loss": total_loss.item(),
        "mean_reward": sum(all_rewards) / len(all_rewards),
        "mean_advantage": sum(all_advantages) / len(all_advantages),
        "mean_kl": sum(all_kl) / len(all_kl),
        "dapo_stats": {"total": total_prompts, "filtered": filtered_prompts, "effective": effective_prompts},
        "shaping": avg_shaping,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Quick smoke test (3 steps)")
    parser.add_argument("--steps", type=int, default=50, help="Number of training steps")
    parser.add_argument("--model-path", default="models/Qwen3-1.7B-Instruct")
    parser.add_argument("--sft-adapter", default="outputs/checkpoints/sft-1.7b")
    parser.add_argument("--output-dir", default="outputs/checkpoints/rl-1.7b-grpo")
    parser.add_argument("--batch-size", type=int, default=2, help="Prompts per step")
    parser.add_argument("--rollout-k", type=int, default=4, help="Rollouts per prompt (DAPO needs >=4)")
    parser.add_argument("--lr", type=float, default=1e-6, help="Learning rate")
    parser.add_argument("--clip-epsilon", type=float, default=0.2, help="PPO clip epsilon")
    parser.add_argument("--kl-coef", type=float, default=0.05, help="KL penalty coefficient")
    parser.add_argument("--max-kl", type=float, default=5.0, help="Max KL divergence before early stop")
    parser.add_argument("--pure-reward", action="store_true", help="Use pure end-state reward (spec-compliant)")
    args = parser.parse_args()

    if args.smoke:
        args.steps = 3

    # Select reward function
    reward_fn = compute_reward_pure if args.pure_reward else compute_reward_with_shaping
    reward_type = "pure (spec-compliant)" if args.pure_reward else "shaped"

    print(f"=== RL Training (GRPO-style REINFORCE) ===")
    print(f"Model: {args.model_path}")
    print(f"SFT Adapter: {args.sft_adapter}")
    print(f"Steps: {args.steps}")
    print(f"Batch size: {args.batch_size}")
    print(f"Rollout K: {args.rollout_k}")
    print(f"Clip epsilon: {args.clip_epsilon}")
    print(f"KL coefficient: {args.kl_coef}")
    print(f"Reward type: {reward_type}")

    # Load models
    print("\nLoading policy model...")
    model, tokenizer = load_model(args.model_path, args.sft_adapter, trainable=True)

    print("Loading reference model...")
    ref_model, _ = load_model(args.model_path, args.sft_adapter, trainable=False)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False

    # Load scenarios
    print("Loading scenarios...")
    import random
    scenarios = [json.loads(l) for l in open("data/processed/scenarios/train.jsonl") if l.strip()]
    print(f"  Loaded {len(scenarios)} training scenarios")

    # Load reward scales
    scales = json.loads(Path("data/processed/reward_scales/dev_scales.json").read_text())
    base_penalty = 10.0

    # Setup optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps)

    # Training loop
    print("\n--- Training ---")
    rng = random.Random(42)
    baseline = RewardBaseline(window_size=100)

    for step in range(args.steps):
        # Sample batch of scenarios
        batch_scenarios = rng.sample(scenarios, args.batch_size)

        # Build prompts
        from crossborder_fulfillment_rl.sft_dataset import _format_scenario_context, _build_prompt
        prompts = []
        for scenario in batch_scenarios:
            context = _format_scenario_context(scenario)
            prompts.append(_build_prompt(context))

        # Zero gradients
        optimizer.zero_grad()

        # GRPO step
        metrics = grpo_step(
            model, ref_model, tokenizer,
            prompts, batch_scenarios,
            scales, base_penalty,
            rollout_k=args.rollout_k,
            clip_epsilon=args.clip_epsilon,
            kl_coef=args.kl_coef,
            baseline=baseline,
            reward_fn=reward_fn,
        )

        # Update weights
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        # Log
        dapo = metrics.get('dapo_stats', {})
        shaping = metrics.get('shaping', {})
        print(f"Step {step+1}/{args.steps}: "
              f"loss={metrics['loss']:.4f} "
              f"reward={metrics['mean_reward']:.2f} "
              f"advantage={metrics['mean_advantage']:.4f} "
              f"kl={metrics['mean_kl']:.4f} "
              f"dapo={dapo.get('effective',0)}/{dapo.get('total',0)}")
        if shaping and isinstance(shaping, dict):
            print(f"  Shaping: {', '.join(f'{k}={v:.1f}' for k, v in shaping.items())}")

        # Early stop if KL diverges too much
        if abs(metrics['mean_kl']) > args.max_kl:
            print(f"\n⚠️  KL divergence ({abs(metrics['mean_kl']):.2f}) exceeded max ({args.max_kl}). Stopping early.")
            break

    # Save
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"\nCheckpoint saved to {output_dir}")

    print("\n=== Done ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
