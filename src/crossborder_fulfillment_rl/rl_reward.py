import json

from crossborder_fulfillment_rl.environment import FulfillmentEnv
from crossborder_fulfillment_rl.reward import compute_plan_score
from crossborder_fulfillment_rl.verifier import verify_episode


def compute_score(data_source: str = None, solution_str: str = None, ground_truth: dict = None, extra_info: dict = None, **kwargs) -> float:
    """Compute reward for verl GRPO training.

    Called by verl's NaiveRewardManager with:
    - data_source: bucket name
    - solution_str: model's generated response text
    - ground_truth: dict with initial_state, final_state, trace, reward_scales, base_penalty, max_actions
    - extra_info: additional info

    Returns: float reward score
    """
    if ground_truth is None:
        # Fallback for direct calls (not through verl)
        ground_truth = kwargs

    # Parse ground_truth
    initial_state = ground_truth["initial_state"] if isinstance(ground_truth["initial_state"], dict) else json.loads(ground_truth["initial_state"])
    scales = ground_truth["reward_scales"] if isinstance(ground_truth["reward_scales"], dict) else json.loads(ground_truth["reward_scales"])
    base_penalty = ground_truth["base_penalty"]
    max_actions = ground_truth["max_actions"]

    # Parse the model's response to get actions
    actions = _parse_response(solution_str, max_actions)

    # Replay actions in the environment
    env = FulfillmentEnv(initial_state=json.loads(json.dumps(initial_state)), max_actions=max_actions)
    env.reset()

    trace = []
    for action in (actions or []):
        try:
            result = env.step(action)
            trace.append(action)
            if not result["accepted"]:
                break
        except (KeyError, TypeError, ValueError):
            break

    # Add finalize_plan if not present
    if not trace or trace[-1].get("type") != "finalize_plan":
        trace.append({"type": "finalize_plan"})

    final_state = env.state

    # Verify and compute reward
    verifier_result = verify_episode(
        initial_state=initial_state,
        trace=trace,
        final_state=final_state,
        max_actions=max_actions,
    )
    reward_breakdown = compute_plan_score(
        verifier_result=verifier_result,
        final_state=final_state,
        scales=scales,
        base_penalty=base_penalty,
        efficiency_weights=scales["efficiency_weights"],
        service_tradeoff_weight=scales["service_tradeoff_weight"],
        unresolved_tradeoff_weight=scales["unresolved_tradeoff_weight"],
    )
    return float(reward_breakdown["final_score"])


def _parse_response(response: str, max_actions: int = 20) -> list:
    """Parse model response to extract actions."""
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
