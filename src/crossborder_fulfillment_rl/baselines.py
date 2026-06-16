from crossborder_fulfillment_rl.environment import FulfillmentEnv
from crossborder_fulfillment_rl.reward import assert_scale_metadata_compatible, compute_plan_score
from crossborder_fulfillment_rl.tools import estimate_plan_impact
from crossborder_fulfillment_rl.verifier import verify_episode


def _finalize_rollout(
    episode: dict,
    env: FulfillmentEnv,
    scales: dict,
    base_penalty: float,
    efficiency_weights: dict,
    service_tradeoff_weight: float,
) -> dict:
    finalize_result = env.step({"type": "finalize_plan"})
    if not finalize_result["accepted"]:
        raise RuntimeError(f"baseline_finalize_failed:{finalize_result['error']}")
    assert_scale_metadata_compatible(scales, base_penalty=base_penalty, efficiency_weights=efficiency_weights)
    verifier_result = verify_episode(
        initial_state=episode["state"],
        trace=list(env.state["trace"]),
        final_state=env.state,
        max_actions=episode["max_actions"],
    )
    reward_breakdown = compute_plan_score(
        verifier_result=verifier_result,
        final_state=env.state,
        scales=scales,
        base_penalty=base_penalty,
        efficiency_weights=efficiency_weights,
        service_tradeoff_weight=service_tradeoff_weight,
        unresolved_tradeoff_weight=scales["unresolved_tradeoff_weight"],
    )
    return {
        "scenario_id": episode["scenario_id"],
        "bucket": episode.get("family") or "unknown",
        "initial_state": episode["state"],
        "max_actions": episode["max_actions"],
        "prompt": episode.get("prompt", ""),
        "base_penalty": base_penalty,
        "trace": list(env.state["trace"]),
        "final_state": env.state,
        "verifier_result": verifier_result,
        "reward_breakdown": reward_breakdown,
        "final_score": reward_breakdown["final_score"],
    }


def _choose_myopic_candidates(env: FulfillmentEnv, order_id: str) -> list[dict]:
    candidates = estimate_plan_impact(env.state, order_id)
    reroutes = candidates.get("reroute_shipment", [])
    actions = []
    if reroutes:
        best_lane = min(reroutes, key=lambda row: (row["base_cost"], row["transit_days"]))
        actions.append({"type": "reroute_shipment", "order_id": order_id, "lane_id": best_lane["lane_id"]})
    reallocations = candidates.get("reallocate_inventory", [])
    if reallocations:
        best_warehouse = max(reallocations, key=lambda row: row["available_units"])
        actions.append({"type": "reallocate_inventory", "order_id": order_id, "warehouse_id": best_warehouse["warehouse_id"]})
    actions.extend(
        [
            {"type": "delay_promise", "order_id": order_id, "delay_tier": "+1 day"},
            {"type": "offer_compensation", "order_id": order_id, "compensation_tier": "coupon"},
            {"type": "offer_compensation", "order_id": order_id, "compensation_tier": "none"},
        ]
    )
    return actions


def _choose_priority_candidates(env: FulfillmentEnv, order: dict) -> list[dict]:
    candidates = estimate_plan_impact(env.state, order["order_id"])
    actions = []
    if order["priority_weight"] >= 0.5:
        reroutes = candidates.get("reroute_shipment", [])
        if reroutes:
            best_lane = min(reroutes, key=lambda row: row["transit_days"])
            actions.append({"type": "reroute_shipment", "order_id": order["order_id"], "lane_id": best_lane["lane_id"]})
        reallocations = candidates.get("reallocate_inventory", [])
        if reallocations:
            best_warehouse = max(reallocations, key=lambda row: row["available_units"])
            actions.append({"type": "reallocate_inventory", "order_id": order["order_id"], "warehouse_id": best_warehouse["warehouse_id"]})
        actions.extend(
            [
                {"type": "offer_compensation", "order_id": order["order_id"], "compensation_tier": "free_shipping"},
                {"type": "delay_promise", "order_id": order["order_id"], "delay_tier": "+1 day"},
                {"type": "offer_compensation", "order_id": order["order_id"], "compensation_tier": "none"},
            ]
        )
    else:
        reroutes = candidates.get("reroute_shipment", [])
        if reroutes:
            best_lane = min(reroutes, key=lambda row: (row["base_cost"], row["transit_days"]))
            actions.append({"type": "reroute_shipment", "order_id": order["order_id"], "lane_id": best_lane["lane_id"]})
        actions.extend(
            [
                {"type": "offer_compensation", "order_id": order["order_id"], "compensation_tier": "coupon"},
                {"type": "delay_promise", "order_id": order["order_id"], "delay_tier": "+1 day"},
                {"type": "offer_compensation", "order_id": order["order_id"], "compensation_tier": "none"},
            ]
        )
    return actions


def _execute_first_accepted(env: FulfillmentEnv, actions: list[dict]) -> dict:
    last_result = None
    for action in actions:
        result = env.step(action)
        if result["accepted"]:
            return result
        last_result = result
    if last_result is None:
        raise RuntimeError("baseline_candidate_list_empty")
    return last_result


def _has_action_budget(env: FulfillmentEnv) -> bool:
    """Check if environment still has action budget remaining."""
    return env.action_count < env.max_actions


def run_myopic_baseline(
    episode: dict,
    scales: dict,
    base_penalty: float,
    efficiency_weights: dict,
    service_tradeoff_weight: float,
) -> dict:
    env = FulfillmentEnv(initial_state=episode["state"], max_actions=episode["max_actions"])
    env.reset()
    for order in episode["orders"]:
        if not _has_action_budget(env):
            break
        result = _execute_first_accepted(env, _choose_myopic_candidates(env, order["order_id"]))
        if not result["accepted"]:
            # If rejected due to budget, stop processing remaining orders
            if result.get("error") == "action_budget_exceeded":
                break
            raise RuntimeError(f"myopic_no_valid_fallback:{result['error']}")
    return _finalize_rollout(episode, env, scales, base_penalty, efficiency_weights, service_tradeoff_weight)


def run_priority_aware_baseline(
    episode: dict,
    scales: dict,
    base_penalty: float,
    efficiency_weights: dict,
    service_tradeoff_weight: float,
) -> dict:
    env = FulfillmentEnv(initial_state=episode["state"], max_actions=episode["max_actions"])
    env.reset()
    for order in sorted(episode["orders"], key=lambda row: row["priority_weight"], reverse=True):
        if not _has_action_budget(env):
            break
        result = _execute_first_accepted(env, _choose_priority_candidates(env, order))
        if not result["accepted"]:
            # If rejected due to budget, stop processing remaining orders
            if result.get("error") == "action_budget_exceeded":
                break
            raise RuntimeError(f"priority_aware_no_valid_fallback:{result['error']}")
    return _finalize_rollout(episode, env, scales, base_penalty, efficiency_weights, service_tradeoff_weight)
