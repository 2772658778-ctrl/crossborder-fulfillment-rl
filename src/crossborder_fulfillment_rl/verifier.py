from copy import deepcopy
from math import isclose

from crossborder_fulfillment_rl.environment import FulfillmentEnv


def verify_episode(initial_state: dict, trace: list[dict], final_state: dict, max_actions: int) -> dict:
    legality = _verify_legality(trace, final_state, max_actions)
    completion = _verify_completion(trace, final_state)
    consistency = _verify_consequence_consistency(initial_state, trace, final_state, max_actions)
    business = _verify_business_quality(final_state)
    return {
        "legality": legality,
        "completion": completion,
        "consequence_consistency": consistency,
        "business_quality": business,
    }


def _verify_legality(trace: list[dict], final_state: dict, max_actions: int) -> dict:
    failure_reasons = []
    for warehouse in final_state.get("inventory", {}).values():
        for units in warehouse.values():
            if units < 0:
                failure_reasons.append("negative_inventory")
    for lane in final_state.get("lanes", {}).values():
        if lane.get("capacity", 0) < 0:
            failure_reasons.append("negative_lane_capacity")
    if final_state.get("budget", {}).get("compensation_remaining", 0.0) < 0:
        failure_reasons.append("budget_overflow")
    # Count only non-finalize actions toward budget (finalize_plan is exempt in env)
    non_finalize_count = sum(1 for step in trace if step["type"] != "finalize_plan")
    if non_finalize_count > max_actions:
        failure_reasons.append("action_budget_exceeded")
    if sum(1 for step in trace if step["type"] == "finalize_plan") > 1:
        failure_reasons.append("duplicate_finalize")
    return {"passed": not failure_reasons, "failure_reasons": sorted(set(failure_reasons))}


def _verify_completion(trace: list[dict], final_state: dict) -> dict:
    missing = [
        order_id
        for order_id, payload in final_state.get("orders", {}).items()
        if not payload.get("terminal_disposition")
    ]
    failure_reasons = []
    if not trace or trace[-1]["type"] != "finalize_plan" or not final_state.get("episode_closed"):
        failure_reasons.append("missing_finalize_plan")
    if missing:
        failure_reasons.append("missing_terminal_disposition")
    return {"passed": not missing and not failure_reasons, "missing_order_ids": missing, "failure_reasons": failure_reasons}


def _verify_consequence_consistency(initial_state: dict, trace: list[dict], final_state: dict, max_actions: int) -> dict:
    replay_env = FulfillmentEnv(initial_state=deepcopy(initial_state), max_actions=max_actions)
    replay_env.reset()
    failure_reasons = []
    for step in trace:
        result = replay_env.step(step)
        if not result["accepted"] and step["type"] != "finalize_plan":
            failure_reasons.append(f"rejected_action:{result['error']}")
            break
    comparable_replay = deepcopy(replay_env.state)
    comparable_final = deepcopy(final_state)
    if not _states_match(comparable_replay, comparable_final):
        failure_reasons.append("trace_replay_mismatch")
    return {"passed": not failure_reasons, "failure_reasons": failure_reasons}


def _states_match(left: object, right: object) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            return False
        return all(_states_match(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return False
        return all(_states_match(left[index], right[index]) for index in range(len(left)))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return isclose(float(left), float(right), rel_tol=1e-6, abs_tol=1e-6)
    return left == right


def _verify_business_quality(final_state: dict) -> dict:
    sla_breach_count = sum(1 for order in final_state.get("orders", {}).values() if order.get("sla_breached"))
    unresolved_count = sum(1 for order in final_state.get("orders", {}).values() if order.get("unresolved_service"))
    compensation_cost = final_state.get("metrics", {}).get("compensation_cost", 0.0)
    inventory_penalty = final_state.get("metrics", {}).get("inventory_penalty", 0.0)
    failure_reasons = [] if final_state.get("episode_closed") is True else ["episode_not_closed"]
    from crossborder_fulfillment_rl.tools import estimate_plan_impact
    for order_id, order in final_state.get("orders", {}).items():
        if order.get("terminal_disposition") != "acknowledged_unfixable":
            continue
        candidates = estimate_plan_impact(final_state, order_id)
        still_recoverable = any(
            candidates.get(action_type)
            for action_type in ["reroute_shipment", "reallocate_inventory", "split_order"]
        )
        if still_recoverable:
            failure_reasons.append(f"unjustified_acknowledged_unfixable:{order_id}")
    passed = not failure_reasons
    return {
        "passed": passed,
        "failure_reasons": failure_reasons,
        "sla_breach_count": sla_breach_count,
        "acknowledged_unfixable_count": unresolved_count,
        "compensation_cost": compensation_cost,
        "inventory_penalty": inventory_penalty,
    }
