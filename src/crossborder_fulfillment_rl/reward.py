def compute_breach_penalty(base_penalty: float, priority_weight: float) -> float:
    return base_penalty * (1 + priority_weight)


def extract_efficiency_inputs(final_state: dict) -> dict[str, float]:
    metrics = final_state.get("metrics", {})
    return {
        "cost": float(metrics.get("fulfillment_cost", 0.0)),
        "compensation": float(metrics.get("compensation_cost", 0.0)),
        "inventory_penalty": float(metrics.get("inventory_penalty", 0.0)),
    }


def compute_service_score(service_penalty: float, scales: dict) -> float:
    service_loss = min(service_penalty / max(scales["service_scale"], 1e-6), 1.0)
    return round(1.0 - service_loss, 4)


def normalize_efficiency(cost: float, compensation: float, inventory_penalty: float, scales: dict) -> dict[str, float]:
    return {
        "cost": round(min(cost / max(scales["cost_scale"], 1e-6), 1.0), 4),
        "compensation": round(min(compensation / max(scales["compensation_scale"], 1e-6), 1.0), 4),
        "inventory": round(min(inventory_penalty / max(scales["inventory_scale"], 1e-6), 1.0), 4),
    }


def compute_service_penalty(orders: list[dict], base_penalty: float) -> float:
    penalty = 0.0
    for order in orders:
        if order.get("sla_breached"):
            penalty += compute_breach_penalty(base_penalty, order.get("priority_weight", 0.0))
    return round(penalty, 4)


def compute_plan_score(
    verifier_result: dict,
    final_state: dict,
    scales: dict,
    base_penalty: float,
    efficiency_weights: dict,
    service_tradeoff_weight: float,
    unresolved_tradeoff_weight: float,
) -> dict:
    feasibility_passed = (
        verifier_result["legality"]["passed"]
        and verifier_result["completion"]["passed"]
        and verifier_result["consequence_consistency"]["passed"]
        and verifier_result["business_quality"]["passed"]
    )
    if not feasibility_passed:
        return {
            "feasibility_passed": False,
            "service_penalty": None,
            "service_score": None,
            "efficiency": None,
            "efficiency_score": None,
            "final_score": -100.0,
            "ranking_key": None,
        }

    orders = list(final_state.get("orders", {}).values())
    service_penalty = compute_service_penalty(orders, base_penalty)
    service_score = compute_service_score(service_penalty, scales)
    efficiency_inputs = extract_efficiency_inputs(final_state)
    efficiency = normalize_efficiency(scales=scales, **efficiency_inputs)
    unresolved_count = sum(1 for order in orders if order.get("unresolved_service"))
    efficiency_loss = (
        (efficiency["cost"] * efficiency_weights["cost"])
        + (efficiency["compensation"] * efficiency_weights["compensation"])
        + (efficiency["inventory"] * efficiency_weights["inventory"])
    )
    efficiency_score = round(1.0 - efficiency_loss, 4)
    final_score = -(
        ((1.0 - service_score) * service_tradeoff_weight)
        + (unresolved_count * unresolved_tradeoff_weight)
        + (1.0 - efficiency_score)
    )
    return {
        "feasibility_passed": True,
        "service_penalty": service_penalty,
        "service_score": service_score,
        "efficiency": efficiency,
        "efficiency_score": efficiency_score,
        "final_score": round(final_score, 4),
        "ranking_key": {
            "service_score": service_score,
            "acknowledged_unfixable_count": unresolved_count,
            "efficiency_score": efficiency_score,
        },
    }


def compute_dev_scales_from_rollouts(rows: list[dict], base_penalty: float, efficiency_weights: dict) -> dict[str, float]:
    service_penalties = []
    costs = []
    compensations = []
    inventory_penalties = []
    for row in rows:
        order_count = max(len(row.get("final_state", {}).get("orders", {})), 1)
        service_penalties.append(
            sum(
                compute_breach_penalty(base_penalty, order.get("priority_weight", 0.0))
                for order in row.get("final_state", {}).get("orders", {}).values()
                if order.get("sla_breached")
            )
            + sum(1 for order in row.get("final_state", {}).get("orders", {}).values() if order.get("unresolved_service"))
        )
        metrics = row.get("final_state", {}).get("metrics", {})
        costs.append(float(metrics.get("fulfillment_cost", 0.0)))
        compensations.append(float(metrics.get("compensation_cost", 0.0)))
        inventory_penalties.append(float(metrics.get("inventory_penalty", 0.0)))
    total_weight = efficiency_weights["cost"] + efficiency_weights["compensation"] + efficiency_weights["inventory"]
    if abs(total_weight - 1.0) > 1e-6:
        raise ValueError("efficiency_weights_must_sum_to_one")
    if not rows:
        raise ValueError("dev_rollouts_required_for_scale_fit")
    return {
        "service_scale": max(max(service_penalties), base_penalty),
        "cost_scale": max(max(costs), 1.0),
        "compensation_scale": max(max(compensations), 1.0),
        "inventory_scale": max(max(inventory_penalties), 1.0),
        "base_penalty": base_penalty,
        "efficiency_weights": efficiency_weights,
        "service_tradeoff_weight": 4.0,
        "unresolved_tradeoff_weight": 24.0,
    }


def assert_scale_metadata_compatible(scales: dict, base_penalty: float, efficiency_weights: dict) -> None:
    if round(float(scales.get("base_penalty", -1.0)), 6) != round(float(base_penalty), 6):
        raise ValueError("reward_scale_base_penalty_mismatch")
    if scales.get("efficiency_weights") != efficiency_weights:
        raise ValueError("reward_scale_efficiency_weight_mismatch")
    if "service_tradeoff_weight" not in scales or "unresolved_tradeoff_weight" not in scales:
        raise ValueError("reward_scale_tradeoff_weight_missing")
