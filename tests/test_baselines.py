from crossborder_fulfillment_rl.baselines import run_myopic_baseline, run_priority_aware_baseline
from crossborder_fulfillment_rl.evaluation import bucket_scenario, summarize_episode_scores


def _episode() -> dict:
    return {
        "scenario_id": "s-1",
        "family": "inventory_stress",
        "event_kinds": ["warehouse_stockout_risk", "customs_inspection_spike"],
        "max_actions": 12,
        "state": {
            "orders": {
                "O-1": {
                    "sku_id": "SKU-1",
                    "destination": "COUNTRY-01",
                    "assigned_warehouse": "WH-001",
                    "assigned_lane": "L-1",
                    "split_allowed": True,
                    "priority_weight": 0.2,
                    "terminal_disposition": None,
                    "sla_breached": False,
                },
                "O-2": {
                    "sku_id": "SKU-2",
                    "destination": "COUNTRY-01",
                    "assigned_warehouse": "WH-001",
                    "assigned_lane": "L-1",
                    "split_allowed": True,
                    "priority_weight": 0.8,
                    "terminal_disposition": None,
                    "sla_breached": False,
                },
            },
            "inventory": {"WH-001": {"SKU-1": 3, "SKU-2": 3}, "WH-002": {"SKU-1": 4, "SKU-2": 4}},
            "inventory_health": {"WH-001": {"SKU-1": {"safety_stock": 1}, "SKU-2": {"safety_stock": 1}}, "WH-002": {"SKU-1": {"safety_stock": 1}, "SKU-2": {"safety_stock": 1}}},
            "lanes": {"L-1": {"destination": "COUNTRY-01", "capacity": 4, "base_cost": 5, "transit_days": 4}},
            "customs": {"COUNTRY-01": {"inspection_risk": 0.2, "avg_clearance_delay_days": 1}},
            "budget": {"compensation_remaining": 100.0, "expedite_remaining": 50.0},
            "metrics": {"fulfillment_cost": 0.0, "compensation_cost": 0.0, "inventory_penalty": 0.0, "invalid_action_count": 0},
            "trace": [],
            "episode_closed": False,
        },
        "orders": [{"order_id": "O-1", "priority_weight": 0.2}, {"order_id": "O-2", "priority_weight": 0.8}],
    }


def test_run_myopic_baseline_returns_full_trace_and_reward_outputs():
    scales = {
        "service_scale": 40.0,
        "cost_scale": 20.0,
        "compensation_scale": 20.0,
        "inventory_scale": 5.0,
        "base_penalty": 10.0,
        "efficiency_weights": {"cost": 0.45, "compensation": 0.20, "inventory": 0.35},
        "service_tradeoff_weight": 4.0,
        "unresolved_tradeoff_weight": 24.0,
    }
    result = run_myopic_baseline(
        _episode(),
        scales=scales,
        base_penalty=10.0,
        efficiency_weights=scales["efficiency_weights"],
        service_tradeoff_weight=4.0,
    )
    assert result["trace"][-1]["type"] == "finalize_plan"
    assert result["scenario_id"] == "s-1"
    assert "final_state" in result
    assert "final_score" in result
    assert "verifier_result" in result
    assert result["verifier_result"]["completion"]["passed"] is True
    assert result["trace"][0]["type"] in {"reroute_shipment", "reallocate_inventory", "delay_promise"}


def test_run_priority_aware_baseline_generates_decision_for_each_order():
    scales = {
        "service_scale": 40.0,
        "cost_scale": 20.0,
        "compensation_scale": 20.0,
        "inventory_scale": 5.0,
        "base_penalty": 10.0,
        "efficiency_weights": {"cost": 0.45, "compensation": 0.20, "inventory": 0.35},
        "service_tradeoff_weight": 4.0,
        "unresolved_tradeoff_weight": 24.0,
    }
    result = run_priority_aware_baseline(
        _episode(),
        scales=scales,
        base_penalty=10.0,
        efficiency_weights=scales["efficiency_weights"],
        service_tradeoff_weight=4.0,
    )
    touched = [step["order_id"] for step in result["trace"] if step["type"] != "finalize_plan"]
    assert set(touched) == {"O-1", "O-2"}
    assert result["reward_breakdown"]["final_score"] == result["final_score"]
    assert any(step["type"] in {"reroute_shipment", "reallocate_inventory"} for step in result["trace"] if step["type"] != "finalize_plan")


def test_baseline_falls_back_instead_of_crashing_on_resource_rejection():
    episode = _episode()
    episode["state"]["lanes"]["L-1"]["capacity"] = 0
    episode["state"]["inventory"]["WH-001"]["SKU-1"] = 0
    episode["state"]["inventory"]["WH-001"]["SKU-2"] = 0
    episode["state"]["inventory"]["WH-002"]["SKU-1"] = 0
    episode["state"]["inventory"]["WH-002"]["SKU-2"] = 0
    scales = {
        "service_scale": 40.0,
        "cost_scale": 20.0,
        "compensation_scale": 20.0,
        "inventory_scale": 5.0,
        "base_penalty": 10.0,
        "efficiency_weights": {"cost": 0.45, "compensation": 0.20, "inventory": 0.35},
        "service_tradeoff_weight": 4.0,
        "unresolved_tradeoff_weight": 24.0,
    }
    result = run_myopic_baseline(
        episode,
        scales=scales,
        base_penalty=10.0,
        efficiency_weights=scales["efficiency_weights"],
        service_tradeoff_weight=4.0,
    )
    assert result["trace"][-1]["type"] == "finalize_plan"
    assert any(step["type"] in {"delay_promise", "offer_compensation"} for step in result["trace"] if step["type"] != "finalize_plan")


def test_baseline_handles_max_actions_less_than_orders():
    """Regression test: baseline should not crash when max_actions < order count.

    This scenario mirrors the real data where 25% of train scenarios have
    max_actions < orders (e.g., max_actions=12, orders=20).
    """
    episode = _episode()
    # Add more orders but keep max_actions small
    episode["max_actions"] = 1  # Only 1 action allowed
    episode["orders"] = [
        {"order_id": "O-1", "priority_weight": 0.8},
        {"order_id": "O-2", "priority_weight": 0.2},
        {"order_id": "O-3", "priority_weight": 0.5},
    ]
    episode["state"]["orders"]["O-3"] = {
        "sku_id": "SKU-1",
        "destination": "COUNTRY-01",
        "assigned_warehouse": "WH-001",
        "assigned_lane": "L-1",
        "split_allowed": True,
        "priority_weight": 0.5,
        "terminal_disposition": None,
        "sla_breached": False,
    }
    scales = {
        "service_scale": 40.0,
        "cost_scale": 20.0,
        "compensation_scale": 20.0,
        "inventory_scale": 5.0,
        "base_penalty": 10.0,
        "efficiency_weights": {"cost": 0.45, "compensation": 0.20, "inventory": 0.35},
        "service_tradeoff_weight": 4.0,
        "unresolved_tradeoff_weight": 24.0,
    }
    # Should not crash even with max_actions=1 and 3 orders
    result = run_myopic_baseline(
        episode,
        scales=scales,
        base_penalty=10.0,
        efficiency_weights=scales["efficiency_weights"],
        service_tradeoff_weight=4.0,
    )
    assert result["trace"][-1]["type"] == "finalize_plan"
    # Only 1 action + finalize = 2 trace entries
    assert len(result["trace"]) == 2
    # Should have processed only 1 order
    action_trace = [s for s in result["trace"] if s["type"] != "finalize_plan"]
    assert len(action_trace) == 1


def test_priority_baseline_handles_max_actions_less_than_orders():
    """Regression test: priority-aware baseline should not crash when max_actions < order count."""
    episode = _episode()
    episode["max_actions"] = 1
    episode["orders"] = [
        {"order_id": "O-1", "priority_weight": 0.8},
        {"order_id": "O-2", "priority_weight": 0.2},
    ]
    scales = {
        "service_scale": 40.0,
        "cost_scale": 20.0,
        "compensation_scale": 20.0,
        "inventory_scale": 5.0,
        "base_penalty": 10.0,
        "efficiency_weights": {"cost": 0.45, "compensation": 0.20, "inventory": 0.35},
        "service_tradeoff_weight": 4.0,
        "unresolved_tradeoff_weight": 24.0,
    }
    # Should not crash even with max_actions=1 and 2 orders
    result = run_priority_aware_baseline(
        episode,
        scales=scales,
        base_penalty=10.0,
        efficiency_weights=scales["efficiency_weights"],
        service_tradeoff_weight=4.0,
    )
    assert result["trace"][-1]["type"] == "finalize_plan"
    # Only 1 action + finalize = 2 trace entries
    assert len(result["trace"]) == 2
    # Should process high-priority order first
    action_trace = [s for s in result["trace"] if s["type"] != "finalize_plan"]
    assert action_trace[0]["order_id"] == "O-1"  # Higher priority
