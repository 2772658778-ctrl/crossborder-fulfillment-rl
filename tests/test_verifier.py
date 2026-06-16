from copy import deepcopy

from crossborder_fulfillment_rl.verifier import verify_episode


def _initial_state() -> dict:
    return {
        "orders": {
            "O-1": {
                "sku_id": "SKU-1",
                "destination": "COUNTRY-01",
                "assigned_warehouse": "WH-001",
                "assigned_lane": "L-1",
                "split_allowed": True,
                "priority_weight": 0.8,
                "terminal_disposition": None,
                "sla_breached": False,
            }
        },
        "inventory": {"WH-001": {"SKU-1": 1}, "WH-002": {"SKU-1": 6}},
        "inventory_health": {"WH-001": {"SKU-1": {"safety_stock": 1}}, "WH-002": {"SKU-1": {"safety_stock": 2}}},
        "lanes": {
            "L-1": {"destination": "COUNTRY-01", "capacity": 4, "base_cost": 5, "transit_days": 4},
            "L-2": {"destination": "COUNTRY-01", "capacity": 3, "base_cost": 7, "transit_days": 6},
        },
        "customs": {"COUNTRY-01": {"inspection_risk": 0.2, "avg_clearance_delay_days": 1}},
        "budget": {"compensation_remaining": 100.0, "expedite_remaining": 50.0},
        "metrics": {"fulfillment_cost": 0.0, "compensation_cost": 0.0, "inventory_penalty": 0.0, "invalid_action_count": 0},
        "trace": [],
        "episode_closed": False,
    }


def test_verify_episode_rejects_negative_inventory():
    final_state = deepcopy(_initial_state())
    final_state["inventory"]["WH-002"]["SKU-1"] = -1
    final_state["episode_closed"] = True
    final_state["orders"]["O-1"]["terminal_disposition"] = "replanned"
    result = verify_episode(initial_state=_initial_state(), trace=[], final_state=final_state, max_actions=12)
    assert result["legality"]["passed"] is False
    assert "negative_inventory" in result["legality"]["failure_reasons"]


def test_verify_episode_requires_terminal_disposition_for_all_orders():
    final_state = deepcopy(_initial_state())
    final_state["episode_closed"] = True
    result = verify_episode(initial_state=_initial_state(), trace=[], final_state=final_state, max_actions=12)
    assert result["completion"]["passed"] is False
    assert result["completion"]["missing_order_ids"] == ["O-1"]


def test_verify_episode_checks_trace_consistency_via_replay():
    final_state = deepcopy(_initial_state())
    final_state["orders"]["O-1"]["assigned_lane"] = "L-2"
    final_state["orders"]["O-1"]["terminal_disposition"] = "replanned"
    final_state["episode_closed"] = True
    final_state["trace"] = [
        {"type": "reroute_shipment", "order_id": "O-1", "lane_id": "L-2"},
        {"type": "finalize_plan"},
    ]
    tampered = deepcopy(final_state)
    tampered["lanes"]["L-2"]["capacity"] = 3
    result = verify_episode(
        initial_state=_initial_state(),
        trace=tampered["trace"],
        final_state=tampered,
        max_actions=12,
    )
    assert result["consequence_consistency"]["passed"] is False
    assert "trace_replay_mismatch" in result["consequence_consistency"]["failure_reasons"]


def test_verify_episode_flags_illegal_trace_shape_and_missing_finalize():
    final_state = deepcopy(_initial_state())
    final_state["trace"] = [{"type": "delay_promise", "order_id": "O-1", "delay_tier": "+3 days"}]
    final_state["orders"]["O-1"]["delay_tier"] = "+3 days"
    final_state["orders"]["O-1"]["sla_breached"] = True
    final_state["orders"]["O-1"]["terminal_disposition"] = "delayed"
    result = verify_episode(
        initial_state=_initial_state(),
        trace=final_state["trace"],
        final_state=final_state,
        max_actions=12,
    )
    assert result["completion"]["passed"] is False
    assert "missing_finalize_plan" in result["completion"]["failure_reasons"]


def test_verify_episode_accepts_acknowledged_unfixable_completion():
    final_state = deepcopy(_initial_state())
    final_state["trace"] = [
        {"type": "offer_compensation", "order_id": "O-1", "compensation_tier": "none"},
        {"type": "finalize_plan"},
    ]
    final_state["orders"]["O-1"]["compensation_tier"] = "none"
    final_state["orders"]["O-1"]["terminal_disposition"] = "acknowledged_unfixable"
    final_state["orders"]["O-1"]["unresolved_service"] = True
    final_state["episode_closed"] = True
    result = verify_episode(
        initial_state=_initial_state(),
        trace=final_state["trace"],
        final_state=final_state,
        max_actions=12,
    )
    assert result["completion"]["passed"] is True
