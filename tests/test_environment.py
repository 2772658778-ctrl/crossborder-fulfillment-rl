from crossborder_fulfillment_rl.environment import FulfillmentEnv
from crossborder_fulfillment_rl.tools import estimate_plan_impact


def _base_state() -> dict:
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


def test_reallocate_inventory_moves_reservation_to_new_warehouse():
    env = FulfillmentEnv(initial_state=_base_state(), max_actions=12)
    env.reset()
    result = env.step({"type": "reallocate_inventory", "order_id": "O-1", "warehouse_id": "WH-002"})
    assert result["accepted"] is True
    assert result["state"]["orders"]["O-1"]["assigned_warehouse"] == "WH-002"
    assert result["state"]["inventory"]["WH-002"]["SKU-1"] == 5
    assert result["state"]["metrics"]["inventory_penalty"] >= 0.0


def test_reroute_consumes_new_lane_capacity_and_updates_cost():
    env = FulfillmentEnv(initial_state=_base_state(), max_actions=12)
    env.reset()
    result = env.step({"type": "reroute_shipment", "order_id": "O-1", "lane_id": "L-2"})
    assert result["accepted"] is True
    assert result["state"]["orders"]["O-1"]["assigned_lane"] == "L-2"
    assert result["state"]["lanes"]["L-2"]["capacity"] == 2
    assert result["state"]["metrics"]["fulfillment_cost"] == 7.0


def test_split_order_applies_template_and_marks_terminal_disposition():
    env = FulfillmentEnv(initial_state=_base_state(), max_actions=12)
    env.reset()
    result = env.step({"type": "split_order", "order_id": "O-1", "split_template_id": "split-two-warehouse"})
    assert result["accepted"] is True
    assert result["state"]["orders"]["O-1"]["split_template_id"] == "split-two-warehouse"
    assert result["state"]["orders"]["O-1"]["terminal_disposition"] == "replanned"


def test_delay_promise_sets_discrete_delay_tier_and_marks_breach():
    env = FulfillmentEnv(initial_state=_base_state(), max_actions=12)
    env.reset()
    result = env.step({"type": "delay_promise", "order_id": "O-1", "delay_tier": "+3 days"})
    assert result["accepted"] is True
    assert result["state"]["orders"]["O-1"]["delay_tier"] == "+3 days"
    assert result["state"]["orders"]["O-1"]["sla_breached"] is True
    assert result["state"]["orders"]["O-1"]["terminal_disposition"] == "delayed"


def test_offer_compensation_consumes_budget_and_accumulates_metric():
    env = FulfillmentEnv(initial_state=_base_state(), max_actions=12)
    env.reset()
    result = env.step({"type": "offer_compensation", "order_id": "O-1", "compensation_tier": "partial_refund"})
    assert result["accepted"] is True
    assert result["state"]["orders"]["O-1"]["compensation_tier"] == "partial_refund"
    assert result["state"]["budget"]["compensation_remaining"] == 80.0
    assert result["state"]["metrics"]["compensation_cost"] == 20.0


def test_finalize_plan_closes_episode_and_sets_flag():
    env = FulfillmentEnv(initial_state=_base_state(), max_actions=12)
    env.reset()
    final = env.step({"type": "finalize_plan"})
    assert final["done"] is True
    assert final["state"]["episode_closed"] is True
    closed = env.step({"type": "finalize_plan"})
    assert closed["error"] == "episode_closed"


def test_offer_compensation_none_marks_acknowledged_unfixable_without_forcing_sla_breach():
    env = FulfillmentEnv(initial_state=_base_state(), max_actions=12)
    env.reset()
    result = env.step({"type": "offer_compensation", "order_id": "O-1", "compensation_tier": "none"})
    assert result["accepted"] is True
    assert result["state"]["orders"]["O-1"]["terminal_disposition"] == "acknowledged_unfixable"
    assert result["state"]["orders"]["O-1"]["sla_breached"] is False
    assert result["state"]["orders"]["O-1"]["unresolved_service"] is True


def test_invalid_action_is_rejected_and_recorded():
    env = FulfillmentEnv(initial_state=_base_state(), max_actions=12)
    env.reset()
    result = env.step({"type": "reroute_shipment", "order_id": "O-1", "lane_id": "UNKNOWN"})
    assert result["accepted"] is False
    assert result["error"] == "unknown_lane"
    assert result["state"]["metrics"]["invalid_action_count"] == 1
