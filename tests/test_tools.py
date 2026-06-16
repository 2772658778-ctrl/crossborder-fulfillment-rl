from crossborder_fulfillment_rl.tools import (
    estimate_plan_impact,
    get_batch_summary,
    get_customs_risk,
    get_inventory_snapshot,
    get_lane_options,
    get_order_detail,
)


def test_get_batch_summary_returns_batch_level_counts():
    state = {"orders": {"O-1": {"priority_weight": 0.8}, "O-2": {"priority_weight": 0.2}}}
    summary = get_batch_summary(state)
    assert summary["order_count"] == 2
    assert summary["high_priority_count"] == 1


def test_get_order_detail_returns_single_order_payload():
    state = {"orders": {"O-1": {"destination": "COUNTRY-01", "assigned_warehouse": "WH-001"}}}
    detail = get_order_detail(state, "O-1")
    assert detail["destination"] == "COUNTRY-01"
    assert detail["assigned_warehouse"] == "WH-001"


def test_get_inventory_snapshot_filters_matching_sku():
    state = {
        "orders": {"O-1": {"sku_id": "SKU-1"}},
        "inventory": {"WH-001": {"SKU-1": 9}, "WH-002": {"SKU-1": 3}, "WH-003": {"SKU-2": 7}},
    }
    snapshot = get_inventory_snapshot(state, "O-1")
    assert snapshot == [{"warehouse_id": "WH-001", "available_units": 9}, {"warehouse_id": "WH-002", "available_units": 3}]


def test_get_lane_options_returns_reachable_candidates():
    state = {
        "orders": {"O-1": {"destination": "COUNTRY-01"}},
        "lanes": {
            "L-1": {"destination": "COUNTRY-01", "capacity": 4, "transit_days": 4},
            "L-2": {"destination": "COUNTRY-01", "capacity": 0, "transit_days": 6},
            "L-3": {"destination": "COUNTRY-02", "capacity": 3, "transit_days": 5},
        },
    }
    assert [row["lane_id"] for row in get_lane_options(state, "O-1")] == ["L-1"]


def test_get_customs_risk_returns_destination_specific_risk():
    state = {"orders": {"O-1": {"destination": "COUNTRY-01"}}, "customs": {"COUNTRY-01": {"inspection_risk": 0.4}}}
    risk = get_customs_risk(state, "O-1")
    assert risk["inspection_risk"] == 0.4


def test_estimate_plan_impact_returns_candidate_sets_for_all_write_actions():
    state = {
        "orders": {"O-1": {"destination": "COUNTRY-01", "sku_id": "SKU-1", "split_allowed": True}},
        "inventory": {"WH-001": {"SKU-1": 5}},
        "lanes": {"L-1": {"destination": "COUNTRY-01", "capacity": 4, "transit_days": 4}},
        "customs": {"COUNTRY-01": {"inspection_risk": 0.4}},
    }
    impact = estimate_plan_impact(state, "O-1")
    assert "reallocate_inventory" in impact
    assert "reroute_shipment" in impact
    assert "split_order" in impact
    assert "delay_promise" in impact
    assert "offer_compensation" in impact
