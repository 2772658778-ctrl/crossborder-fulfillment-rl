from crossborder_fulfillment_rl.adversarial_templates import MANUAL_ADVERSARIAL_TEMPLATES
from crossborder_fulfillment_rl.scenario_builder import build_batch_scenario, split_by_family_and_slice


def test_manual_adversarial_templates_are_named_and_family_bound():
    assert MANUAL_ADVERSARIAL_TEMPLATES["inventory_pinch"]["family"] == "inventory_stress"
    assert MANUAL_ADVERSARIAL_TEMPLATES["customs_stack"]["family"] == "multi_constraint_conflict"


def test_build_batch_scenario_returns_environment_ready_state():
    world = {
        "countries": ["COUNTRY-01", "COUNTRY-02"],
        "warehouses": ["WH-001", "WH-002"],
        "skus": ["SKU-00001", "SKU-00002", "SKU-00003"],
        "lanes": [
            {"lane_id": "LANE-1", "origin": "WH-001", "destination": "COUNTRY-01", "capacity": 40, "base_cost": 5, "transit_days": 4},
            {"lane_id": "LANE-2", "origin": "WH-002", "destination": "COUNTRY-02", "capacity": 25, "base_cost": 8, "transit_days": 6},
        ],
    }
    scenario = build_batch_scenario(
        world=world,
        scenario_id="train-001",
        family="inventory_stress",
        world_slice_id="slice-a",
        seed=17,
        orders_per_batch_min=8,
        orders_per_batch_max=20,
        events_per_batch_min=2,
        events_per_batch_max=5,
    )
    assert 8 <= len(scenario["orders"]) <= 20
    assert 2 <= len(scenario["event_kinds"]) <= 5
    assert scenario["family"] == "inventory_stress"
    assert scenario["world_slice_id"] == "slice-a"
    assert 12 <= scenario["max_actions"] <= 20
    assert set(scenario["state"]["orders"]) == {row["order_id"] for row in scenario["orders"]}
    assert "metrics" in scenario["state"]
    assert "inventory_health" in scenario["state"]
    assert scenario["state"]["trace"] == []


def test_split_by_family_and_slice_keeps_test_world_slice_disjoint():
    rows = [
        {"scenario_id": "s1", "family": "inventory_stress", "world_slice_id": "slice-a"},
        {"scenario_id": "s2", "family": "inventory_stress", "world_slice_id": "slice-a"},
        {"scenario_id": "s3", "family": "sla_crisis", "world_slice_id": "slice-b"},
        {"scenario_id": "s4", "family": "multi_constraint_conflict", "world_slice_id": "slice-c"},
    ]
    split = split_by_family_and_slice(
        rows,
        train_families={"inventory_stress"},
        dev_families={"sla_crisis"},
        held_out_world_slices={"slice-c"},
    )
    assert {row["scenario_id"] for row in split["train"]} == {"s1", "s2"}
    assert {row["scenario_id"] for row in split["dev"]} == {"s3"}
    assert {row["scenario_id"] for row in split["test"]} == {"s4"}
