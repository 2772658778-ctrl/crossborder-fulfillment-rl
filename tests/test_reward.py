import json
from pathlib import Path

from crossborder_fulfillment_rl.reward import (
    assert_scale_metadata_compatible,
    compute_breach_penalty,
    compute_dev_scales_from_rollouts,
    compute_plan_score,
    compute_service_penalty,
    compute_service_score,
    extract_efficiency_inputs,
    normalize_efficiency,
)


def test_compute_breach_penalty_uses_base_plus_priority():
    assert compute_breach_penalty(base_penalty=10.0, priority_weight=0.5) == 15.0


def test_normalize_efficiency_uses_fixed_dev_scales():
    scales = {"cost_scale": 100.0, "compensation_scale": 40.0, "inventory_scale": 20.0}
    score = normalize_efficiency(cost=50.0, compensation=20.0, inventory_penalty=10.0, scales=scales)
    assert score == {"cost": 0.5, "compensation": 0.5, "inventory": 0.5}


def test_compute_service_penalty_aggregates_all_breached_orders():
    orders = [
        {"priority_weight": 0.0, "sla_breached": True},
        {"priority_weight": 0.8, "sla_breached": True},
        {"priority_weight": 0.2, "sla_breached": False},
    ]
    assert compute_service_penalty(orders, base_penalty=10.0) == 28.0


def test_compute_service_score_normalizes_service_penalty():
    scales = {"service_scale": 56.0}
    assert compute_service_score(service_penalty=28.0, scales=scales) == 0.5


def test_extract_efficiency_inputs_reads_final_state_metrics():
    final_state = {"metrics": {"fulfillment_cost": 12.0, "compensation_cost": 5.0, "inventory_penalty": 1.0}}
    assert extract_efficiency_inputs(final_state) == {"cost": 12.0, "compensation": 5.0, "inventory_penalty": 1.0}


def test_compute_plan_score_short_circuits_on_infeasible():
    result = compute_plan_score(
        verifier_result={
            "legality": {"passed": False},
            "completion": {"passed": True},
            "consequence_consistency": {"passed": True},
            "business_quality": {"passed": True},
        },
        final_state={"orders": {}, "metrics": {"fulfillment_cost": 0.0, "compensation_cost": 0.0, "inventory_penalty": 0.0}},
        scales={"service_scale": 56.0, "cost_scale": 100.0, "compensation_scale": 40.0, "inventory_scale": 20.0},
        base_penalty=10.0,
        efficiency_weights={"cost": 0.45, "compensation": 0.20, "inventory": 0.35},
        service_tradeoff_weight=4.0,
        unresolved_tradeoff_weight=24.0,
    )
    assert result["feasibility_passed"] is False
    assert result["final_score"] == -100.0


def test_compute_reward_scales_script_consumes_dev_baseline_rollouts(tmp_path: Path):
    dev_path = tmp_path / "dev_baselines_raw.jsonl"
    dev_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "final_state": {
                            "orders": {"O-1": {"priority_weight": 0.0, "sla_breached": True}, "O-2": {"priority_weight": 0.5, "sla_breached": False}},
                            "metrics": {"fulfillment_cost": 14.0, "compensation_cost": 8.0, "inventory_penalty": 2.0},
                        },
                    }
                ),
                json.dumps(
                    {
                        "final_state": {
                            "orders": {
                                "O-1": {"priority_weight": 0.8, "sla_breached": True},
                                "O-2": {"priority_weight": 0.2, "sla_breached": True},
                                "O-3": {"priority_weight": 0.0, "sla_breached": False, "unresolved_service": True},
                            },
                            "metrics": {"fulfillment_cost": 21.0, "compensation_cost": 20.0, "inventory_penalty": 4.0},
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    scales = compute_dev_scales_from_rollouts(
        [
            json.loads(line)
            for line in dev_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ],
        base_penalty=10.0,
        efficiency_weights={"cost": 0.45, "compensation": 0.20, "inventory": 0.35},
    )
    assert scales["service_scale"] == 31.0
    assert scales["cost_scale"] == 21.0
    assert scales["compensation_scale"] == 20.0
    assert scales["inventory_scale"] == 4.0


def test_assert_scale_metadata_compatible_rejects_base_penalty_drift():
    scales = {
        "service_scale": 21.0,
        "cost_scale": 21.0,
        "compensation_scale": 20.0,
        "inventory_scale": 4.0,
        "base_penalty": 10.0,
        "efficiency_weights": {"cost": 0.45, "compensation": 0.20, "inventory": 0.35},
        "service_tradeoff_weight": 4.0,
        "unresolved_tradeoff_weight": 24.0,
    }
    assert_scale_metadata_compatible(scales, base_penalty=10.0, efficiency_weights={"cost": 0.45, "compensation": 0.20, "inventory": 0.35})
