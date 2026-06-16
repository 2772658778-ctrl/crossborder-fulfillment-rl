import json

from crossborder_fulfillment_rl.reward import compute_plan_score
from crossborder_fulfillment_rl.rl_dataset import build_rl_records, select_replay_slice
from crossborder_fulfillment_rl.verifier import verify_episode


def test_select_replay_slice_caps_hard_case_fraction():
    rows = [{"bucket": "sla_crisis"} for _ in range(8)] + [{"bucket": "inventory_stress"} for _ in range(12)]
    replay = select_replay_slice(rows, hard_case_cap=0.5)
    assert [row["bucket"] for row in replay].count("sla_crisis") <= len(replay) * 0.5


def test_build_rl_records_preserves_replay_context():
    rows = [
        {
            "scenario_id": "s-1",
            "bucket": "standard",
            "prompt": "repair",
            "final_score": -4.0,
            "initial_state": {"orders": {}},
            "trace": [{"type": "finalize_plan"}],
            "final_state": {"orders": {}, "episode_closed": True},
            "reward_scales": {
                "service_scale": 21.0,
                "cost_scale": 10.0,
                "compensation_scale": 10.0,
                "inventory_scale": 10.0,
                "base_penalty": 10.0,
                "efficiency_weights": {"cost": 0.45, "compensation": 0.20, "inventory": 0.35},
            },
            "base_penalty": 10.0,
            "max_actions": 12,
        }
    ]
    records = build_rl_records(rows)
    assert records[0]["scenario_id"] == "s-1"
    assert records[0]["final_score"] == -4.0
    assert json.loads(records[0]["trace"]) == [{"type": "finalize_plan"}]
