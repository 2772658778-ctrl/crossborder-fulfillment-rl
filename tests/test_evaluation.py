from crossborder_fulfillment_rl.evaluation import bucket_scenario, summarize_episode_scores


def test_bucket_scenario_maps_multi_constraint_case():
    # multi_constraint_conflict uses customs_inspection_spike + last_mile_capacity_drop
    scenario = {"event_kinds": ["customs_inspection_spike", "last_mile_capacity_drop"]}
    assert bucket_scenario(scenario) == "multi_constraint_conflict"


def test_summarize_episode_scores_returns_bucketed_rollup():
    summary = summarize_episode_scores(
        [
            {"bucket": "inventory_stress", "final_score": -5.0, "verifier_result": {"legality": {"passed": True}}, "reward_breakdown": {"service_score": 0.8, "efficiency_score": 0.6}},
            {"bucket": "inventory_stress", "final_score": -3.0, "verifier_result": {"legality": {"passed": False}}, "reward_breakdown": {"service_score": 0.9, "efficiency_score": 0.7}},
        ]
    )
    assert summary["episode_count"] == 2
    assert summary["mean_final_score"] == -4.0
    assert summary["bucket_metrics"]["inventory_stress"]["legality_pass_rate"] == 0.5
