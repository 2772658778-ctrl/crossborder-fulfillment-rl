from crossborder_fulfillment_rl.sft_train import checkpoint_is_acceptable, measure_action_legality


def test_measure_action_legality_returns_ratio():
    ratio = measure_action_legality(
        outputs=['{"type":"finalize_plan"}', '{"type":"reroute_shipment"}'],
        parse_flags=[True, False],
    )
    assert ratio == 0.5


def test_checkpoint_is_acceptable_requires_legality_threshold():
    assert checkpoint_is_acceptable({"action_legality": 0.96, "state_continuation": 0.90}) is True
    assert checkpoint_is_acceptable({"action_legality": 0.80, "state_continuation": 0.90}) is False
