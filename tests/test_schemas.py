import pytest

from crossborder_fulfillment_rl.schemas import Action, CompensationTier, DelayTier


def test_offer_compensation_accepts_only_discrete_tiers():
    action = Action(
        type="offer_compensation",
        order_id="O-001",
        compensation_tier=CompensationTier.partial_refund,
    )
    assert action.compensation_tier is CompensationTier.partial_refund

    with pytest.raises(ValueError):
        Action(type="offer_compensation", order_id="O-001", compensation_tier="cash")


def test_delay_promise_uses_fixed_delay_buckets():
    action = Action(type="delay_promise", order_id="O-002", delay_tier=DelayTier.plus_3_days)
    assert action.delay_tier is DelayTier.plus_3_days
