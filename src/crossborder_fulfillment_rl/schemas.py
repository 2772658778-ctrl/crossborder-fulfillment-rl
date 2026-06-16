from enum import Enum
from typing import Literal

from pydantic import BaseModel, model_validator


class CompensationTier(str, Enum):
    none = "none"
    coupon = "coupon"
    free_shipping = "free_shipping"
    partial_refund = "partial_refund"
    full_refund = "full_refund"


class DelayTier(str, Enum):
    plus_1_day = "+1 day"
    plus_2_days = "+2 days"
    plus_3_days = "+3 days"
    plus_5_days = "+5 days"


class Action(BaseModel):
    type: Literal[
        "reallocate_inventory",
        "reroute_shipment",
        "split_order",
        "delay_promise",
        "offer_compensation",
        "finalize_plan",
    ]
    order_id: str | None = None
    warehouse_id: str | None = None
    lane_id: str | None = None
    split_template_id: str | None = None
    delay_tier: DelayTier | None = None
    compensation_tier: CompensationTier | None = None

    @model_validator(mode="after")
    def validate_required_fields(self) -> "Action":
        if self.type == "offer_compensation" and self.compensation_tier is None:
            raise ValueError("offer_compensation requires compensation_tier")
        if self.type == "delay_promise" and self.delay_tier is None:
            raise ValueError("delay_promise requires delay_tier")
        if self.type == "reroute_shipment" and self.lane_id is None:
            raise ValueError("reroute_shipment requires lane_id")
        if self.type == "reallocate_inventory" and self.warehouse_id is None:
            raise ValueError("reallocate_inventory requires warehouse_id")
        if self.type == "split_order" and self.split_template_id is None:
            raise ValueError("split_order requires split_template_id")
        return self
