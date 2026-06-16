from copy import deepcopy


COMPENSATION_COST = {
    "none": 0.0,
    "coupon": 5.0,
    "free_shipping": 8.0,
    "partial_refund": 20.0,
    "full_refund": 40.0,
}

DELAY_TO_DAYS = {
    "+1 day": 1,
    "+2 days": 2,
    "+3 days": 3,
    "+5 days": 5,
}

SPLIT_TEMPLATES = {
    "split-two-warehouse": {"terminal_disposition": "replanned", "extra_cost": 4.0},
    "split-backorder": {"terminal_disposition": "fallback", "extra_cost": 2.0},
}


class FulfillmentEnv:
    def __init__(self, initial_state: dict, max_actions: int = 12):
        self._base_state = deepcopy(initial_state)
        self.max_actions = max_actions
        self.state = {}
        self.done = False
        self.action_count = 0

    def reset(self) -> dict:
        self.state = deepcopy(self._base_state)
        self.done = False
        self.action_count = 0
        self.state["trace"] = []
        self.state["episode_closed"] = False
        return {"state": deepcopy(self.state), "done": False}

    def step(self, action: dict) -> dict:
        if self.done:
            return {"state": deepcopy(self.state), "done": True, "accepted": False, "error": "episode_closed"}

        action_type = action["type"]

        # finalize_plan is allowed even when action budget is exceeded
        #因为它只是关闭 episode，不是真正的状态变更动作
        if action_type != "finalize_plan" and self.action_count >= self.max_actions:
            # Auto-finalize: when budget is exhausted, close the episode gracefully.
            # Do NOT increment invalid_action_count here — the rejected action is not
            # in the trace, so replay would see a different count and fail consistency.
            self.done = True
            self.state["episode_closed"] = True
            self.state["trace"].append({"type": "finalize_plan"})
            return {"state": deepcopy(self.state), "done": True, "accepted": False, "error": "action_budget_exceeded"}

        handler = {
            "reallocate_inventory": lambda: self._reallocate_inventory(action["order_id"], action["warehouse_id"]),
            "reroute_shipment": lambda: self._reroute_shipment(action["order_id"], action["lane_id"]),
            "split_order": lambda: self._split_order(action["order_id"], action["split_template_id"]),
            "delay_promise": lambda: self._delay_promise(action["order_id"], action["delay_tier"]),
            "offer_compensation": lambda: self._offer_compensation(action["order_id"], action["compensation_tier"]),
            "finalize_plan": self._finalize_plan,
        }[action_type]

        try:
            handler()
            accepted = True
            error = None
            # Only count non-finalize actions toward budget (consistent with verifier)
            if action_type != "finalize_plan":
                self.action_count += 1
            self.state["trace"].append(deepcopy(action))
        except ValueError as exc:
            accepted = False
            error = str(exc)
            self.state["metrics"]["invalid_action_count"] += 1
        return {"state": deepcopy(self.state), "done": self.done, "accepted": accepted, "error": error}

    def _reallocate_inventory(self, order_id: str, warehouse_id: str) -> None:
        order = self.state["orders"][order_id]
        sku_id = order["sku_id"]
        if warehouse_id not in self.state["inventory"]:
            raise ValueError("unknown_warehouse")
        available_units = self.state["inventory"][warehouse_id].get(sku_id, 0)
        if available_units <= 0:
            raise ValueError("insufficient_inventory")
        self.state["inventory"][warehouse_id][sku_id] -= 1
        order["assigned_warehouse"] = warehouse_id
        order["terminal_disposition"] = "replanned"
        safety_stock = self.state["inventory_health"][warehouse_id].get(sku_id, {}).get("safety_stock", 0)
        if self.state["inventory"][warehouse_id][sku_id] < safety_stock:
            self.state["metrics"]["inventory_penalty"] += 1.0

    def _reroute_shipment(self, order_id: str, lane_id: str) -> None:
        order = self.state["orders"][order_id]
        if lane_id not in self.state["lanes"]:
            raise ValueError("unknown_lane")
        lane = self.state["lanes"][lane_id]
        if lane["capacity"] <= 0:
            raise ValueError("lane_capacity_exhausted")
        if lane["destination"] != order["destination"]:
            raise ValueError("lane_destination_mismatch")
        lane["capacity"] -= 1
        order["assigned_lane"] = lane_id
        order["terminal_disposition"] = "replanned"
        self.state["metrics"]["fulfillment_cost"] += float(lane["base_cost"])

    def _split_order(self, order_id: str, split_template_id: str) -> None:
        order = self.state["orders"][order_id]
        if not order.get("split_allowed"):
            raise ValueError("split_not_allowed")
        if split_template_id not in SPLIT_TEMPLATES:
            raise ValueError("unknown_split_template")
        template = SPLIT_TEMPLATES[split_template_id]
        order["split_template_id"] = split_template_id
        order["terminal_disposition"] = template["terminal_disposition"]
        self.state["metrics"]["fulfillment_cost"] += template["extra_cost"]

    def _delay_promise(self, order_id: str, delay_tier: str) -> None:
        if delay_tier not in DELAY_TO_DAYS:
            raise ValueError("unknown_delay_tier")
        order = self.state["orders"][order_id]
        order["delay_tier"] = delay_tier
        order["sla_breached"] = True
        order["terminal_disposition"] = "delayed"

    def _offer_compensation(self, order_id: str, compensation_tier: str) -> None:
        if compensation_tier not in COMPENSATION_COST:
            raise ValueError("unknown_compensation_tier")
        cost = COMPENSATION_COST[compensation_tier]
        if self.state["budget"]["compensation_remaining"] < cost:
            raise ValueError("compensation_budget_exceeded")
        self.state["orders"][order_id]["compensation_tier"] = compensation_tier
        if compensation_tier == "none":
            self.state["orders"][order_id]["terminal_disposition"] = "acknowledged_unfixable"
            self.state["orders"][order_id]["unresolved_service"] = True
        else:
            self.state["orders"][order_id]["terminal_disposition"] = "compensated"
        self.state["budget"]["compensation_remaining"] -= cost
        self.state["metrics"]["compensation_cost"] += cost

    def _finalize_plan(self) -> None:
        self.done = True
        self.state["episode_closed"] = True
