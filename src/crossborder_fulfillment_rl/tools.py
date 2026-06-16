from crossborder_fulfillment_rl.schemas import CompensationTier, DelayTier


def get_batch_summary(state: dict) -> dict:
    orders = state["orders"].values()
    return {
        "order_count": len(state["orders"]),
        "high_priority_count": sum(1 for order in orders if order.get("priority_weight", 0.0) >= 0.5),
    }


def get_order_detail(state: dict, order_id: str) -> dict:
    return dict(state["orders"][order_id])


def get_inventory_snapshot(state: dict, order_id: str) -> list[dict]:
    sku_id = state["orders"][order_id]["sku_id"]
    rows = []
    for warehouse_id, sku_map in state["inventory"].items():
        if sku_id in sku_map:
            rows.append({"warehouse_id": warehouse_id, "available_units": sku_map[sku_id]})
    return rows


def get_lane_options(state: dict, order_id: str) -> list[dict]:
    destination = state["orders"][order_id]["destination"]
    return [
        {"lane_id": lane_id, **payload}
        for lane_id, payload in state["lanes"].items()
        if payload["destination"] == destination and payload["capacity"] > 0
    ]


def get_customs_risk(state: dict, order_id: str) -> dict:
    destination = state["orders"][order_id]["destination"]
    return dict(state["customs"][destination])


def estimate_plan_impact(state: dict, order_id: str) -> dict:
    inventory_options = get_inventory_snapshot(state, order_id)
    lane_options = get_lane_options(state, order_id)
    split_templates = [{"template_id": "split-two-warehouse"}, {"template_id": "split-backorder"}] if state["orders"][order_id].get("split_allowed") else []
    return {
        "reallocate_inventory": inventory_options,
        "reroute_shipment": lane_options,
        "split_order": split_templates,
        "delay_promise": [tier.value for tier in DelayTier],
        "offer_compensation": [tier.value for tier in CompensationTier],
    }
