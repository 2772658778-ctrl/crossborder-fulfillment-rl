import random
from copy import deepcopy

from crossborder_fulfillment_rl.adversarial_templates import MANUAL_ADVERSARIAL_TEMPLATES


def _sample_orders(world: dict, scenario_id: str, order_count: int, rng: random.Random) -> list[dict]:
    orders = []
    lanes_by_destination = {}
    for lane in world["lanes"]:
        lanes_by_destination.setdefault(lane["destination"], []).append(lane["lane_id"])
    for index in range(order_count):
        destination = rng.choice(world["countries"])
        assigned_warehouse = rng.choice(world["warehouses"])
        assigned_lane = rng.choice(lanes_by_destination.get(destination, [world["lanes"][0]["lane_id"]]))
        orders.append(
            {
                "order_id": f"{scenario_id}-O-{index:03d}",
                "destination": destination,
                "assigned_warehouse": assigned_warehouse,
                "assigned_lane": assigned_lane,
                "sku_id": rng.choice(world["skus"]),
                "priority_weight": rng.choice([0.0, 0.2, 0.5, 0.8, 1.0]),
                "split_allowed": rng.choice([True, False]),
                "sla_breached": False,
                "unresolved_service": False,
                "terminal_disposition": None,
            }
        )
    return orders


def _slice_world(world: dict, world_slice_id: str) -> dict:
    slice_index = {"slice-a": 0, "slice-b": 1, "slice-c": 2}[world_slice_id]
    warehouses = [warehouse for index, warehouse in enumerate(world["warehouses"]) if index % 3 == slice_index]
    countries = [country for index, country in enumerate(world["countries"]) if index % 3 == slice_index]
    if not warehouses:
        warehouses = list(world["warehouses"][: max(1, len(world["warehouses"]) // 3)])
    if not countries:
        countries = list(world["countries"][: max(1, len(world["countries"]) // 3)])
    lanes = [
        lane
        for lane in world["lanes"]
        if lane["origin"] in warehouses and lane["destination"] in countries
    ]
    if not lanes:
        lanes = [lane for lane in world["lanes"] if lane["origin"] in warehouses][: max(1, len(world["lanes"]) // 4)]
    return {
        "warehouses": warehouses,
        "countries": countries,
        "skus": list(world["skus"]),
        "lanes": lanes,
    }


def _build_environment_state(world: dict, orders: list[dict], rng: random.Random) -> dict:
    destinations = {order["destination"] for order in orders}
    lanes = {
        lane["lane_id"]: deepcopy(lane)
        for lane in world["lanes"]
        if lane["destination"] in destinations
    }
    inventory = {warehouse_id: {} for warehouse_id in world["warehouses"]}
    inventory_health = {warehouse_id: {} for warehouse_id in world["warehouses"]}
    for order in orders:
        inventory[order["assigned_warehouse"]][order["sku_id"]] = inventory[order["assigned_warehouse"]].get(order["sku_id"], 0) + rng.randint(2, 8)
        inventory_health[order["assigned_warehouse"]][order["sku_id"]] = {"safety_stock": 2}
    customs = {
        destination: {
            "inspection_risk": round(rng.uniform(0.05, 0.35), 2),
            "avg_clearance_delay_days": rng.randint(0, 3),
        }
        for destination in destinations
    }
    return {
        "orders": {order["order_id"]: deepcopy(order) for order in orders},
        "inventory": inventory,
        "inventory_health": inventory_health,
        "lanes": lanes,
        "customs": customs,
        "budget": {
            "compensation_remaining": 120.0,
            "expedite_remaining": 90.0,
        },
        "metrics": {
            "fulfillment_cost": 0.0,
            "compensation_cost": 0.0,
            "inventory_penalty": 0.0,
            "invalid_action_count": 0,
        },
        "trace": [],
        "episode_closed": False,
    }


def _apply_event_effects(state: dict, event_kinds: list[str], severity: str, rng: random.Random) -> None:
    severity_scale = {"mild": 1, "medium": 2, "high": 3}[severity]
    for event_kind in event_kinds:
        if event_kind == "warehouse_stockout_risk":
            for warehouse_id, sku_map in state["inventory"].items():
                for sku_id, units in list(sku_map.items()):
                    sku_map[sku_id] = max(units - severity_scale, 0)
        elif event_kind == "port_congestion":
            for lane in state["lanes"].values():
                lane["transit_days"] += severity_scale
        elif event_kind == "carrier_price_surge":
            for lane in state["lanes"].values():
                lane["base_cost"] += severity_scale * 2
        elif event_kind == "customs_inspection_spike":
            for risk_row in state["customs"].values():
                risk_row["inspection_risk"] = min(0.95, round(risk_row["inspection_risk"] + (0.08 * severity_scale), 2))
        elif event_kind == "vip_deadline_cluster":
            for order in state["orders"].values():
                if order["priority_weight"] >= 0.5:
                    order["urgent"] = True
        elif event_kind == "last_mile_capacity_drop":
            for lane in state["lanes"].values():
                lane["capacity"] = max(lane["capacity"] - severity_scale, 0)


def build_batch_scenario(
    world: dict,
    scenario_id: str,
    family: str,
    world_slice_id: str,
    seed: int,
    orders_per_batch_min: int,
    orders_per_batch_max: int,
    events_per_batch_min: int,
    events_per_batch_max: int,
) -> dict:
    rng = random.Random(seed)
    sliced_world = _slice_world(world, world_slice_id)
    order_count = rng.randint(orders_per_batch_min, orders_per_batch_max)
    event_count = rng.randint(events_per_batch_min, events_per_batch_max)
    template = next(payload for payload in MANUAL_ADVERSARIAL_TEMPLATES.values() if payload["family"] == family)
    orders = _sample_orders(sliced_world, scenario_id, order_count, rng)
    event_kinds = [template["event_kinds"][index % len(template["event_kinds"])] for index in range(event_count)]
    state = _build_environment_state(sliced_world, orders, rng)
    _apply_event_effects(state, event_kinds, template["severity"], rng)
    # max_actions must be >= order_count so all orders CAN be handled.
    # The model is still rewarded for efficiency (fewer actions = better score).
    max_actions = max(order_count, rng.randint(12, 20))
    return {
        "scenario_id": scenario_id,
        "family": family,
        "world_slice_id": world_slice_id,
        "orders": [{"order_id": order["order_id"], "priority_weight": order["priority_weight"]} for order in orders],
        "event_kinds": event_kinds,
        "event_severity": template["severity"],
        "state": state,
        "max_actions": max_actions,
    }


def split_by_family_and_slice(
    records: list[dict],
    train_families: set[str],
    dev_families: set[str],
    held_out_world_slices: set[str],
) -> dict[str, list[dict]]:
    split = {"train": [], "dev": [], "test": []}
    for record in records:
        if record["world_slice_id"] in held_out_world_slices:
            split["test"].append(record)
        elif record["family"] in train_families:
            split["train"].append(record)
        elif record["family"] in dev_families:
            split["dev"].append(record)
        else:
            split["test"].append(record)
    return split
