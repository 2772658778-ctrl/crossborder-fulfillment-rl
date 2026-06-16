import json
import random
from copy import deepcopy

from crossborder_fulfillment_rl.environment import FulfillmentEnv


def _format_scenario_context(row: dict) -> str:
    """Format scenario details into a compact prompt context string.

    Optimized for small models: only includes essential info (orders + available_lanes).
    Removes redundant lane details, inventory, customs, budget.

    Supports both baseline rows (initial_state) and scenario objects (state).
    """
    # Support both baseline rows (initial_state) and scenario objects (state)
    state = row.get("initial_state") or row.get("state") or {}
    if isinstance(state, str):
        state = json.loads(state)

    # Extract orders and lanes
    orders = state.get("orders", {})
    lanes = state.get("lanes", {})

    # Build destination -> lanes mapping
    dest_to_lanes = {}
    for lane_id, lane in lanes.items():
        dest = lane.get("destination")
        if dest:
            dest_to_lanes.setdefault(dest, []).append(lane_id)

    # Extract orders with available lanes (compact format)
    order_summary = []
    for order_id, order in list(orders.items())[:20]:
        destination = order.get("destination", "N/A")
        available_lanes = dest_to_lanes.get(destination, [])
        order_summary.append(f"  - {order_id} dest={destination} lanes={available_lanes}")

    # Build compact context
    max_actions = row.get('max_actions', 20)
    context_parts = [
        f"Max actions: {max_actions} (CRITICAL: do NOT exceed this limit)",
        f"Orders ({len(orders)}):",
    ]
    context_parts.extend(order_summary)

    return "\n".join(context_parts)


def build_sft_records(baseline_rows: list[dict], adversarial_rows: list[dict]) -> list[dict]:
    """Build SFT training records with detailed scenario context in prompts."""
    rows = []
    for row in [*baseline_rows, *adversarial_rows]:
        # Build detailed prompt with scenario context
        scenario_context = _format_scenario_context(row)
        prompt = f"""You are a cross-border fulfillment optimizer. Given the following scenario, generate a list of actions to repair the fulfillment plan.

{scenario_context}

IMPORTANT RULES:
1. For reroute_shipment actions, you MUST use a lane_id from the order's available_lanes list.
2. Each order's destination must match the lane's destination.
3. Always end with a finalize_plan action.

Respond with a JSON array of actions. Each action should have a "type" field and relevant parameters.
Valid action types: reroute_shipment, reallocate_inventory, split_order, delay_promise, offer_compensation, finalize_plan."""

        rows.append(
            {
                "source": row.get("source", row.get("baseline", "unknown")),
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": json.dumps(row["trace"], ensure_ascii=True)},
                ],
            }
        )
    return rows


def _generate_diverse_trace(state: dict, max_actions: int, rng: random.Random) -> list[dict]:
    """Generate a diverse action trace by randomly selecting valid lanes.

    Unlike myopic baseline which always picks the "best" lane, this function
    randomly selects from all valid lanes for each order, increasing lane coverage.
    """
    orders = state.get("orders", {})
    lanes = state.get("lanes", {})
    inventory = state.get("inventory", {})

    # Build destination -> lanes mapping
    dest_to_lanes = {}
    for lane_id, lane in lanes.items():
        dest = lane.get("destination")
        if dest and lane.get("capacity", 0) > 0:
            dest_to_lanes.setdefault(dest, []).append(lane_id)

    # Build warehouse -> SKU availability mapping
    wh_sku_availability = {}
    for wh_id, stock in inventory.items():
        if isinstance(stock, dict):
            for sku_id, units in stock.items():
                if units > 0:
                    wh_sku_availability.setdefault(sku_id, []).append(wh_id)

    env = FulfillmentEnv(initial_state=deepcopy(state), max_actions=max_actions)
    env.reset()

    action_count = 0
    for order_id, order in orders.items():
        if action_count >= max_actions:  # finalize_plan doesn't count toward budget
            break

        destination = order.get("destination")
        sku_id = order.get("sku_id")
        terminal = order.get("terminal_disposition")

        # Skip orders that already have a terminal disposition
        if terminal:
            continue

        # Try actions in random order for diversity
        action_types = ["reroute_shipment", "reallocate_inventory", "delay_promise", "offer_compensation"]
        rng.shuffle(action_types)

        acted = False
        for action_type in action_types:
            if acted or action_count >= max_actions:
                break

            if action_type == "reroute_shipment":
                available = dest_to_lanes.get(destination, [])
                if available:
                    # Randomly select a valid lane (not just the cheapest)
                    lane_id = rng.choice(available)
                    action = {"type": "reroute_shipment", "order_id": order_id, "lane_id": lane_id}
                    result = env.step(action)
                    if result["accepted"]:
                        action_count += 1
                        acted = True

            elif action_type == "reallocate_inventory":
                available_wh = wh_sku_availability.get(sku_id, [])
                if available_wh:
                    wh_id = rng.choice(available_wh)
                    action = {"type": "reallocate_inventory", "order_id": order_id, "warehouse_id": wh_id}
                    result = env.step(action)
                    if result["accepted"]:
                        action_count += 1
                        acted = True

            elif action_type == "delay_promise":
                delay_tiers = ["+1 day", "+2 days", "+3 days", "+5 days"]
                delay_tier = rng.choice(delay_tiers)
                action = {"type": "delay_promise", "order_id": order_id, "delay_tier": delay_tier}
                result = env.step(action)
                if result["accepted"]:
                    action_count += 1
                    acted = True

            elif action_type == "offer_compensation":
                comp_tiers = ["coupon", "free_shipping", "partial_refund", "full_refund", "none"]
                comp_tier = rng.choice(comp_tiers)
                action = {"type": "offer_compensation", "order_id": order_id, "compensation_tier": comp_tier}
                result = env.step(action)
                if result["accepted"]:
                    action_count += 1
                    acted = True

    # Always finalize
    env.step({"type": "finalize_plan"})
    return list(env.state["trace"])


def build_diverse_sft_records(
    baseline_rows: list[dict],
    adversarial_rows: list[dict],
    scenarios: list[dict],
    variants_per_scenario: int = 3,
    adversarial_fraction: float = 0.30,
    budget_aware_fraction: float = 0.30,
    seed: int = 42,
) -> list[dict]:
    """Build SFT training records with diverse lane selections.

    For each scenario, generates multiple variants with randomly selected valid lanes,
    ensuring all lane IDs are covered in the training data.

    Args:
        baseline_rows: Original baseline rollout rows (for trace-backed records).
        adversarial_rows: Original adversarial rollout rows.
        scenarios: Full scenario data (with state) for generating diverse traces.
        variants_per_scenario: Number of diverse variants per scenario.
        adversarial_fraction: Target fraction of adversarial records (0.0-1.0).
        seed: Random seed for reproducibility.
    """
    rng = random.Random(seed)

    # Build scenario lookup
    scenario_lookup = {s["scenario_id"]: s for s in scenarios}

    rows = []

    # Keep original baseline and adversarial records (they have valid traces)
    for row in [*baseline_rows, *adversarial_rows]:
        scenario_context = _format_scenario_context(row)
        prompt = _build_prompt(scenario_context)
        rows.append({
            "source": row.get("source", row.get("baseline", "unknown")),
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": json.dumps(row["trace"], ensure_ascii=True)},
            ],
        })

    # Generate diverse variants for each scenario
    for scenario in scenarios:
        scenario_id = scenario["scenario_id"]
        state = scenario.get("state", {})
        max_actions = scenario.get("max_actions", 20)

        for variant_idx in range(variants_per_scenario):
            trace = _generate_diverse_trace(state, max_actions, rng)
            if not trace:
                continue

            scenario_context = _format_scenario_context(scenario)
            prompt = _build_prompt(scenario_context)
            rows.append({
                "source": f"diverse-v{variant_idx}",
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": json.dumps(trace, ensure_ascii=True)},
                ],
            })

    # Generate adversarial traces from real scenarios
    # Target: adversarial_fraction of FINAL total (not pre-adversarial total)
    # If final total = T, adversarial = T * adversarial_fraction
    # So pre-adversarial = T * (1 - adversarial_fraction)
    # Therefore adversarial = pre_adversarial * adversarial_fraction / (1 - adversarial_fraction)
    pre_adversarial_count = len(rows)
    adversarial_target = int(pre_adversarial_count * adversarial_fraction / (1 - adversarial_fraction))
    adversarial_per_scenario = max(1, adversarial_target // max(len(scenarios), 1))

    adversarial_count = 0
    for scenario in scenarios:
        state = scenario.get("state", {})
        max_actions = scenario.get("max_actions", 20)

        for variant_idx in range(adversarial_per_scenario):
            if adversarial_count >= adversarial_target:
                break

            trace = _generate_adversarial_trace(state, max_actions, rng)
            if not trace:
                continue

            scenario_context = _format_scenario_context(scenario)
            prompt = _build_prompt(scenario_context)
            rows.append({
                "source": "adversarial",
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": json.dumps(trace, ensure_ascii=True)},
                ],
            })
            adversarial_count += 1

    # Generate budget-aware traces
    # These traces stop early when approaching budget limit
    pre_budget_aware_count = len(rows)
    budget_aware_target = int(pre_budget_aware_count * budget_aware_fraction / (1 - budget_aware_fraction))
    budget_aware_per_scenario = max(1, budget_aware_target // max(len(scenarios), 1))

    budget_aware_count = 0
    for scenario in scenarios:
        state = scenario.get("state", {})
        max_actions = scenario.get("max_actions", 20)

        for variant_idx in range(budget_aware_per_scenario):
            if budget_aware_count >= budget_aware_target:
                break

            trace = _generate_budget_aware_trace(state, max_actions, rng)
            if not trace:
                continue

            scenario_context = _format_scenario_context(scenario)
            prompt = _build_prompt(scenario_context)
            rows.append({
                "source": "budget_aware",
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": json.dumps(trace, ensure_ascii=True)},
                ],
            })
            budget_aware_count += 1

    # Generate truncated traces (existing traces cut to fit budget)
    # This teaches the model to stop early when budget is tight
    truncated_count = 0
    truncated_target = int(len(rows) * 0.20)  # 20% of total
    truncated_per_scenario = max(1, truncated_target // max(len(scenarios), 1))

    for scenario in scenarios:
        state = scenario.get("state", {})
        max_actions = scenario.get("max_actions", 20)

        # Get existing traces for this scenario from baseline rows
        scenario_traces = []
        for row in baseline_rows:
            if row.get("scenario_id") == scenario.get("scenario_id"):
                scenario_traces.append(row.get("trace", []))

        if not scenario_traces:
            continue

        for variant_idx in range(truncated_per_scenario):
            if truncated_count >= truncated_target:
                break

            # Take an existing trace and truncate it
            original_trace = rng.choice(scenario_traces)
            # Truncate to 70-90% of max_actions (simulate early termination)
            truncate_at = int(max_actions * rng.uniform(0.7, 0.9))
            truncated_trace = _truncate_trace_to_budget(original_trace, truncate_at)

            if not truncated_trace:
                continue

            scenario_context = _format_scenario_context(scenario)
            prompt = _build_prompt(scenario_context)
            rows.append({
                "source": "truncated",
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": json.dumps(truncated_trace, ensure_ascii=True)},
                ],
            })
            truncated_count += 1

    return rows


def _build_prompt(scenario_context: str) -> str:
    """Build a compact prompt string optimized for small models."""
    return f"""Repair this fulfillment plan. Generate a JSON array of actions.

{scenario_context}

CRITICAL RULES:
1. reroute_shipment: lane_id MUST be from the order's lanes list. NEVER invent a lane_id.
2. reallocate_inventory: warehouse_id MUST be a valid warehouse.
3. Each order needs exactly ONE terminal action (reroute, reallocate, split, delay, or compensate).
4. BUDGET: Generate exactly Max actions non-finalize actions, then end with finalize_plan.
5. Always end with {{"type":"finalize_plan"}}.
6. Valid action types: reroute_shipment, reallocate_inventory, split_order, delay_promise, offer_compensation, finalize_plan."""


def _generate_budget_aware_trace(state: dict, max_actions: int, rng: random.Random) -> list[dict]:
    """Generate budget-aware traces that stop early when approaching limit.

    Key differences from diverse traces:
    1. Prioritize high-priority orders
    2. Stop when remaining budget < remaining orders
    3. Always include finalize_plan
    """
    orders = state.get("orders", {})
    lanes = state.get("lanes", {})
    inventory = state.get("inventory", {})

    dest_to_lanes = {}
    for lane_id, lane in lanes.items():
        dest = lane.get("destination")
        if dest and lane.get("capacity", 0) > 0:
            dest_to_lanes.setdefault(dest, []).append(lane_id)

    wh_sku_availability = {}
    for wh_id, stock in inventory.items():
        if isinstance(stock, dict):
            for sku_id, units in stock.items():
                if units > 0:
                    wh_sku_availability.setdefault(sku_id, []).append(wh_id)

    env = FulfillmentEnv(initial_state=deepcopy(state), max_actions=max_actions)
    env.reset()

    # Sort orders by priority (high priority first)
    sorted_orders = sorted(orders.items(), key=lambda x: x[1].get("priority_weight", 0.0), reverse=True)

    action_count = 0
    for order_id, order in sorted_orders:
        # Budget-aware check: stop if remaining budget < remaining orders
        remaining_budget = max_actions - action_count  # finalize_plan doesn't count
        remaining_orders = sum(1 for _, o in sorted_orders[action_count:] if not o.get("terminal_disposition"))
        if remaining_budget <= 0 or remaining_budget < remaining_orders // 2:
            break

        destination = order.get("destination")
        sku_id = order.get("sku_id")
        terminal = order.get("terminal_disposition")

        if terminal:
            continue

        # Try reroute first (most common successful action)
        available = dest_to_lanes.get(destination, [])
        if available:
            lane_id = rng.choice(available)
            action = {"type": "reroute_shipment", "order_id": order_id, "lane_id": lane_id}
            result = env.step(action)
            if result["accepted"]:
                action_count += 1
                continue

        # Try reallocate
        available_wh = wh_sku_availability.get(sku_id, [])
        if available_wh:
            wh_id = rng.choice(available_wh)
            action = {"type": "reallocate_inventory", "order_id": order_id, "warehouse_id": wh_id}
            result = env.step(action)
            if result["accepted"]:
                action_count += 1
                continue

        # Try delay
        delay_tier = rng.choice(["+1 day", "+2 days", "+3 days", "+5 days"])
        action = {"type": "delay_promise", "order_id": order_id, "delay_tier": delay_tier}
        result = env.step(action)
        if result["accepted"]:
            action_count += 1
            continue

    # Always finalize
    env.step({"type": "finalize_plan"})
    return list(env.state["trace"])


def _truncate_trace_to_budget(trace: list[dict], max_actions: int) -> list[dict]:
    """Truncate a trace to fit within budget, ensuring finalize_plan is present.

    This is used to create "early termination" examples from existing traces.
    """
    # Separate finalize_plan from other actions
    non_finalize = [a for a in trace if a.get("type") != "finalize_plan"]
    has_finalize = any(a.get("type") == "finalize_plan" for a in trace)

    # Truncate to max_actions (finalize_plan doesn't count toward budget)
    truncated = non_finalize[:max_actions]

    # Add finalize_plan if not present
    if not has_finalize:
        truncated.append({"type": "finalize_plan"})

    return truncated


def _generate_adversarial_trace(state: dict, max_actions: int, rng: random.Random) -> list[dict]:
    """Generate adversarial traces that exercise diverse action types.

    Unlike diverse traces which randomly pick action types, adversarial traces
    deliberately use harder strategies: compensation for low-priority, delay for
    high-priority, split orders, and multi-action per order.
    """
    orders = state.get("orders", {})
    lanes = state.get("lanes", {})
    inventory = state.get("inventory", {})

    dest_to_lanes = {}
    for lane_id, lane in lanes.items():
        dest = lane.get("destination")
        if dest and lane.get("capacity", 0) > 0:
            dest_to_lanes.setdefault(dest, []).append(lane_id)

    wh_sku_availability = {}
    for wh_id, stock in inventory.items():
        if isinstance(stock, dict):
            for sku_id, units in stock.items():
                if units > 0:
                    wh_sku_availability.setdefault(sku_id, []).append(wh_id)

    env = FulfillmentEnv(initial_state=deepcopy(state), max_actions=max_actions)
    env.reset()

    action_count = 0
    for order_id, order in orders.items():
        if action_count >= max_actions:  # finalize_plan doesn't count
            break

        destination = order.get("destination")
        sku_id = order.get("sku_id")
        terminal = order.get("terminal_disposition")
        priority = order.get("priority_weight", 0.0)

        if terminal:
            continue

        # Adversarial strategy: pick actions that are "harder"
        if priority >= 0.5:
            # High-priority: try delay (counter-intuitive), then reroute
            strategies = ["delay_promise", "reroute_shipment", "offer_compensation"]
        else:
            # Low-priority: try compensation (cheaper), then reallocate
            strategies = ["offer_compensation", "reallocate_inventory", "reroute_shipment"]

        rng.shuffle(strategies)

        for strategy in strategies:
            if action_count >= max_actions:  # finalize_plan doesn't count
                break

            action = None
            if strategy == "reroute_shipment":
                available = dest_to_lanes.get(destination, [])
                if available:
                    action = {"type": "reroute_shipment", "order_id": order_id, "lane_id": rng.choice(available)}

            elif strategy == "reallocate_inventory":
                available_wh = wh_sku_availability.get(sku_id, [])
                if available_wh:
                    action = {"type": "reallocate_inventory", "order_id": order_id, "warehouse_id": rng.choice(available_wh)}

            elif strategy == "delay_promise":
                delay_tier = rng.choice(["+1 day", "+2 days", "+3 days", "+5 days"])
                action = {"type": "delay_promise", "order_id": order_id, "delay_tier": delay_tier}

            elif strategy == "offer_compensation":
                comp_tier = rng.choice(["coupon", "free_shipping", "partial_refund", "full_refund", "none"])
                action = {"type": "offer_compensation", "order_id": order_id, "compensation_tier": comp_tier}

            if action:
                result = env.step(action)
                if result["accepted"]:
                    action_count += 1
                    break  # One action per order for adversarial

    env.step({"type": "finalize_plan"})
    return list(env.state["trace"])


def validate_sft_records(records: list[dict]) -> dict:
    """Validate SFT records: check lane_ids are from available_lanes in prompt."""
    import re
    total = len(records)
    valid = 0
    invalid_records = []

    for i, row in enumerate(records):
        prompt = row["messages"][0]["content"]
        response = row["messages"][1]["content"]

        prompt_lanes = set(re.findall(r"LANE-\d+", prompt))

        try:
            actions = json.loads(response)
            response_lanes = {a.get("lane_id") for a in actions if a.get("lane_id")}
        except json.JSONDecodeError:
            invalid_records.append({"index": i, "reason": "invalid_json"})
            continue

        invalid_lanes = response_lanes - prompt_lanes
        if not invalid_lanes:
            valid += 1
        else:
            invalid_records.append({"index": i, "reason": "invalid_lane_ids", "lanes": sorted(invalid_lanes)})

    return {
        "total": total,
        "valid": valid,
        "invalid": total - valid,
        "valid_rate": round(valid / max(total, 1), 4),
        "invalid_records": invalid_records[:10],  # First 10 for debugging
    }
