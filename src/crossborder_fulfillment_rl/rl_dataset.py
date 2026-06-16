import json


def _build_compact_prompt(state: dict, max_actions: int) -> str:
    """Build compact prompt with scenario context (matching sft_dataset.py format)."""
    orders = state.get("orders", {})
    lanes = state.get("lanes", {})

    # Build destination -> lanes mapping
    dest_to_lanes = {}
    for lane_id, lane in lanes.items():
        dest = lane.get("destination")
        if dest:
            dest_to_lanes.setdefault(dest, []).append(lane_id)

    # Compact order format
    order_summary = []
    for order_id, order in list(orders.items())[:20]:
        destination = order.get("destination", "N/A")
        available_lanes = dest_to_lanes.get(destination, [])
        order_summary.append(f"  - {order_id} dest={destination} lanes={available_lanes}")

    context_parts = [
        f"Max actions: {max_actions}",
        f"Orders ({len(orders)}):",
    ]
    context_parts.extend(order_summary)

    scenario_context = "\n".join(context_parts)
    return f"""Repair this fulfillment plan. Generate a JSON array of actions.

{scenario_context}

Rules:
- reroute_shipment: lane_id MUST be from the order's lanes list
- Always end with {{"type":"finalize_plan"}}
- Valid types: reroute_shipment, reallocate_inventory, split_order, delay_promise, offer_compensation, finalize_plan"""


def select_replay_slice(
    rows: list[dict],
    hard_case_cap: float,
    hard_buckets: set[str] | None = None,
) -> list[dict]:
    hard_bucket_set = hard_buckets or {"multi_constraint_conflict", "sla_crisis"}
    hard = [row for row in rows if row["bucket"] in hard_bucket_set]
    standard = [row for row in rows if row["bucket"] not in hard_bucket_set]
    hard_limit = min(len(hard), int(len(rows) * hard_case_cap))
    return [*hard[:hard_limit], *standard[: len(rows) - hard_limit]]


def rescore_rollouts(
    rows: list[dict],
    scales: dict,
    base_penalty: float,
    service_tradeoff_weight: float,
    unresolved_tradeoff_weight: float,
) -> list[dict]:
    from crossborder_fulfillment_rl.reward import compute_plan_score
    from crossborder_fulfillment_rl.verifier import verify_episode

    rescored = []
    for row in rows:
        verifier_result = verify_episode(
            initial_state=row["initial_state"],
            trace=row["trace"],
            final_state=row["final_state"],
            max_actions=row["max_actions"],
        )
        reward_breakdown = compute_plan_score(
            verifier_result=verifier_result,
            final_state=row["final_state"],
            scales=scales,
            base_penalty=base_penalty,
            efficiency_weights=scales["efficiency_weights"],
            service_tradeoff_weight=service_tradeoff_weight,
            unresolved_tradeoff_weight=unresolved_tradeoff_weight,
        )
        rescored.append(
            {
                **row,
                "verifier_result": verifier_result,
                "reward_breakdown": reward_breakdown,
                "final_score": reward_breakdown["final_score"],
                "reward_scales": scales,
            }
        )
    return rescored


def build_rl_records(rows: list[dict]) -> list[dict]:
    """Build RL records for verl training.

    verl's NaiveRewardManager expects:
    - data_item.non_tensor_batch["reward_model"]["ground_truth"] passed to compute_score
    - compute_score(data_source, solution_str, ground_truth, extra_info) signature

    We pack all reward computation inputs into ground_truth.
    """
    records = []
    for row in rows:
        # Build compact prompt with scenario context (matching SFT format)
        initial_state = row["initial_state"]
        if isinstance(initial_state, str):
            initial_state = json.loads(initial_state)
        prompt = _build_compact_prompt(initial_state, row["max_actions"])

        # Pack reward computation inputs into ground_truth
        ground_truth = {
            "initial_state": row["initial_state"] if isinstance(row["initial_state"], str) else json.dumps(row["initial_state"], ensure_ascii=True),
            "final_state": row["final_state"] if isinstance(row["final_state"], str) else json.dumps(row["final_state"], ensure_ascii=True),
            "trace": row["trace"] if isinstance(row["trace"], str) else json.dumps(row["trace"], ensure_ascii=True),
            "reward_scales": row["reward_scales"] if isinstance(row["reward_scales"], str) else json.dumps(row["reward_scales"], ensure_ascii=True),
            "base_penalty": row["base_penalty"],
            "max_actions": row["max_actions"],
        }

        records.append({
            "scenario_id": row["scenario_id"],
            "bucket": row["bucket"],
            "prompt": prompt,
            "final_score": row["final_score"],
            "data_source": row["bucket"],  # verl uses this for reward_fn_key
            "reward_model": {"ground_truth": ground_truth},
            "initial_state": json.dumps(row["initial_state"], ensure_ascii=True) if isinstance(row["initial_state"], dict) else row["initial_state"],
            "trace": json.dumps(row["trace"], ensure_ascii=True) if isinstance(row["trace"], list) else row["trace"],
            "final_state": json.dumps(row["final_state"], ensure_ascii=True) if isinstance(row["final_state"], dict) else row["final_state"],
            "reward_scales": json.dumps(row["reward_scales"], ensure_ascii=True) if isinstance(row["reward_scales"], dict) else row["reward_scales"],
            "base_penalty": row["base_penalty"],
            "max_actions": row["max_actions"],
        })
    return records
