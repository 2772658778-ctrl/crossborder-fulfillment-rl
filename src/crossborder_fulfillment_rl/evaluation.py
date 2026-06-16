def bucket_scenario(scenario: dict) -> str:
    """Map scenario to evaluation bucket.

    Uses the family field directly if available (set by scenario builder).
    Falls back to event_kinds heuristic for legacy compatibility.
    """
    family = scenario.get("family")
    if family in {"low_disruption", "inventory_stress", "multi_constraint_conflict", "sla_crisis"}:
        return family

    # Fallback: event_kinds heuristic
    event_kinds = set(scenario.get("event_kinds", []))
    if {"customs_inspection_spike", "last_mile_capacity_drop"} <= event_kinds:
        return "multi_constraint_conflict"
    if {"warehouse_stockout_risk", "vip_deadline_cluster"} <= event_kinds:
        return "inventory_stress"
    if "warehouse_stockout_risk" in event_kinds:
        return "inventory_stress"
    if "vip_deadline_cluster" in event_kinds:
        return "sla_crisis"
    return "low_disruption"


def _safe_get(row: dict, *keys, default=0.0):
    """Safely get nested value from dict, returning default if None or missing."""
    val = row
    for key in keys:
        if not isinstance(val, dict):
            return default
        val = val.get(key)
        if val is None:
            return default
    return val


def summarize_episode_scores(rows: list[dict]) -> dict:
    if not rows:
        return {"episode_count": 0, "mean_final_score": 0.0, "bucket_metrics": {}}
    bucket_metrics = {}
    for bucket in sorted({row["bucket"] for row in rows}):
        subset = [row for row in rows if row["bucket"] == bucket]
        n = len(subset)
        bucket_metrics[bucket] = {
            "episode_count": n,
            "mean_final_score": round(sum(row.get("final_score", -100.0) for row in subset) / n, 4),
            "mean_service_score": round(sum(_safe_get(row, "reward_breakdown", "service_score") for row in subset) / n, 4),
            "mean_efficiency_score": round(sum(_safe_get(row, "reward_breakdown", "efficiency_score") for row in subset) / n, 4),
            "legality_pass_rate": round(
                sum(1 for row in subset if _safe_get(row, "verifier_result", "legality", "passed", default=False)) / n,
                4,
            ),
        }
    total = len(rows)
    return {
        "episode_count": total,
        "mean_final_score": round(sum(row.get("final_score", -100.0) for row in rows) / total, 4),
        "mean_service_score": round(sum(_safe_get(row, "reward_breakdown", "service_score") for row in rows) / total, 4),
        "mean_efficiency_score": round(sum(_safe_get(row, "reward_breakdown", "efficiency_score") for row in rows) / total, 4),
        "bucket_metrics": bucket_metrics,
    }
