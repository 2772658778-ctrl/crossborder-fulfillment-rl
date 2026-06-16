def measure_action_legality(outputs: list[str], parse_flags: list[bool]) -> float:
    if not outputs:
        return 0.0
    legal = sum(1 for flag in parse_flags if flag)
    return round(legal / len(outputs), 4)


def checkpoint_is_acceptable(metrics: dict, action_threshold: float = 0.95, state_threshold: float = 0.85) -> bool:
    return metrics["action_legality"] >= action_threshold and metrics["state_continuation"] >= state_threshold
