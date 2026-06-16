MANUAL_ADVERSARIAL_TEMPLATES = {
    "mild_lane_jitter": {
        "family": "low_disruption",
        "severity": "mild",
        "event_kinds": ["port_congestion", "carrier_price_surge"],
    },
    "inventory_pinch": {
        "family": "inventory_stress",
        "severity": "medium",
        "event_kinds": ["warehouse_stockout_risk", "vip_deadline_cluster"],
    },
    "carrier_spike": {
        "family": "sla_crisis",
        "severity": "high",
        "event_kinds": ["carrier_price_surge", "port_congestion"],
    },
    "customs_stack": {
        "family": "multi_constraint_conflict",
        "severity": "high",
        "event_kinds": ["customs_inspection_spike", "last_mile_capacity_drop"],
    },
}
