from crossborder_fulfillment_rl.world_builder import build_world


def test_build_world_is_deterministic():
    world_a = build_world(seed=11, warehouse_count=4, lane_count=8, country_count=3, sku_count=16)
    world_b = build_world(seed=11, warehouse_count=4, lane_count=8, country_count=3, sku_count=16)
    assert world_a == world_b


def test_build_world_respects_requested_counts():
    world = build_world(seed=13, warehouse_count=5, lane_count=9, country_count=4, sku_count=20)
    assert len(world["warehouses"]) == 5
    assert len(world["lanes"]) == 9
    assert len(world["countries"]) == 4
    assert len(world["skus"]) == 20
