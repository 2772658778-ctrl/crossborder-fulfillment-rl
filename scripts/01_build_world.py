from pathlib import Path

from crossborder_fulfillment_rl.config import load_yaml
from crossborder_fulfillment_rl.world_builder import build_world, dump_world


if __name__ == "__main__":
    config = load_yaml("configs/world.yaml")
    world = build_world(**config)
    dump_world(world, Path("data/processed/worlds/world.json"))
    print(f"World built: {len(world['warehouses'])} warehouses, {len(world['lanes'])} lanes, {len(world['countries'])} countries, {len(world['skus'])} SKUs")
