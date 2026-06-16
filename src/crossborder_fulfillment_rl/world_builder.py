import json
import random
from pathlib import Path


def build_world(seed: int, warehouse_count: int, lane_count: int, country_count: int, sku_count: int) -> dict:
    rng = random.Random(seed)
    slices = ["slice-a", "slice-b", "slice-c"]
    countries = [f"COUNTRY-{index:02d}" for index in range(country_count)]
    warehouses = [f"WH-{index:03d}" for index in range(warehouse_count)]
    skus = [f"SKU-{index:05d}" for index in range(sku_count)]
    warehouse_slices = {warehouse_id: slices[index % len(slices)] for index, warehouse_id in enumerate(warehouses)}
    country_slices = {country_id: slices[index % len(slices)] for index, country_id in enumerate(countries)}
    lanes = []
    for index in range(lane_count):
        slice_id = slices[index % len(slices)]
        slice_warehouses = [warehouse_id for warehouse_id, value in warehouse_slices.items() if value == slice_id]
        slice_countries = [country_id for country_id, value in country_slices.items() if value == slice_id]
        lanes.append(
            {
                "lane_id": f"LANE-{index:04d}",
                "origin": rng.choice(slice_warehouses),
                "destination": rng.choice(slice_countries),
                "capacity": rng.randint(20, 80),
                "base_cost": rng.randint(4, 18),
                "transit_days": rng.randint(3, 11),
                "slice_id": slice_id,
            }
        )
    return {
        "countries": countries,
        "warehouses": warehouses,
        "skus": skus,
        "lanes": lanes,
        "warehouse_slices": warehouse_slices,
        "country_slices": country_slices,
    }


def dump_world(world: dict, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(world, ensure_ascii=True, indent=2), encoding="utf-8")
    return path
