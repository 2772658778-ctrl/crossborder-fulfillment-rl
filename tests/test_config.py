from pathlib import Path

from crossborder_fulfillment_rl.config import load_yaml


def test_load_yaml_roundtrip(tmp_path: Path):
    path = tmp_path / "sample.yaml"
    path.write_text("train:\n  seed: 7\n", encoding="utf-8")

    payload = load_yaml(path)

    assert payload["train"]["seed"] == 7
