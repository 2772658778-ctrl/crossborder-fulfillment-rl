from crossborder_fulfillment_rl.sft_dataset import build_sft_records


def test_build_sft_records_uses_trajectory_sources():
    baseline = [{"source": "baseline", "trace": [{"type": "delay_promise"}, {"type": "finalize_plan"}]} for _ in range(7)]
    adversarial = [{"source": "adversarial", "trace": [{"type": "offer_compensation"}, {"type": "finalize_plan"}]} for _ in range(3)]
    records = build_sft_records(baseline_rows=baseline, adversarial_rows=adversarial)
    assert [row["source"] for row in records].count("baseline") == 7
    assert [row["source"] for row in records].count("adversarial") == 3


def test_build_sft_records_serializes_full_trace_into_messages():
    rows = build_sft_records(
        baseline_rows=[{"source": "baseline", "scenario_id": "s-1", "trace": [{"type": "delay_promise"}, {"type": "finalize_plan"}]}],
        adversarial_rows=[],
    )
    assert rows[0]["messages"][0]["role"] == "user"
    assert rows[0]["messages"][-1]["role"] == "assistant"
    assert "finalize_plan" in rows[0]["messages"][-1]["content"]
