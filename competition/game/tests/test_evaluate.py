"""The one-command evaluator with dummy responders and dump output."""

import json

import pytest
from game.evaluate import evaluate, main
from game.generate import generate_items
from game.responders import (
    ConstantResponder,
    NoneResponder,
    RandomResponder,
    RandomSearchResponder,
    SolverResponder,
    resolve_checkpoint,
)


def test_solver_scores_one():
    report = evaluate(SolverResponder(), seeds=[0, 1], n_witness=5, n_none=5, seed_base=7000)
    assert report["score"] == 1.0
    assert report["witness_accuracy"] == report["none_accuracy"] == 1.0
    assert report["excess_moves"] == 0.0
    assert report["pooled"]["valid_rate"] == 1.0
    assert len(report["per_seed"]) == 2
    assert report["per_seed"][0]["n_witness"] == 5
    assert report["per_seed"][0]["n_none"] == 5


def test_always_none_gets_only_the_none_half():
    report = evaluate(NoneResponder(), seeds=[0], n_witness=5, n_none=5, seed_base=7000)
    assert report["witness_accuracy"] == 0.0
    assert report["none_accuracy"] == 1.0
    assert report["score"] == 0.5
    assert report["excess_moves"] is None
    assert report["pooled"]["format_error_rate"] == 0.0


def test_constant_answer_is_a_format_clean_miss():
    report = evaluate(ConstantResponder("A: U"), seeds=[0], n_witness=3, n_none=3, seed_base=7000)
    assert report["score"] == 0.0
    assert report["witness_accuracy"] == 0.0
    assert report["none_accuracy"] == 0.0
    assert report["pooled"]["format_error_rate"] == 0.0


def test_random_play_scores_zero_and_repeats():
    first = evaluate(RandomResponder(seed=2), seeds=[0], n_witness=6, n_none=6, seed_base=7000)
    second = evaluate(RandomResponder(seed=2), seeds=[0], n_witness=6, n_none=6, seed_base=7000)
    assert first["score"] == second["score"] == 0.0
    assert first["none_accuracy"] == 0.0


def test_random_search_beats_random_play_without_false_positives():
    report = evaluate(RandomSearchResponder(seed=2, trials=64), seeds=[0], n_witness=6, n_none=6, seed_base=7000)
    assert report["none_accuracy"] == 1.0
    assert report["witness_accuracy"] > 0.0


def test_dump_matches_the_item_stream(tmp_path):
    dump = tmp_path / "items.jsonl"
    evaluate(SolverResponder(), seeds=[0], n_witness=3, n_none=3, seed_base=7000, dump_path=str(dump))
    rows = [json.loads(line) for line in dump.read_text().splitlines()]
    items = generate_items("eval", 7000, 3, 3, verbose=False)
    assert [row["item_id"] for row in rows] == [item.item_id for item in items]
    assert all(row["correct"] for row in rows)


def test_main_writes_report_and_dump_into_a_fresh_directory(tmp_path):
    (tmp_path / "fresh").mkdir()
    report_path = tmp_path / "fresh" / "out" / "report.json"
    dump_path = tmp_path / "fresh" / "out" / "items.jsonl"
    assert (
        main(
            [
                "--model",
                "dummy:solver",
                "--seeds",
                "1",
                "--n-witness",
                "2",
                "--n-none",
                "2",
                "--out",
                str(report_path),
                "--dump",
                str(dump_path),
                "--quiet",
            ]
        )
        == 0
    )
    assert json.loads(report_path.read_text())["score"] == 1.0
    assert len(dump_path.read_text().splitlines()) == 4


def test_slices_split_by_topology_and_mechanic():
    report = evaluate(SolverResponder(), seeds=[0], n_witness=8, n_none=8, seed_base=7000)
    assert any(name.startswith("topology:") for name in report["slices"])
    assert any(name.startswith("changed:") for name in report["slices"])
    for summary in report["slices"].values():
        assert summary["n"] >= 1


def test_adapter_directory_resolves_to_its_base(tmp_path):
    adapter = tmp_path / "checkpoint-500"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507"})
    )
    assert resolve_checkpoint(str(adapter), None) == ("Qwen/Qwen3-4B-Instruct-2507", str(adapter))
    assert resolve_checkpoint("Qwen/Qwen3-4B-Instruct-2507", str(adapter)) == (
        "Qwen/Qwen3-4B-Instruct-2507",
        str(adapter),
    )
    merged = tmp_path / "merged"
    merged.mkdir()
    assert resolve_checkpoint(str(merged), None) == (str(merged), None)
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError):
        resolve_checkpoint(str(broken), None)
