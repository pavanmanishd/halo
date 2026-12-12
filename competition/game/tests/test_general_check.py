"""General-capability retention check: dataset shape, deterministic graders, and eval CLI integration."""

import json
import re

import pytest
from game import general_check
from game.evaluate import main
from game.responders import Responder


class _StubResponder(Responder):
    name = "stub"

    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = mapping

    def answer_prompts(self, prompts, *, max_new_tokens=None):
        return [self.mapping.get(messages[0]["content"], "") for messages in prompts]


def test_general_check_dataset_is_balanced_across_five_areas():
    items = general_check.load_items()
    assert len(items) == 40
    by_area: dict[str, int] = {}
    for item in items:
        by_area[item["area"]] = by_area.get(item["area"], 0) + 1
        if item["kind"] == "regex":
            re.compile(item["pattern"])
    assert by_area == {"code": 8, "instruction": 8, "knowledge": 8, "math": 8, "tool": 8}


def test_general_check_grades_every_kind():
    items = {item["id"]: item for item in general_check.load_items()}
    assert general_check.score_answer(items["ins-1"], "Ready!") is True
    assert general_check.score_answer(items["ins-1"], "not ready") is False
    assert general_check.score_answer(items["ins-2"], "Blue waves crash at dawn.") is True
    assert general_check.score_answer(items["ins-2"], "Blue waves.") is False
    assert general_check.score_answer(items["knw-1"], "The capital of Australia is Canberra.") is True
    assert general_check.score_answer(items["knw-1"], "Sydney") is False
    assert general_check.score_answer(items["mth-1"], "391") is True
    assert general_check.score_answer(items["mth-1"], "3910") is False
    assert general_check.score_answer(items["tol-5"], '{"ok": true}') is True
    assert general_check.score_answer(items["tol-5"], '{"ok": false}') is False
    with pytest.raises(ValueError, match="unknown check kind"):
        general_check.score_answer({"kind": "bogus"}, "x")


def test_general_check_run_aggregates_by_area():
    items = general_check.load_items()
    answers = {
        items[0]["prompt"]: "ready",
        items[8]["prompt"]: "Canberra",
    }
    report = general_check.run(_StubResponder(answers), items)
    assert report["count"] == 40
    assert report["passed"] == 2
    assert report["score"] == pytest.approx(2 / 40)
    assert report["by_area"]["instruction"] == pytest.approx(1 / 8)
    assert report["by_area"]["knowledge"] == pytest.approx(1 / 8)
    assert report["by_area"]["math"] == 0.0


def test_evaluate_cli_supports_general_check_flag(tmp_path):
    out = tmp_path / "report.json"
    code = main(
        [
            "--model",
            "dummy:none",
            "--seeds",
            "1",
            "--n-witness",
            "1",
            "--n-none",
            "1",
            "--general-check",
            "--out",
            str(out),
            "--quiet",
        ]
    )
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["general_check"]["count"] == 40
    assert set(report["general_check"]["by_area"]) == {"code", "instruction", "knowledge", "math", "tool"}
