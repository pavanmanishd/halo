"""Generator invariants: certified labels, balance, held-out combos, dedupe and determinism."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from game.evaluate import evaluate
from game.generate import EVAL_SETS, TRAIN_SETS, generate_items, summarize
from game.prompts import ANSWERS, STYLES, render_messages, rule_lists
from game.responders import SolverResponder
from game.verifier import verify_item


@pytest.fixture(scope="module")
def train_items():
    return generate_items("train", 41, 6, 6, verbose=False)


@pytest.fixture(scope="module")
def eval_items():
    return generate_items("eval", 7000, 20, 20, verbose=False)


def test_every_label_is_certified(train_items, eval_items):
    for item in train_items + eval_items:
        verify_item(item)
        assert item.limit <= 14
        assert item.changed in item.features
        assert item.item_id and len(item.item_id) == 12


def test_classes_are_balanced(train_items):
    assert sum(item.witness is not None for item in train_items) == 6
    assert sum(item.witness is None for item in train_items) == 6


def test_none_invariant(train_items):
    for item in train_items:
        if item.witness is None:
            winnable = [item.winnable_a, item.winnable_b]
            if item.none_kind == "equivalent":
                assert all(value is not None for value in winnable)
            elif item.none_kind == "unreachable":
                assert all(value is None for value in winnable)
            else:
                raise AssertionError(item.none_kind)
        else:
            assert item.winner in ("A", "B")
            assert item.optimal == len(item.witness) <= item.limit
            assert item.none_kind is None


def test_feature_sets_are_split_and_disjoint(train_items, eval_items):
    train_sets = {item.features for item in train_items}
    eval_sets = {item.features for item in eval_items}
    assert train_sets <= set(TRAIN_SETS)
    assert eval_sets <= set(EVAL_SETS)
    assert not train_sets & eval_sets


def test_topologies_are_held_out(train_items, eval_items):
    assert "spiral" not in {item.topology for item in train_items}
    assert "spiral" in {item.topology for item in eval_items}


def test_generation_is_deterministic():
    first = generate_items("train", 777, 3, 3, verbose=False)
    second = generate_items("train", 777, 3, 3, verbose=False)
    assert [item.item_id for item in first] == [item.item_id for item in second]
    assert [item.to_json() for item in first] == [item.to_json() for item in second]


def test_generation_is_deterministic_across_hash_seeds():
    root = Path(__file__).resolve().parents[1]
    code = (
        "from game.generate import generate_items; "
        "print([item.item_id for item in generate_items('train', 12, 2, 2, verbose=False)])"
    )
    outputs = []
    for hash_seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(root)}
        result = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        outputs.append(result.stdout)
    assert outputs[0] == outputs[1]


def test_ids_are_unique():
    items = generate_items("train", 99, 12, 12, verbose=False)
    assert len({item.item_id for item in items}) == len(items)


def test_prompts_render_one_rule_difference(train_items):
    for item in train_items:
        rules = rule_lists(item)
        assert len(rules["A"]) == len(rules["B"])
        differences = [left != right for left, right in zip(rules["A"][1:], rules["B"][1:], strict=True)]
        assert sum(differences) == 1, (item.item_id, item.changed)
        messages = render_messages(item)
        assert [message["role"] for message in messages] == ["system", "user"]
        assert "BUILD A RULES" in messages[1]["content"]
        assert "BUILD B RULES" in messages[1]["content"]
        assert "A:" in messages[1]["content"]
        assert "B:" in messages[1]["content"]
        assert "none" in messages[1]["content"]
        assert len(messages[1]["content"]) < 8000


def test_prompt_styles_all_render(train_items):
    item = train_items[0]
    for style in STYLES:
        messages = render_messages(item, style)
        assert messages[0]["role"] == "system"
        assert "A:" in messages[1]["content"]
        assert "B:" in messages[1]["content"]
        assert "none" in messages[1]["content"]
        assert str(item.limit) in messages[1]["content"]


def test_answer_contract_has_no_dual_build_template():
    for style in STYLES:
        contract = ANSWERS[style]
        assert " / " not in contract, style
        for line in contract.splitlines():
            assert not ("A: <" in line and "B: <" in line), (style, line)


def test_summary_counts(train_items):
    summary = summarize(train_items)
    assert summary["items"] == len(train_items)
    assert summary["witness"] + summary["none"] == len(train_items)
    assert sum(summary["changed"].values()) == len(train_items)


def test_solver_is_a_perfect_oracle(eval_items):
    report = evaluate(SolverResponder(), seeds=[0], n_witness=4, n_none=4, seed_base=7000)
    assert report["score"] == 1.0
    assert report["witness_accuracy"] == 1.0
    assert report["none_accuracy"] == 1.0
    assert report["excess_moves"] == 0.0
    assert report["per_seed"][0]["n_witness"] == 4
    assert report["per_seed"][0]["n_none"] == 4
