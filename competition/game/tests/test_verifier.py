"""Answer parsing, replay scoring and the label verifier."""

from dataclasses import replace

import pytest
import tiny
from game.generate import generate_items
from game.items import Item
from game.rules import RuleSet
from game.search import shortest_witness
from game.verifier import parse_answer, reward, score_item, verify_item


@pytest.fixture(scope="module")
def samples():
    items = generate_items("train", 5, 3, 3, verbose=False)
    witness = next(item for item in items if item.witness is not None)
    none = next(item for item in items if item.witness is None)
    return witness, none


def test_parse_formats():
    assert parse_answer("A: U D L").kind == "witness"
    assert parse_answer("A: U D L").actions == ("U", "D", "L")
    assert parse_answer("build b: up, left, right").build == "B"
    assert parse_answer("B - w d").actions == ("W", "D")
    assert parse_answer("none").kind == "none"
    assert parse_answer("None.").kind == "none"
    assert parse_answer("Answer: none").kind == "none"
    assert parse_answer("`A: U`").kind == "witness"
    assert parse_answer("**B:** R R").build == "B"
    assert parse_answer("A: up up stay").actions == ("U", "U", "W")


def test_parse_rejects_garbage():
    assert parse_answer("").kind == "error"
    assert parse_answer("I think build A wins").kind == "error"
    assert parse_answer("A: U X").kind == "error"
    assert parse_answer("A:").kind == "error"


def test_parse_finds_a_late_answer_line_loosely():
    parsed = parse_answer("Let me trace both builds.\nB: R R L\nThat should close the bridge.")
    assert parsed.kind == "witness"
    assert parsed.build == "B"
    assert parsed.loose is True


def test_solver_answers_score_perfectly(samples):
    witness, none = samples
    assert score_item(witness, witness.answer()).correct
    assert score_item(witness, witness.answer()).excess == 0
    assert score_item(none, "none").correct
    assert reward(witness, witness.answer()) == 1.0
    assert reward(none, "none") == 1.0


def test_none_on_a_witness_is_wrong(samples):
    witness, _ = samples
    score = score_item(witness, "none")
    assert not score.correct
    assert not score.valid
    assert reward(witness, "none") == 0.0


def test_actions_on_a_none_item_are_wrong(samples):
    _, none = samples
    score = score_item(none, "A: U")
    assert not score.correct
    assert reward(none, "A: U") == 0.0


def test_wrong_build_label_is_invalid(samples):
    witness, _ = samples
    other = "B" if witness.winner == "A" else "A"
    answer = f"{other}: {' '.join(witness.witness)}"
    score = score_item(witness, answer)
    assert not score.correct
    assert not score.valid
    assert score.excess is None


def test_over_the_limit_is_invalid(samples):
    witness, _ = samples
    padded = ("W",) * (witness.limit + 1 - witness.optimal)
    actions = padded + witness.witness
    answer = f"{witness.winner}: {' '.join(actions)}"
    score = score_item(witness, answer)
    assert not score.correct
    assert not score.valid


def test_wait_prefix_is_valid_with_excess(samples):
    witness, _ = samples
    if witness.optimal >= witness.limit:
        pytest.skip("item has no slack")
    answer = f"{witness.winner}: W {' '.join(witness.witness)}"
    score = score_item(witness, answer)
    assert score.correct
    assert score.excess == 1
    assert 0.5 <= reward(witness, answer) < 1.0


def test_verify_item_accepts_generated_items(samples):
    for item in samples:
        verify_item(item)


def test_verify_item_rejects_a_tampered_limit(samples):
    witness, _ = samples
    with pytest.raises(ValueError):
        verify_item(replace(witness, limit=witness.optimal - 1))


def test_verify_item_rejects_a_tampered_winner(samples):
    witness, _ = samples
    other = "B" if witness.winner == "A" else "A"
    with pytest.raises(ValueError):
        verify_item(replace(witness, winner=other))


def test_reward_tiers_use_the_excess():
    item = Item(
        item_id="x",
        split="test",
        topology="tiny",
        features=("goals",),
        changed="goals",
        limit=4,
        witness=("R", "R"),
        winner="A",
        optimal=2,
        winnable_a=2,
        winnable_b=None,
        none_kind=None,
        game_map=tiny.GOALS,
        rules_a=RuleSet(goals="any"),
        rules_b=RuleSet(goals="all"),
    )
    assert reward(item, "A: R R") == 1.0
    assert 0.5 <= reward(item, "A: W R R") < 1.0
    assert reward(item, "A: U") == 0.0


def test_shortest_witness_is_used_by_the_item():
    items = generate_items("train", 8, 4, 0, verbose=False)
    for item in items:
        found = shortest_witness(item.game_map.level(), item.rules_a, item.rules_b, item.limit)
        assert found is not None and len(found) == item.optimal
