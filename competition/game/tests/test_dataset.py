"""Halo dataset row shapes and verifier-backed rewards."""

import json

from game.dataset import grpo_candidates, grpo_row, sft_row
from game.generate import generate_items
from game.verifier import reward

ITEMS = generate_items("train", 31, 4, 4, verbose=False)


def test_sft_rows_are_halo_conversations():
    for item in ITEMS:
        row = sft_row(item)
        json.dumps(row)
        messages = row["prompt"]
        assert [message["role"] for message in messages] == ["system", "user", "assistant"]
        assert messages[-1]["content"] == item.answer()
        assert row["item_id"] == item.item_id


def test_grpo_rows_hold_a_positive_and_a_negative():
    for item in ITEMS:
        row = grpo_row(item)
        assert row is not None
        assert len(row["completions"]) == len(row["rewards"]) == 4
        assert all(len(completion) == 1 and completion[0]["role"] == "assistant" for completion in row["completions"])
        assert 1.0 in row["rewards"]
        assert 0.0 in row["rewards"]
        assert len(set(row["rewards"])) >= 2
        for completion, value in zip(row["completions"], row["rewards"], strict=True):
            assert reward(item, completion[0]["content"]) == value


def test_grpo_candidates_follow_the_verifier():
    for item in ITEMS:
        candidates = grpo_candidates(item)
        values = [reward(item, candidate) for candidate in candidates]
        assert values[0] == 1.0
        assert candidates[0] == item.answer()
        assert len(candidates) == 4
