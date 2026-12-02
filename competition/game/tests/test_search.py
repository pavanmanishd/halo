"""Exact search against brute force, and the bounded-negative invariant."""

import pytest
import tiny
from game.search import SearchBudgetExceeded, shortest_win, shortest_witness
from game.verifier import brute_force_witness


def test_single_build_shortest_wins():
    assert shortest_win(tiny.KEYS.level(), tiny.rules(keys="keep"), 10) == 6
    assert shortest_win(tiny.KEYS.level(), tiny.rules(keys="consume"), 10) is None
    assert shortest_win(tiny.KEYS_ONE_DOOR.level(), tiny.rules(keys="consume"), 10) == 6
    assert shortest_win(tiny.BRIDGE.level(), tiny.rules(bridges="press_on_enter"), 12) == 6
    assert shortest_win(tiny.BRIDGE.level(), tiny.rules(bridges="press_on_exit"), 12) == 8
    assert shortest_win(tiny.HAZARD.level(), tiny.rules(hazards="lethal"), 10) is None
    assert shortest_win(tiny.GOALS.level(), tiny.rules(goals="any"), 10) == 2
    assert shortest_win(tiny.GOALS.level(), tiny.rules(goals="all"), 10) == 4


def test_paired_witness_is_the_shortest_and_matches_brute_force():
    cases = [
        (tiny.KEYS, tiny.rules(keys="consume"), tiny.rules(keys="keep"), 8),
        (tiny.BRIDGE, tiny.rules(bridges="press_on_enter"), tiny.rules(bridges="press_on_exit"), 7),
        (tiny.BRIDGE_UP, tiny.rules(bridges="press_on_enter"), tiny.rules(bridges="press_on_exit"), 7),
        (tiny.HAZARD, tiny.rules(hazards="lethal"), tiny.rules(hazards="decorative"), 6),
        (tiny.GOALS, tiny.rules(goals="any"), tiny.rules(goals="all"), 6),
    ]
    for game_map, rules_a, rules_b, limit in cases:
        level = game_map.level()
        found = shortest_witness(level, rules_a, rules_b, limit)
        brute = brute_force_witness(level, rules_a, rules_b, limit)
        assert found is not None and brute is not None
        assert len(found) == len(brute)
        assert len(found) <= limit


def test_no_witness_when_the_difference_is_unobservable():
    level = tiny.KEYS_ONE_DOOR.level()
    assert shortest_witness(level, tiny.rules(keys="consume"), tiny.rules(keys="keep"), 10) is None
    assert shortest_witness(level, tiny.rules(), tiny.rules(), 10) is None


def test_limit_bounds_the_certificate():
    level = tiny.KEYS.level()
    rules_a, rules_b = tiny.rules(keys="consume"), tiny.rules(keys="keep")
    assert shortest_witness(level, rules_a, rules_b, 5) is None
    assert shortest_witness(level, rules_a, rules_b, 6) is not None


def test_budget_failure_is_loud():
    level = tiny.KEYS.level()
    with pytest.raises(SearchBudgetExceeded):
        shortest_witness(level, tiny.rules(keys="consume"), tiny.rules(keys="keep"), 10, max_nodes=1)
    with pytest.raises(SearchBudgetExceeded):
        shortest_win(level, tiny.rules(keys="keep"), 10, max_nodes=1)
