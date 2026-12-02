"""Deterministic step semantics for every mechanic variant."""

import random

import game.maps as maps
import tiny
from game.transition import step
from game.world import ALIVE, LOST, WON, initial_state


def run(game_map, rules, actions):
    level = game_map.level()
    state, status = initial_state(level)
    for action in actions:
        state, status = step(level, rules, state, status, action)
    return state, status


def test_wall_and_wait_are_no_ops():
    state, status = run(tiny.ROOM, tiny.rules(), ["U"])
    assert status == ALIVE
    assert state.pos == (1, 1)
    state, status = run(tiny.ROOM, tiny.rules(), ["W", "W"])
    assert status == ALIVE
    assert state.pos == (1, 1)


def test_consume_spends_the_key_and_keep_does_not():
    actions = ["R"] * 6
    consumed, status = run(tiny.KEYS, tiny.rules(keys="consume"), actions)
    assert status == ALIVE
    assert consumed.pos == (1, 5)
    assert consumed.doors == frozenset({(1, 4)})
    kept, status = run(tiny.KEYS, tiny.rules(keys="keep"), actions)
    assert status == WON


def test_one_door_makes_consume_and_keep_identical():
    actions = ["R"] * 6
    assert run(tiny.KEYS_ONE_DOOR, tiny.rules(keys="consume"), actions)[1] == WON
    assert run(tiny.KEYS_ONE_DOOR, tiny.rules(keys="keep"), actions)[1] == WON


def test_closed_door_without_key_blocks():
    state, status = run(tiny.DOOR_NO_KEY, tiny.rules(keys="keep"), ["R", "R", "R"])
    assert status == ALIVE
    assert state.pos == (1, 3)


def test_bridge_toggles_on_enter_and_on_exit():
    level = tiny.BRIDGE.level()
    state, status = initial_state(level)
    state, status = step(level, tiny.rules(bridges="press_on_enter"), state, status, "R")
    state, status = step(level, tiny.rules(bridges="press_on_enter"), state, status, "R")
    assert state.pos == (1, 3)
    assert 0 in state.bridges

    state, status = initial_state(level)
    state, status = step(level, tiny.rules(bridges="press_on_exit"), state, status, "R")
    state, status = step(level, tiny.rules(bridges="press_on_exit"), state, status, "R")
    assert state.pos == (1, 3)
    assert 0 not in state.bridges
    state, status = step(level, tiny.rules(bridges="press_on_exit"), state, status, "L")
    assert state.pos == (1, 2)
    assert 0 in state.bridges


def test_bridge_timing_decides_whether_the_direct_route_wins():
    direct = ["R"] * 6
    assert run(tiny.BRIDGE, tiny.rules(bridges="press_on_enter"), direct)[1] == WON
    assert run(tiny.BRIDGE, tiny.rules(bridges="press_on_exit"), direct)[1] == ALIVE
    assert run(tiny.BRIDGE_UP, tiny.rules(bridges="press_on_enter"), direct)[1] == ALIVE
    assert run(tiny.BRIDGE_UP, tiny.rules(bridges="press_on_exit"), direct)[1] == WON


def test_exit_press_needs_a_successful_move():
    state, status = run(tiny.BRIDGE, tiny.rules(bridges="press_on_exit"), ["R", "R", "R", "R"])
    assert status == ALIVE
    assert state.pos == (1, 3)
    assert 0 not in state.bridges


def test_ice_stops_on_a_switch_or_slides_through_it():

    chamber = maps.ice_chamber(random.Random(0), "witness").freeze()
    level = chamber.level()
    switch_pos = next(iter(level.switch_at))
    goal_col = next(iter(level.goals))[1]
    side = "R" if goal_col > switch_pos[1] else "L"
    stopped, status = run(chamber, tiny.rules(ice="stop_on_switch"), ["R"])
    assert status == ALIVE
    assert stopped.pos == switch_pos
    assert 0 in stopped.bridges
    slid, status = run(chamber, tiny.rules(ice="slide_through_switch"), ["R"])
    assert status == ALIVE
    assert slid.pos == (1, level.width - 2)
    assert 0 in slid.bridges
    assert run(chamber, tiny.rules(ice="stop_on_switch"), ["R", "D", side])[1] == WON
    assert run(chamber, tiny.rules(ice="slide_through_switch"), ["R", "D", side])[1] == ALIVE


def test_ice_none_chamber_reaches_the_goal_in_both_builds():

    chamber = maps.ice_chamber(random.Random(0), "none").freeze()
    assert run(chamber, tiny.rules(ice="stop_on_switch"), ["R"])[1] == WON
    assert run(chamber, tiny.rules(ice="slide_through_switch"), ["R"])[1] == WON


def test_blocks_push_one_or_a_chain():
    single = tiny.rules(blocks="push_single")
    state, _ = run(tiny.BLOCKS, single, ["R", "R"])
    assert state.pos == (1, 2)
    assert state.blocks == frozenset({(1, 3), (1, 4)})

    chain = tiny.rules(blocks="push_chain")
    state, _ = run(tiny.BLOCKS, chain, ["R", "R"])
    assert state.pos == (1, 3)
    assert state.blocks == frozenset({(1, 4), (1, 5)})


def test_one_block_pushes_under_both_variants():
    for variant in ("push_single", "push_chain"):
        state, _ = run(tiny.BLOCKS_ONE, tiny.rules(blocks=variant), ["R", "R"])
        assert state.pos == (1, 3)
        assert state.blocks == frozenset({(1, 4)})


def test_spikes_lose_or_do_not():
    lethal, status = run(tiny.HAZARD, tiny.rules(hazards="lethal"), ["R", "R"])
    assert status == LOST
    assert lethal.pos == (1, 3)
    _, status = run(tiny.HAZARD, tiny.rules(hazards="decorative"), ["R", "R", "R", "R"])
    assert status == WON


def test_goals_any_or_all():
    state, status = run(tiny.GOALS, tiny.rules(goals="any"), ["R", "R"])
    assert status == WON
    assert state.goals_done == frozenset({(1, 3)})
    state, status = run(tiny.GOALS, tiny.rules(goals="all"), ["R", "R"])
    assert status == ALIVE
    state, status = run(tiny.GOALS, tiny.rules(goals="all"), ["R", "R", "R", "R"])
    assert status == WON
    assert state.goals_done == frozenset({(1, 3), (1, 5)})


def test_status_is_absorbing():
    level = tiny.HAZARD.level()
    rules = tiny.rules(hazards="decorative")
    state, status = run(tiny.HAZARD, rules, ["R", "R", "R", "R"])
    assert status == WON
    after, status_after = step(level, rules, state, status, "D")
    assert status_after == WON
    assert after == state


def test_keys_are_taken_once():
    state, _ = run(tiny.KEYS, tiny.rules(keys="keep"), ["R", "R"])
    assert state.keys == (1,)
    assert state.taken == frozenset({(1, 3)})
