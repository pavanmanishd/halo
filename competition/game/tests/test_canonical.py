"""Rotation, reflection and symbol-renaming invariance of the dedupe key."""

from itertools import permutations

from game.canonical import (
    TRANSFORMS,
    canonical_key,
    item_id,
    relabel_map,
    transform_map,
    transformed_dims,
)
from game.rules import RuleSet
from game.world import GameMap


def two_symbol_map() -> GameMap:
    return GameMap(
        terrain=("#######", "#.....#", "#..G..#", "#.....#", "#######"),
        start=(1, 1),
        keys=(((1, 2), 0), ((1, 3), 1)),
        doors=(((3, 2), 0), ((3, 3), 1)),
        switches=(((1, 4), 0), ((3, 4), 1)),
        bridges=(((2, 5), 0), ((3, 5), 1)),
        bridge_up=((0, True), (1, False)),
    )


def test_every_rigid_transform_keeps_the_canonical_key():
    game_map = GameMap.from_json(
        {
            "rows": ["#######", "#.....#", "#..G..#", "#.....#", "#######"],
            "start": [1, 1],
            "keys": [[1, 2, 0], [1, 3, 1]],
            "doors": [[3, 2, 0], [3, 3, 1]],
            "switches": [[1, 4, 0], [3, 4, 1]],
            "bridges": [[2, 5, 0], [3, 5, 1]],
            "bridge_up": [[0, True], [1, False]],
            "blocks": [],
        }
    )
    rules_a, rules_b = RuleSet(keys="keep"), RuleSet(keys="consume")
    expected = canonical_key(game_map, rules_a, rules_b, 7)
    for transform in TRANSFORMS:
        moved = transform_map(game_map, transform)
        assert moved.height == transformed_dims(transform, game_map.height, game_map.width)[0]
        assert canonical_key(moved, rules_a, rules_b, 7) == expected


def test_symbol_renaming_keeps_the_canonical_key():
    game_map = two_symbol_map()
    rules_a, rules_b = RuleSet(keys="keep", bridges="press_on_exit"), RuleSet(keys="consume", bridges="press_on_exit")
    expected = canonical_key(game_map, rules_a, rules_b, 9)
    for key_order in permutations(range(2)):
        for bridge_order in permutations(range(2)):
            renamed = relabel_map(
                game_map,
                dict(enumerate(key_order)),
                dict(enumerate(bridge_order)),
            )
            assert canonical_key(renamed, rules_a, rules_b, 9) == expected


def test_build_swap_keeps_the_canonical_key():
    game_map = two_symbol_map()
    rules_a, rules_b = RuleSet(keys="keep"), RuleSet(keys="consume")
    assert canonical_key(game_map, rules_a, rules_b, 9) == canonical_key(game_map, rules_b, rules_a, 9)


def test_different_maps_and_limits_differ():
    game_map = two_symbol_map()
    rules_a, rules_b = RuleSet(keys="keep"), RuleSet(keys="consume")
    base = canonical_key(game_map, rules_a, rules_b, 9)
    assert (
        canonical_key(
            game_map.with_overrides(terrain=("#######", "#.....#", "#..G..#", "##....#", "#######")),
            rules_a,
            rules_b,
            9,
        )
        != base
    )
    assert canonical_key(game_map, rules_a, rules_b, 10) != base
    assert canonical_key(game_map, rules_a, rules_b.with_variant("goals", "all"), 9) != base


def test_item_id_is_short_and_stable():
    key = canonical_key(two_symbol_map(), RuleSet(), RuleSet(keys="keep"), 4)
    assert item_id(key) == item_id(key)
    assert len(item_id(key)) == 12
    assert all(character in "0123456789abcdef" for character in item_id(key))
