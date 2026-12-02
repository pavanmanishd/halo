"""Map validation, compiled level lookups and text rendering."""

import pytest
from game.world import GameMap, Level


def test_render_shows_terrain_and_object():
    game_map = GameMap(
        terrain=("######", "#.**.#", "#...G#", "######"),
        start=(1, 1),
        switches=(((1, 2), 0),),
        bridges=(((2, 3), 0),),
        bridge_up=((0, False),),
    )
    rows = game_map.level().render((1, 1))
    assert rows[1].split() == ["#.", ".p", "*s", "*.", "..", "#."]
    assert rows[2].split() == ["#.", "..", "..", ".b", "G.", "#."]


def test_json_round_trip():
    game_map = GameMap(
        terrain=("#####", "#..G#", "#####"),
        start=(1, 1),
        keys=(((1, 2), 0),),
        doors=(((1, 3), 0),),
    )
    assert GameMap.from_json(game_map.to_json()) == game_map


def test_missing_goal_is_refused():
    with pytest.raises(ValueError):
        GameMap(terrain=("###", "#.#", "###"), start=(1, 1))


def test_unknown_terrain_is_refused():
    with pytest.raises(ValueError):
        GameMap(terrain=("###", "#x#", "##G"), start=(1, 1))


def test_two_objects_on_one_cell_is_refused():
    with pytest.raises(ValueError):
        GameMap(
            terrain=("####", "#.G#", "####"),
            start=(1, 1),
            keys=(((1, 2), 0),),
            doors=(((1, 2), 0),),
        )


def test_block_on_wall_is_refused():
    with pytest.raises(ValueError):
        GameMap(terrain=("####", "#.G#", "####"), start=(1, 1), blocks=((0, 0),))


def test_start_on_object_is_refused():
    with pytest.raises(ValueError):
        GameMap(terrain=("#####", "#..G#", "#####"), start=(1, 1), keys=(((1, 1), 0),))


def test_level_labels_are_stable():
    game_map = GameMap(
        terrain=("#######", "#.....#", "#.....#", "#....G#", "#######"),
        start=(1, 1),
        keys=(((1, 2), 1), ((1, 3), 0)),
        doors=(((1, 4), 0), ((1, 5), 1)),
        bridges=(((2, 2), 0), ((2, 3), 1)),
        switches=(((2, 4), 0), ((2, 5), 1)),
        bridge_up=((0, True), (1, False)),
    )
    level = Level(game_map)
    assert level.key_labels[0] == "k"
    assert level.key_labels[1] == "l"
    assert level.door_labels[0] == "d"
    assert level.bridge_labels[1] == "c"
    assert level.initial_bridges == frozenset({0})
