"""Tiny hand-built maps and rule sets shared by the tests."""

from game.rules import RuleSet
from game.world import GameMap


def rules(**overrides) -> RuleSet:
    return RuleSet(**overrides)


def game_map(rows, start, **entities) -> GameMap:
    return GameMap(terrain=tuple(rows), start=start, **entities)


KEYS = game_map(
    ["#########", "#......G#", "#########"],
    (1, 1),
    keys=(((1, 3), 0),),
    doors=(((1, 4), 0), ((1, 6), 0)),
)
KEYS_ONE_DOOR = game_map(
    ["#########", "#......G#", "#########"],
    (1, 1),
    keys=(((1, 3), 0),),
    doors=(((1, 4), 0),),
)
DOOR_NO_KEY = game_map(
    ["#########", "#......G#", "#########"],
    (1, 1),
    doors=(((1, 4), 0),),
)
BRIDGE = game_map(
    ["#########", "#......G#", "#########"],
    (1, 1),
    switches=(((1, 3), 0),),
    bridges=(((1, 4), 0),),
    bridge_up=((0, False),),
)
BRIDGE_UP = game_map(
    ["#########", "#......G#", "#########"],
    (1, 1),
    switches=(((1, 3), 0),),
    bridges=(((1, 4), 0),),
    bridge_up=((0, True),),
)
BLOCKS = game_map(
    ["#########", "#......G#", "#########"],
    (1, 1),
    blocks=((1, 3), (1, 4)),
)
BLOCKS_ONE = game_map(
    ["#########", "#......G#", "#########"],
    (1, 1),
    blocks=((1, 3),),
)
HAZARD = game_map(["#######", "#..^.G#", "#######"], (1, 1))
GOALS = game_map(["#######", "#..G.G#", "#######"], (1, 1))
ROOM = game_map(["#####", "#..G#", "#####"], (1, 1))
