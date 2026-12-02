"""Place each mechanic's two-build case on a topology, and the decoys that pad a feature combination."""

import random

from game.maps import (
    MutableMap,
    ice_chamber,
    ice_chamber_path,
    maze_map,
    open_map,
    rooms_map,
    seal_start,
    shortest_path,
    spiral_map,
)
from game.world import FLOOR, ICE, SPIKE, GameMap

TOPOLOGIES = {
    "open": open_map,
    "corridor": maze_map,
    "rooms": rooms_map,
    "spiral": spiral_map,
}


def present_features(game_map: GameMap) -> set[str]:
    features = {"goals"}
    if game_map.keys or game_map.doors:
        features.add("keys")
    if game_map.switches or game_map.bridges:
        features.add("bridges")
    if any(ICE in row for row in game_map.terrain):
        features.add("ice")
    if game_map.blocks:
        features.add("blocks")
    if any(SPIKE in row for row in game_map.terrain):
        features.add("hazards")
    return features


def build_case(
    rng: random.Random,
    topology: str,
    features: tuple[str, ...],
    intent: str,
    subtype: str | None,
    changed: str,
) -> MutableMap | None:
    if changed == "ice":
        game_map = ice_chamber(rng, "witness" if intent == "witness" else "none")
        path = ice_chamber_path(game_map)
        placed = present_features(game_map.freeze())
        for feature in sorted(set(features) - {changed, "goals"}):
            if feature in placed:
                continue
            if not _place_decoy(game_map, rng, feature, path):
                return None
        if intent == "none" and subtype == "unreachable":
            seal_start(game_map)
        return game_map
    game_map = TOPOLOGIES[topology](rng)
    path = shortest_path(game_map.rows, game_map.start, game_map.goal)
    if len(path) < 5:
        return None
    if not _place_changed(game_map, rng, path, changed, intent, subtype):
        return None
    placed = present_features(game_map.freeze())
    for feature in sorted(set(features) - {changed, "goals"}):
        if feature in placed:
            continue
        if not _place_decoy(game_map, rng, feature, path):
            return None
    if intent == "none" and subtype == "unreachable":
        seal_start(game_map)
    return game_map


def _place_changed(
    game_map: MutableMap,
    rng: random.Random,
    path: list[tuple[int, int]],
    changed: str,
    intent: str,
    subtype: str | None,
) -> bool:
    unreachable = intent == "none" and subtype == "unreachable"
    if changed == "keys":
        return _place_keys(game_map, rng, path, intent, unreachable)
    if changed == "bridges":
        return _place_bridges(game_map, rng, path, intent, unreachable)
    if changed == "blocks":
        return _place_blocks(game_map, rng, path, intent, unreachable)
    if changed == "hazards":
        return _place_hazards(game_map, rng, path, intent)
    if changed == "goals":
        return _place_goals(game_map, rng, path, intent)
    raise ValueError(f"unknown changed mechanic {changed!r}")


def _place_keys(game_map, rng, path, intent, unreachable) -> bool:
    if intent == "witness" or unreachable:
        if len(path) < 7:
            return False
        first = 3 if unreachable else rng.choice([2, 3])
        second = min(len(path) - 2, first + rng.choice([2, 3]))
        if second <= first:
            return False
        positions = [path[first - 1], path[first], path[second]]
    else:
        if len(path) < 5:
            return False
        positions = [path[1], path[3]]
    key_pos, doors = positions[0], positions[1:]
    if any(game_map.at(pos) != FLOOR or game_map.occupied(pos) for pos in positions):
        return False
    game_map.keys[key_pos] = 0
    for pos in doors:
        game_map.doors[pos] = 0
    return True


def _place_bridges(game_map, rng, path, intent, unreachable) -> bool:
    if intent == "witness" or unreachable:
        if len(path) < 5:
            return False
        switch_pos, bridge_pos = path[2], path[3]
        if game_map.at(switch_pos) != FLOOR or game_map.at(bridge_pos) != FLOOR:
            return False
        if game_map.occupied(switch_pos) or game_map.occupied(bridge_pos):
            return False
        game_map.switches[switch_pos] = 0
        game_map.bridges[bridge_pos] = 0
        game_map.bridge_up[0] = rng.random() < 0.5
        return True
    return _place_decoy(game_map, rng, "bridges", path)


def _place_blocks(game_map, rng, path, intent, unreachable) -> bool:
    found = _find_block_turn(game_map, path)
    if found is None:
        return False
    index, direction = found
    turn = path[index]
    ahead = (turn[0] + direction[0], turn[1] + direction[1])
    if game_map.occupied(turn) or game_map.occupied(ahead):
        return False
    game_map.blocks.add(turn)
    if intent == "witness":
        game_map.blocks.add(ahead)
    return True


def _place_hazards(game_map, rng, path, intent) -> bool:
    if intent == "witness":
        if len(path) < 6:
            return False
        for pos in path[3:5]:
            if game_map.at(pos) != FLOOR or game_map.occupied(pos):
                return False
        for pos in path[3:5]:
            game_map.rows[pos[0]][pos[1]] = SPIKE
        return True
    return _place_decoy(game_map, rng, "hazards", path)


def _place_goals(game_map, rng, path, intent) -> bool:
    if intent == "witness":
        if len(path) < 7:
            return False
        pos = path[3]
        if game_map.at(pos) != FLOOR or game_map.occupied(pos):
            return False
        game_map.add_goal(pos)
    return True


def _find_block_turn(game_map: MutableMap, path) -> tuple[int, tuple[int, int]] | None:
    for index in range(1, len(path) - 1):
        previous, current, following = path[index - 1], path[index], path[index + 1]
        direction = (current[0] - previous[0], current[1] - previous[1])
        turn = (following[0] - current[0], following[1] - current[1])
        if direction == turn:
            continue
        ahead = (current[0] + direction[0], current[1] + direction[1])
        beyond = (current[0] + 2 * direction[0], current[1] + 2 * direction[1])
        if not (game_map.inside(ahead) and game_map.inside(beyond)):
            continue
        if game_map.at(current) != FLOOR or game_map.at(ahead) != FLOOR or game_map.at(beyond) != FLOOR:
            continue
        if game_map.occupied(current) or game_map.occupied(ahead) or game_map.occupied(beyond):
            continue
        if ahead in path or beyond in path:
            continue
        return index, direction
    return None


def _place_decoy(game_map: MutableMap, rng: random.Random, feature: str, path) -> bool:
    protected = set(path) | {game_map.start, game_map.goal}
    candidates = [
        (row, col)
        for row in range(1, game_map.height - 1)
        for col in range(1, game_map.width - 1)
        if game_map.rows[row][col] == FLOOR
        and (row, col) not in protected
        and not game_map.occupied((row, col))
        and (row, col) != game_map.goal
    ]
    rng.shuffle(candidates)
    if feature == "hazards":
        if not candidates:
            return False
        pos = candidates[0]
        game_map.rows[pos[0]][pos[1]] = SPIKE
        return True
    if feature == "ice":
        if not candidates:
            return False
        pos = candidates[0]
        game_map.rows[pos[0]][pos[1]] = ICE
        return True
    if feature == "blocks":
        if not candidates:
            return False
        game_map.blocks.add(candidates[0])
        return True
    if feature == "keys":
        if len(candidates) < 2:
            return False
        symbol = _next_symbol(game_map.keys.values(), game_map.doors.values())
        game_map.keys[candidates[0]] = symbol
        game_map.doors[candidates[1]] = symbol
        return True
    if feature == "bridges":
        if len(candidates) < 2:
            return False
        symbol = _next_symbol(game_map.switches.values(), game_map.bridges.values())
        game_map.switches[candidates[0]] = symbol
        game_map.bridges[candidates[1]] = symbol
        game_map.bridge_up[symbol] = False
        return True
    raise ValueError(f"no decoy placement for {feature!r}")


def _next_symbol(*tables) -> int:
    symbols = {symbol for table in tables for symbol in table}
    return max(symbols) + 1 if symbols else 0
