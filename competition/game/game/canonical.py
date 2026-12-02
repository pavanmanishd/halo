"""Canonical form of an item: rotations, reflections and symbol renamings that leave its behaviour unchanged."""

import hashlib
from itertools import permutations

from game.rules import MECHANICS, RuleSet
from game.world import GameMap

TRANSFORMS = ("identity", "rot90", "rot180", "rot270", "flip_columns", "flip_rows", "transpose", "anti_transpose")


def map_point(transform: str, pos: tuple[int, int], height: int, width: int) -> tuple[int, int]:
    row, col = pos
    if transform == "identity":
        return row, col
    if transform == "rot90":
        return col, height - 1 - row
    if transform == "rot180":
        return height - 1 - row, width - 1 - col
    if transform == "rot270":
        return width - 1 - col, row
    if transform == "flip_columns":
        return row, width - 1 - col
    if transform == "flip_rows":
        return height - 1 - row, col
    if transform == "transpose":
        return col, row
    if transform == "anti_transpose":
        return width - 1 - col, height - 1 - row
    raise ValueError(f"unknown transform {transform!r}")


def transformed_dims(transform: str, height: int, width: int) -> tuple[int, int]:
    if transform in ("rot90", "rot270", "transpose", "anti_transpose"):
        return width, height
    return height, width


def transform_map(game_map: GameMap, transform: str) -> GameMap:
    height, width = game_map.height, game_map.width
    new_height, new_width = transformed_dims(transform, height, width)

    def move(pos):
        return map_point(transform, pos, height, width)

    rows = [["?"] * new_width for _ in range(new_height)]
    for row in range(height):
        for col in range(width):
            new_row, new_col = move((row, col))
            rows[new_row][new_col] = game_map.terrain[row][col]
    if any("?" in row for row in rows):
        raise ValueError("transform left cells uncovered")

    def cells(items):
        return tuple(sorted((move(pos), symbol) for pos, symbol in items))

    return GameMap(
        terrain=tuple("".join(row) for row in rows),
        start=move(game_map.start),
        keys=cells(game_map.keys),
        doors=cells(game_map.doors),
        switches=cells(game_map.switches),
        bridges=cells(game_map.bridges),
        bridge_up=tuple(sorted(game_map.bridge_up)),
        blocks=tuple(sorted(move(pos) for pos in game_map.blocks)),
    )


def relabel_map(game_map: GameMap, key_permutation: dict[int, int], bridge_permutation: dict[int, int]) -> GameMap:
    return GameMap(
        terrain=game_map.terrain,
        start=game_map.start,
        keys=tuple((pos, key_permutation[symbol]) for pos, symbol in game_map.keys),
        doors=tuple((pos, key_permutation[symbol]) for pos, symbol in game_map.doors),
        switches=tuple((pos, bridge_permutation[symbol]) for pos, symbol in game_map.switches),
        bridges=tuple((pos, bridge_permutation[symbol]) for pos, symbol in game_map.bridges),
        bridge_up=tuple((bridge_permutation[symbol], up) for symbol, up in game_map.bridge_up),
        blocks=game_map.blocks,
    )


def canonical_key(game_map: GameMap, rules_a: RuleSet, rules_b: RuleSet, limit: int) -> str:
    key_symbols = _count_symbols(game_map.keys, game_map.doors)
    bridge_symbols = _count_symbols(game_map.switches, game_map.bridges)
    best = None
    for transform in TRANSFORMS:
        moved = transform_map(game_map, transform)
        for key_permutation in _permutations(key_symbols):
            for bridge_permutation in _permutations(bridge_symbols):
                relabelled = relabel_map(moved, key_permutation, bridge_permutation)
                for first, second in ((rules_a, rules_b), (rules_b, rules_a)):
                    candidate = _serialize(relabelled, first, second, limit)
                    if best is None or candidate < best:
                        best = candidate
    return best


def item_id(canonical: str) -> str:
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:12]


def _count_symbols(*tables) -> int:
    symbols = {symbol for table in tables for _, symbol in table}
    return max(symbols) + 1 if symbols else 0


def _permutations(count: int) -> list[dict[int, int]]:
    return [dict(enumerate(order)) for order in permutations(range(count))]


def _serialize(game_map: GameMap, rules_first: RuleSet, rules_second: RuleSet, limit: int) -> str:
    parts = [f"{game_map.height}x{game_map.width}", *game_map.terrain, f"start={game_map.start}"]
    for name, cells in (
        ("keys", game_map.keys),
        ("doors", game_map.doors),
        ("switches", game_map.switches),
        ("bridges", game_map.bridges),
    ):
        parts.append(name + "=" + "|".join(f"{row},{col},{symbol}" for (row, col), symbol in sorted(cells)))
    parts.append("up=" + "|".join(f"{symbol}:{int(up)}" for symbol, up in sorted(game_map.bridge_up)))
    parts.append("blocks=" + "|".join(f"{row},{col}" for row, col in sorted(game_map.blocks)))
    parts.append("first=" + "|".join(f"{mechanic}:{rules_first.variant(mechanic)}" for mechanic in MECHANICS))
    parts.append("second=" + "|".join(f"{mechanic}:{rules_second.variant(mechanic)}" for mechanic in MECHANICS))
    parts.append(f"limit={limit}")
    return ";".join(parts)
