"""Tile maps, the compiled level a simulator walks, and play states."""

from dataclasses import dataclass

FLOOR = "."
WALL = "#"
ICE = "*"
GOAL = "G"
SPIKE = "^"
BLOCK = "x"
START = "p"

TERRAIN_CHARS = frozenset({FLOOR, WALL, ICE, GOAL, SPIKE})

DIRECTIONS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
MOVES = ("U", "D", "L", "R")

KEY_LABELS = ("k", "l", "m")
DOOR_LABELS = ("d", "e", "f")
SWITCH_LABELS = ("s", "t", "u")
BRIDGE_LABELS = ("b", "c", "v")


@dataclass(frozen=True, order=True)
class GameMap:
    terrain: tuple[str, ...]
    start: tuple[int, int]
    keys: tuple[tuple[tuple[int, int], int], ...] = ()
    doors: tuple[tuple[tuple[int, int], int], ...] = ()
    switches: tuple[tuple[tuple[int, int], int], ...] = ()
    bridges: tuple[tuple[tuple[int, int], int], ...] = ()
    bridge_up: tuple[tuple[int, bool], ...] = ()
    blocks: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        height, width = len(self.terrain), len(self.terrain[0]) if self.terrain else 0
        if not height or not width or any(len(row) != width for row in self.terrain):
            raise ValueError("terrain must be a non-empty rectangle")
        bad = {char for row in self.terrain for char in row} - TERRAIN_CHARS
        if bad:
            raise ValueError(f"unknown terrain characters {sorted(bad)}")
        self._check_position(self.start, "start")
        if self.at(self.start) == WALL:
            raise ValueError("start is on a wall")
        occupied: set[tuple[int, int]] = set()
        for name, cells in (
            ("key", self.keys),
            ("door", self.doors),
            ("switch", self.switches),
            ("bridge", self.bridges),
        ):
            for pos, symbol in cells:
                self._check_position(pos, name)
                if self.at(pos) == WALL:
                    raise ValueError(f"{name} at {pos} is on a wall")
                if symbol < 0:
                    raise ValueError(f"{name} at {pos} has a negative symbol")
                if pos in occupied:
                    raise ValueError(f"two objects share {pos}")
                occupied.add(pos)
        for pos in self.blocks:
            self._check_position(pos, "block")
            if self.at(pos) == WALL:
                raise ValueError(f"block at {pos} is on a wall")
            if pos in occupied:
                raise ValueError(f"two objects share {pos}")
            occupied.add(pos)
        if self.start in occupied:
            raise ValueError("start shares a cell with an object")
        if self.start in self.blocks:
            raise ValueError("start shares a cell with a block")
        bridge_symbols = {symbol for _, symbol in self.bridges}
        listed = {symbol for symbol, _ in self.bridge_up}
        if listed - bridge_symbols:
            raise ValueError(f"bridge_up names absent symbols {sorted(listed - bridge_symbols)}")
        if not any(GOAL in row for row in self.terrain):
            raise ValueError("map has no goal")

    def _check_position(self, pos: tuple[int, int], name: str) -> None:
        row, col = pos
        if not (0 <= row < self.height and 0 <= col < self.width):
            raise ValueError(f"{name} at {pos} is outside the map")

    @property
    def height(self) -> int:
        return len(self.terrain)

    @property
    def width(self) -> int:
        return len(self.terrain[0])

    def at(self, pos: tuple[int, int]) -> str:
        return self.terrain[pos[0]][pos[1]]

    def goals(self) -> frozenset[tuple[int, int]]:
        return frozenset(
            (row, col) for row, cells in enumerate(self.terrain) for col, char in enumerate(cells) if char == GOAL
        )

    def with_overrides(
        self,
        terrain: tuple[str, ...] | None = None,
        start: tuple[int, int] | None = None,
        **entities: tuple,
    ) -> "GameMap":
        fields = {
            "terrain": self.terrain if terrain is None else terrain,
            "start": self.start if start is None else start,
            "keys": self.keys,
            "doors": self.doors,
            "switches": self.switches,
            "bridges": self.bridges,
            "bridge_up": self.bridge_up,
            "blocks": self.blocks,
        }
        fields.update(entities)
        return GameMap(**fields)

    def level(self) -> "Level":
        return Level(self)

    def to_json(self) -> dict:
        return {
            "rows": list(self.terrain),
            "start": list(self.start),
            "keys": [[row, col, symbol] for (row, col), symbol in self.keys],
            "doors": [[row, col, symbol] for (row, col), symbol in self.doors],
            "switches": [[row, col, symbol] for (row, col), symbol in self.switches],
            "bridges": [[row, col, symbol] for (row, col), symbol in self.bridges],
            "bridge_up": [[symbol, up] for symbol, up in self.bridge_up],
            "blocks": [[row, col] for row, col in self.blocks],
        }

    @classmethod
    def from_json(cls, data: dict) -> "GameMap":
        def cells(name: str) -> tuple[tuple[tuple[int, int], int], ...]:
            return tuple(((int(row), int(col)), int(symbol)) for row, col, symbol in data.get(name, ()))

        return cls(
            terrain=tuple(data["rows"]),
            start=tuple(data["start"]),
            keys=cells("keys"),
            doors=cells("doors"),
            switches=cells("switches"),
            bridges=cells("bridges"),
            bridge_up=tuple((int(symbol), bool(up)) for symbol, up in data.get("bridge_up", ())),
            blocks=tuple((int(row), int(col)) for row, col in data.get("blocks", ())),
        )


class Level:
    """A map compiled into the lookups the transition function reads on every step."""

    __slots__ = (
        "terrain",
        "width",
        "height",
        "start",
        "key_at",
        "door_at",
        "switch_at",
        "bridge_at",
        "initial_bridges",
        "initial_blocks",
        "goals",
        "key_symbols",
        "key_index",
        "bridge_symbols",
        "bridge_index",
        "bridge_up",
        "key_labels",
        "door_labels",
        "switch_labels",
        "bridge_labels",
    )

    def __init__(self, game_map: GameMap) -> None:
        self.terrain = tuple(tuple(row) for row in game_map.terrain)
        self.height = game_map.height
        self.width = game_map.width
        self.start = game_map.start
        self.key_at = dict(game_map.keys)
        self.door_at = dict(game_map.doors)
        self.switch_at = dict(game_map.switches)
        self.bridge_at = dict(game_map.bridges)
        self.initial_blocks = frozenset(game_map.blocks)
        self.goals = game_map.goals()
        self.bridge_up = dict(game_map.bridge_up)
        self.initial_bridges = frozenset(symbol for symbol, up in self.bridge_up.items() if up)
        self.key_symbols = sorted({*self.key_at.values(), *self.door_at.values()})
        self.bridge_symbols = sorted({*self.switch_at.values(), *self.bridge_at.values()})
        self.key_index = {symbol: index for index, symbol in enumerate(self.key_symbols)}
        self.bridge_index = {symbol: index for index, symbol in enumerate(self.bridge_symbols)}
        self.key_labels = {symbol: KEY_LABELS[index] for index, symbol in enumerate(self.key_symbols)}
        self.door_labels = {symbol: DOOR_LABELS[index] for index, symbol in enumerate(self.key_symbols)}
        self.switch_labels = {symbol: SWITCH_LABELS[index] for index, symbol in enumerate(self.bridge_symbols)}
        self.bridge_labels = {symbol: BRIDGE_LABELS[index] for index, symbol in enumerate(self.bridge_symbols)}

    def at(self, pos: tuple[int, int]) -> str:
        return self.terrain[pos[0]][pos[1]]

    def inside(self, pos: tuple[int, int]) -> bool:
        return 0 <= pos[0] < self.height and 0 <= pos[1] < self.width

    def initial_keys(self) -> tuple[int, ...]:
        return (0,) * len(self.key_symbols)

    def render(
        self, player: tuple[int, int] | None = None, blocks: frozenset[tuple[int, int]] | None = None
    ) -> list[str]:
        """The text grid the prompt shows; two characters per cell, so terrain and object stay visible together."""
        blocks = self.initial_blocks if blocks is None else blocks
        lines = []
        for row in range(self.height):
            cells = []
            for col in range(self.width):
                pos = (row, col)
                if player is not None and pos == player:
                    cells.append(self.at(pos) + START)
                elif pos in blocks:
                    cells.append(self.at(pos) + BLOCK)
                else:
                    cells.append(self._object_cell(pos))
            lines.append(" ".join(cells))
        return lines

    def _object_cell(self, pos: tuple[int, int]) -> str:
        terrain = self.at(pos)
        for table, labels in (
            (self.key_at, self.key_labels),
            (self.door_at, self.door_labels),
            (self.switch_at, self.switch_labels),
            (self.bridge_at, self.bridge_labels),
        ):
            if pos in table:
                return terrain + labels[table[pos]]
        return terrain + FLOOR


@dataclass(frozen=True)
class State:
    pos: tuple[int, int]
    keys: tuple[int, ...]
    doors: frozenset[tuple[int, int]]
    bridges: frozenset[int]
    blocks: frozenset[tuple[int, int]]
    taken: frozenset[tuple[int, int]]
    goals_done: frozenset[tuple[int, int]]


ALIVE = 0
WON = 1
LOST = 2


def initial_state(level: Level) -> tuple[State, int]:
    state = State(
        pos=level.start,
        keys=level.initial_keys(),
        doors=frozenset(),
        bridges=level.initial_bridges,
        blocks=level.initial_blocks,
        taken=frozenset(),
        goals_done=frozenset(),
    )
    return state, ALIVE
