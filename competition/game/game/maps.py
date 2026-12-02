"""Seeded map topologies: open field, perfect maze, room grid, spiral and the ice chamber."""

from collections import deque
from dataclasses import dataclass, field

from game.world import FLOOR, GOAL, ICE, WALL, GameMap

Pos = tuple[int, int]


@dataclass
class MutableMap:
    rows: list[list[str]]
    start: Pos
    goal: Pos
    keys: dict[Pos, int] = field(default_factory=dict)
    doors: dict[Pos, int] = field(default_factory=dict)
    switches: dict[Pos, int] = field(default_factory=dict)
    bridges: dict[Pos, int] = field(default_factory=dict)
    bridge_up: dict[int, bool] = field(default_factory=dict)
    blocks: set[Pos] = field(default_factory=set)

    @property
    def height(self) -> int:
        return len(self.rows)

    @property
    def width(self) -> int:
        return len(self.rows[0])

    def at(self, pos: Pos) -> str:
        return self.rows[pos[0]][pos[1]]

    def inside(self, pos: Pos) -> bool:
        return 0 <= pos[0] < self.height and 0 <= pos[1] < self.width

    def occupied(self, pos: Pos) -> bool:
        return (
            pos in self.keys or pos in self.doors or pos in self.switches or pos in self.bridges or pos in self.blocks
        )

    def free_cell(self, pos: Pos) -> bool:
        return (
            self.inside(pos)
            and self.at(pos) != WALL
            and pos != self.start
            and pos != self.goal
            and not self.occupied(pos)
        )

    def freeze(self) -> GameMap:
        symbols = {*self.switches.values(), *self.bridges.values()}
        bridge_up = tuple(sorted((symbol, self.bridge_up.get(symbol, False)) for symbol in symbols))
        return GameMap(
            terrain=tuple("".join(row) for row in self.rows),
            start=self.start,
            keys=tuple(sorted(self.keys.items())),
            doors=tuple(sorted(self.doors.items())),
            switches=tuple(sorted(self.switches.items())),
            bridges=tuple(sorted(self.bridges.items())),
            bridge_up=bridge_up,
            blocks=tuple(sorted(self.blocks)),
        )

    def add_goal(self, pos: Pos) -> None:
        if self.at(pos) != FLOOR or self.occupied(pos) or pos in (self.start, self.goal):
            raise ValueError(f"cannot put a second goal on {pos}")
        self.rows[pos[0]][pos[1]] = GOAL


def open_map(rng) -> MutableMap:
    height, width = rng.choice([7, 9]), rng.choice([7, 9])
    rows = [[WALL] * width for _ in range(height)]
    for row in range(1, height - 1):
        for col in range(1, width - 1):
            rows[row][col] = FLOOR
    start = rng.choice([(1, 1), (1, width - 2), (height - 2, 1), (height - 2, width - 2)])
    for row in range(1, height - 1):
        for col in range(1, width - 1):
            if abs(row - start[0]) + abs(col - start[1]) <= 1:
                continue
            if rng.random() < 0.12:
                rows[row][col] = WALL
    distances = distance_map(rows, start)
    goal = choose_far(distances, start, 5, 9, rng)
    rows[goal[0]][goal[1]] = GOAL
    return MutableMap(rows=rows, start=start, goal=goal)


def maze_map(rng) -> MutableMap:
    size = 7 if rng.random() < 0.75 else 9
    rows = [[WALL] * size for _ in range(size)]
    start = (1, 1)
    rows[1][1] = FLOOR
    stack = [start]
    while stack:
        row, col = stack[-1]
        moves = []
        for drow, dcol in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            nxt = (row + drow, col + dcol)
            if 0 < nxt[0] < size - 1 and 0 < nxt[1] < size - 1 and rows[nxt[0]][nxt[1]] == WALL:
                moves.append(nxt)
        if not moves:
            stack.pop()
            continue
        nxt = rng.choice(moves)
        rows[(row + nxt[0]) // 2][(col + nxt[1]) // 2] = FLOOR
        rows[nxt[0]][nxt[1]] = FLOOR
        stack.append(nxt)
    distances = distance_map(rows, start)
    goal = choose_far(distances, start, 5, 8, rng)
    rows[goal[0]][goal[1]] = GOAL
    return MutableMap(rows=rows, start=start, goal=goal)


def rooms_map(rng) -> MutableMap:
    size = 9
    rows = [[FLOOR] * size for _ in range(size)]
    for index in range(size):
        rows[0][index] = WALL
        rows[size - 1][index] = WALL
        rows[index][0] = WALL
        rows[index][size - 1] = WALL
    for line in (3, 6):
        for index in range(1, size - 1):
            rows[line][index] = WALL
            rows[index][line] = WALL
    for row, col in ((3, 2), (3, 7), (6, 2), (6, 7), (2, 3), (7, 3), (2, 6), (7, 6)):
        rows[row][col] = FLOOR
    start = (rng.choice([1, 2]), rng.choice([1, 2]))
    goal = (rng.choice([7, 8]), rng.choice([7, 8]))
    if goal not in distance_map(rows, start):
        raise ValueError("room grid did not connect")
    rows[goal[0]][goal[1]] = GOAL
    return MutableMap(rows=rows, start=start, goal=goal)


def spiral_map(rng) -> MutableMap:
    size = rng.choice([7, 9])
    rows = [[WALL] * size for _ in range(size)]
    top, bottom, left, right = 1, size - 2, 1, size - 2
    first_ring = True
    while top <= bottom and left <= right:
        if not first_ring:
            rows[top - 1][left] = FLOOR
        for col in range(left, right + 1):
            rows[top][col] = FLOOR
        for row in range(top + 1, bottom + 1):
            rows[row][right] = FLOOR
        if top < bottom:
            for col in range(right - 1, left - 1, -1):
                rows[bottom][col] = FLOOR
        if left < right:
            for row in range(bottom - 1, top, -1):
                rows[row][left] = FLOOR
        top, bottom, left, right = top + 2, bottom - 2, left + 2, right - 2
        first_ring = False
    start = (1, 1)
    distances = distance_map(rows, start)
    goal = choose_far(distances, start, 6, 10, rng)
    rows[goal[0]][goal[1]] = GOAL
    return MutableMap(rows=rows, start=start, goal=goal)


def ice_chamber(rng, kind: str) -> MutableMap:
    """A sealed ice hall: the only way to the goal pocket is stopping on the switch that sits on the ice.

    The bottom row is a sealed storage room, so items in a held-out feature combination have somewhere to sit
    without changing the route. Width, ice length, switch column and goal side vary so the chamber is not one item.
    """
    width = rng.choice([8, 9, 10, 11])
    ice_end = width - 2
    if kind == "witness":
        switch_col = rng.randint(3, ice_end - 1)
        goal_col = switch_col + 1 if switch_col + 1 <= width - 3 and rng.random() < 0.5 else switch_col - 1
        rows = [["#"] * width for _ in range(5)]
        for col in range(1, width - 1):
            rows[1][col] = ICE
            rows[3][col] = FLOOR
        rows[1][1] = FLOOR
        rows[2][switch_col] = FLOOR
        rows[2][goal_col] = GOAL
        game_map = MutableMap(rows=rows, start=(1, 1), goal=(2, goal_col))
        for col in rng.sample(range(1, width - 1), k=rng.randint(0, 2)):
            rows[3][col] = WALL
        game_map.switches[(1, switch_col)] = 0
        game_map.bridges[(2, switch_col)] = 0
        game_map.bridge_up[0] = False
        return game_map
    switch_col = rng.choice([3, 4, width - 3])
    rows = [["#"] * width for _ in range(5)]
    for col in range(1, width - 1):
        rows[1][col] = ICE
        rows[3][col] = FLOOR
    rows[1][1] = FLOOR
    rows[1][width - 2] = GOAL
    rows[2][1] = FLOOR
    rows[2][switch_col] = FLOOR
    game_map = MutableMap(rows=rows, start=(1, 1), goal=(1, width - 2))
    for col in rng.sample(range(2, width - 2), k=rng.randint(0, 2)):
        rows[3][col] = WALL
    game_map.switches[(2, 1)] = 0
    game_map.bridges[(2, switch_col)] = 0
    game_map.bridge_up[0] = False
    return game_map


def ice_chamber_path(game_map: MutableMap) -> list[Pos]:
    """The ice route and its pocket; the storage row underneath is left free for decoys."""
    row = game_map.start[0]
    return (
        [game_map.start]
        + [(row, col) for col in range(2, game_map.width - 1)]
        + [(row + 1, col) for col in range(1, game_map.width - 1)]
    )


def seal_start(game_map: MutableMap) -> None:
    """Wall every exit of the start cell, so neither build can reach the goal; the objects stay visible."""
    row, col = game_map.start
    for drow, dcol in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        pos = (row + drow, col + dcol)
        if not game_map.inside(pos) or game_map.at(pos) == WALL:
            continue
        game_map.keys.pop(pos, None)
        game_map.doors.pop(pos, None)
        game_map.switches.pop(pos, None)
        game_map.bridges.pop(pos, None)
        game_map.blocks.discard(pos)
        game_map.rows[pos[0]][pos[1]] = WALL


def distance_map(rows: list[list[str]], start: Pos) -> dict[Pos, int]:
    distances = {start: 0}
    queue = deque([start])
    while queue:
        row, col = queue.popleft()
        for drow, dcol in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (row + drow, col + dcol)
            if not (0 <= nxt[0] < len(rows) and 0 <= nxt[1] < len(rows[0])):
                continue
            if rows[nxt[0]][nxt[1]] == WALL or nxt in distances:
                continue
            distances[nxt] = distances[(row, col)] + 1
            queue.append(nxt)
    return distances


def shortest_path(rows: list[list[str]], start: Pos, goal: Pos) -> list[Pos]:
    if start == goal:
        return [start]
    parents = {start: None}
    queue = deque([start])
    while queue:
        row, col = queue.popleft()
        for drow, dcol in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (row + drow, col + dcol)
            if not (0 <= nxt[0] < len(rows) and 0 <= nxt[1] < len(rows[0])):
                continue
            if rows[nxt[0]][nxt[1]] == WALL or nxt in parents:
                continue
            parents[nxt] = (row, col)
            if nxt == goal:
                path = [goal]
                while parents[path[-1]] is not None:
                    path.append(parents[path[-1]])
                return list(reversed(path))
            queue.append(nxt)
    return []


def choose_far(distances: dict[Pos, int], start: Pos, low: int, high: int, rng) -> Pos:
    candidates = [pos for pos, distance in distances.items() if pos != start and low <= distance <= high]
    if not candidates:
        candidates = [pos for pos in distances if pos != start]
        if not candidates:
            raise ValueError("map has no cell reachable from its start")
        return max(candidates, key=lambda pos: distances[pos])
    best = max(distances[pos] for pos in candidates)
    near_best = [pos for pos in candidates if distances[pos] == best]
    return rng.choice(near_best)
