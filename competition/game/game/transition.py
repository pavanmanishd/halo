"""One deterministic step of a build: a controller action in, a new state and outcome out."""

from game.rules import RuleSet
from game.world import ALIVE, DIRECTIONS, GOAL, ICE, LOST, SPIKE, WALL, WON, Level, State


def step(level: Level, rules: RuleSet, state: State, status: int, action: str) -> tuple[State, int]:
    if status != ALIVE or action == "W":
        return state, status
    dx, dy = DIRECTIONS[action]
    keys = list(state.keys)
    doors = set(state.doors)
    bridges = set(state.bridges)
    blocks = set(state.blocks)
    taken = set(state.taken)
    goals_done = set(state.goals_done)
    cur = state.pos
    moved = False
    lost = False
    won = False
    sliding = level.at(state.pos) == ICE

    while True:
        nxt = (cur[0] + dx, cur[1] + dy)
        if not level.inside(nxt):
            break
        terrain = level.at(nxt)
        if terrain == WALL:
            break
        bridge_symbol = level.bridge_at.get(nxt)
        if bridge_symbol is not None and bridge_symbol not in bridges:
            break
        door_symbol = level.door_at.get(nxt)
        if door_symbol is not None and nxt not in doors:
            index = level.key_index[door_symbol]
            if keys[index] < 1:
                break
            if rules.keys == "consume":
                keys[index] -= 1
            doors.add(nxt)
        if nxt in blocks:
            if moved or sliding:
                break
            if not _push(level, rules, blocks, nxt, dx, dy):
                break
        cur = nxt
        moved = True
        switch_symbol = level.switch_at.get(cur)
        if switch_symbol is not None and rules.bridges == "press_on_enter":
            _toggle(bridges, switch_symbol)
        key_symbol = level.key_at.get(cur)
        if key_symbol is not None and cur not in taken:
            taken.add(cur)
            keys[level.key_index[key_symbol]] += 1
        if terrain == SPIKE and rules.hazards == "lethal":
            lost = True
            break
        if terrain == GOAL:
            goals_done.add(cur)
            if rules.goals == "any" or goals_done >= level.goals:
                won = True
                break
        if terrain != ICE:
            break
        if rules.ice == "stop_on_switch" and switch_symbol is not None:
            break

    if not moved:
        return state, status
    if rules.bridges == "press_on_exit":
        start_switch = level.switch_at.get(state.pos)
        if start_switch is not None:
            _toggle(bridges, start_switch)
    new_state = State(
        pos=cur,
        keys=tuple(keys),
        doors=frozenset(doors),
        bridges=frozenset(bridges),
        blocks=frozenset(blocks),
        taken=frozenset(taken),
        goals_done=frozenset(goals_done),
    )
    return new_state, LOST if lost else WON if won else ALIVE


def _toggle(bridges: set[int], symbol: int) -> None:
    if symbol in bridges:
        bridges.remove(symbol)
    else:
        bridges.add(symbol)


def _push(
    level: Level, rules: RuleSet, blocks: set[tuple[int, int]], first: tuple[int, int], dx: int, dy: int
) -> bool:
    chain = []
    cur = first
    while cur in blocks:
        chain.append(cur)
        cur = (cur[0] + dx, cur[1] + dy)
        if len(chain) > 1 and rules.blocks == "push_single":
            return False
    if cur in blocks or not _block_target_free(level, cur):
        return False
    for pos in chain:
        blocks.remove(pos)
    for pos in chain:
        blocks.add((pos[0] + dx, pos[1] + dy))
    return True


def _block_target_free(level: Level, pos: tuple[int, int]) -> bool:
    if not level.inside(pos) or level.at(pos) == WALL:
        return False
    return (
        pos not in level.key_at
        and pos not in level.door_at
        and pos not in level.switch_at
        and pos not in level.bridge_at
    )
