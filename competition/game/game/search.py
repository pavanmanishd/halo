"""Exact search over builds: shortest distinguishing sequences and shortest single-build wins."""

from dataclasses import dataclass

from game.rules import RuleSet
from game.transition import step
from game.world import ALIVE, LOST, MOVES, WON, Level, State, initial_state


class SearchBudgetExceeded(RuntimeError):
    """The explored paired states passed the caller's cap; the result is not a certificate."""


@dataclass(frozen=True)
class Witness:
    actions: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.actions)


def outcome(level: Level, rules: RuleSet, actions) -> tuple[State, int]:
    state, status = initial_state(level)
    for action in actions:
        state, status = step(level, rules, state, status, action)
    return state, status


def shortest_witness(
    level: Level, rules_a: RuleSet, rules_b: RuleSet, limit: int, max_nodes: int = 2_000_000
) -> Witness | None:
    """The shortest action sequence after which exactly one build has won, or None when none exists within limit.

    A build that has won stops moving, but the pair is only abandoned once both builds have won or both have lost:
    a losing build can still win later, and that later win is itself a witness at that step.
    """
    root = (initial_state(level), initial_state(level))
    seen = {root}
    frontier = [root]
    parents: dict[tuple, tuple[tuple | None, str | None]] = {root: (None, None)}
    for _ in range(limit):
        next_frontier = []
        for parent in frontier:
            (state_a, status_a), (state_b, status_b) = parent
            for action in MOVES:
                moved_a = step(level, rules_a, state_a, status_a, action)
                moved_b = step(level, rules_b, state_b, status_b, action)
                if (moved_a[1] == WON) != (moved_b[1] == WON):
                    return Witness(_path(parents, parent) + (action,))
                if moved_a[1] == WON or moved_b[1] == WON:
                    continue
                if moved_a[1] == LOST and moved_b[1] == LOST:
                    continue
                child = (moved_a, moved_b)
                if child in seen:
                    continue
                seen.add(child)
                if len(seen) > max_nodes:
                    raise SearchBudgetExceeded(f"paired search exceeded {max_nodes} states")
                parents[child] = (parent, action)
                next_frontier.append(child)
        if not next_frontier:
            break
        frontier = next_frontier
    return None


def shortest_win(level: Level, rules: RuleSet, limit: int, max_nodes: int = 1_000_000) -> int | None:
    """The fewest moves that win under one build within limit, or None."""
    root = initial_state(level)
    seen = {root}
    frontier = [root]
    for depth in range(limit):
        next_frontier = []
        for state, status in frontier:
            for action in MOVES:
                moved = step(level, rules, state, status, action)
                if moved[1] == WON:
                    return depth + 1
                if moved[1] != ALIVE:
                    continue
                if moved in seen:
                    continue
                seen.add(moved)
                if len(seen) > max_nodes:
                    raise SearchBudgetExceeded(f"single search exceeded {max_nodes} states")
                next_frontier.append(moved)
        if not next_frontier:
            break
        frontier = next_frontier
    return None


def _path(parents, node) -> tuple[str, ...]:
    actions = []
    while node is not None:
        parent, action = parents[node]
        if action is not None:
            actions.append(action)
        node = parent
    return tuple(reversed(actions))
