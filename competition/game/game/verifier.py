"""Parse a model answer, replay it under both builds, and score it against the certified label."""

import itertools
import re
from dataclasses import dataclass, replace

from game.items import Item
from game.search import outcome, shortest_win, shortest_witness
from game.world import MOVES, WON, Level

MOVE_WORDS = {
    "u": "U",
    "up": "U",
    "↑": "U",
    "d": "D",
    "down": "D",
    "↓": "D",
    "l": "L",
    "left": "L",
    "←": "L",
    "r": "R",
    "right": "R",
    "→": "R",
    "w": "W",
    "wait": "W",
    "stay": "W",
}

_PREFIX = re.compile(r"^(?:final\s+answer|answer|result)\s*[:=]\s*", re.IGNORECASE)
_NONE = re.compile(r"^none[.!]?$", re.IGNORECASE)
_BUILD = re.compile(r"^(?:build\s+)?([ab])\s*[:=\-]\s*(.+)$", re.IGNORECASE)


@dataclass(frozen=True)
class ParsedAnswer:
    kind: str
    build: str | None = None
    actions: tuple[str, ...] = ()
    loose: bool = False
    reason: str | None = None


@dataclass(frozen=True)
class ItemScore:
    item_id: str
    kind: str
    parsed_kind: str
    correct: bool
    valid: bool
    excess: int | None
    format_error: bool
    answer: str


def parse_answer(text: str | None) -> ParsedAnswer:
    if not text:
        return ParsedAnswer(kind="error", reason="empty answer")
    lines = [line.strip() for line in text.replace("**", "").replace("`", "").splitlines() if line.strip()]
    if not lines:
        return ParsedAnswer(kind="error", reason="empty answer")
    for index in range(len(lines) - 1, -1, -1):
        parsed = _parse_line(lines[index])
        if parsed is not None:
            return replace(parsed, loose=index != len(lines) - 1)
    return ParsedAnswer(kind="error", reason=f"no answer line in {text[:120]!r}")


def _parse_line(line: str) -> ParsedAnswer | None:
    cleaned = _PREFIX.sub("", line.strip())
    if _NONE.match(cleaned):
        return ParsedAnswer(kind="none")
    match = _BUILD.match(cleaned)
    if not match:
        return None
    build = match.group(1).upper()
    tokens = [token for token in re.split(r"[\s,]+", match.group(2).strip()) if token]
    actions = []
    for token in tokens:
        move = MOVE_WORDS.get(token.strip(".").lower())
        if move is None:
            return ParsedAnswer(kind="error", reason=f"unknown move {token!r}")
        actions.append(move)
    if not actions:
        return ParsedAnswer(kind="error", reason="no moves after the build label")
    return ParsedAnswer(kind="witness", build=build, actions=tuple(actions))


def score_item(item: Item, text: str | None) -> ItemScore:
    parsed = parse_answer(text)
    if item.witness is None:
        return ItemScore(
            item_id=item.item_id,
            kind="none",
            parsed_kind=parsed.kind,
            correct=parsed.kind == "none",
            valid=False,
            excess=None,
            format_error=parsed.kind == "error",
            answer=text or "",
        )
    if parsed.kind != "witness" or len(parsed.actions) > item.limit:
        return ItemScore(
            item_id=item.item_id,
            kind="witness",
            parsed_kind=parsed.kind,
            correct=False,
            valid=False,
            excess=None,
            format_error=parsed.kind == "error",
            answer=text or "",
        )
    level = item.game_map.level()
    won_a = outcome(level, item.rules_a, parsed.actions)[1] == WON
    won_b = outcome(level, item.rules_b, parsed.actions)[1] == WON
    claimed_won = won_a if parsed.build == "A" else won_b
    other_won = won_b if parsed.build == "A" else won_a
    valid = claimed_won and not other_won
    return ItemScore(
        item_id=item.item_id,
        kind="witness",
        parsed_kind=parsed.kind,
        correct=valid,
        valid=valid,
        excess=len(parsed.actions) - item.optimal if valid else None,
        format_error=False,
        answer=text or "",
    )


def reward(item: Item, text: str | None) -> float:
    score = score_item(item, text)
    if item.witness is None:
        return 1.0 if score.correct else 0.0
    if not score.valid:
        return 0.0
    if score.excess == 0:
        return 1.0
    return max(0.5, 0.95 - 0.1 * score.excess)


def verify_item(item: Item) -> None:
    """Raise when a stored label does not match a fresh replay and exact search."""
    level = item.game_map.level()
    if item.witness is None:
        if shortest_witness(level, item.rules_a, item.rules_b, item.limit) is not None:
            raise ValueError(f"{item.item_id}: labelled none but a witness exists within {item.limit}")
        won_a = shortest_win(level, item.rules_a, item.limit)
        won_b = shortest_win(level, item.rules_b, item.limit)
        if item.none_kind == "equivalent" and (won_a is None or won_b is None):
            raise ValueError(f"{item.item_id}: none_kind equivalent but a build cannot win")
        if item.none_kind == "unreachable" and (won_a is not None or won_b is not None):
            raise ValueError(f"{item.item_id}: none_kind unreachable but a build can win")
        return
    if item.optimal != len(item.witness) or item.optimal > item.limit:
        raise ValueError(f"{item.item_id}: stored witness length disagrees with optimal or limit")
    won_a = outcome(level, item.rules_a, item.witness)[1] == WON
    won_b = outcome(level, item.rules_b, item.witness)[1] == WON
    if won_a == won_b:
        raise ValueError(f"{item.item_id}: stored witness does not distinguish the builds")
    if (item.winner == "A") != won_a:
        raise ValueError(f"{item.item_id}: stored winner disagrees with the replay")
    shortest = shortest_witness(level, item.rules_a, item.rules_b, item.limit)
    if shortest is None or len(shortest) != item.optimal:
        raise ValueError(f"{item.item_id}: search did not confirm the stored optimal length")


def brute_force_witness(level: Level, rules_a, rules_b, limit: int):
    """Enumerate every sequence up to limit; only for tests on tiny horizons."""
    for depth in range(1, limit + 1):
        for actions in itertools.product(MOVES, repeat=depth):
            won_a = outcome(level, rules_a, actions)[1] == WON
            won_b = outcome(level, rules_b, actions)[1] == WON
            if won_a != won_b:
                return actions
    return None
