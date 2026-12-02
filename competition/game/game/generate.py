"""Seeded item generation: a certified witness or a certified none, with balanced classes and dedupe."""

import argparse
import json
import random
import sys
from collections import Counter
from dataclasses import replace

from game.canonical import canonical_key, item_id
from game.items import Item
from game.layout import build_case, present_features
from game.rules import MECHANICS, random_rules, rule_pair
from game.search import SearchBudgetExceeded, outcome, shortest_win, shortest_witness
from game.world import WON

MAX_LIMIT = 14
MAX_WITNESS = 11

TRAIN_TOPOLOGIES = ("open", "corridor", "rooms")
EVAL_TOPOLOGIES = ("spiral", "open")
BLOCK_TOPOLOGIES = ("open", "rooms")

TRAIN_SETS = (
    ("goals",),
    ("goals", "keys"),
    ("bridges", "goals"),
    ("blocks", "goals"),
    ("goals", "hazards"),
    ("bridges", "goals", "ice"),
    ("blocks", "goals", "keys"),
    ("goals", "hazards", "keys"),
    ("bridges", "goals", "hazards"),
    ("bridges", "goals", "keys"),
)

EVAL_SETS = (
    ("blocks", "goals", "hazards"),
    ("bridges", "goals", "ice", "keys"),
    ("bridges", "goals", "hazards", "keys"),
)


def generate_items(split: str, seed: int, n_witness: int, n_none: int, verbose: bool = True) -> list[Item]:
    rng = random.Random(seed)
    seen: set[str] = set()
    items: list[Item] = []
    for intent, target in (("witness", n_witness), ("none", n_none)):
        made = 0
        attempts = 0
        cycle = 0
        while made < target and attempts < target * 60:
            attempts += 1
            changed = MECHANICS[cycle % len(MECHANICS)]
            cycle += 1
            features = _pick_features(rng, split, changed)
            if features is None:
                continue
            subtype = None
            if intent == "none":
                subtype = "unreachable" if made % 7 == 6 else "equivalent"
            built = build_item(rng, split, features, intent, subtype, changed)
            if built is None:
                continue
            item, key = built
            if key in seen:
                continue
            seen.add(key)
            items.append(item)
            made += 1
            if verbose and made % 250 == 0:
                sys.stderr.write(f"  {split} {intent}: {made}/{target}\n")
    if len([item for item in items if item.witness is None]) < n_none:
        missing = n_none - len([item for item in items if item.witness is None])
        raise RuntimeError(f"generator produced {missing} fewer none items than requested; rerun with a new seed")
    if len([item for item in items if item.witness is not None]) < n_witness:
        missing = n_witness - len([item for item in items if item.witness is not None])
        raise RuntimeError(f"generator produced {missing} fewer witness items than requested; rerun with a new seed")
    return items


def build_item(
    rng: random.Random,
    split: str,
    features: tuple[str, ...],
    intent: str,
    subtype: str | None,
    changed: str,
) -> tuple[Item, str] | None:
    for _ in range(30):
        topology = "chamber" if changed == "ice" else rng.choice(_topologies(split, changed))
        try:
            mutable = build_case(rng, topology, features, intent, subtype, changed)
            if mutable is None:
                continue
            game_map = mutable.freeze()
        except (ValueError, KeyError):
            continue
        if present_features(game_map) != set(features):
            continue
        level = game_map.level()
        base = random_rules(rng, set(features), changed)
        rules_a, rules_b = rule_pair(rng, base, changed)
        try:
            probe = shortest_witness(level, rules_a, rules_b, MAX_LIMIT)
        except SearchBudgetExceeded:
            continue
        if intent == "witness":
            built = _witness_item(rng, features, changed, game_map, rules_a, rules_b, probe)
        else:
            built = _none_item(rng, features, changed, game_map, rules_a, rules_b, subtype, probe)
        if built is None:
            continue
        limit = built.limit
        key = canonical_key(game_map, rules_a, rules_b, limit)
        return replace(built, item_id=item_id(key), split=split, topology=topology), key
    return None


def _witness_item(rng, features, changed, game_map, rules_a, rules_b, probe) -> Item | None:
    if probe is None or not 3 <= len(probe) <= MAX_WITNESS:
        return None
    level = game_map.level()
    limit = min(MAX_LIMIT, len(probe) + rng.choice([0, 1, 2]))
    final = shortest_witness(level, rules_a, rules_b, limit)
    if final is None or len(final) != len(probe):
        return None
    status_a = outcome(level, rules_a, final.actions)[1]
    status_b = outcome(level, rules_b, final.actions)[1]
    if (status_a == WON) == (status_b == WON):
        return None
    winner = "A" if status_a == WON else "B"
    try:
        winnable_a = shortest_win(level, rules_a, limit)
        winnable_b = shortest_win(level, rules_b, limit)
    except SearchBudgetExceeded:
        return None
    return Item(
        item_id="",
        split="",
        topology="",
        features=features,
        changed=changed,
        limit=limit,
        witness=final.actions,
        winner=winner,
        optimal=len(final),
        winnable_a=winnable_a,
        winnable_b=winnable_b,
        none_kind=None,
        game_map=game_map,
        rules_a=rules_a,
        rules_b=rules_b,
    )


def _none_item(rng, features, changed, game_map, rules_a, rules_b, subtype, probe) -> Item | None:
    if probe is not None:
        return None
    level = game_map.level()
    try:
        win_a = shortest_win(level, rules_a, MAX_LIMIT)
        win_b = shortest_win(level, rules_b, MAX_LIMIT)
    except SearchBudgetExceeded:
        return None
    if subtype == "equivalent":
        if win_a is None or win_b is None:
            return None
        limit = min(MAX_LIMIT, max(4, max(win_a, win_b) + rng.choice([0, 1, 2])))
    else:
        if win_a is not None or win_b is not None:
            return None
        limit = rng.choice([7, 8, 9])
    if shortest_witness(level, rules_a, rules_b, limit) is not None:
        return None
    try:
        winnable_a = shortest_win(level, rules_a, limit)
        winnable_b = shortest_win(level, rules_b, limit)
    except SearchBudgetExceeded:
        return None
    if subtype == "equivalent" and (winnable_a is None or winnable_b is None):
        return None
    if subtype == "unreachable" and (winnable_a is not None or winnable_b is not None):
        return None
    return Item(
        item_id="",
        split="",
        topology="",
        features=features,
        changed=changed,
        limit=limit,
        witness=None,
        winner=None,
        optimal=None,
        winnable_a=winnable_a,
        winnable_b=winnable_b,
        none_kind=subtype,
        game_map=game_map,
        rules_a=rules_a,
        rules_b=rules_b,
    )


def _pick_features(rng: random.Random, split: str, changed: str) -> tuple[str, ...] | None:
    sets = TRAIN_SETS if split == "train" else EVAL_SETS
    compatible = [features for features in sets if changed in features]
    if not compatible:
        return None
    return rng.choice(compatible)


def _topologies(split: str, changed: str) -> tuple[str, ...]:
    if changed == "blocks":
        return BLOCK_TOPOLOGIES if split == "train" else ("open",)
    return TRAIN_TOPOLOGIES if split == "train" else EVAL_TOPOLOGIES


def summarize(items: list[Item]) -> dict:
    return {
        "items": len(items),
        "witness": sum(item.witness is not None for item in items),
        "none": sum(item.witness is None for item in items),
        "witness_lengths": dict(sorted(Counter(len(item.witness) for item in items if item.witness).items())),
        "changed": dict(sorted(Counter(item.changed for item in items).items())),
        "topology": dict(sorted(Counter(item.topology for item in items).items())),
        "features": dict(sorted(Counter(",".join(item.features) for item in items).items())),
        "none_kind": dict(sorted(Counter(item.none_kind for item in items if item.none_kind).items())),
        "winner": dict(sorted(Counter(item.winner for item in items if item.winner).items())),
    }


def write_items(items: list[Item], path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item.to_json(), ensure_ascii=False) + "\n")


def read_items(path: str) -> list[Item]:
    with open(path, encoding="utf-8") as handle:
        return [Item.from_json(json.loads(line)) for line in handle if line.strip()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate certified game-regression items.")
    parser.add_argument("--split", choices=("train", "eval"), default="train")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--n-witness", type=int, default=100)
    parser.add_argument("--n-none", type=int, default=100)
    parser.add_argument("--out", required=True)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    items = generate_items(args.split, args.seed, args.n_witness, args.n_none, verbose=not args.quiet)
    write_items(items, args.out)
    sys.stdout.write(json.dumps(summarize(items), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
