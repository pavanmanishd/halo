"""Write the SFT rows and the offline-GRPO rows Halo reads, with rewards from the verifier."""

import argparse
import json
import random
import sys
from collections import Counter

from game.generate import read_items
from game.items import Item
from game.prompts import render_messages
from game.verifier import reward


def load_paraphrases(path: str | None) -> dict[str, dict[str, list[str]]]:
    if path is None:
        return {}
    paraphrases: dict[str, dict[str, list[str]]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            paraphrases.setdefault(row["item_id"], {})[row["build"]] = row["lines"]
    return paraphrases


def sft_row(item: Item, paraphrase: dict | None = None) -> dict:
    messages = render_messages(item, paraphrase=paraphrase)
    messages.append({"role": "assistant", "content": item.answer()})
    return {
        "prompt": messages,
        "item_id": item.item_id,
        "split": item.split,
        "changed": item.changed,
        "topology": item.topology,
        "limit": item.limit,
    }


def grpo_candidates(item: Item) -> list[str]:
    if item.witness is None:
        return ["none", "A: U", "B: U U", "A: W"]
    optimal = item.answer()
    other = "B" if item.winner == "A" else "A"
    moves = " ".join(item.witness)
    candidates = [optimal]
    if item.optimal < item.limit:
        candidates.append(f"{item.winner}: W {moves}")
    else:
        candidates.append("none")
    candidates.append("none")
    candidates.append(f"{other}: {moves}")
    return candidates


def grpo_row(item: Item, paraphrase: dict | None = None) -> dict | None:
    candidates = grpo_candidates(item)
    rewards = [reward(item, candidate) for candidate in candidates]
    if len(set(rewards)) < 2:
        return None
    return {
        "prompt": render_messages(item, paraphrase=paraphrase),
        "completions": [[{"role": "assistant", "content": candidate}] for candidate in candidates],
        "rewards": rewards,
        "item_id": item.item_id,
    }


def write_jsonl(rows, path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Render generated items into Halo training rows.")
    parser.add_argument("mode", choices=("sft", "grpo"))
    parser.add_argument("--items", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--paraphrase", default=None, help="JSONL from paraphrase.py; audited by hand")
    args = parser.parse_args(argv)
    items = read_items(args.items)
    paraphrases = load_paraphrases(args.paraphrase)
    if args.mode == "sft":
        rows = [sft_row(item, paraphrases.get(item.item_id)) for item in items]
        write_jsonl(rows, args.out)
        summary = {"rows": len(rows), "witness": sum(item.witness is not None for item in items)}
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")
        return 0
    random.Random(args.seed).shuffle(items)
    if args.max_items is not None:
        items = items[: args.max_items]
    rows = [row for row in (grpo_row(item, paraphrases.get(item.item_id)) for item in items) if row is not None]
    write_jsonl(rows, args.out)
    rewards = Counter(reward for row in rows for reward in row["rewards"])
    summary = {
        "rows": len(rows),
        "prompts": len(items),
        "witness_prompts": sum(item.witness is not None for item in items),
        "none_prompts": sum(item.witness is None for item in items),
        "rewards": {str(key): value for key, value in sorted(rewards.items())},
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
