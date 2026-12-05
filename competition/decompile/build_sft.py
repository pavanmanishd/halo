"""Build the SFT rows: one conversation per verified pair, dropped when it would not fit the training window.

Halo's SFT drops rows over ``max_length`` instead of truncating them, so this script reports exactly which
pairs that costs — per length bucket, because the long functions are the ones this entry is about.

    python competition/decompile/build_sft.py --items data/items --out data/sft
    python competition/decompile/build_sft.py --tokenizer mistralai/Ministral-3-8B-Instruct-2512-BF16
"""

# ruff: noqa: T201

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Mapping
from pathlib import Path

import items
import prompt

DEFAULT_ITEMS = Path(__file__).with_name("data") / "items"
DEFAULT_REPLAY = Path(__file__).with_name("data") / "replay.jsonl"
DEFAULT_OUT = Path(__file__).with_name("data") / "sft"
DEFAULT_MAX_TOKENS = 4096
CHARS_PER_TOKEN = 3.4
MESSAGE_OVERHEAD = 4


class CharEstimator:
    """A token count without a tokenizer: enough to decide whether a row fits, not to train on."""

    name = f"estimate({CHARS_PER_TOKEN} chars/token)"

    def count(self, conversation: list[dict]) -> int:
        characters = sum(len(message["content"]) for message in conversation)
        return int(characters / CHARS_PER_TOKEN) + MESSAGE_OVERHEAD * len(conversation)


class HubTokenizer:
    def __init__(self, model: str, revision: str | None = None) -> None:
        from transformers import AutoTokenizer  # noqa: PLC0415

        self.name = f"tokenizer: {model}"
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)

    def count(self, conversation: list[dict]) -> int:
        try:
            encoded = self.tokenizer.apply_chat_template(
                conversation, tokenize=True, add_generation_prompt=False, return_dict=True
            )
        except TypeError:
            encoded = self.tokenizer.apply_chat_template(conversation, tokenize=True, add_generation_prompt=False)
        return len(encoded["input_ids"] if isinstance(encoded, Mapping) else encoded)


def check_counter(rows: list[dict]) -> None:
    """Fail loud when the counter measures fields instead of tokens: 2 tokens for a 900-character row."""
    if not rows:
        return
    characters = statistics.median(sum(len(message["content"]) for message in row["prompt"]) for row in rows)
    tokens = statistics.median(row["tokens"] for row in rows)
    if characters > 200 and tokens < characters / 16:
        raise ValueError(
            f"the token counter reads {tokens} tokens for a {characters:.0f}-character conversation on average, "
            "so it is counting messages or encoding fields rather than tokens"
        )


def token_counter(model: str | None, revision: str | None) -> CharEstimator | HubTokenizer:
    return CharEstimator() if model is None else HubTokenizer(model, revision)


def load_items(path: Path) -> list[items.Item]:
    return [items.Item.from_dict(json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def build_rows(entries: list[items.Item], counter, max_tokens: int) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    dropped: list[dict] = []
    for item in entries:
        conversation = prompt.render_prompt(item.listing)
        conversation.append({"role": "assistant", "content": item.target + "\n"})
        tokens = counter.count(conversation)
        if tokens > max_tokens:
            dropped.append({"item_id": item.item_id, "bucket": item.bucket, "tokens": tokens})
            continue
        rows.append({"prompt": conversation, "item_id": item.item_id, "bucket": item.bucket, "tokens": tokens})
    return rows, dropped


def merge_replay(rows: list[dict], replay: Path, fraction: float, counter, max_tokens: int) -> tuple[list[dict], dict]:
    """Add general prompts answered by the base model, about ``fraction`` of the final row count."""
    empty = {"rows": 0, "fraction": 0.0, "source": None}
    if fraction <= 0 or not replay.exists():
        return rows, empty
    extra = []
    for line in replay.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if counter.count(row["prompt"]) <= max_tokens:
            extra.append(row)
    if not extra or not rows:
        return rows, {**empty, "source": str(replay)}
    wanted = min(len(extra), max(1, round(len(rows) * fraction / (1 - fraction))))
    step = len(extra) / wanted
    chosen = [extra[int(index * step)] for index in range(wanted)]
    return rows + chosen, {
        "rows": len(chosen),
        "fraction": round(len(chosen) / (len(rows) + len(chosen)), 4),
        "source": str(replay),
    }


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps({"prompt": row["prompt"]}) + "\n")


def summarise(rows: list[dict], dropped: list[dict], max_tokens: int, counter) -> dict:
    buckets = {name: {"kept": 0, "dropped": 0} for name in items.BUCKETS}
    for row in rows:
        buckets[row["bucket"]]["kept"] += 1
    for row in dropped:
        buckets[row["bucket"]]["dropped"] += 1
    tokens = sorted(row["tokens"] for row in rows)
    return {
        "counter": counter.name,
        "max_tokens": max_tokens,
        "rows": len(rows),
        "dropped": len(dropped),
        "dropped_share": len(dropped) / (len(rows) + len(dropped)) if rows or dropped else 0.0,
        "buckets": buckets,
        "tokens_p50": tokens[len(tokens) // 2] if tokens else 0,
        "tokens_p90": tokens[int(len(tokens) * 0.9)] if tokens else 0,
        "tokens_max": tokens[-1] if tokens else 0,
        "tokens_total": sum(tokens),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--tokenizer", help="Hub id or local path; without it, a characters-per-token estimate")
    parser.add_argument("--revision")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--max-rows", type=int, help="keep a stratified sample of this many rows, for a pilot")
    parser.add_argument(
        "--replay",
        type=Path,
        default=DEFAULT_REPLAY,
        help="general rows answered by the base model (build_replay.py); merged when the file exists",
    )
    parser.add_argument("--replay-fraction", type=float, default=0.1, help="share of the final train rows")
    args = parser.parse_args()

    counter = token_counter(args.tokenizer, args.revision)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for split in ("train", "eval"):
        path = args.items / f"items_{split}.jsonl"
        if not path.exists():
            continue
        entries = load_items(path)
        if args.max_rows and split == "train":
            entries = items.sample(entries, args.max_rows)
        rows, dropped = build_rows(entries, counter, args.max_tokens)
        if not rows:
            raise SystemExit(f"{path} produced no rows under {args.max_tokens} tokens")
        check_counter(rows)
        summary = summarise(rows, dropped, args.max_tokens, counter)
        if split == "train" and args.replay:
            rows, summary["replay"] = merge_replay(rows, args.replay, args.replay_fraction, counter, args.max_tokens)
            if not summary["replay"]["rows"]:
                print(f"warning: no replay rows from {args.replay}; run build_replay.py collect first", flush=True)
        write_rows(args.out / f"{split}.jsonl", rows)
        report[split] = summary
        report[split]["dis_lines_median"] = statistics.median(item.dis_lines for item in entries) if entries else 0
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
