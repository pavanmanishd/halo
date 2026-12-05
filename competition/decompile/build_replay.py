"""Replay rows: general prompts answered by the base model, mixed into the SFT set so the adapter keeps its voice.

The prompts are ours and committed (`data/replay_prompts.jsonl`, five areas: instruction following, knowledge,
math, code and tool use). The answers are sampled from the base checkpoint and never edited, so a replay row shows
the model what it already does rather than what we wish it did. A decompiler fine-tune on 70M tokens of listings
would otherwise teach it to answer every question with a function definition.

    python competition/decompile/build_replay.py prompts --count 7000 --out data/replay_prompts_cycle.jsonl
    VLLM_SERVER_URL=http://localhost:8000/v1 python competition/decompile/build_replay.py collect \\
        --prompts data/replay_prompts_cycle.jsonl --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \\
        --out data/replay.jsonl
"""

# ruff: noqa: T201

from __future__ import annotations

import argparse
import json
from pathlib import Path

import backends

DATA = Path(__file__).with_name("data")
DEFAULT_PROMPTS = DATA / "replay_prompts.jsonl"
DEFAULT_OUT = DATA / "replay.jsonl"


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def cmd_prompts(args: argparse.Namespace) -> None:
    """Cycle the pool in a fixed order: a count changes how many rows there are, never which prompts."""
    pool = read_rows(args.prompts)
    chosen = [pool[index % len(pool)] for index in range(args.count)]
    write_rows(args.out, chosen)
    print(json.dumps({"prompts": len(chosen), "pool": len(pool)}, indent=2))
    print(f"wrote {args.out}")


def cmd_collect(args: argparse.Namespace) -> None:
    entries = read_rows(args.prompts)
    backend = backends.build_backend(
        args.model,
        [],
        adapter=args.adapter,
        backend=args.backend,
        base_url=args.base_url or backends.default_base_url(),
        api_key_env=args.api_key_env,
        batch_size=args.batch_size,
    )
    conversations = [[{"role": "user", "content": entry["prompt"]}] for entry in entries]
    answers = backend.complete(conversations, max_new_tokens=args.max_new_tokens, temperature=args.temperature)
    rows = []
    for entry, conversation, answer in zip(entries, conversations, answers, strict=True):
        if not answer.strip():
            continue
        rows.append(
            {
                "prompt": [*conversation, {"role": "assistant", "content": answer.strip() + "\n"}],
                "area": entry.get("area"),
            }
        )
    write_rows(args.out, rows)
    print(json.dumps({"rows": len(rows), "prompts": len(entries), "model": backend.name}, indent=2))
    print(f"wrote {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    prompts = sub.add_parser("prompts", help="write the prompt list to sample from")
    prompts.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    prompts.add_argument("--out", type=Path, default=DATA / "replay_prompts_cycle.jsonl")
    prompts.add_argument("--count", type=int, default=7000)
    prompts.set_defaults(func=cmd_prompts)

    collect = sub.add_parser("collect", help="have the base model answer them, and keep every answer")
    collect.add_argument("--prompts", type=Path, default=DATA / "replay_prompts_cycle.jsonl")
    collect.add_argument("--out", type=Path, default=DEFAULT_OUT)
    collect.add_argument("--model", required=True)
    collect.add_argument("--adapter")
    collect.add_argument("--backend", choices=("auto", "dummy", "transformers", "openai"), default="auto")
    collect.add_argument("--base-url", help="defaults to $VLLM_SERVER_URL, then http://localhost:8000/v1")
    collect.add_argument("--api-key-env", default="OPENAI_API_KEY")
    collect.add_argument("--batch-size", type=int, default=4)
    collect.add_argument("--temperature", type=float, default=0.7)
    collect.add_argument("--max-new-tokens", type=int, default=512)
    collect.set_defaults(func=cmd_collect)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
