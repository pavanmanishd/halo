"""Offline-GRPO rows from sampled answers, scored by the compiler: 1 exact, else half the opcode agreement.

    python competition/decompile/build_grpo.py prompts --out data/grpo/prompts.jsonl --count 2000
    python competition/decompile/build_grpo.py collect --prompts data/grpo/prompts.jsonl \\
        --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --adapter checkpoints/decompile-lora \\
        --completions 8 --out data/grpo/scored.jsonl --failures-out data/grpo/round2_prompts.jsonl
    python competition/decompile/build_grpo.py whitecircle --rows data/grpo/scored.jsonl --out data/grpo/final.jsonl

A row holds one prompt and its whole group of completions, the shape Halo's offline GRPO expects. ``whitecircle``
is optional and off the training path: it multiplies each reward by White Circle's policy score for that answer.
"""

# ruff: noqa: T201

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

import backends
import items
import prompt
import verifier
import whitecircle

DEFAULT_ITEMS = Path(__file__).with_name("data") / "items" / "items_train.jsonl"
EXACT_REWARD = 1.0
SIMILARITY_WEIGHT = 0.5


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def score(source: str, target: str, name: str) -> dict:
    """The reward for one answer: 1 when the bytecode matches, half the opcode agreement otherwise, 0 unbuildable."""
    original = verifier.find_function(verifier.compile_source(target, filename="<gold>"), name)
    try:
        candidate = verifier.find_function(verifier.compile_source(source), name)
    except verifier.CompileError as error:
        return {"reward": 0.0, "kind": error.kind, "feedback": error.feedback, "similarity": 0.0}
    result = verifier.compare(original, candidate)
    if result.ok:
        return {"reward": EXACT_REWARD, "kind": "exact", "feedback": "", "similarity": 1.0}
    similarity = verifier.similarity(original, candidate)
    return {
        "reward": SIMILARITY_WEIGHT * similarity,
        "kind": result.kind,
        "feedback": result.feedback,
        "similarity": similarity,
    }


def cmd_prompts(args: argparse.Namespace) -> None:
    entries = [items.Item.from_dict(row) for row in read_rows(args.items)]
    if args.bucket:
        entries = [entry for entry in entries if entry.bucket in args.bucket]
    entries.sort(key=lambda entry: (entry.bucket, entry.bytecode_hash))
    entries = entries[: args.count]
    write_rows(
        args.out,
        [{"prompt": prompt.render_prompt(entry.listing), "item_id": entry.item_id} for entry in entries],
    )
    write_rows(
        args.out.with_name(args.out.stem + "_meta.jsonl"),
        [
            {
                "item_id": entry.item_id,
                "target": entry.target,
                "name": entry.name,
                "bucket": entry.bucket,
                "dis_lines": entry.dis_lines,
            }
            for entry in entries
        ],
    )
    print(json.dumps({"prompts": len(entries), "buckets": dict(Counter(entry.bucket for entry in entries))}, indent=2))


def cmd_collect(args: argparse.Namespace) -> None:
    prompts = read_rows(args.prompts)
    meta = read_rows(args.prompts.with_name(args.prompts.stem + "_meta.jsonl"))
    if len(prompts) != len(meta):
        raise SystemExit(f"{args.prompts} and its meta file hold different row counts")
    size = min(args.count, len(prompts))
    prompts, meta = prompts[:size], meta[:size]
    backend = backends.build_backend(
        args.model,
        backends.examples_from_rows(prompts, meta),
        adapter=args.adapter,
        backend=args.backend,
        base_url=args.base_url or backends.default_base_url(),
        api_key_env=args.api_key_env,
        batch_size=args.batch_size,
        concurrency=args.concurrency,
    )
    conversations = [row["prompt"] for row in prompts]
    groups: list[list[str]] = [[] for _ in prompts]
    for round_index in range(args.completions):
        print(f"round {round_index + 1}/{args.completions}: sampling {len(prompts)} prompts", flush=True)
        outputs = backend.complete(conversations, max_new_tokens=args.max_new_tokens, temperature=args.temperature)
        for index, output in enumerate(outputs):
            groups[index].append(prompt.extract_code(output))

    rows, scored, failures = [], [], []
    for row, item, group in zip(prompts, meta, groups, strict=True):
        scores = [score(source, item["target"], item["name"]) for source in group]
        rows.append(
            {
                "prompt": row["prompt"],
                "completions": [[{"role": "assistant", "content": source}] for source in group],
                "rewards": [entry["reward"] for entry in scores],
            }
        )
        scored.append({"item_id": item["item_id"], "bucket": item["bucket"], "scores": scores})
        if max(entry["reward"] for entry in scores) < EXACT_REWARD:
            failures.append({**row, "item_id": item["item_id"]})
    write_rows(args.out, rows)
    write_rows(args.out.with_name(args.out.stem + "_scores.jsonl"), scored)
    if args.failures_out:
        write_rows(args.failures_out, failures)

    rewards = [reward for row in rows for reward in row["rewards"]]
    ties = sum(len(set(row["rewards"])) == 1 for row in rows)
    print(
        json.dumps(
            {
                "rows": len(rows),
                "completions": len(rewards),
                "exact_share": sum(reward == EXACT_REWARD for reward in rewards) / len(rewards) if rewards else 0.0,
                "mean_reward": statistics.fmean(rewards) if rewards else 0.0,
                "tied_groups": ties,
                "unsolved_prompts": len(failures),
                "kinds": dict(Counter(entry["kind"] for row in scored for entry in row["scores"])),
            },
            indent=2,
        )
    )
    print(f"wrote {args.out}")


def cmd_whitecircle(args: argparse.Namespace) -> None:
    rows = read_rows(args.rows)
    before = [reward for row in rows for reward in row["rewards"]]
    spare_at = EXACT_REWARD if args.spare_exact else None
    if args.scores_in:
        scored = read_rows(args.scores_in)
        scores = [score for row in scored for score in row["rewards"]]
        merged = whitecircle.merge_penalty(rows, scored, args.weight, spare_at)
        stats = {"scored_completions": len(scores), "flagged_completions": sum(score < 1.0 for score in scores)}
    else:
        merged, stats = whitecircle.apply(rows, args.weight, args.scores_out, spare_at)
    write_rows(args.out, merged)
    after = [reward for row in merged for reward in row["rewards"]]
    print(
        json.dumps(
            {
                **stats,
                "rows": len(merged),
                "completions": len(after),
                "mean_reward_before": statistics.fmean(before) if before else 0.0,
                "mean_reward_after": statistics.fmean(after) if after else 0.0,
                "tied_groups": sum(len(set(row["rewards"])) == 1 for row in merged),
            },
            indent=2,
        )
    )
    print(f"wrote {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    prompts = sub.add_parser("prompts", help="write the prompt set and its item metadata")
    prompts.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    prompts.add_argument("--out", type=Path, required=True)
    prompts.add_argument("--count", type=int, default=2000)
    prompts.add_argument("--bucket", nargs="*", choices=items.BUCKETS, help="keep only these length buckets")
    prompts.set_defaults(func=cmd_prompts)

    collect = sub.add_parser("collect", help="sample completions, score them and write the GRPO rows")
    collect.add_argument("--prompts", type=Path, required=True)
    collect.add_argument("--out", type=Path, required=True)
    collect.add_argument("--failures-out", type=Path, help="prompts nothing answered exactly, for another round")
    collect.add_argument("--model", required=True, help="Hub id, local path, or dummy:<gold|empty|broken|repair>")
    collect.add_argument("--adapter")
    collect.add_argument("--backend", choices=("auto", "dummy", "transformers", "openai"), default="auto")
    collect.add_argument("--base-url", help="defaults to $VLLM_SERVER_URL, then http://localhost:8000/v1")
    collect.add_argument("--api-key-env", default="OPENAI_API_KEY")
    collect.add_argument("--count", type=int, default=10_000)
    collect.add_argument("--batch-size", type=int, default=4)
    collect.add_argument("--completions", type=int, default=4)
    collect.add_argument("--temperature", type=float, default=0.8)
    collect.add_argument("--max-new-tokens", type=int, default=800)
    collect.add_argument("--concurrency", type=int, default=8, help="requests in flight against a served model")
    collect.set_defaults(func=cmd_collect)

    policy = sub.add_parser("whitecircle", help="penalise rows with White Circle's policy scores")
    policy.add_argument("--rows", type=Path, required=True)
    policy.add_argument("--out", type=Path, required=True)
    policy.add_argument("--weight", type=float, default=whitecircle.DEFAULT_WEIGHT)
    policy.add_argument("--scores-in", type=Path, help="merge White Circle scores saved by --scores-out, no API call")
    policy.add_argument("--spare-exact", action="store_true", help="never penalise an exact answer")
    policy.add_argument("--scores-out", type=Path, help="also keep White Circle's own per-completion scores")
    policy.set_defaults(func=cmd_whitecircle)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
