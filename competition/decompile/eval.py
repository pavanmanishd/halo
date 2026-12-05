"""One-command eval: turn 1 accuracy and verified@K through the compile-and-diff agent loop.

The model decompiles one function per turn. After a rejected answer it gets one short line from the verifier —
`instr 37: expected LOAD_FAST x, got LOAD_GLOBAL x` — and up to `--turns K` attempts. Reports turn-1 accuracy
and verified@K, split by held-out package and by fresh package, and by disassembly-length bucket.

    python competition/decompile/eval.py --model dummy:gold --count 60
    python competition/decompile/eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \\\\
        --adapter checkpoints/decompile-lora --splits eval fresh --turns 3
    OPENAI_API_KEY=... python competition/decompile/eval.py --backend openai --base-url http://localhost:8000/v1 \\\\
        --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --turns 1
"""

# ruff: noqa: T201

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import backends
import general_check
import items
import prompt
import verifier

DEFAULT_ITEMS = Path(__file__).with_name("data") / "items"
FIRST_TURN, ALL_TURNS = "exact_at_1", "verified_at_k"


def parse_seeds(values: list[str]) -> list[int]:
    if len(values) == 1:
        return list(range(int(values[0])))
    return [int(value) for value in values]


def load_split(items_dir: Path, split: str) -> list[items.Item]:
    path = items_dir / f"items_{split}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} does not exist; build it with make_items.py")
    return [items.Item.from_dict(json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def sample(entries: list[items.Item], count: int, stratify: bool) -> list[items.Item]:
    """Deterministic pick, spread over the length buckets so long functions are always in the report."""
    ordered = sorted(entries, key=lambda entry: entry.bytecode_hash)
    if not stratify:
        return ordered[:count]
    buckets = {name: [entry for entry in ordered if entry.bucket == name] for name in items.BUCKETS}
    per_bucket = max(1, count // len(items.BUCKETS))
    chosen: list[items.Item] = []
    for name in items.BUCKETS:
        available = buckets[name]
        step = max(1, len(available) // per_bucket) if available else 1
        chosen.extend(available[::step][:per_bucket])
    return sorted(chosen, key=lambda entry: entry.bytecode_hash)[:count]


def original_code(entry: items.Item):
    module = verifier.compile_source(entry.target, filename=f"<{entry.item_id}>")
    return verifier.find_function(module, entry.name)


def run_once(backend, entries: list[items.Item], seed: int, args: argparse.Namespace) -> dict:
    originals = [original_code(entry) for entry in entries]
    conversations = [prompt.render_prompt(entry.listing) for entry in entries]
    solved: dict[int, int] = {}
    last_failure: dict[int, str] = {}
    pending = list(range(len(entries)))
    started = time.monotonic()
    for turn in range(1, args.turns + 1):
        if not pending:
            break
        print(f"[seed {seed}] turn {turn}: {len(pending)} items", flush=True)
        outputs = backend.complete(
            [conversations[index] for index in pending],
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        still_pending = []
        for index, output in zip(pending, outputs, strict=True):
            entry = entries[index]
            source = prompt.extract_code(output)
            result = verifier.verify(source, originals[index], entry.name)
            if result.ok:
                solved[index] = turn
                continue
            last_failure[index] = f"{result.kind}: {result.feedback}"
            conversations[index] = [
                *conversations[index],
                {"role": "assistant", "content": output},
                {"role": "user", "content": prompt.feedback_message(result.feedback)},
            ]
            still_pending.append(index)
        pending = still_pending
    seconds = time.monotonic() - started

    rows = [
        {
            "item_id": entry.item_id,
            "package": entry.package,
            "bucket": entry.bucket,
            "dis_lines": entry.dis_lines,
            "solved_at": solved.get(index),
            "failure": last_failure.get(index, ""),
        }
        for index, entry in enumerate(entries)
    ]
    return {
        "seed": seed,
        "metrics": metrics(rows),
        "by_bucket": by_field(rows, "bucket"),
        "seconds": seconds,
        "rows": rows,
    }


def _rate(values: list[bool]) -> float:
    return sum(values) / len(values) if values else 0.0


def metrics(rows: list[dict]) -> dict:
    return {
        "items": len(rows),
        FIRST_TURN: _rate([row["solved_at"] == 1 for row in rows]),
        ALL_TURNS: _rate([row["solved_at"] is not None for row in rows]),
        "failed": sum(row["solved_at"] is None for row in rows),
        "turns_used": statistics.fmean(row["solved_at"] for row in rows if row["solved_at"])
        if any(row["solved_at"] for row in rows)
        else 0.0,
    }


def by_field(rows: list[dict], field: str) -> dict:
    values = sorted({row[field] for row in rows}, key=str)
    return {value: metrics([row for row in rows if row[field] == value]) for value in values}


def failure_kinds(rows: list[dict]) -> dict:
    kinds: dict[str, int] = {}
    for row in rows:
        if row["solved_at"] is None and row["failure"]:
            kinds[row["failure"].split(":", 1)[0]] = kinds.get(row["failure"].split(":", 1)[0], 0) + 1
    return dict(sorted(kinds.items(), key=lambda pair: -pair[1]))


def aggregate(runs: list[dict]) -> dict:
    return {
        metric: {
            "mean": statistics.fmean(run["metrics"][metric] for run in runs),
            "std": statistics.pstdev(run["metrics"][metric] for run in runs),
        }
        for metric in (FIRST_TURN, ALL_TURNS)
    }


def _release_cuda_cache() -> None:
    try:
        import torch  # noqa: PLC0415 - optional: the dummy and OpenAI backends run without it
    except ImportError:
        return
    torch.cuda.empty_cache()


def evaluate(backend, entries: list[items.Item], seeds: list[int], args: argparse.Namespace, label: str) -> dict:
    runs = []
    for seed in seeds:
        run = run_once(backend, entries, seed, args)
        runs.append(run)
        print(
            f"[{label}] seed {seed}: turn-1 {run['metrics'][FIRST_TURN]:.3f}  "
            f"verified@{args.turns} {run['metrics'][ALL_TURNS]:.3f}  "
            f"({run['metrics']['failed']} failed, {run['seconds']:.0f}s)",
            flush=True,
        )
        for bucket, bucket_metrics in run["by_bucket"].items():
            print(
                f"[{label}]   {bucket:<8} n={bucket_metrics['items']:<4} "
                f"turn-1 {bucket_metrics[FIRST_TURN]:.3f}  verified {bucket_metrics[ALL_TURNS]:.3f}",
                flush=True,
            )
    result = {
        "label": label,
        "model": backend.name,
        "turns": args.turns,
        "runs": [{key: value for key, value in run.items() if key != "rows"} for run in runs],
        "aggregate": aggregate(runs),
        "by_bucket": by_field([row for run in runs for row in run["rows"]], "bucket"),
        "failure_kinds": failure_kinds([row for run in runs for row in run["rows"]]),
    }
    if args.general_check:
        print(f"[{label}] general check", flush=True)
        result["general_check"] = general_check.run(backend, general_check.load_items())
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hub id, local path, or dummy:<gold|empty|broken|repair>")
    parser.add_argument("--revision", help="Hub revision of --model, e.g. the commit the training recipe pins")
    parser.add_argument("--adapter", help="PEFT adapter directory or Hub id for the tuned model")
    parser.add_argument("--compare-base", action="store_true", help="also score --model without the adapter")
    parser.add_argument("--backend", choices=("auto", "dummy", "transformers", "openai"), default="auto")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    parser.add_argument("--splits", nargs="+", choices=("eval", "fresh"), default=["eval"])
    parser.add_argument("--count", type=int, default=100, help="items per split")
    parser.add_argument("--no-stratify", action="store_true", help="pick items at random instead of per bucket")
    parser.add_argument("--turns", type=int, default=1, help="attempts per item, each with verifier feedback")
    parser.add_argument("--seeds", nargs="+", default=["1"], help="a count (3 -> seeds 0,1,2) or explicit seeds")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=800)
    parser.add_argument("--general-check", action="store_true")
    parser.add_argument("--output", type=Path, help="write the full result JSON here")
    args = parser.parse_args()

    seeds = parse_seeds(args.seeds)
    splits = {split: sample(load_split(args.items, split), args.count, not args.no_stratify) for split in args.splits}
    for split, entries in splits.items():
        if not entries:
            raise SystemExit(f"--split {split} sampled no items from {args.items}")
        print(
            json.dumps(
                {
                    "split": split,
                    "items": len(entries),
                    "buckets": {name: sum(e.bucket == name for e in entries) for name in items.BUCKETS},
                }
            )
        )

    started = time.monotonic()
    examples = backends.examples_from_items([entry for entries in splits.values() for entry in entries])
    results = []
    if args.compare_base:
        if not args.adapter:
            raise SystemExit("--compare-base needs --adapter")
        base = backends.build_backend(
            args.model,
            examples,
            backend=args.backend,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            batch_size=args.batch_size,
            revision=args.revision,
        )
        results.extend(evaluate(base, entries, seeds, args, f"base/{split}") for split, entries in splits.items())
        del base
        gc.collect()
        _release_cuda_cache()
    backend = backends.build_backend(
        args.model,
        examples,
        adapter=args.adapter,
        backend=args.backend,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        batch_size=args.batch_size,
        revision=args.revision,
    )
    label_prefix = "" if not args.adapter else "tuned/"
    results.extend(
        evaluate(backend, entries, seeds, args, f"{label_prefix}{split}") for split, entries in splits.items()
    )

    report = {
        "model": backend.name,
        "turns": args.turns,
        "seeds": seeds,
        "seconds": time.monotonic() - started,
        "results": results,
    }
    print(json.dumps({"summary": _summary(results), "seconds": report["seconds"]}, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.output}")


def _summary(results: list[dict]) -> list[dict]:
    return [
        {
            "label": result["label"],
            FIRST_TURN: round(result["aggregate"][FIRST_TURN]["mean"], 4),
            ALL_TURNS: round(result["aggregate"][ALL_TURNS]["mean"], 4),
            "by_bucket": {bucket: round(value[ALL_TURNS], 4) for bucket, value in result["by_bucket"].items()},
            "failure_kinds": result["failure_kinds"],
        }
        for result in results
    ]


if __name__ == "__main__":
    main()
