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
import contextlib
import gc
import json
import statistics
import time
from pathlib import Path

import backends
import baseten_sandbox
import general_check
import items
import prompt
import verifier

DEFAULT_ITEMS = Path(__file__).with_name("data") / "items"
FIRST_TURN, ALL_TURNS = "exact_at_1", "verified_at_k"


def backend_choice(name: str, model: str) -> str:
    """A served model is the primary path: VLLM_SERVER_URL selects it, HF generate is the fallback."""
    if name != "auto":
        return name
    if model.startswith("dummy:"):
        return "dummy"
    return "openai" if backends.served() else "transformers"


def parse_seeds(values: list[str]) -> list[int]:
    if len(values) == 1:
        return list(range(int(values[0])))
    return [int(value) for value in values]


def load_split(items_dir: Path, split: str) -> list[items.Item]:
    path = items_dir / f"items_{split}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} does not exist; build it with make_items.py")
    return [items.Item.from_dict(json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def original_code(entry: items.Item):
    module = verifier.compile_source(entry.target, filename=f"<{entry.item_id}>")
    return verifier.find_function(module, entry.name)


def over_budget(seconds: float, budget_minutes: float) -> bool:
    """The organisers allow two hours per seed for one served-model run, grading included."""
    return seconds > budget_minutes * 60


def run_once(
    backend,
    entries: list[items.Item],
    seed: int,
    args: argparse.Namespace,
    *,
    batch_verifier=None,
    trajectory_writer=None,
    split_label: str = "",
) -> dict:
    backend.set_seed(seed)
    originals = None if batch_verifier is not None else [original_code(entry) for entry in entries]
    conversations = [prompt.render_prompt(entry.listing) for entry in entries]
    solved: dict[int, int] = {}
    last_failure: dict[int, str] = {}
    pending = list(range(len(entries)))
    started = time.monotonic()
    for turn in range(1, args.turns + 1):
        if not pending:
            break
        turn_started = time.monotonic()
        outputs = backend.complete(
            [conversations[index] for index in pending],
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        sources = [prompt.extract_code(output) for output in outputs]
        if batch_verifier is not None:
            results = batch_verifier.verify_batch(
                [
                    {
                        "source": source,
                        "target": entries[index].target,
                        "name": entries[index].name,
                        "item_id": entries[index].item_id,
                    }
                    for index, source in zip(pending, sources, strict=True)
                ]
            )
        else:
            assert originals is not None
            results = [
                verifier.verify(source, originals[index], entries[index].name)
                for index, source in zip(pending, sources, strict=True)
            ]
        still_pending = []
        for index, output, source, result in zip(pending, outputs, sources, results, strict=True):
            entry = entries[index]
            if trajectory_writer is not None:
                trajectory_writer(
                    {
                        "label": split_label,
                        "seed": seed,
                        "turn": turn,
                        "item_id": entry.item_id,
                        "package": entry.package,
                        "name": entry.name,
                        "bucket": entry.bucket,
                        "dis_lines": entry.dis_lines,
                        "output": output,
                        "source": source,
                        "target": entry.target,
                        "ok": result.ok,
                        "kind": result.kind,
                        "feedback": result.feedback,
                    }
                )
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
        print(
            f"[seed {seed}] turn {turn}: {len(outputs)} items, {len(solved)} solved, "
            f"{time.monotonic() - turn_started:.0f}s",
            flush=True,
        )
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
    solved_by_turn = {
        str(turn): sum(row["solved_at"] is not None and row["solved_at"] <= turn for row in rows)
        for turn in range(1, args.turns + 1)
    }
    return {
        "seed": seed,
        "metrics": metrics(rows),
        "solved_by_turn": solved_by_turn,
        "by_bucket": by_field(rows, "bucket"),
        "seconds": seconds,
        "over_budget": over_budget(seconds, args.budget_minutes),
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


def evaluate(
    backend,
    entries: list[items.Item],
    seeds: list[int],
    args: argparse.Namespace,
    label: str,
    *,
    run_general_check: bool = True,
    batch_verifier=None,
    trajectory_writer=None,
) -> dict:
    runs = []
    for seed in seeds:
        run = run_once(
            backend,
            entries,
            seed,
            args,
            batch_verifier=batch_verifier,
            trajectory_writer=trajectory_writer,
            split_label=label,
        )
        runs.append(run)
        print(
            f"[{label}] seed {seed}: turn-1 {run['metrics'][FIRST_TURN]:.3f}  "
            f"verified@{args.turns} {run['metrics'][ALL_TURNS]:.3f}  "
            f"({run['metrics']['failed']} failed, {run['seconds'] / 60:.1f} min of {args.budget_minutes:g})",
            flush=True,
        )
        if run["over_budget"]:
            print(
                f"[{label}] seed {seed}: over the {args.budget_minutes:g}-minute budget; "
                f"drop --count or --turns before reporting this number",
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
        "budget_minutes": args.budget_minutes,
        "over_budget": any(run["over_budget"] for run in runs),
        "aggregate": aggregate(runs),
        "by_bucket": by_field([row for run in runs for row in run["rows"]], "bucket"),
        "failure_kinds": failure_kinds([row for run in runs for row in run["rows"]]),
    }
    if args.general_check and run_general_check:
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
    parser.add_argument("--base-url", help="defaults to $VLLM_SERVER_URL, then http://localhost:8000/v1")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    parser.add_argument("--splits", nargs="+", choices=("eval", "fresh"), default=["eval"])
    parser.add_argument("--count", type=int, default=100, help="items per split")
    parser.add_argument("--no-stratify", action="store_true", help="pick items at random instead of per bucket")
    parser.add_argument("--turns", type=int, default=1, help="attempts per item, each with verifier feedback")
    parser.add_argument("--seeds", nargs="+", default=["1"], help="a count (3 -> seeds 0,1,2) or explicit seeds")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=16, help="concurrent HTTP requests for the openai backend")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=800)
    parser.add_argument("--general-check", action="store_true")
    parser.add_argument(
        "--verify-backend",
        choices=("local", "baseten"),
        default="local",
        help="where to run CPython 3.12 bytecode verification: local process or isolated Baseten microVM",
    )
    parser.add_argument("--baseten-sandbox-image", default=baseten_sandbox.DEFAULT_IMAGE)
    parser.add_argument("--baseten-sandbox-cpu", type=int, default=baseten_sandbox.DEFAULT_CPU)
    parser.add_argument("--baseten-sandbox-memory", type=int, default=baseten_sandbox.DEFAULT_MEMORY_MB)
    parser.add_argument("--baseten-sandbox-region", default=None)
    parser.add_argument(
        "--trajectories-out",
        type=Path,
        help="optional JSONL file recording per-turn raw outputs, extracted code, and verifier results",
    )
    parser.add_argument(
        "--budget-minutes",
        type=float,
        default=120.0,
        help="wall clock allowed per seed, the organisers' two hours on a served model",
    )
    parser.add_argument("--output", type=Path, help="write the full result JSON here")
    args = parser.parse_args()

    seeds = parse_seeds(args.seeds)
    args.backend = backend_choice(args.backend, args.model)
    print(
        json.dumps(
            {
                "backend": args.backend,
                "base_url": args.base_url or backends.default_base_url(),
                "verify_backend": args.verify_backend,
            }
        )
    )
    splits = {
        split: items.sample(load_split(args.items, split), args.count, stratify=not args.no_stratify)
        for split in args.splits
    }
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
    batch_verifier = None
    with contextlib.ExitStack() as stack:
        trajectory_writer = None
        if args.trajectories_out:
            args.trajectories_out.parent.mkdir(parents=True, exist_ok=True)
            traj_fh = stack.enter_context(args.trajectories_out.open("w", encoding="utf-8"))

            def trajectory_writer(record: dict) -> None:
                traj_fh.write(json.dumps(record) + "\n")
                traj_fh.flush()

        if args.verify_backend == "baseten":
            batch_verifier = stack.enter_context(
                baseten_sandbox.BasetenSandboxVerifier(
                    image=args.baseten_sandbox_image,
                    cpu=args.baseten_sandbox_cpu,
                    memory_mb=args.baseten_sandbox_memory,
                    region=args.baseten_sandbox_region,
                    lazy=True,
                )
            )

        if args.compare_base:
            if not args.adapter:
                raise SystemExit("--compare-base needs --adapter")
            base = backends.build_backend(
                args.model,
                examples,
                backend=args.backend,
                base_url=args.base_url or backends.default_base_url(),
                api_key_env=args.api_key_env,
                batch_size=args.batch_size,
                revision=args.revision,
                concurrency=args.concurrency,
            )
            results.extend(
                evaluate(
                    base,
                    entries,
                    seeds,
                    args,
                    f"base/{split}",
                    run_general_check=(index == 0),
                    batch_verifier=batch_verifier,
                    trajectory_writer=trajectory_writer,
                )
                for index, (split, entries) in enumerate(splits.items())
            )
            del base
            gc.collect()
            _release_cuda_cache()
        backend = backends.build_backend(
            args.model,
            examples,
            adapter=args.adapter,
            backend=args.backend,
            base_url=args.base_url or backends.default_base_url(),
            api_key_env=args.api_key_env,
            batch_size=args.batch_size,
            revision=args.revision,
            concurrency=args.concurrency,
        )
        label_prefix = "" if not args.adapter else "tuned/"
        results.extend(
            evaluate(
                backend,
                entries,
                seeds,
                args,
                f"{label_prefix}{split}",
                run_general_check=(index == 0),
                batch_verifier=batch_verifier,
                trajectory_writer=trajectory_writer,
            )
            for index, (split, entries) in enumerate(splits.items())
        )

    report = {
        "model": backend.name,
        "turns": args.turns,
        "seeds": seeds,
        "verify_backend": args.verify_backend,
        "seconds": time.monotonic() - started,
        "results": results,
    }
    if batch_verifier is not None:
        report["baseten_sandbox"] = batch_verifier.stats()
    if hasattr(backend, "usage_summary"):
        report["usage"] = backend.usage_summary()
    print(json.dumps({"summary": _summary(results), "seconds": round(report["seconds"], 1)}, indent=2))
    print(f"total {report['seconds'] / 60:.1f} min")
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
            "minutes_per_seed": round(statistics.fmean(run["seconds"] for run in result["runs"]) / 60, 2),
            "over_budget": result["over_budget"],
        }
        for result in results
    ]


if __name__ == "__main__":
    main()
