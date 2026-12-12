"""Generate held-out eval items, ask a model, and score witness and none cases separately."""

import argparse
import json
import statistics
import sys
from pathlib import Path

from game import general_check
from game.generate import generate_items
from game.prompts import render_messages
from game.responders import build_responder
from game.verifier import ItemScore, score_item


def evaluate(
    responder, seeds, n_witness, n_none, seed_base, dump_path=None, *, run_general_check: bool = False
) -> dict:
    per_seed = []
    all_scores: list[ItemScore] = []
    all_items = []
    for seed in seeds:
        items = generate_items("eval", seed_base + seed, n_witness, n_none, verbose=False)
        prompts = [render_messages(item) for item in items]
        answers = responder.answer(items, prompts)
        if len(answers) != len(items):
            raise RuntimeError(f"responder returned {len(answers)} answers for {len(items)} items")
        scores = [score_item(item, answer) for item, answer in zip(items, answers, strict=True)]
        summary = _aggregate(scores)
        summary["seed"] = seed
        per_seed.append(summary)
        all_scores.extend(scores)
        all_items.extend((item, score, answer) for item, score, answer in zip(items, scores, answers, strict=True))
    pooled = _aggregate(all_scores)
    report = {
        "responder": responder.name,
        "seeds": list(seeds),
        "settings": {
            "n_witness": n_witness,
            "n_none": n_none,
            "seed_base": seed_base,
        },
        "per_seed": per_seed,
        "witness_accuracy": _mean([summary["witness_accuracy"] for summary in per_seed]),
        "none_accuracy": _mean([summary["none_accuracy"] for summary in per_seed]),
        "score": _mean([summary["score"] for summary in per_seed]),
        "excess_moves": _mean([summary["excess_moves"] for summary in per_seed]),
        "pooled": pooled,
        "slices": _slices(all_scores, all_items),
    }
    if run_general_check:
        report["general_check"] = general_check.run(responder)
    if dump_path:
        _dump(all_items, dump_path)
    return report


def _aggregate(scores: list[ItemScore]) -> dict:
    witness = [score for score in scores if score.kind == "witness"]
    none = [score for score in scores if score.kind == "none"]
    valid = [score for score in witness if score.valid]
    return {
        "n_witness": len(witness),
        "n_none": len(none),
        "witness_accuracy": _mean([score.correct for score in witness]),
        "none_accuracy": _mean([score.correct for score in none]),
        "score": _mean(
            [
                _mean([score.correct for score in witness]),
                _mean([score.correct for score in none]),
            ]
        ),
        "excess_moves": _mean([score.excess for score in valid]),
        "valid_rate": _mean([score.valid for score in witness]),
        "format_error_rate": _mean([score.format_error for score in scores]),
    }


def _mean(values) -> float | None:
    values = [value for value in values if value is not None]
    return statistics.fmean(values) if values else None


def _slices(scores: list[ItemScore], items_with_scores) -> dict:
    groups: dict[str, list[ItemScore]] = {}
    for item, score, _ in items_with_scores:
        for key, value in (
            ("topology", item.topology),
            ("changed", item.changed),
            ("features", ",".join(item.features)),
            ("none_kind", item.none_kind or "witness"),
        ):
            groups.setdefault(f"{key}:{value}", []).append(score)
    result = {}
    for name, group in sorted(groups.items()):
        witness = [score for score in group if score.kind == "witness"]
        none = [score for score in group if score.kind == "none"]
        result[name] = {
            "n": len(group),
            "witness_accuracy": _mean([score.correct for score in witness]),
            "none_accuracy": _mean([score.correct for score in none]),
        }
    return result


def _dump(items_with_scores, path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for item, score, answer in items_with_scores:
            handle.write(
                json.dumps(
                    {
                        "item_id": item.item_id,
                        "kind": score.kind,
                        "topology": item.topology,
                        "changed": item.changed,
                        "limit": item.limit,
                        "answer": answer,
                        "parsed_kind": score.parsed_kind,
                        "correct": score.correct,
                        "valid": score.valid,
                        "excess": score.excess,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def _print_table(report: dict) -> None:
    lines = [f"responder: {report['responder']}"]
    lines.append(f"{'seed':>6}  {'witness':>8}  {'none':>8}  {'score':>8}  {'excess':>7}  {'valid':>7}  {'format':>7}")
    for summary in report["per_seed"]:
        lines.append(
            f"{summary['seed']:>6}  {_fmt(summary['witness_accuracy']):>8}  {_fmt(summary['none_accuracy']):>8}  "
            f"{_fmt(summary['score']):>8}  {_fmt(summary['excess_moves']):>7}  {_fmt(summary['valid_rate']):>7}  "
            f"{_fmt(summary['format_error_rate']):>7}"
        )
    lines.append(
        f"{'mean':>6}  {_fmt(report['witness_accuracy']):>8}  {_fmt(report['none_accuracy']):>8}  "
        f"{_fmt(report['score']):>8}  {_fmt(report['excess_moves']):>7}"
    )
    lines.append("")
    lines.append("pooled slices")
    for name, summary in report["slices"].items():
        lines.append(
            f"  {name:<44} n={summary['n']:<4} witness={_fmt(summary['witness_accuracy']):>6} "
            f"none={_fmt(summary['none_accuracy']):>6}"
        )
    if "general_check" in report:
        gc = report["general_check"]
        lines.append("")
        lines.append(f"general check: {gc['score']:.3f} ({gc['passed']}/{gc['count']})")
        for area, score in gc["by_area"].items():
            lines.append(f"  {area:<14} {score:.3f}")
    sys.stdout.write("\n".join(lines) + "\n")


def _fmt(value) -> str:
    return "-" if value is None else f"{value:.3f}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Score a model on fresh two-build game items.")
    parser.add_argument(
        "--model", default="dummy:solver", help="Hub id, local path, or dummy:solver|none|random|search|constant"
    )
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seed-base", type=int, default=7000)
    parser.add_argument("--n-witness", type=int, default=100)
    parser.add_argument("--n-none", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--random-trials", type=int, default=128)
    parser.add_argument("--out", default=None)
    parser.add_argument("--dump", default=None)
    parser.add_argument("--general-check", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    for path in (args.out, args.dump):
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
    options = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "device": args.device,
        "dtype": args.dtype,
        "random_trials": args.random_trials,
    }
    responder = build_responder(args.model, seed=args.seed_base, adapter=args.adapter, **options)
    report = evaluate(
        responder,
        seeds=list(range(args.seeds)),
        n_witness=args.n_witness,
        n_none=args.n_none,
        seed_base=args.seed_base,
        dump_path=args.dump,
        run_general_check=args.general_check,
    )
    if not args.quiet:
        _print_table(report)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
