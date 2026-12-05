"""Build the decompiler corpus from a source tree or a manifest of downloaded sdists.

    python competition/decompile/make_items.py --src /usr/lib/python3.12 --package stdlib --licence PSF-2.0
    python competition/decompile/make_items.py --manifest data/sdists/manifest.jsonl --out data/items

Every row is a verified pair: the canonical target compiles back to the original function's code object. The
split is by package, so no package contributes to both train and the held-out eval.
"""

# ruff: noqa: T201

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import items

DEFAULT_OUT = Path(__file__).with_name("data") / "items"


def load_manifest(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def collect(args: argparse.Namespace) -> tuple[list[items.Item], dict]:
    if args.manifest:
        entries = load_manifest(args.manifest)
    else:
        if not args.package or not args.licence:
            raise SystemExit("--src needs --package and --licence")
        entries = [
            {
                "package": args.package,
                "licence": args.licence,
                "path": str(args.src),
                "split": args.split or items.package_split(args.package, args.eval_fraction),
            }
        ]

    found: list[items.Item] = []
    dropped: Counter = Counter()
    for entry in entries:
        root = Path(entry["path"])
        if not root.exists():
            dropped["missing_tree"] += 1
            continue
        split = entry.get("split") or items.package_split(entry["package"], args.eval_fraction)
        package_items, package_dropped = items.extract_tree(
            root,
            package=entry["package"],
            licence=entry["licence"],
            split=split,
            min_dis_lines=args.min_dis_lines,
            max_dis_lines=args.max_dis_lines,
        )
        if args.max_per_package:
            package_items.sort(key=lambda item: (item.module_path, item.qualname))
            package_items = package_items[: args.max_per_package]
        found.extend(package_items)
        dropped.update(package_dropped)
    kept, duplicates = items.dedupe(found)
    if duplicates:
        dropped["duplicate"] = len(duplicates)
    report = items.summary(kept) | {"dropped": dict(sorted(dropped.items()))}
    train_packages = {item.package for item in kept if item.split == "train"}
    for split in ("eval", "fresh"):
        report[f"package_overlap_{split}"] = len(
            train_packages & {item.package for item in kept if item.split == split}
        )
    return kept, report


def write_split(out_dir: Path, split: str, rows: list[items.Item]) -> Path | None:
    """An empty split writes nothing, so a second run cannot wipe the eval set it did not rebuild."""
    if not rows:
        return None
    path = out_dir / f"items_{split}.jsonl"
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row.to_dict(), sort_keys=True) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, help="one source tree, with --package and --licence")
    parser.add_argument("--package", help="package name recorded on every row of --src")
    parser.add_argument("--licence", help="licence recorded on every row of --src, e.g. MIT")
    parser.add_argument(
        "--manifest", type=Path, help="JSONL of {package, licence, path[, split]} written by fetch_data.py"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--split", choices=("train", "eval", "fresh"), help="override the package split of --src")
    parser.add_argument("--eval-fraction", type=float, default=items.EVAL_FRACTION)
    parser.add_argument("--min-dis-lines", type=int, default=12)
    parser.add_argument("--max-dis-lines", type=int, default=1500)
    parser.add_argument("--max-per-package", type=int, default=120)
    args = parser.parse_args()

    kept, report = collect(args)
    if not kept:
        raise SystemExit("no items kept; check --src and the licence")
    args.out.mkdir(parents=True, exist_ok=True)
    report["written"] = [
        str(path)
        for split in ("train", "eval", "fresh")
        if (path := write_split(args.out, split, [item for item in kept if item.split == split])) is not None
    ]
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
