"""Pin, download and unpack permissively licensed PyPI sdists for the corpus, plus a fresh eval set.

Runs on a machine with internet and no GPU; the image's own Python is enough, since everything here is
``urllib`` and ``tarfile``.

    python competition/decompile/fetch_data.py pin --count 1500 --out data/packages.jsonl
    python competition/decompile/fetch_data.py download --pins data/packages.jsonl --out data/sdists
    python competition/decompile/fetch_data.py fresh --since 2026-01-01 --count 80 --out data/fresh.jsonl
    python competition/decompile/fetch_data.py download --pins data/fresh.jsonl --out data/sdists

``pin`` freezes ``name==version`` plus the licence it found, so a rerun downloads exactly the same sdists.
``fresh`` picks packages whose first PyPI release is after ``--since``: nothing in the training corpus can
hold their code, because the code did not exist when the corpus was pinned.
"""

# ruff: noqa: T201

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from xml.etree import ElementTree

PYPI = "https://pypi.org/pypi/{package}/json"
TOP_PACKAGES = "https://hugovk.github.io/top-pypi-packages/top-pypi-packages-30-days.min.json"
NEW_PACKAGES = "https://pypi.org/rss/packages.xml"
USER_AGENT = "halo-decompile-corpus/1.0 (+https://whitecircle.com/halo)"

_CLASSIFIER_LICENCES = {
    "License :: OSI Approved :: MIT License": "MIT",
    "License :: OSI Approved :: Apache Software License": "Apache-2.0",
    "License :: OSI Approved :: BSD License": "BSD-3-Clause",
    "License :: OSI Approved :: BSD License (3 clause)": "BSD-3-Clause",
    "License :: OSI Approved :: BSD License (2 clause)": "BSD-2-Clause",
    "License :: OSI Approved :: ISC License (ISCL)": "ISC",
}
ACCEPTED = ("MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause")

DEFAULT_OUT = Path(__file__).with_name("data")


def fetch_json(url: str, attempts: int = 3, timeout: float = 30.0) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            if attempt == attempts - 1:
                raise
            time.sleep(1.0 + attempt)
    raise RuntimeError("unreachable")


def _expression_licence(expression: str) -> str | None:
    """The first accepted alternative of a PEP 639 expression; a conjunction is refused whole."""
    if " AND " in f" {expression.upper()} ":
        return None
    tokens = expression.replace("(", " ").replace(")", " ").split()
    for token in tokens:
        if token in ACCEPTED:
            return token
    return None


def licence_of(info: dict) -> tuple[str, str] | None:
    """The canonical licence id and the evidence for it, or None when it is not one we accept."""
    expression = (info.get("license_expression") or "").strip()
    if expression:
        canonical = _expression_licence(expression)
        if canonical is not None:
            return canonical, f"license_expression: {expression}"
        return None
    declared = (info.get("license") or "").strip()
    upper = declared.upper()
    if upper in {"MIT", "MIT LICENSE", "MIT LICENCE"}:
        return "MIT", f"license: {declared}"
    if upper.startswith("APACHE") and "2" in upper:
        return "Apache-2.0", f"license: {declared}"
    if upper.startswith("BSD") and ("3" in upper or "THREE" in upper):
        return "BSD-3-Clause", f"license: {declared}"
    if upper.startswith("BSD") and ("2" in upper or "TWO" in upper):
        return "BSD-2-Clause", f"license: {declared}"
    for classifier in info.get("classifiers") or ():
        canonical = _CLASSIFIER_LICENCES.get(classifier)
        if canonical in ACCEPTED:
            return canonical, f"classifier: {classifier}"
    return None


def latest_sdist(payload: dict, before: str = "") -> tuple[str, dict] | None:
    """The newest release that ships an sdist (the source is what we need), newest first, yanked skipped.

    ``before`` freezes the corpus at a snapshot date: only releases uploaded by then are eligible.
    """
    releases = payload.get("releases") or {}

    def uploaded(version: str) -> str:
        rows = [row for row in releases.get(version, ()) if row.get("upload_time_iso_8601")]
        stamps = [row["upload_time_iso_8601"] for row in rows]
        if before:
            stamps = [stamp for stamp in stamps if stamp <= before]
        return max(stamps, default="")

    ordered = sorted((version for version, rows in releases.items() if rows), key=uploaded, reverse=True)
    for version in ordered:
        if not uploaded(version):
            continue
        rows = [row for row in releases.get(version, ()) if row.get("packagetype") == "sdist"]
        rows = [row for row in rows if not row.get("yanked")]
        if before:
            rows = [row for row in rows if row.get("upload_time_iso_8601", "") <= before]
        if rows:
            return version, rows[0]
    return None


def first_release(payload: dict) -> str:
    stamps = [
        row["upload_time_iso_8601"]
        for rows in (payload.get("releases") or {}).values()
        for row in rows
        if row.get("upload_time_iso_8601")
    ]
    return min(stamps) if stamps else ""


def top_packages(count: int, sleep: float) -> list[str]:
    payload = fetch_json(TOP_PACKAGES)
    names = [row["project"] for row in payload.get("rows") or ()]
    if sleep:
        time.sleep(sleep)
    return names[:count]


def newest_packages(sleep: float) -> list[str]:
    """The names on PyPI's new-project feed: brand new projects never reach the popular list."""
    request = urllib.request.Request(NEW_PACKAGES, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            feed = ElementTree.fromstring(response.read())
    except (urllib.error.URLError, TimeoutError, ElementTree.ParseError):
        return []
    if sleep:
        time.sleep(sleep)
    names = []
    for item in feed.iter("item"):
        link = (item.findtext("link") or "").rstrip("/")
        if "/project/" in link:
            names.append(link.rsplit("/", 1)[-1])
    return names


def pin_command(args: argparse.Namespace) -> None:
    rows: list[dict] = []
    for name in top_packages(args.pool, args.sleep):
        if len(rows) >= args.count:
            break
        try:
            payload = fetch_json(PYPI.format(package=name))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            print(f"skip {name}: {error}")
            continue
        licence = licence_of(payload.get("info") or {})
        if licence is None:
            continue
        picked = latest_sdist(payload, args.before or "")
        if picked is None:
            continue
        version, sdist = picked
        rows.append(
            {
                "package": name,
                "version": version,
                "licence": licence[0],
                "licence_evidence": licence[1],
                "sdist_url": sdist["url"],
                "sha256": sdist.get("digests", {}).get("sha256", ""),
                "upload_time": sdist.get("upload_time_iso_8601", ""),
            }
        )
        if args.sleep:
            time.sleep(args.sleep)
    write_rows(args.out, rows)
    print(json.dumps({"pinned": len(rows), "pool": args.pool, "before": args.before, "out": str(args.out)}, indent=2))


def fresh_command(args: argparse.Namespace) -> None:
    """Packages whose first release is after --since, at the newest version that has an sdist."""
    rows: list[dict] = []
    candidates = list(top_packages(args.pool, args.sleep))
    for name in [*newest_packages(args.sleep), *(args.names or ())]:
        if name not in candidates:
            candidates.append(name)
    for name in candidates:
        if len(rows) >= args.count:
            break
        try:
            payload = fetch_json(PYPI.format(package=name))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            print(f"skip {name}: {error}")
            continue
        if first_release(payload) <= args.since:
            continue
        licence = licence_of(payload.get("info") or {})
        if licence is None:
            continue
        picked = latest_sdist(payload)
        if picked is None or picked[1].get("upload_time_iso_8601", "") <= args.since:
            continue
        version, sdist = picked
        rows.append(
            {
                "package": name,
                "version": version,
                "licence": licence[0],
                "licence_evidence": licence[1],
                "sdist_url": sdist["url"],
                "sha256": sdist.get("digests", {}).get("sha256", ""),
                "upload_time": sdist.get("upload_time_iso_8601", ""),
                "split": "fresh",
            }
        )
        if args.sleep:
            time.sleep(args.sleep)
    write_rows(args.out, rows)
    if len(rows) < args.count:
        print(f"only {len(rows)} packages first released after {args.since} in the top {args.pool}")
    print(json.dumps({"fresh": len(rows), "since": args.since, "out": str(args.out)}, indent=2))


def download(url: str, target: Path, sha256: str, timeout: float = 120.0) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    digest = hashlib.sha256()
    with urllib.request.urlopen(request, timeout=timeout) as response, target.open("wb") as handle:
        for chunk in iter(lambda: response.read(1 << 20), b""):
            digest.update(chunk)
            handle.write(chunk)
    if sha256 and digest.hexdigest() != sha256:
        target.unlink()
        raise ValueError(f"sha256 mismatch for {url}")


def extract(tarball: Path, target: Path) -> Path:
    """Unpack one sdist and return its top directory; members escaping the target are refused."""
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tarball) as archive:
        archive.extractall(target, filter="data")
    tops = [path for path in target.iterdir() if path.is_dir()]
    return tops[0] if len(tops) == 1 else target


def download_command(args: argparse.Namespace) -> None:
    rows = read_rows(args.pins)
    args.out.mkdir(parents=True, exist_ok=True)
    tarballs = args.out / "tarballs"
    tarballs.mkdir(exist_ok=True)
    manifest = []
    for index, row in enumerate(rows, start=1):
        split = row.get("split") or args.split
        directory = args.out / f"{row['package']}-{row['version']}"
        if args.only and row["package"] not in args.only:
            continue
        if not (directory / "manifest.json").exists():
            tarball = tarballs / f"{row['package']}-{row['version']}.tar.gz"
            if not tarball.exists():
                try:
                    download(row["sdist_url"], tarball, row.get("sha256", ""))
                except (urllib.error.URLError, TimeoutError, ValueError) as error:
                    print(f"skip {row['package']}: {error}")
                    continue
            if tarball.stat().st_size > args.max_mb * 1_000_000:
                tarball.unlink()
                print(f"skip {row['package']}: sdist is over {args.max_mb} MB")
                continue
            directory.mkdir(parents=True, exist_ok=True)
            try:
                root = extract(tarball, directory)
            except (tarfile.TarError, EOFError, OSError) as error:
                shutil.rmtree(directory, ignore_errors=True)
                tarball.unlink(missing_ok=True)
                print(f"skip {row['package']}: not a readable tar archive ({error})")
                continue
            (directory / "manifest.json").write_text(json.dumps({**row, "root": str(root)}, indent=2))
            tarball.unlink()
        recorded = json.loads((directory / "manifest.json").read_text())
        manifest.append(
            {
                "package": recorded["package"],
                "version": recorded["version"],
                "licence": recorded["licence"],
                "path": recorded["root"],
                "split": split,
            }
        )
        if index % 50 == 0:
            print(f"{index}/{len(rows)} downloaded")
        if args.sleep:
            time.sleep(args.sleep)
    write_rows(args.out / f"manifest-{args.split}.jsonl", manifest)
    print(json.dumps({"downloaded": len(manifest), "out": str(args.out)}, indent=2))


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    pin = sub.add_parser("pin", help="freeze a list of permissively licensed packages and their sdists")
    pin.add_argument("--count", type=int, default=1500)
    pin.add_argument("--pool", type=int, default=6000, help="how many top PyPI names to consider")
    pin.add_argument("--before", help="snapshot date: only releases uploaded by then, e.g. 2026-06-01")
    pin.add_argument("--out", type=Path, default=DEFAULT_OUT / "packages.jsonl")
    pin.add_argument("--sleep", type=float, default=0.05)
    pin.set_defaults(func=pin_command)

    fresh = sub.add_parser("fresh", help="pin packages whose first release is after --since")
    fresh.add_argument("--since", required=True, help="ISO date, e.g. 2026-01-01")
    fresh.add_argument("--count", type=int, default=80)
    fresh.add_argument("--pool", type=int, default=6000)
    fresh.add_argument("--names", nargs="*", help="extra package names to test, e.g. ones you know are new")
    fresh.add_argument("--out", type=Path, default=DEFAULT_OUT / "fresh.jsonl")
    fresh.add_argument("--sleep", type=float, default=0.05)
    fresh.set_defaults(func=fresh_command)

    download_parser = sub.add_parser("download", help="download and unpack the pinned sdists")
    download_parser.add_argument("--pins", type=Path, required=True)
    download_parser.add_argument("--out", type=Path, default=DEFAULT_OUT / "sdists")
    download_parser.add_argument("--split", choices=("train", "eval", "fresh"), default="train")
    download_parser.add_argument("--only", nargs="*", help="package names to fetch, for a spot check")
    download_parser.add_argument("--max-mb", type=float, default=60.0)
    download_parser.add_argument("--sleep", type=float, default=0.0)
    download_parser.set_defaults(func=download_command)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
