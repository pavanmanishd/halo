"""Pin, download and unpack permissively licensed PyPI sdists for the corpus, plus a fresh eval set.

Runs on a machine with internet and no GPU; the image's own Python is enough, since everything here is
``urllib``, ``tarfile`` and ``zipfile``.

    python competition/decompile/fetch_data.py pin --count 1500 --out data/packages.jsonl
    python competition/decompile/fetch_data.py download --pins data/packages.jsonl --out data/sdists
    python competition/decompile/fetch_data.py discover --since 2026-09-01
    python competition/decompile/fetch_data.py fresh --since 2026-09-01 --count 80 --out data/fresh.jsonl \\
        --candidates data/fresh-candidates.jsonl
    python competition/decompile/fetch_data.py download --pins data/fresh.jsonl --out data/sdists

``pin`` freezes ``name==version`` plus the licence it found, so a rerun downloads exactly the same sdists.
``fresh`` picks packages whose first PyPI release is after ``--since``: nothing in the training corpus can
hold their code, because the code did not exist when the corpus was pinned. ``discover`` widens the pool that
``fresh`` draws from, by asking GitHub for young, permissively licensed Python repositories.
"""

# ruff: noqa: T201

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from xml.etree import ElementTree

PYPI = "https://pypi.org/pypi/{package}/json"
TOP_PACKAGES = "https://hugovk.github.io/top-pypi-packages/top-pypi-packages-30-days.min.json"
NEW_PACKAGES = "https://pypi.org/rss/packages.xml"
UPDATED_PACKAGES = "https://pypi.org/rss/updates.xml"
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

ALEXANDRIA_SOURCE = "firecrawl:github-com/repositories/search_repos"
ALEXANDRIA_CAPABILITY = "repositories/search_repos"
ALEXANDRIA_PROVIDER = "github-com"
ALEXANDRIA_CREDITS_PER_CALL = 5
GITHUB_LICENCES = ("mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc")
DISCOVERED_BY = {"firecrawl": "firecrawl"}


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


def feed_names(url: str, sleep: float) -> list[str]:
    """Project names on one of PyPI's RSS feeds: new projects, or projects that just released."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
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
            # the updated feed links to /project/<name>/<version>/, so the last segment is not the name
            names.append(link.split("/project/", 1)[1].split("/")[0])
    return names


def pep503(name: str) -> str:
    """The normalised project name every index and API agrees on."""
    return re.sub(r"[-_.]+", "-", name).lower()


def pypi_project_name(url: str | None) -> str | None:
    """The project a ``pypi.org/project/<name>`` URL points at, or None for any other homepage."""
    if not url:
        return None
    parts = urllib.parse.urlsplit(url)
    if (parts.hostname or "").lower() not in {"pypi.org", "www.pypi.org"}:
        return None
    segments = [segment for segment in parts.path.split("/") if segment]
    if len(segments) >= 2 and segments[0] == "project":
        return segments[1]
    return None


def repository_names(repository: dict) -> list[str]:
    """The PyPI names one repository could publish under: its own name, and the PyPI link it advertises."""
    names = [repository.get("name") or "", pypi_project_name(repository.get("homepage")) or ""]
    return [pep503(name) for name in names if name]


def github_queries(since: str, min_stars: int) -> list[str]:
    """One GitHub search per licence we accept, so no query has to page past GitHub's 1,000-result cap."""
    return [f"language:python created:>{since} license:{licence} stars:>{min_stars}" for licence in GITHUB_LICENCES]


class SearchFailed(Exception):
    """The search tool reported an error, carrying the calls it billed before it did."""

    def __init__(self, message: str, calls: int) -> None:
        super().__init__(message)
        self.calls = calls


def paced_scrape(client: object, alexandria: dict, interval: float, attempts: int = 4) -> object:
    """One Alexandria call, spaced ``interval`` seconds after the last and retried when the rate limit refuses it."""
    for attempt in range(attempts):
        time.sleep(interval)
        try:
            return client.scrape(alexandria=alexandria)
        except Exception as error:
            if type(error).__name__ != "RateLimitError" or attempt == attempts - 1:
                raise
            time.sleep(max(interval, 1.0) * 3)
    raise AssertionError("unreachable")


def search_repositories(client: object, query: str, max_pages: int, interval: float = 0.0) -> tuple[list[dict], int]:
    """Every repository the query returns, and the number of billed calls it took to collect them."""
    repositories: list[dict] = []
    page = 1
    calls = 0
    while page <= max_pages:
        result = paced_scrape(
            client,
            {
                "provider": ALEXANDRIA_PROVIDER,
                "capability": ALEXANDRIA_CAPABILITY,
                "options": {"query": query, "sort": "stars", "order": "desc", "per_page": 100, "page": page},
            },
            interval,
        )
        calls += 1
        hits = getattr(result, "alexandria", None) or []
        if not hits:
            break
        tool = hits[0]
        if tool.error is not None:
            raise SearchFailed(f"{query} page {page}: {tool.error}", calls)
        data = tool.data or {}
        repositories.extend(data.get("repositories") or [])
        if not data.get("has_next"):
            break
        page = data.get("next_page") or page + 1
    return repositories, calls


def firecrawl_client(key_file: Path | None) -> object:
    """A Firecrawl client, keyed from the file or the environment; the key itself is never printed."""
    from firecrawl import Firecrawl  # noqa: PLC0415

    key = (key_file.read_text().strip() if key_file is not None else "") or os.environ.get("FIRECRAWL_API_KEY", "")
    key = key.strip()
    if not key:
        raise SystemExit("no Firecrawl key: pass --key-file or set FIRECRAWL_API_KEY")
    return Firecrawl(api_key=key)


def discover_command(args: argparse.Namespace, client: object | None = None) -> dict:
    """Candidate PyPI names for the fresh split, discovered from GitHub and written one JSONL row each."""
    client = client if client is not None else firecrawl_client(args.key_file)
    rows: dict[str, dict] = {}
    seen = 0
    calls = 0
    for query in github_queries(args.since, args.min_stars):
        try:
            repositories, used = search_repositories(client, query, args.max_pages, getattr(args, "interval", 0.0))
        except SearchFailed as error:
            calls += error.calls
            print(f"skip query {query}: {error}")
            continue
        calls += used
        for repository in repositories:
            seen += 1
            if repository.get("is_fork") or repository.get("archived"):
                continue
            licence = (repository.get("license") or {}).get("spdx_id") or ""
            for name in repository_names(repository):
                if name in rows:
                    continue
                rows[name] = {
                    "name": name,
                    "repo": repository.get("full_name") or "",
                    "stars": repository.get("stars") or 0,
                    "created_at": repository.get("created_at") or "",
                    "licence": licence,
                    "query": query,
                    "source": ALEXANDRIA_SOURCE,
                }
    write_rows(args.out, list(rows.values()))
    report = {
        "candidates": len(rows),
        "repositories": seen,
        "calls": calls,
        "credits": calls * ALEXANDRIA_CREDITS_PER_CALL,
        "since": args.since,
        "out": str(args.out),
    }
    print(json.dumps(report, indent=2))
    return report


def read_candidate_names(path: Path | None) -> list[str]:
    """The names in a ``discover`` output file, in the order it wrote them."""
    if path is None or not path.exists():
        return []
    return [row["name"] for row in read_rows(path) if row.get("name")]


def fresh_candidates(args: argparse.Namespace) -> list[tuple[str, str]]:
    """Every name worth testing for a first release after the snapshot, each tagged with where it came from.

    The popular list is deep enough to hold a few packages created after any snapshot; the two feeds hold the
    projects that were created recently, which no popularity ranking reaches yet. A discovered list comes first,
    because those names were chosen for age rather than popularity.
    """
    sources = [
        ("firecrawl", read_candidate_names(getattr(args, "candidates", None))),
        ("popular", top_packages(args.pool, args.sleep)),
        ("newest", feed_names(NEW_PACKAGES, args.sleep)),
        ("updated", feed_names(UPDATED_PACKAGES, args.sleep)),
        ("named", list(args.names or ())),
    ]
    seen: dict[str, str] = {}
    ordered: list[tuple[str, str]] = []
    for source, names in sources:
        for name in names:
            if name in seen:
                continue
            seen[name] = source
            ordered.append((name, source))
    return ordered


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


def fresh_command(args: argparse.Namespace, fetch: object | None = None) -> None:
    """Packages whose first release is after --since, at the newest version that has an sdist."""
    fetch = fetch if fetch is not None else fetch_json
    rows: list[dict] = []
    scanned: dict[str, int] = {}
    admitted: dict[str, int] = {}
    for name, source in fresh_candidates(args):
        if len(rows) >= args.count:
            break
        scanned[source] = scanned.get(source, 0) + 1
        try:
            payload = fetch(PYPI.format(package=name))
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
                "discovered_by": DISCOVERED_BY.get(source, "pypi-feed"),
            }
        )
        admitted[source] = admitted.get(source, 0) + 1
        if args.sleep:
            time.sleep(args.sleep)
    write_rows(args.out, rows)
    report = {"fresh": len(rows), "since": args.since, "out": str(args.out), "scanned": scanned, "admitted": admitted}
    if len(rows) < args.count:
        report["short"] = (
            f"only {len(rows)} of {args.count} wanted: raise --pool, or take a later --since, "
            "or widen the pool with discover and --candidates"
        )
    print(json.dumps(report, indent=2))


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


class UnsupportedArchive(Exception):
    """The bytes are neither a tar nor a zip: an HTML error page, a truncated download, a placeholder."""


class Skipped(Exception):
    """A package this run deliberately does not vendor, carrying the reason for the counter."""


def archive_kind(path: Path) -> str | None:
    """The payload the download actually holds, not the suffix PyPI served it under."""
    if tarfile.is_tarfile(path):
        return "tar"
    if zipfile.is_zipfile(path):
        return "zip"
    return None


def extract(archive: Path, target: Path) -> Path:
    """Unpack one sdist, tar or zip, and return its top directory."""
    kind = archive_kind(archive)
    if kind is None:
        raise UnsupportedArchive(archive.name)
    target.mkdir(parents=True, exist_ok=True)
    if kind == "tar":
        with tarfile.open(archive) as handle:
            handle.extractall(target, filter="data")
    else:
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(target)
    tops = [path for path in target.iterdir() if path.is_dir()]
    return tops[0] if len(tops) == 1 else target


def download_command(args: argparse.Namespace) -> None:
    """Download and unpack, appending one manifest line per package so a crash loses nothing.

    Rerunning on the same output directory resumes: a package already extracted is not fetched again, and its
    manifest line is restored from the directory, so a partial run costs only the packages it never reached.
    """
    rows = read_rows(args.pins)
    args.out.mkdir(parents=True, exist_ok=True)
    staging = args.out / "archives"
    staging.mkdir(exist_ok=True)
    manifest_path = args.out / f"manifest-{args.split}.jsonl"
    done = {entry["package"]: entry for entry in read_rows(manifest_path)} if manifest_path.exists() else {}
    skipped: dict[str, int] = {}
    fetched = 0

    def skip(package: str, reason: str, detail: object) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1
        print(f"skip {package} ({reason}): {detail}", flush=True)

    with manifest_path.open("a") as manifest_handle:
        for index, row in enumerate(rows, start=1):
            package = row["package"]
            split = row.get("split") or args.split
            if args.only and package not in args.only:
                continue
            if package in done:
                continue
            directory = args.out / f"{package}-{row['version']}"
            archive = staging / f"{package}-{row['version']}"
            try:
                if not (directory / "manifest.json").exists():
                    if not archive.exists():
                        download(row["sdist_url"], archive, row.get("sha256", ""))
                    if archive.stat().st_size > args.max_mb * 1_000_000:
                        raise Skipped(f"sdist is over {args.max_mb} MB")
                    root = extract(archive, directory)
                    (directory / "manifest.json").write_text(
                        json.dumps({**row, "root": str(root), "archive": archive_kind(archive)}, indent=2)
                    )
                    archive.unlink(missing_ok=True)
                    fetched += 1
                recorded = json.loads((directory / "manifest.json").read_text())
            except Skipped as error:
                archive.unlink(missing_ok=True)
                skip(package, "size", error)
                continue
            except UnsupportedArchive as error:
                shutil.rmtree(directory, ignore_errors=True)
                archive.unlink(missing_ok=True)
                skip(package, "not_an_archive", error)
                continue
            except (tarfile.TarError, zipfile.BadZipFile, EOFError, OSError) as error:
                shutil.rmtree(directory, ignore_errors=True)
                archive.unlink(missing_ok=True)
                skip(package, "archive", error)
                continue
            except (urllib.error.URLError, TimeoutError, ValueError) as error:
                archive.unlink(missing_ok=True)
                skip(package, "download", error)
                continue
            done[package] = recorded
            manifest_handle.write(
                json.dumps(
                    {
                        "package": recorded["package"],
                        "version": recorded["version"],
                        "licence": recorded["licence"],
                        "path": recorded["root"],
                        "archive": recorded.get("archive"),
                        "split": split,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
            manifest_handle.flush()
            if index % 50 == 0:
                print(f"{index}/{len(rows)} read, {len(done)} in the manifest", flush=True)
            if args.sleep:
                time.sleep(args.sleep)
    print(
        json.dumps(
            {"manifest": str(manifest_path), "packages": len(done), "fetched": fetched, "skipped": skipped}, indent=2
        )
    )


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
    fresh.add_argument("--pool", type=int, default=5000, help="how many top PyPI names to scan for new packages")
    fresh.add_argument("--names", nargs="*", help="extra package names to test, e.g. ones you know are new")
    fresh.add_argument("--candidates", type=Path, help="a `discover` output file to test before the feeds")
    fresh.add_argument("--out", type=Path, default=DEFAULT_OUT / "fresh.jsonl")
    fresh.add_argument("--sleep", type=float, default=0.05)
    fresh.set_defaults(func=fresh_command)

    discover = sub.add_parser("discover", help="candidate names from GitHub, for `fresh --candidates`")
    discover.add_argument("--since", required=True, help="ISO date the repositories must be created after")
    discover.add_argument("--min-stars", type=int, default=10)
    discover.add_argument("--max-pages", type=int, default=10, help="GitHub returns at most 1,000 results per query")
    discover.add_argument("--out", type=Path, default=DEFAULT_OUT / "fresh-candidates.jsonl")
    discover.add_argument("--key-file", type=Path, help="Firecrawl key file; defaults to $FIRECRAWL_API_KEY")
    discover.add_argument(
        "--interval", type=float, default=6.5, help="seconds between calls; the Free plan allows 10 a minute"
    )
    discover.set_defaults(func=discover_command)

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
