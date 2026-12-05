"""Data-source regressions: licence filtering, sdist choice, fresh-item selection and safe unpacking."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tarfile
import urllib.error
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

DECOMPILE_DIR = Path(__file__).resolve().parents[1]
if str(DECOMPILE_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMPILE_DIR))

import fetch_data  # noqa: E402


def test_a_permissive_licence_is_recognised_from_every_field_pypi_uses():
    assert fetch_data.licence_of({"license_expression": "MIT"}) == ("MIT", "license_expression: MIT")
    assert fetch_data.licence_of({"license_expression": "BSD-3-Clause"})[0] == "BSD-3-Clause"
    assert fetch_data.licence_of({"license_expression": "Apache-2.0 OR MIT"})[0] == "Apache-2.0"
    assert fetch_data.licence_of({"license": "MIT License"})[0] == "MIT"
    assert fetch_data.licence_of({"license": "BSD 2-Clause"})[0] == "BSD-2-Clause"
    assert fetch_data.licence_of({"classifiers": ["License :: OSI Approved :: MIT License"]})[0] == "MIT"


def test_a_copyleft_or_mixed_licence_is_refused():
    assert fetch_data.licence_of({"license_expression": "GPL-3.0-only"}) is None
    assert fetch_data.licence_of({"license_expression": "MIT AND LGPL-2.1-only"}) is None
    assert fetch_data.licence_of({"license": "BSD"}) is None
    assert fetch_data.licence_of({"classifiers": ["License :: OSI Approved :: GNU GPLv3"]}) is None
    assert fetch_data.licence_of({}) is None


def _release(version: str, stamp: str, *, sdist: bool = True, yanked: bool = False) -> list[dict]:
    rows = [
        {
            "packagetype": "bdist_wheel",
            "upload_time_iso_8601": stamp,
            "url": f"https://files/{version}.whl",
            "yanked": False,
        }
    ]
    if sdist:
        rows.append(
            {
                "packagetype": "sdist",
                "upload_time_iso_8601": stamp,
                "url": f"https://files/{version}.tar.gz",
                "yanked": yanked,
                "digests": {"sha256": f"sha-{version}"},
            }
        )
    return rows


def test_the_newest_release_that_ships_an_sdist_wins():
    payload = {
        "info": {"version": "2.0"},
        "releases": {
            "1.0": _release("1.0", "2024-01-01T00:00:00Z"),
            "2.0": _release("2.0", "2025-01-01T00:00:00Z", sdist=False),
            "1.5": _release("1.5", "2024-06-01T00:00:00Z"),
        },
    }
    version, sdist = fetch_data.latest_sdist(payload)
    assert version == "1.5"
    assert sdist["url"].endswith("1.5.tar.gz")


def test_a_yanked_sdist_is_skipped_and_the_first_release_is_the_earliest_upload():
    payload = {
        "info": {"version": "2.0"},
        "releases": {
            "1.0": _release("1.0", "2024-01-01T00:00:00Z"),
            "2.0": _release("2.0", "2025-01-01T00:00:00Z", yanked=True),
        },
    }
    assert fetch_data.latest_sdist(payload)[0] == "1.0"
    assert fetch_data.first_release(payload) == "2024-01-01T00:00:00Z"
    assert fetch_data.first_release({"releases": {}}) == ""


def test_a_fresh_package_is_one_whose_first_release_is_after_the_snapshot():
    payload = {"info": {"version": "1.0"}, "releases": {"1.0": _release("1.0", "2026-03-01T00:00:00Z")}}
    assert fetch_data.first_release(payload) > "2026-01-01"
    older = {"info": {"version": "2.0"}, "releases": {"2.0": _release("2.0", "2026-03-01T00:00:00Z")}}
    older["releases"]["0.1"] = _release("0.1", "2023-01-01T00:00:00Z")
    assert fetch_data.first_release(older) < "2026-01-01"


def test_unpacking_refuses_a_member_that_escapes_the_target(tmp_path):
    tarball = tmp_path / "evil.tar.gz"
    with tarfile.open(tarball, "w:gz") as archive:
        payload = b"x"
        member = tarfile.TarInfo("../escaped.txt")
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))
    with pytest.raises(tarfile.OutsideDestinationError):
        fetch_data.extract(tarball, tmp_path / "unpacked")
    assert not (tmp_path / "escaped.txt").exists()


def test_unpacking_returns_the_single_top_directory(tmp_path):
    tarball = tmp_path / "demo-1.0.tar.gz"
    with tarfile.open(tarball, "w:gz") as archive:
        for name in ("demo-1.0/demo/__init__.py", "demo-1.0/setup.py"):
            payload = b"VALUE = 1\n"
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
    root = fetch_data.extract(tarball, tmp_path / "unpacked")
    assert root.name == "demo-1.0"
    assert (root / "demo" / "__init__.py").read_text() == "VALUE = 1\n"


def _zip_sdist(path: Path, name: str = "demo-1.0") -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{name}/demo/__init__.py", "VALUE = 1\n")
        archive.writestr(f"{name}/setup.py", "from setuptools import setup\n")
    return path


def test_a_zip_sdist_is_unpacked_like_a_tarball(tmp_path):
    archive = _zip_sdist(tmp_path / "demo-1.0.zip")
    assert fetch_data.archive_kind(archive) == "zip"
    root = fetch_data.extract(archive, tmp_path / "unpacked")
    assert root.name == "demo-1.0"
    assert (root / "demo" / "__init__.py").read_text() == "VALUE = 1\n"


def test_the_payload_decides_the_archive_kind_not_the_suffix(tmp_path):
    tarball_named_zip = tmp_path / "awkward.zip"
    with tarfile.open(tarball_named_zip, "w:gz") as handle:
        payload = b"VALUE = 1\n"
        member = tarfile.TarInfo("demo-1.0/demo.py")
        member.size = len(payload)
        handle.addfile(member, io.BytesIO(payload))
    assert fetch_data.archive_kind(tarball_named_zip) == "tar"
    html = tmp_path / "error.tar.gz"
    html.write_bytes(b"<!DOCTYPE html><title>502</title>")
    assert fetch_data.archive_kind(html) is None
    with pytest.raises(fetch_data.UnsupportedArchive):
        fetch_data.extract(html, tmp_path / "unpacked")


def test_the_download_manifest_is_appended_as_it_goes_and_resumes(tmp_path, capsys):
    good = _zip_sdist(tmp_path / "good-1.0.zip", "good-1.0")
    broken = tmp_path / "broken-1.0.tar.gz"
    broken.write_bytes(b"<!DOCTYPE html><title>502 Bad Gateway</title>")
    rows = [
        {"package": "broken", "version": "1.0", "licence": "MIT", "sdist_url": broken.as_uri(), "sha256": ""},
        {"package": "good", "version": "1.0", "licence": "MIT", "sdist_url": good.as_uri(), "sha256": ""},
    ]
    pins = tmp_path / "pins.jsonl"
    pins.write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = tmp_path / "sdists"
    args = SimpleNamespace(pins=pins, out=out, split="train", only=None, max_mb=50, sleep=0)

    fetch_data.download_command(args)
    manifest_file = out / "manifest-train.jsonl"
    manifest = [json.loads(line) for line in manifest_file.read_text().splitlines()]
    assert [entry["package"] for entry in manifest] == ["good"]
    assert manifest[0]["archive"] == "zip"
    assert json.loads((out / "good-1.0" / "manifest.json").read_text())["archive"] == "zip"
    printed = capsys.readouterr().out
    assert '"skipped": {' in printed and '"not_an_archive": 1' in printed
    assert '"fetched": 1' in printed

    # a second run on the same volume downloads nothing and appends no duplicate line
    fetch_data.download_command(args)
    resumed = capsys.readouterr().out
    assert '"fetched": 0' in resumed
    assert '"packages": 1' in resumed
    lines = manifest_file.read_text().splitlines()
    assert len(lines) == 1

    # a package directory with no manifest of its own (a crash mid-extract) is rebuilt, not trusted
    (out / "good-1.0" / "manifest.json").unlink()
    manifest_file.unlink()
    fetch_data.download_command(args)
    rebuilt = capsys.readouterr().out
    assert '"fetched": 1' in rebuilt
    assert [json.loads(line)["package"] for line in manifest_file.read_text().splitlines()] == ["good"]


def test_a_downloaded_file_is_checked_against_its_sha256(tmp_path):
    source = tmp_path / "payload.bin"
    source.write_bytes(b"abc")
    digest = hashlib.sha256(b"abc").hexdigest()
    target = tmp_path / "copy.bin"
    fetch_data.download(source.as_uri(), target, digest)
    assert target.read_bytes() == b"abc"
    with pytest.raises(ValueError, match="sha256 mismatch"):
        fetch_data.download(source.as_uri(), tmp_path / "copy2.bin", "0" * 64)
    assert not (tmp_path / "copy2.bin").exists()


def test_a_download_that_is_not_a_tar_archive_is_skipped_and_the_rest_continue(tmp_path):
    good = tmp_path / "good-1.0.tar.gz"
    with tarfile.open(good, "w:gz") as archive:
        payload = b"VALUE = 1\n"
        member = tarfile.TarInfo("good-1.0/good.py")
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))
    bad = tmp_path / "bad-1.0.zip"
    bad.write_bytes(b"PK\x03\x04 not a tarball")
    pins = tmp_path / "pins.jsonl"
    rows = [
        {"package": "bad", "version": "1.0", "sdist_url": bad.as_uri(), "sha256": "", "licence": "MIT"},
        {"package": "good", "version": "1.0", "sdist_url": good.as_uri(), "sha256": "", "licence": "MIT"},
    ]
    pins.write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = tmp_path / "sdists"
    args = argparse.Namespace(pins=pins, out=out, split="train", only=None, max_mb=50, sleep=0)
    fetch_data.download_command(args)
    manifest = [json.loads(line) for line in (out / "manifest-train.jsonl").read_text().splitlines()]
    assert [entry["package"] for entry in manifest] == ["good"]
    assert not (out / "bad-1.0").exists()
    assert not (out / "tarballs" / "bad-1.0.tar.gz").exists()


def test_fresh_candidates_keep_the_first_source_that_named_a_package(monkeypatch):
    calls = []

    def fake_top(pool, sleep):
        calls.append(("popular", pool))
        return ["alpha", "beta"]

    def fake_feed(url, sleep):
        calls.append(("feed", url))
        return ["gamma", "alpha"] if "NEW" in url else ["beta", "delta"]

    monkeypatch.setattr(fetch_data, "top_packages", fake_top)
    monkeypatch.setattr(fetch_data, "feed_names", fake_feed)
    monkeypatch.setattr(fetch_data, "NEW_PACKAGES", "NEW")
    monkeypatch.setattr(fetch_data, "UPDATED_PACKAGES", "UPDATED")
    args = SimpleNamespace(pool=5000, sleep=0, names=["delta", "epsilon"])

    candidates = fetch_data.fresh_candidates(args)

    assert candidates == [
        ("alpha", "popular"),
        ("beta", "popular"),
        ("gamma", "newest"),
        ("delta", "updated"),
        ("epsilon", "named"),
    ]
    assert calls == [("popular", 5000), ("feed", "NEW"), ("feed", "UPDATED")]


def test_feed_names_read_the_project_out_of_both_link_shapes(monkeypatch):
    feed = b"""<rss><channel>
      <item><link>https://pypi.org/project/brand-new/</link></item>
      <item><link>https://pypi.org/project/just-released/2026.12.5/</link></item>
      <item><link>https://example.test/elsewhere/</link></item>
    </channel></rss>"""

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return feed

    monkeypatch.setattr(fetch_data.urllib.request, "urlopen", lambda request, timeout: Response())

    assert fetch_data.feed_names("https://pypi.org/rss/packages.xml", 0) == ["brand-new", "just-released"]


def _repository(full_name: str, **overrides) -> dict:
    repository = {
        "full_name": full_name,
        "name": full_name.split("/")[-1],
        "created_at": "2026-10-01T00:00:00Z",
        "stars": 40,
        "source_url": f"https://github.com/{full_name}",
        "homepage": None,
        "is_fork": False,
        "archived": False,
        "license": {"spdx_id": "MIT"},
    }
    repository.update(overrides)
    return repository


class FakeFirecrawl:
    """One recorded call per scrape, answering from ``pages[(query, page)] = (repositories, has_next, error)``."""

    def __init__(self, pages: dict[tuple[str, int], tuple[list[dict], bool, object]]):
        self.pages = pages
        self.calls: list[dict] = []

    def scrape(self, alexandria: dict) -> SimpleNamespace:
        self.calls.append(alexandria)
        options = alexandria["options"]
        repositories, has_next, error = self.pages[(options["query"], options["page"])]
        data = {"repositories": repositories, "has_next": has_next, "next_page": options["page"] + 1}
        return SimpleNamespace(alexandria=[SimpleNamespace(error=error, data=data)])


def test_a_repository_name_and_its_pypi_link_both_become_candidate_names():
    repository = _repository("acme/fresh_tool", homepage="https://pypi.org/project/Fresh.Tool/")
    assert fetch_data.repository_names(repository) == ["fresh-tool", "fresh-tool"]
    assert fetch_data.repository_names(_repository("acme/other", homepage="https://example.test/other")) == ["other"]
    assert fetch_data.pypi_project_name("https://pypi.org/project/Pkg_Name/1.2.3/") == "Pkg_Name"
    assert fetch_data.pypi_project_name(None) is None


def test_discover_pages_each_licence_query_and_skips_forks_and_archived_repositories(tmp_path):
    queries = fetch_data.github_queries("2026-09-01", 10)
    assert queries[0] == "language:python created:>2026-09-01 license:mit stars:>10"
    assert len(queries) == len(fetch_data.GITHUB_LICENCES)
    pages = {(query, 1): ([], False, None) for query in queries}
    pages[(queries[0], 1)] = (
        [
            _repository("acme/fresh-tool", homepage="https://pypi.org/project/Fresh_Tool/"),
            _repository("acme/forked", is_fork=True),
        ],
        True,
        None,
    )
    pages[(queries[0], 2)] = ([_repository("acme/archived", archived=True), _repository("acme/other")], False, None)
    client = FakeFirecrawl(pages)
    out = tmp_path / "fresh-candidates.jsonl"
    args = SimpleNamespace(since="2026-09-01", min_stars=10, max_pages=10, out=out)

    report = fetch_data.discover_command(args, client=client)

    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(row["name"], row["repo"]) for row in rows] == [
        ("fresh-tool", "acme/fresh-tool"),
        ("other", "acme/other"),
    ]
    assert rows[0] == {
        "name": "fresh-tool",
        "repo": "acme/fresh-tool",
        "stars": 40,
        "created_at": "2026-10-01T00:00:00Z",
        "licence": "MIT",
        "query": queries[0],
        "source": "firecrawl:github-com/repositories/search_repos",
    }
    assert report == {
        "candidates": 2,
        "repositories": 4,
        "calls": len(queries) + 1,
        "credits": (len(queries) + 1) * 5,
        "since": "2026-09-01",
        "out": str(out),
    }
    first = client.calls[0]
    assert first["provider"] == "github-com"
    assert first["capability"] == "repositories/search_repos"
    assert first["options"] == {"query": queries[0], "sort": "stars", "order": "desc", "per_page": 100, "page": 1}
    assert [call["options"]["page"] for call in client.calls if call["options"]["query"] == queries[0]] == [1, 2]


def test_a_query_the_search_tool_errors_on_is_skipped_and_the_rest_still_run(tmp_path, capsys):
    queries = fetch_data.github_queries("2026-09-01", 10)
    pages = {(query, 1): ([], False, None) for query in queries}
    pages[(queries[0], 1)] = ([], False, "credit limit reached")
    pages[(queries[1], 1)] = ([_repository("acme/kept")], False, None)
    out = tmp_path / "fresh-candidates.jsonl"
    args = SimpleNamespace(since="2026-09-01", min_stars=10, max_pages=10, out=out)

    report = fetch_data.discover_command(args, client=FakeFirecrawl(pages))

    assert [json.loads(line)["name"] for line in out.read_text().splitlines()] == ["kept"]
    assert report["calls"] == len(queries)
    assert report["credits"] == len(queries) * 5
    printed = capsys.readouterr().out
    assert "skip query" in printed and "credit limit reached" in printed


def _fresh_payload(stamp: str = "2026-10-01T00:00:00Z", licence: str = "MIT") -> dict:
    return {"info": {"version": "1.0", "license": licence}, "releases": {"1.0": _release("1.0", stamp)}}


def test_fresh_tests_the_candidate_file_before_the_feeds_and_records_where_a_name_came_from(tmp_path, monkeypatch):
    candidates = tmp_path / "fresh-candidates.jsonl"
    candidates.write_text(
        "\n".join(json.dumps({"name": name, "repo": f"acme/{name}"}) for name in ("absent", "second")) + "\n"
    )
    tested: list[str] = []

    def fake_fetch(url: str, attempts: int = 3, timeout: float = 30.0) -> dict:
        name = url.split("/")[-2]
        tested.append(name)
        if name == "absent":
            raise urllib.error.URLError("404 Not Found")
        return _fresh_payload()

    monkeypatch.setattr(fetch_data, "top_packages", lambda count, sleep: ["fed"])
    monkeypatch.setattr(fetch_data, "feed_names", lambda url, sleep: [])
    out = tmp_path / "fresh.jsonl"
    args = SimpleNamespace(since="2026-09-01", count=10, pool=50, names=None, candidates=candidates, out=out, sleep=0)

    fetch_data.fresh_command(args, fetch=fake_fetch)

    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert tested == ["absent", "second", "fed"]
    assert [(row["package"], row["discovered_by"], row["split"]) for row in rows] == [
        ("second", "firecrawl", "fresh"),
        ("fed", "pypi-feed", "fresh"),
    ]
    assert rows[0]["licence"] == "MIT"
    assert rows[0]["sdist_url"] == "https://files/1.0.tar.gz"
    assert rows[0]["upload_time"] == "2026-10-01T00:00:00Z"
