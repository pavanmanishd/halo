"""Data-source regressions: licence filtering, sdist choice, fresh-item selection and safe unpacking."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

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
