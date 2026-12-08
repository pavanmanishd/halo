#!/usr/bin/env python
"""Resolving a checkpoint's source from a cache that already holds it: a pinned commit never needs the Hub's file list,
which on a large model costs seconds of start-up."""

import json
from pathlib import Path

import huggingface_hub.constants as hub_constants
import pytest

from halo.model_loading.parallel import model_source
from halo.model_loading.parallel.model_source import _complete_cached_snapshot, _resolve_on_this_rank

REPO = "acme/tiny"
COMMIT = "1297fd7dfeac4598948a5d15886968435c81c2b7"
BRANCH = "main"


@pytest.fixture
def cache(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "hub"
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(root))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    return root


def _snapshot(cache: Path, revision: str, *, weight: bool = True, index: bool = False) -> Path:
    directory = cache / f"models--{REPO.replace('/', '--')}" / "snapshots" / revision
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps({"model_type": "llama"}))
    if index:
        (directory / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": {"a": "model-00001-of-00001.safetensors"}})
        )
        if weight:
            (directory / "model-00001-of-00001.safetensors").write_bytes(b"\0" * 64)
    elif weight:
        (directory / "model.safetensors").write_bytes(b"\0" * 64)
    return directory


def test_a_pinned_commit_already_in_the_cache_is_not_listed(cache, monkeypatch):
    directory = _snapshot(cache, COMMIT)
    calls: list[bool] = []
    download = model_source.snapshot_download
    monkeypatch.setattr(
        model_source,
        "snapshot_download",
        lambda *a, **k: calls.append(k["local_files_only"]) or download(*a, **k),
    )

    assert _complete_cached_snapshot(REPO, COMMIT, fetch=True, whole_repo=False) == str(directory)
    assert _resolve_on_this_rank(REPO, COMMIT, fetch=True, whole_repo=False).snapshot == str(directory)
    assert calls == [True, True], "neither resolution may ask the hub for the commit's file list"


def test_an_indexed_snapshot_needs_every_shard_it_names(cache):
    _snapshot(cache, COMMIT, weight=False, index=True)

    assert _complete_cached_snapshot(REPO, COMMIT, fetch=True, whole_repo=False) is None, (
        "a shard the index names is missing, so the hub is asked for it"
    )

    _snapshot(cache, COMMIT, weight=True, index=True)
    assert _complete_cached_snapshot(REPO, COMMIT, fetch=True, whole_repo=False) is not None


@pytest.mark.parametrize("revision", [BRANCH, "v1.2.3", None])
def test_a_revision_that_can_move_is_always_listed(cache, revision):
    _snapshot(cache, revision or BRANCH)

    assert _complete_cached_snapshot(REPO, revision, fetch=True, whole_repo=False) is None


def test_a_commit_the_cache_lacks_is_fetched(cache):
    assert _complete_cached_snapshot(REPO, COMMIT, fetch=True, whole_repo=False) is None


def test_a_rank_that_does_not_fetch_never_resolves_here(cache):
    _snapshot(cache, COMMIT)

    assert _complete_cached_snapshot(REPO, COMMIT, fetch=False, whole_repo=False) is None


def test_a_whole_repo_fetch_still_lists_the_subfolders(cache):
    _snapshot(cache, COMMIT)

    assert _complete_cached_snapshot(REPO, COMMIT, fetch=True, whole_repo=True) is None


def test_offline_reads_the_cache_as_before(cache, monkeypatch):
    """Offline already resolves locally; the shortcut must not change what that path reports."""
    _snapshot(cache, COMMIT)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(model_source, "is_offline_mode", lambda: True)

    assert _complete_cached_snapshot(REPO, COMMIT, fetch=True, whole_repo=False) is None
    assert _resolve_on_this_rank(REPO, COMMIT, fetch=True, whole_repo=False).snapshot is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
