#!/usr/bin/env python3
"""A Hub repo that root-carries a second, consolidated copy of its weights beside its HF-layout shards is fetched without
it; a repo whose weights are that copy alone keeps it, and a listing that cannot be read keeps the whole fetch."""

import pytest
from huggingface_hub import constants as hub_constants
from huggingface_hub.errors import LocalEntryNotFoundError
from huggingface_hub.utils import filter_repo_objects

from halo.checkpoint import hub_files
from halo.checkpoint.format import DUPLICATE_COPY_IGNORE_PATTERNS, carries_duplicate_weight_copy
from halo.checkpoint.hub_files import duplicate_copy_ignore_patterns
from halo.checkpoint.tools import offline_export
from halo.model_loading.parallel import model_source

REPO = "mistralai/Mistral-Small-4-119B-2603"
COMMIT = "c" * 40
# Two shard sets of one checkpoint, as that repo ships them: the HF layout, and the consolidated copy beside it.
SHARED = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "params.json")
HF_LAYOUT = ("model.safetensors.index.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
CONSOLIDATED = (
    "consolidated.safetensors.index.json",
    "consolidated-00001-of-00002.safetensors",
    "consolidated-00002-of-00002.safetensors",
)


class _Listing:
    """``HfApi`` over one repo's files, recording every listing asked for."""

    def __init__(self, files) -> None:
        self.files = list(files)
        self.calls = []

    def list_repo_files(self, repo_id, revision=None, **kwargs):
        self.calls.append((repo_id, revision))
        return self.files


def _listing(monkeypatch, files) -> _Listing:
    listing = _Listing(files)
    monkeypatch.setattr(hub_files, "HfApi", lambda: listing)
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", False)
    return listing


def test_a_repo_shipping_both_copies_keeps_only_the_hf_layout():
    listing = [*SHARED, *HF_LAYOUT, *CONSOLIDATED]

    assert carries_duplicate_weight_copy(listing)
    kept = list(filter_repo_objects(listing, ignore_patterns=list(DUPLICATE_COPY_IGNORE_PATTERNS)))
    assert kept == [*SHARED, *HF_LAYOUT]


def test_a_repo_of_the_consolidated_copy_alone_keeps_it():
    """It is that repo's only copy of its weights, so skipping it would leave the fetch with none."""
    assert not carries_duplicate_weight_copy([*SHARED, *CONSOLIDATED])


def test_the_listing_earns_the_patterns_once(monkeypatch):
    listing = _listing(monkeypatch, [*SHARED, *HF_LAYOUT, *CONSOLIDATED])

    assert duplicate_copy_ignore_patterns(REPO, COMMIT) == DUPLICATE_COPY_IGNORE_PATTERNS
    assert listing.calls == [(REPO, COMMIT)]


def test_a_repo_of_the_consolidated_copy_alone_earns_none(monkeypatch):
    _listing(monkeypatch, [*SHARED, *CONSOLIDATED])

    assert duplicate_copy_ignore_patterns(REPO, COMMIT) == ()


def test_a_listing_that_fails_downloads_the_repo_whole(monkeypatch):
    def refuse(repo_id, revision=None, **kwargs):
        raise OSError("the Hub is unreachable")

    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(hub_files, "HfApi", lambda: type("Api", (), {"list_repo_files": staticmethod(refuse)})())

    assert duplicate_copy_ignore_patterns(REPO, COMMIT) == ()


def test_an_offline_run_asks_for_no_listing(monkeypatch):
    listing = _listing(monkeypatch, [*SHARED, *HF_LAYOUT, *CONSOLIDATED])
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", True)

    assert duplicate_copy_ignore_patterns(REPO, COMMIT) == ()
    assert listing.calls == []


def test_the_checkpoint_tool_leaves_the_copy_behind(monkeypatch):
    calls = []
    _listing(monkeypatch, [*SHARED, *HF_LAYOUT, *CONSOLIDATED])
    monkeypatch.setattr(offline_export, "snapshot_download", lambda repo, **kwargs: calls.append(kwargs) or "dir")

    assert offline_export.resolve_checkpoint_source(REPO, COMMIT) == "dir"
    assert set(DUPLICATE_COPY_IGNORE_PATTERNS) <= set(calls[0]["ignore_patterns"])


def test_a_model_load_leaves_the_copy_behind(tmp_path, monkeypatch):
    fetched = []

    def snapshot_download(repo_id, *, revision=None, local_files_only=False, ignore_patterns=None):
        fetched.append(ignore_patterns)
        raise AssertionError("the fetch ends the test")

    _listing(monkeypatch, [*SHARED, *HF_LAYOUT, *CONSOLIDATED])
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(model_source, "snapshot_download", snapshot_download)

    with pytest.raises(AssertionError, match="the fetch ends the test"):
        model_source._resolve_on_this_rank(REPO, COMMIT, fetch=True, whole_repo=False)

    assert set(DUPLICATE_COPY_IGNORE_PATTERNS) <= set(fetched[0])


def test_a_rank_that_reads_its_cache_asks_for_no_listing(tmp_path, monkeypatch):
    listing = _listing(monkeypatch, [*SHARED, *HF_LAYOUT, *CONSOLIDATED])
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    ignored = []

    def absent(repo_id, **kwargs):
        ignored.append(kwargs["ignore_patterns"])
        raise LocalEntryNotFoundError("no snapshot in this cache")

    monkeypatch.setattr(model_source, "snapshot_download", absent)

    with pytest.raises(FileNotFoundError):
        model_source._resolve_on_this_rank(REPO, COMMIT, fetch=False, whole_repo=False)

    assert listing.calls == []
    assert ignored == [list(model_source.HUB_SUBFOLDER_IGNORE_PATTERNS)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
