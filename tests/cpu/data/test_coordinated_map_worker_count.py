#!/usr/bin/env python
"""A coordinated map sizes its worker pool to its rows: one worker per ``ROWS_PER_MAP_WORKER`` of the widest split, and
none below that, so a small map runs in the caller's process instead of paying a fork per worker to spread work one
process finishes sooner. The rows do not depend on the worker count."""

import os

import pytest
from datasets import Dataset, DatasetDict

from halo.data.pipeline.coordinated_map import ROWS_PER_MAP_WORKER, coordinated_map, resolve_map_workers

_FOUR_WORKERS = 4 * ROWS_PER_MAP_WORKER

_WIDE_ROWS = 24 * ROWS_PER_MAP_WORKER

_CONFIGURED_WORKERS = 24


def _dataset_of(rows: int) -> Dataset:
    return Dataset.from_dict({"x": list(range(rows))})


def _pid_of(row):
    return {"pid": os.getpid()}


def _doubled(row):
    return {"y": row["x"] * 2}


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        (0, 1),
        (1, 1),
        (3 * ROWS_PER_MAP_WORKER, 3),
        (3 * ROWS_PER_MAP_WORKER + 1, 4),
        (_WIDE_ROWS, _CONFIGURED_WORKERS),
        (10 * _WIDE_ROWS, _CONFIGURED_WORKERS),
    ],
)
def test_a_pool_is_one_worker_per_rows_per_map_worker(rows, expected):
    assert resolve_map_workers(_CONFIGURED_WORKERS, _dataset_of(rows)) == expected


def test_the_budget_sizes_off_the_widest_split():
    splits = DatasetDict({"train": _dataset_of(_WIDE_ROWS), "test": _dataset_of(1)})
    assert resolve_map_workers(_CONFIGURED_WORKERS, splits) == _CONFIGURED_WORKERS


@pytest.mark.parametrize("num_proc", [1, 2])
def test_the_configured_count_is_the_ceiling(num_proc):
    assert resolve_map_workers(num_proc, _dataset_of(_WIDE_ROWS)) == num_proc


def test_a_map_below_the_budget_runs_in_the_caller_process():
    mapped = coordinated_map(_dataset_of(ROWS_PER_MAP_WORKER - 1), _pid_of, desc="pid", num_proc=_CONFIGURED_WORKERS)
    assert set(mapped["pid"]) == {os.getpid()}


def test_a_map_above_the_budget_forks_its_workers():
    mapped = coordinated_map(_dataset_of(_WIDE_ROWS), _pid_of, desc="pid", num_proc=_CONFIGURED_WORKERS)
    assert len(set(mapped["pid"])) > 1


@pytest.mark.parametrize("num_proc", [1, _CONFIGURED_WORKERS])
def test_the_rows_do_not_depend_on_the_worker_count(num_proc):
    mapped = coordinated_map(_dataset_of(_FOUR_WORKERS), _doubled, desc="doubled", num_proc=num_proc)
    assert mapped["y"] == [2 * x for x in range(_FOUR_WORKERS)]


def test_an_unset_worker_count_stays_unset():
    assert resolve_map_workers(None, _dataset_of(4096)) is None
