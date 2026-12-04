"""The coordinated direct encode of a raw-text corpus: forked span workers write one Arrow file of ids each and the
load rank maps them back in order, with no map shards, read-back copies or concatenation."""

import os
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset

from halo.data.pipeline.coordinated_map import run_coordinated_spans
from halo.data.pipeline.map_cache_key import map_cache_file_name
from halo.data.pipeline.rejected_rows import REJECTION_MARKER

# The text column types a span is balanced over; anything else balances by rows.
_BYTES_TYPES = (pa.string(), pa.large_string(), pa.binary(), pa.large_binary())

# Documents per encoder call: a batch encodes each distinct chunk once, so bigger batches repeat fewer chunks.
_BATCH_ROWS = 4096


def _byte_balanced_spans(texts: pa.ChunkedArray, count: int) -> list[tuple[int, int]]:
    """``count`` or fewer contiguous row spans of about equal encoder cost: UTF-8 bytes, or rows for a non-text column."""
    costs = (
        pc.fill_null(pc.binary_length(texts), 0).to_numpy(zero_copy_only=False)
        if texts.type in _BYTES_TYPES
        else np.ones(len(texts), dtype=np.int64)
    )
    ends = np.cumsum(costs, dtype=np.int64)
    if ends[-1] == 0:
        ends = np.arange(1, len(texts) + 1, dtype=np.int64)
    cuts = np.searchsorted(ends, ends[-1] * np.arange(1, count) / count)
    bounds = np.unique(np.concatenate(([0], cuts, [len(texts)]))).tolist()
    return list(zip(bounds[:-1], bounds[1:], strict=True))


def ensure_fork_safe_encoding() -> None:
    """A forked span worker inherits tokenizers' thread pool with no threads behind it, and a batched encode on it never
    returns: the Rust encoder reads this variable per call, so the worker encodes on its own thread instead."""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _write_text_span(
    texts: pa.ChunkedArray,
    process: Callable[[dict[str, list[Any]]], pa.Table],
    text_field: str,
    start: int,
    end: int,
    path: str,
) -> None:
    """One span's kept rows to its Arrow stream, the rejected documents dropped here; a fully rejected batch writes no
    row but keeps the schema."""
    sink = writer = None
    try:
        for batch_start in range(start, end, _BATCH_ROWS):
            batch_stop = min(end, batch_start + _BATCH_ROWS)
            table = process({text_field: texts.slice(batch_start, batch_stop - batch_start).to_pylist()})
            marker = table[REJECTION_MARKER]
            if pc.any(marker).as_py():
                table = table.filter(pc.invert(marker))
            table = table.drop_columns(REJECTION_MARKER)
            if writer is None:
                sink = pa.OSFile(path, "wb")
                writer = pa.ipc.new_stream(sink, table.schema)
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
        if sink is not None:
            sink.close()


def coordinated_text_encode(
    dataset: Dataset,
    process: Callable[[dict[str, list[Any]]], pa.Table],
    text_field: str,
    *,
    desc: str,
    num_proc: int,
) -> Dataset:
    """COLLECTIVE: the text map's rows, from forked workers over byte-balanced spans. The load rank encodes and writes
    one Arrow file per span; every rank maps the files back in order, so the rows match a map at any worker count."""
    if not len(dataset) or text_field not in dataset.column_names:
        return Dataset.from_dict({})
    texts = dataset.with_format("arrow", columns=[text_field])[:][text_field]
    # Twice the workers, so a worker that draws short content takes another span instead of leaving the rest idle.
    span_count = min(len(texts), 2 * num_proc if num_proc > 1 else 1)
    spans = _byte_balanced_spans(texts, max(1, span_count))
    cache_file_name = map_cache_file_name("map", process, dataset, desc, {"batched": True, "batch_size": _BATCH_ROWS})

    def write(index: int, path: str) -> None:
        start, end = spans[index]
        _write_text_span(texts, process, text_field, start, end, path)

    return run_coordinated_spans(
        dataset, spans, desc, num_proc, cache_file_name, write, prepare_worker=ensure_fork_safe_encoding
    )
