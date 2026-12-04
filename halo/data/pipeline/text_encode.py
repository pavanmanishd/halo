"""The coordinated direct encode of a raw-text corpus: forked span workers write one Arrow file of ids each and the
load rank maps them back in order, with no map shards, read-back copies or concatenation."""

import dataclasses
import json
import multiprocessing
import os
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from datasets.table import ConcatenationTable, MemoryMappedTable

from halo.data.pipeline.coordinated_map import coordinated_dataset_operation, ensure_cache_dir
from halo.data.pipeline.map_cache_key import map_cache_file_name
from halo.data.pipeline.rejected_rows import REJECTION_MARKER

# The text column types a span is balanced over; anything else balances by rows.
_BYTES_TYPES = (pa.string(), pa.large_string(), pa.binary(), pa.large_binary())

# Documents per encoder call: a batch encodes each distinct chunk once, and a smaller one lets a worker write its file
# while the next batch encodes.
_BATCH_ROWS = 2048

# The job a forked worker adopts from its pool initializer, so the tokenizer and the corpus are inherited, not pickled.
_inherited_encode_job: "_TextEncodeJob | None" = None


@dataclasses.dataclass(frozen=True)
class _TextEncodeJob:
    """One worker's share: the corpus and encoder it inherits, the rows it encodes, the file it writes."""

    texts: pa.ChunkedArray
    text_field: str
    process: Callable[[dict[str, list[Any]]], pa.Table]
    paths: tuple[str, ...]
    spans: tuple[tuple[int, int], ...]


def _adopt_encode_job(job: _TextEncodeJob) -> None:
    global _inherited_encode_job
    _inherited_encode_job = job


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


def _encode_span(index: int, job: _TextEncodeJob | None = None) -> None:
    """One span's kept rows to its Arrow stream, the rejected documents dropped here; a fully rejected batch writes no
    row but keeps the schema."""
    job = job or _inherited_encode_job
    start, end = job.spans[index]
    sink = writer = None
    try:
        for batch_start in range(start, end, _BATCH_ROWS):
            batch_stop = min(end, batch_start + _BATCH_ROWS)
            table = job.process({job.text_field: job.texts.slice(batch_start, batch_stop - batch_start).to_pylist()})
            marker = table[REJECTION_MARKER]
            if pc.any(marker).as_py():
                table = table.filter(pc.invert(marker))
            table = table.drop_columns(REJECTION_MARKER)
            if writer is None:
                sink = pa.OSFile(job.paths[index], "wb")
                writer = pa.ipc.new_stream(sink, table.schema)
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
        if sink is not None:
            sink.close()


def _encode_spans(
    texts: pa.ChunkedArray,
    process: Callable[[dict[str, list[Any]]], pa.Table],
    text_field: str,
    paths: Sequence[str],
    spans: Sequence[tuple[int, int]],
) -> None:
    job = _TextEncodeJob(texts, text_field, process, tuple(paths), tuple(spans))
    if len(spans) == 1:
        _encode_span(0, job)
        return
    context = multiprocessing.get_context("fork")
    with context.Pool(len(spans), initializer=_adopt_encode_job, initargs=(job,)) as pool:
        for _ in pool.imap_unordered(_encode_span, range(len(spans))):
            pass


def _dataset_from_files(paths: Sequence[str], fingerprint: str) -> Dataset:
    """The files as one dataset, each span memory-mapped: a pickled dataset carries their paths, not their rows."""
    blocks = [[MemoryMappedTable.from_file(path)] for path in paths]
    return Dataset(ConcatenationTable.from_blocks(blocks), fingerprint=fingerprint)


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
    spans = _byte_balanced_spans(texts, max(1, min(num_proc, len(texts))))
    cache_file_name = map_cache_file_name("map", process, dataset, desc, {"batched": True, "batch_size": _BATCH_ROWS})

    def build_dataset(**operation_kwargs) -> Dataset:
        cache_dir = ensure_cache_dir()
        stem = cache_file_name[: -len(".arrow")]
        manifest = os.path.join(cache_dir, f"{stem}.spans.json")
        try:
            with open(manifest) as handle:
                paths = [os.path.join(cache_dir, name) for name in json.load(handle)]
        except FileNotFoundError:
            paths = [os.path.join(cache_dir, f"{stem}.span-{start}-{end}.arrow") for start, end in spans]
            _encode_spans(texts, process, text_field, paths, spans)
            partial = f"{manifest}.tmp-{os.getpid()}"
            with open(partial, "w") as handle:
                json.dump([os.path.basename(path) for path in paths], handle)
            os.replace(partial, manifest)
        return _dataset_from_files(paths, cache_file_name)

    return coordinated_dataset_operation(build_dataset, dataset, desc, num_proc, cache_file_name)
