"""Checkpoint payloads read by a thread pool into pinned host buffers and copied straight onto a device.

``from_pretrained`` hands each tensor it reads to a copy the driver stages through its own buffer, one tensor at a time,
so a 30B model's load is a chain of small synchronous copies. Reading the payload bytes here instead, into pinned
memory, makes each device copy a real asynchronous DMA that overlaps the next read.
"""

from __future__ import annotations

import json
import os
import struct
import threading
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TypeVar

import torch
from safetensors.torch import _TYPES as _SAFETENSORS_DTYPES

T = TypeVar("T")

# Eight little-endian bytes of header length, then the JSON header, then the payloads it offsets.
_HEADER_PREFIX_BYTES = 8
# One staging buffer's worth of a tensor: large enough to keep a copy engine busy, small enough that a pool of them
# stays out of the pinned page pool.
TILE_BYTES = 32 << 20
# Buffers per thread: one being filled while the other's copy is in flight.
_BUFFERS = 2
# Reading is stall-bound on the page cache rather than CPU-bound; past a handful of threads the copies serialize again.
MAX_THREADS = 8


def load_threads() -> int:
    """How many threads read a checkpoint."""
    return max(1, min(MAX_THREADS, os.cpu_count() or 1))


@dataclass(frozen=True)
class Payload:
    """Where a tensor's bytes sit in its shard, and the shape and dtype the shard's header declares for them."""

    offset: int
    nbytes: int
    shape: tuple[int, ...]
    dtype: str


def read_payloads(path: str) -> dict[str, Payload]:
    """The shard's tensor names mapped to their payload ranges."""
    with open(path, "rb") as handle:
        (header_bytes,) = struct.unpack("<Q", handle.read(_HEADER_PREFIX_BYTES))
        header = json.loads(handle.read(header_bytes))
    data_start = _HEADER_PREFIX_BYTES + header_bytes
    payloads = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        begin, end = entry["data_offsets"]
        payloads[name] = Payload(data_start + begin, end - begin, tuple(entry["shape"]), entry["dtype"])
    return payloads


class _Staging:
    """One thread's pinned buffers and the copies still reading them."""

    def __init__(self, device: torch.device, capacity: int):
        self._device = device
        self._capacity = capacity
        pinned = device.type == "cuda"
        self._staged = [torch.empty(capacity, dtype=torch.uint8, pin_memory=pinned) for _ in range(_BUFFERS)]
        self._views = [memoryview(tensor.numpy()) for tensor in self._staged]
        self._done = [torch.cuda.Event() if pinned else None for _ in range(_BUFFERS)]
        self._next = 0

    def slot(self, count: int) -> tuple[int, torch.Tensor]:
        """The index and buffer of the slot to fill with at least ``count`` bytes, its previous copy landed."""
        if count > self._capacity:
            self._capacity = count
            pinned = self._device.type == "cuda"
            for index in range(_BUFFERS):
                if self._done[index] is not None:
                    self._done[index].synchronize()
                self._staged[index] = torch.empty(count, dtype=torch.uint8, pin_memory=pinned)
                self._views[index] = memoryview(self._staged[index].numpy())
        index = self._next
        self._next = (self._next + 1) % _BUFFERS
        done = self._done[index]
        if done is not None:
            # This buffer was handed to a copy on the previous round: filling it early would put the tail of one
            # tensor into another's rows.
            done.synchronize()
        return index, self._staged[index]

    def view(self, index: int, count: int) -> memoryview:
        """The writable buffer ``count`` bytes of the staging slot ``index`` reads into."""
        return self._views[index][:count]

    def landed(self, index: int) -> None:
        done = self._done[index]
        if done is not None:
            done.record()


class PinnedTensorReader:
    """Reads whole tensors of a safetensors checkpoint onto ``device`` through pinned staging buffers."""

    def __init__(self, model_path: str, device: torch.device | str, *, tile_bytes: int = TILE_BYTES):
        self._model_path = model_path
        self._device = torch.device(device)
        self._tile_bytes = tile_bytes
        self._payloads: dict[str, dict[str, Payload]] = {}
        self._fds: dict[str, int] = {}
        self._lock = threading.Lock()
        self._local = threading.local()

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()
        self._payloads.clear()

    def read(self, shard_file: str, name: str, *, dtype: torch.dtype, shape: Sequence[int]) -> torch.Tensor | None:
        """``name`` on ``device`` as a ``shape``-shaped ``dtype`` tensor, or ``None`` where the shard's own tensor is
        another dtype or shape and the caller must read and convert it itself."""
        payload = self._payload(shard_file).get(name)
        expected = _numel(shape) * torch.empty((), dtype=dtype).element_size()
        if payload is None or payload.dtype != _disk_dtype(dtype) or payload.shape != tuple(shape):
            return None
        if payload.nbytes != expected:
            raise RuntimeError(
                f"{shard_file}: {name} declares {payload.nbytes} bytes for a {payload.dtype} tensor of shape "
                f"{tuple(shape)}, which takes {expected}. The shard's header disagrees with itself."
            )
        target = torch.empty(payload.shape, dtype=dtype, device=self._device)
        self._fill(shard_file, payload, target.view(torch.uint8).reshape(-1))
        return target

    def _fill(self, shard_file: str, payload: Payload, flat: torch.Tensor) -> None:
        staging = self._staging()
        fd = self._fd(shard_file)
        for start in range(0, payload.nbytes, self._tile_bytes):
            count = min(self._tile_bytes, payload.nbytes - start)
            index, staged = staging.slot(count)
            read = os.preadv(fd, [staging.view(index, count)], payload.offset + start)
            if read != count:
                raise RuntimeError(
                    f"{shard_file} yielded {read} of the {count} bytes at offset {payload.offset + start}: the shard "
                    f"is truncated, or something is rewriting it under the load."
                )
            flat[start : start + count].copy_(staged[:count], non_blocking=True)
            staging.landed(index)

    def _staging(self) -> _Staging:
        staging = getattr(self._local, "staging", None)
        if staging is None:
            staging = self._local.staging = _Staging(self._device, self._tile_bytes)
        return staging

    def _payload(self, shard_file: str) -> dict[str, Payload]:
        with self._lock:
            payloads = self._payloads.get(shard_file)
            if payloads is None:
                payloads = self._payloads[shard_file] = read_payloads(os.path.join(self._model_path, shard_file))
            return payloads

    def _fd(self, shard_file: str) -> int:
        with self._lock:
            fd = self._fds.get(shard_file)
            if fd is None:
                fd = self._fds[shard_file] = os.open(os.path.join(self._model_path, shard_file), os.O_RDONLY)
            return fd


def _numel(shape: Sequence[int]) -> int:
    total = 1
    for extent in shape:
        total *= extent
    return total


def _disk_dtype(dtype: torch.dtype) -> str | None:
    """The safetensors header's spelling of ``dtype``, ``None`` for a dtype the format cannot hold."""
    for name, candidate in _SAFETENSORS_DTYPES.items():
        if candidate is dtype:
            return name
    return None


def prefetch(reads: Sequence[Callable[[], T]], *, workers: int, window: int | None = None) -> Iterator[T]:
    """Yield ``reads``' results in order, keeping ``workers`` of them running and ``window`` alive at once.

    The window bounds what a run-ahead worker has already allocated on the device, which for a 30B checkpoint is the
    difference between a load and an out-of-memory error.
    """
    if workers <= 1 or len(reads) <= 1:
        for read in reads:
            yield read()
        return
    window = max(window or workers * 2, 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending: deque = deque()
        for read in reads:
            pending.append(pool.submit(read))
            if len(pending) >= window:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
