#!/usr/bin/env python
"""Reading a checkpoint's payloads by a thread pool from pinned staging: the tensors must be the serial load's, byte for
byte, and the window must stay bounded so a whole model cannot be in flight at once."""

import threading

import pytest
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

from halo.model_loading.lazy_safetensors.materialization import (
    SafetensorsWeightLoader,
    WeightAction,
    WeightPlan,
)
from halo.model_loading.lazy_safetensors.pinned_stream import (
    PinnedTensorReader,
    prefetch,
    read_payloads,
)

SHARD = "model.safetensors"


def _write_checkpoint(directory) -> dict[str, torch.Tensor]:
    tensors = {
        "lin.weight": torch.randn(64, 128, dtype=torch.bfloat16),
        "lin.bias": torch.randn(64, dtype=torch.bfloat16),
        "embed.weight": torch.randn(96, 32, dtype=torch.float32),
        "index": torch.arange(1000, dtype=torch.int32).reshape(10, 100),
        "short": torch.randn(3, dtype=torch.float32),
    }
    path = directory / SHARD
    save_file(tensors, str(path))
    return tensors


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(128, 64, bias=True, dtype=torch.bfloat16)
        self.embed = nn.Embedding(96, 32, dtype=torch.float32)
        self.register_buffer("index", torch.zeros(10, 100, dtype=torch.int32))


_PLANS = [
    WeightPlan(WeightAction.REPLICATE, SHARD, "lin.weight", "lin.weight"),
    WeightPlan(WeightAction.REPLICATE, SHARD, "lin.bias", "lin.bias"),
    WeightPlan(WeightAction.REPLICATE, SHARD, "embed.weight", "embed.weight"),
    WeightPlan(WeightAction.REPLICATE, SHARD, "index", "index"),
]


def _checkpoint(tmp_path):
    directory = tmp_path / "checkpoint"
    directory.mkdir()
    return directory, _write_checkpoint(directory)


def test_the_header_names_the_ranges_the_library_reads(tmp_path):
    directory, tensors = _checkpoint(tmp_path)

    payloads = read_payloads(str(directory / SHARD))

    assert set(payloads) == set(tensors), "every tensor and no metadata entry"
    with safe_open(str(directory / SHARD), framework="pt") as handle:
        for name, tensor in tensors.items():
            payload = payloads[name]
            assert payload.shape == tuple(tensor.shape)
            assert payload.nbytes == tensor.numel() * tensor.element_size()
            assert torch.equal(handle.get_tensor(name), tensor)


def test_pinned_reads_reproduce_their_tensors_beyond_one_tile(tmp_path):
    directory, tensors = _checkpoint(tmp_path)
    reader = PinnedTensorReader(str(directory), "cpu", tile_bytes=1024)
    try:
        for name, tensor in tensors.items():
            read = reader.read(SHARD, name, dtype=tensor.dtype, shape=tensor.shape)
            assert read is not None
            assert read.dtype == tensor.dtype and read.shape == tensor.shape
            assert torch.equal(read, tensor), f"{name} came back changed"
            assert torch.equal(read.view(torch.uint8), tensor.view(torch.uint8)), f"{name} is not bit-identical"
    finally:
        reader.close()


def test_a_tensor_in_another_dtype_or_shape_is_declined(tmp_path):
    """The caller converts those itself: a raw byte copy would reinterpret them."""
    directory, tensors = _checkpoint(tmp_path)
    reader = PinnedTensorReader(str(directory), "cpu")
    try:
        assert reader.read(SHARD, "lin.weight", dtype=torch.float32, shape=(64, 128)) is None
        assert reader.read(SHARD, "lin.weight", dtype=torch.bfloat16, shape=(128, 64)) is None
        assert reader.read(SHARD, "absent", dtype=torch.bfloat16, shape=(64, 128)) is None
    finally:
        reader.close()


def test_a_truncated_shard_fails_loudly(tmp_path):
    directory, _ = _checkpoint(tmp_path)
    path = directory / SHARD
    path.write_bytes(path.read_bytes()[:-16])
    reader = PinnedTensorReader(str(directory), "cpu")
    try:
        with pytest.raises(RuntimeError, match="bytes at offset"):
            reader.read(SHARD, "lin.weight", dtype=torch.bfloat16, shape=(64, 128))
    finally:
        reader.close()


def _loaded(threads: int, directory) -> dict[str, torch.Tensor]:
    model = _Tiny()
    loader = SafetensorsWeightLoader(
        str(directory), {p.disk_key: SHARD for p in _PLANS}, device="cpu", threads=threads
    )
    loader.load_into_model(model, _PLANS)
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


def test_a_threaded_load_assigns_what_the_serial_load_did(tmp_path, monkeypatch):
    directory, tensors = _checkpoint(tmp_path)

    serial = _loaded(0, directory)
    reads = []
    original = PinnedTensorReader.read
    monkeypatch.setattr(PinnedTensorReader, "read", lambda self, *a, **k: reads.append(a) or original(self, *a, **k))
    threaded = _loaded(4, directory)

    assert len(reads) == len(_PLANS), "the threaded load reads the payloads itself, not through safetensors"
    assert list(threaded) == list(serial), "the same tensors, in the same order"
    for plan in _PLANS:
        assert torch.equal(threaded[plan.model_key].view(torch.uint8), tensors[plan.disk_key].view(torch.uint8))


def test_a_plan_the_reader_cannot_serve_keeps_the_load_serial(tmp_path):
    """A ranged read or a conversion op goes through safetensors handles the reader does not own, so the load keeps
    one thread even where the rest of the plans could have read ahead."""
    directory, tensors = _checkpoint(tmp_path)
    whole = WeightPlan(WeightAction.REPLICATE, SHARD, "lin.weight", "lin.weight")
    sharded = WeightPlan(WeightAction.EXPERT_SHARD, SHARD, "index", "index", shard_dim=0, shard_start=0, shard_end=10)
    model = _Tiny()
    loader = SafetensorsWeightLoader(
        str(directory), {plan.disk_key: SHARD for plan in (whole, sharded)}, device="cpu", threads=4
    )
    assert loader._read_workers([whole]) == 4, "a whole-tensor load reads ahead"
    assert loader._read_workers([whole, sharded]) == 1

    loader.load_into_model(model, [whole, sharded])

    assert torch.equal(model.lin.weight, tensors["lin.weight"])
    assert torch.equal(model.index, tensors["index"])


def test_the_window_bounds_what_the_workers_hold(tmp_path):
    """A run-ahead worker has already allocated its tensor; unbounded, a load materializes the whole model first."""
    in_flight, peak = 0, 0
    lock = threading.Lock()

    def read(index: int) -> int:
        nonlocal in_flight, peak
        with lock:
            in_flight += 1
            peak = max(peak, in_flight)
        tensor = torch.zeros(1 << 16)
        with lock:
            in_flight -= 1
        return index + int(tensor.sum())

    out = list(prefetch([lambda index=index: read(index) for index in range(40)], workers=4, window=6))

    assert out == list(range(40)), "results come back in order"
    assert peak <= 6, f"{peak} reads ran at once, over the window of 6"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
