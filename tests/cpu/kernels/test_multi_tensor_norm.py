#!/usr/bin/env python
"""Multi-tensor L2 norm squared (``halo/kernels/multi_tensor_norm.py``): index tables, cache reuse and eviction,
CUDA-capture fallback, mixed-dtype/non-contiguous routing, and numerical parity with ``torch._foreach_norm``."""

import math

import pytest
import torch

from halo.kernels import multi_tensor_norm
from halo.kernels.multi_tensor_norm import (
    _BLOCK_SIZE,
    _BLOCKS_PER_PROGRAM,
    _MAX_PLANS,
    _MAX_TENSORS_PER_LAUNCH,
    _ROW_FIRST_PROGRAM,
    _ROW_NUMEL,
    _ROW_OFFSET,
    _get_norm_plan,
    _norm_launch_table,
    clear_norm_plan_cache,
    multi_tensor_l2_norm_sq,
)


class _FakeCudaTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def is_cuda(self) -> bool:
        return True


def _simulate_kernel(tensors: list[torch.Tensor], plan) -> torch.Tensor:
    """Pure-PyTorch mirror of ``_multi_tensor_l2_norm_sq_kernel`` over ``plan.index``."""
    base = tensors[0]
    rows = plan.index.tolist()
    num_tensors = len(tensors)
    per_program = _BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    partial = torch.empty(plan.num_programs, dtype=torch.float32)
    for pid in range(plan.num_programs):
        tensor_idx = 0
        for level in range(_MAX_TENSORS_PER_LAUNCH.bit_length() - 1):
            probe = min(tensor_idx + (_MAX_TENSORS_PER_LAUNCH >> (level + 1)), num_tensors - 1)
            if rows[_ROW_FIRST_PROGRAM][probe] <= pid:
                tensor_idx = probe
        n_elements = rows[_ROW_NUMEL][tensor_idx]
        elem_offset = rows[_ROW_OFFSET][tensor_idx]
        first_block = (pid - rows[_ROW_FIRST_PROGRAM][tensor_idx]) * _BLOCKS_PER_PROGRAM
        end_block = min(first_block + _BLOCKS_PER_PROGRAM, math.ceil(n_elements / _BLOCK_SIZE))
        # Verify the table addresses the exact tensor via base + elem_offset.
        assert base.data_ptr() + elem_offset * base.element_size() == tensors[tensor_idx].data_ptr()
        flat = tensors[tensor_idx].reshape(-1).float()
        start = first_block * _BLOCK_SIZE
        end = min(end_block * _BLOCK_SIZE, n_elements)
        chunk = flat[start:end]
        assert end - start <= per_program
        partial[pid] = (chunk * chunk).sum()
    return partial.sum()


@pytest.fixture(autouse=True)
def _clean_cache():
    clear_norm_plan_cache()
    yield
    clear_norm_plan_cache()


def test_norm_launch_table_addresses_positive_and_negative_offsets():
    per_program = _BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    shared = torch.zeros(2 * per_program + 5000, dtype=torch.bfloat16)
    tensors = [
        shared[2000:3025],
        shared[7:2106],  # sits before base -> negative offset
        shared[4500 : 4500 + per_program + 1],
    ]
    index, num_programs = _norm_launch_table(tensors)
    rows = index.tolist()

    assert num_programs == 4
    assert rows[_ROW_FIRST_PROGRAM] == [0, 1, 2]
    assert rows[_ROW_NUMEL] == [1025, 2099, per_program + 1]
    assert rows[_ROW_OFFSET][1] < 0
    for tensor, offset in zip(tensors, rows[_ROW_OFFSET], strict=True):
        assert tensors[0].data_ptr() + offset * tensor.element_size() == tensor.data_ptr()


def test_norm_launch_table_refuses_non_contiguous_tensor():
    good = torch.zeros(16, dtype=torch.bfloat16)
    bad = torch.zeros(8, 4, dtype=torch.bfloat16).t()
    with pytest.raises(ValueError, match="contiguous element-aligned"):
        _norm_launch_table([good, bad])


def test_plan_cache_reuses_same_layout_and_evicts_lru(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    tensors = [torch.randn(32, dtype=torch.bfloat16) for _ in range(_MAX_PLANS + 2)]
    first_pair = [tensors[0], tensors[1]]
    plan0 = _get_norm_plan(first_pair)
    assert _get_norm_plan(first_pair) is plan0

    for i in range(1, _MAX_PLANS + 1):
        _get_norm_plan([tensors[i], tensors[i + 1]])

    assert len(multi_tensor_norm._norm_plans) == _MAX_PLANS
    assert _get_norm_plan(first_pair) is not plan0


def test_cache_miss_during_graph_capture_falls_back_cleanly(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setattr(multi_tensor_norm, "_is_stream_capturing", lambda: True)
    a, b = (
        _FakeCudaTensor(torch.randn(64, dtype=torch.bfloat16)),
        _FakeCudaTensor(torch.randn(32, dtype=torch.bfloat16)),
    )
    assert _get_norm_plan([a, b]) is None

    got = multi_tensor_l2_norm_sq([a, b], device="cpu")
    want = torch.linalg.vector_norm(torch.stack(torch._foreach_norm([a, b], dtype=torch.float32))).pow(2)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def test_fused_dispatch_matches_foreach_norm_and_propagates_nonfinite(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    launches = []

    def fake_launch(tensors, plan):
        launches.append(len(tensors))
        return _simulate_kernel(tensors, plan)

    monkeypatch.setattr(multi_tensor_norm, "_launch_norm_sq", fake_launch)
    gen = torch.Generator().manual_seed(11)
    bf16_shards = [
        _FakeCudaTensor(torch.randn(n, generator=gen).bfloat16())
        for n in (1, 17, 2048, 2049, _BLOCK_SIZE * _BLOCKS_PER_PROGRAM + 5)
    ]
    fp32_shards = [_FakeCudaTensor(torch.randn(n, generator=gen)) for n in (13, 64)]
    strided = _FakeCudaTensor(torch.randn(8, 4, generator=gen).bfloat16().t())
    shards = [*bf16_shards, *fp32_shards, strided]

    got = multi_tensor_l2_norm_sq(shards, device="cpu")
    want = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(shards, dtype=torch.float32))).pow(2)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    assert sorted(launches) == [2, 5], f"expected one launch per dtype group, got {launches}"

    # Non-finite values must propagate so NonFiniteStepGuardMixin skips the step.
    bf16_shards[2][100] = float("nan")
    assert torch.isnan(multi_tensor_l2_norm_sq(bf16_shards, device="cpu"))
    bf16_shards[2][100] = float("inf")
    assert torch.isinf(multi_tensor_l2_norm_sq(bf16_shards, device="cpu"))


def test_env_flag_zero_disables_fused_norm(monkeypatch):
    monkeypatch.setenv("HALO_FUSED_GRAD_NORM", "0")
    monkeypatch.setattr(
        multi_tensor_norm,
        "_launch_norm_sq",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("ran fused")),
    )
    shards = [_FakeCudaTensor(torch.randn(32, dtype=torch.bfloat16)) for _ in range(4)]
    got = multi_tensor_l2_norm_sq(shards, device="cpu")
    want = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(shards, dtype=torch.float32))).pow(2)
    torch.testing.assert_close(got, want)


def test_empty_shards_return_zero_on_device():
    got = multi_tensor_l2_norm_sq([], device="cpu")
    assert got.shape == () and got.dtype == torch.float32 and got.item() == 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
