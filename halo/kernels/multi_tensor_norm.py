"""Single-launch vectorized Triton multi-tensor L2 norm squared for CUDA gradient clipping. Replaces PyTorch's
per-tensor ``_foreach_norm`` launches with one 128-bit-vectorized Triton launch per 512 aligned tensors plus a small
fp32 reduction, caching device tables so CUDA graph captures make zero host copies."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor

from halo.env import env_flag

_ROW_FIRST_PROGRAM = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_OFFSET = tl.constexpr(2)
_INDEX_ROWS = 3

# Binary search over 512 slots is 9 probes per program, covering an entire 4B-30B dense model in one launch.
_MAX_TENSORS_PER_LAUNCH = 512
_BLOCK_SIZE = 2048
_BLOCKS_PER_PROGRAM = 32
_NUM_WARPS = 8
_DIVISIBILITY = 16
_MAX_INT32_NUMEL = (1 << 31) - _BLOCK_SIZE
_MAX_PLANS = 16
_SUPPORTED_DTYPES = frozenset({torch.bfloat16, torch.float16, torch.float32})


class _NormLaunchPlan(NamedTuple):
    index: Tensor  # [3, num_tensors] int64 on device
    partial: Tensor  # [num_programs] fp32 on device
    num_programs: int
    numel_divisible: bool
    ptr_aligned: bool


# Lowercase mutable module state, LRU-evicted by insertion order.
_norm_plans: dict[tuple, _NormLaunchPlan] = {}


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit(do_not_specialize=["num_tensors"])
def _multi_tensor_l2_norm_sq_kernel(
    base_ptr,
    index_table,
    partial_ptr,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    PTR_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Per-program vectorized fp32 sum-of-squares over up to ``BLOCKS_PER_PROGRAM`` blocks of one tensor, writing one
    partial scalar per program so the reduction is deterministic and atomic-free."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor).to(tl.int32)
    elem_offset = tl.load(index_table + _ROW_OFFSET * num_tensors + tensor)
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, 16)
    if PTR_ALIGNED:
        elem_offset = tl.multiple_of(elem_offset, 16 // base_ptr.dtype.element_ty.itemsize)
    first_block = ((pid - tl.load(index_table + tensor)) * BLOCKS_PER_PROGRAM).to(tl.int32)
    end_block = tl.minimum(first_block + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))

    tensor_ptr = base_ptr + elem_offset
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    cols = tl.arange(0, BLOCK_SIZE)
    for block in range(first_block, end_block):
        offsets = block * BLOCK_SIZE + cols
        mask = offsets < n_elements
        vals = tl.load(tensor_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        acc += vals * vals
    tl.store(partial_ptr + pid, tl.sum(acc, axis=0))


def _norm_launch_table(tensors: Sequence[Tensor]) -> tuple[Tensor, int]:
    """Host int64 ``[3, len(tensors)]`` index table (first program, numel, element offset from ``tensors[0]``) and
    total program count. Raises ``ValueError`` if any tensor is not contiguous or not element-aligned to base."""
    base_ptr = tensors[0].data_ptr()
    itemsize = tensors[0].element_size()
    per_program = _BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    first_programs: list[int] = []
    numels: list[int] = []
    offsets: list[int] = []
    num_programs = 0
    for tensor in tensors:
        n = tensor.numel()
        byte_offset = tensor.data_ptr() - base_ptr
        if not tensor.is_contiguous() or byte_offset % itemsize:
            raise ValueError(
                f"multi_tensor_l2_norm_sq requires contiguous element-aligned tensors: got shape "
                f"{tuple(tensor.shape)} with strides {tensor.stride()} at byte offset {byte_offset}"
            )
        first_programs.append(num_programs)
        numels.append(n)
        offsets.append(byte_offset // itemsize)
        num_programs += (n + per_program - 1) // per_program
    return torch.tensor([first_programs, numels, offsets], dtype=torch.int64), num_programs


def _norm_layout_key(tensors: Sequence[Tensor]) -> tuple:
    first = tensors[0]
    return (first.device, first.dtype, tuple((t.data_ptr(), t.numel(), t.is_contiguous()) for t in tensors))


def _is_stream_capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _get_norm_plan(tensors: Sequence[Tensor]) -> _NormLaunchPlan | None:
    """Return the cached device plan for ``tensors``, building it on a miss; returns ``None`` if a miss occurs
    during CUDA graph capture where host-to-device staging is forbidden."""
    key = _norm_layout_key(tensors)
    plan = _norm_plans.pop(key, None)
    if plan is None:
        if tensors[0].is_cuda and _is_stream_capturing():
            return None
        index, num_programs = _norm_launch_table(tensors)
        device = tensors[0].device
        index_dev = index.pin_memory().to(device, non_blocking=True) if tensors[0].is_cuda else index.to(device)
        partial = torch.empty((num_programs,), device=device, dtype=torch.float32)
        numel_divisible = all(t.numel() % _DIVISIBILITY == 0 for t in tensors)
        ptr_aligned = all(t.data_ptr() % _DIVISIBILITY == 0 for t in tensors)
        plan = _NormLaunchPlan(index_dev, partial, num_programs, numel_divisible, ptr_aligned)
        while len(_norm_plans) >= _MAX_PLANS:
            _norm_plans.pop(next(iter(_norm_plans)))
    _norm_plans[key] = plan
    return plan


def _launch_norm_sq(tensors: Sequence[Tensor], plan: _NormLaunchPlan) -> Tensor:
    _multi_tensor_l2_norm_sq_kernel[(plan.num_programs,)](
        tensors[0],
        plan.index,
        plan.partial,
        len(tensors),
        NUMEL_DIVISIBLE=plan.numel_divisible,
        PTR_ALIGNED=plan.ptr_aligned,
        TABLE_SIZE=_MAX_TENSORS_PER_LAUNCH,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=_NUM_WARPS,
    )
    return plan.partial.sum()


def _foreach_l2_norm_sq(shards: Sequence[Tensor], *, device: torch.device | str) -> Tensor:
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)
    norms = torch._foreach_norm(list(shards), dtype=torch.float32)
    return torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(device)


def clear_norm_plan_cache() -> None:
    """Drop cached device tables, freeing their tiny index and partial buffers."""
    _norm_plans.clear()


def multi_tensor_l2_norm_sq(shards: Sequence[Tensor], *, device: torch.device | str) -> Tensor:
    """Exact fp32 sum of squared L2 norms across ``shards``, 0-dim on ``device``. Uses one vectorized Triton launch
    per 512 contiguous CUDA tensors sharing dtype and 16-byte alignment when ``HALO_FUSED_GRAD_NORM`` is enabled,
    falling back to ``torch._foreach_norm`` for CPU, single-tensor, non-contiguous or exotic-dtype shards."""
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)
    if not env_flag("HALO_FUSED_GRAD_NORM", True):
        return _foreach_l2_norm_sq(shards, device=device)

    groups: dict[tuple[torch.device, torch.dtype, bool], list[Tensor]] = defaultdict(list)
    fallback: list[Tensor] = []
    for shard in shards:
        n = shard.numel()
        if n == 0:
            continue
        if shard.is_cuda and shard.dtype in _SUPPORTED_DTYPES and shard.is_contiguous() and n <= _MAX_INT32_NUMEL:
            key = (shard.device, shard.dtype, shard.data_ptr() % _DIVISIBILITY == 0)
            groups[key].append(shard)
        else:
            fallback.append(shard)

    total: Tensor | None = None
    for group in groups.values():
        if len(group) < 2:
            fallback.extend(group)
            continue
        for start in range(0, len(group), _MAX_TENSORS_PER_LAUNCH):
            chunk = group[start : start + _MAX_TENSORS_PER_LAUNCH]
            if len(chunk) < 2:
                fallback.extend(chunk)
                continue
            base_ptr = chunk[0].data_ptr()
            itemsize = chunk[0].element_size()
            if any((t.data_ptr() - base_ptr) % itemsize for t in chunk):
                fallback.extend(chunk)
                continue
            plan = _get_norm_plan(chunk)
            if plan is None:
                fallback.extend(chunk)
                continue
            chunk_sq = _launch_norm_sq(chunk, plan).to(device)
            total = chunk_sq if total is None else total + chunk_sq

    if fallback:
        fb_sq = _foreach_l2_norm_sq(fallback, device=device)
        total = fb_sq if total is None else total + fb_sq
    return torch.zeros((), device=device, dtype=torch.float32) if total is None else total
