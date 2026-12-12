"""Full-parameter Hopper/Blackwell FP8 (``float8_e4m3fn``) training linear layers for dense transformer decoders.
Uses 1-pass row-wise and 2-kernel transposed Triton quantizers, compact 1-byte saved activations, ``torch._scaled_mm``
with configurable Hopper/Blackwell fast-accum, horizontal QKV / Gate+Up fusion, and direct ``dW`` overwrite."""

from __future__ import annotations

import contextlib
import weakref
from collections.abc import Iterator, Sequence

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor, nn

from halo.env import env_flag, env_non_negative_int, env_str

E4M3_MAX = 448.0
_AMAX_MIN = 1e-12
_MIN_DIM = 512
_ALIGN = 16
_SINGLE_PASS_MAX_COLS = 8192
_ROW_BLOCK_C = 2048
_COL_AMAX_BR = 256
_COL_AMAX_BC = 64
_TRANS_BR = 64
_TRANS_BC = 64
FULL_FP8_PROJECTIONS = frozenset({"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"})
_TARGET_LINEAR_NAMES = FULL_FP8_PROJECTIONS
_FAST_ACCUM_MODES = frozenset({"none", "fwd_dx", "all"})

# Lowercase mutable module state: tracks active caches and suppresses writes during activation-memory probes.
_fp8_weight_cache_suppressed: bool = False
_weight_caches: weakref.WeakSet[WeightVersionCache] = weakref.WeakSet()


def clear_fp8_weight_caches() -> None:
    """Clear every live :class:`WeightVersionCache`."""
    for cache in list(_weight_caches):
        cache.clear()


def full_fp8_linear_enabled() -> bool:
    return env_flag("HALO_FULL_FP8_LINEAR", False)


def full_fp8_min_tokens() -> int:
    return env_non_negative_int("HALO_FULL_FP8_MIN_TOKENS", 1024)


def full_fp8_fast_accum_flags() -> tuple[bool, bool, bool]:
    """``(fwd_fast_accum, dx_fast_accum, dw_fast_accum)`` from ``HALO_FULL_FP8_FAST_ACCUM``."""
    mode = (env_str("HALO_FULL_FP8_FAST_ACCUM", "fwd_dx") or "fwd_dx").strip().lower()
    if mode not in _FAST_ACCUM_MODES:
        mode = "fwd_dx"
    if mode == "all":
        return True, True, True
    if mode == "fwd_dx":
        return True, True, False
    return False, False, False


@contextlib.contextmanager
def fp8_weight_cache_disabled(model: nn.Module | None = None) -> Iterator[None]:
    """Suppress persistent FP8 weight caching inside the block (and clear existing caches on ``model`` if given), so
    activation-memory probes measure true per-token activations rather than one-time weight caches."""
    global _fp8_weight_cache_suppressed
    prev = _fp8_weight_cache_suppressed
    _fp8_weight_cache_suppressed = True
    try:
        yield
    finally:
        _fp8_weight_cache_suppressed = prev
        if model is not None:
            for mod in model.modules():
                if isinstance(mod, FullFP8Linear):
                    mod.cache.clear()


def _pad16(n: int) -> int:
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN


def _is_stream_capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


@triton.jit
def _rowwise_quant_e4m3_single_pass_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    rows,
    cols,
    x_stride_r,
    out_stride_r,
    BLOCK_C: tl.constexpr,
    E4M3_MAX_VAL: tl.constexpr,
    AMIN: tl.constexpr,
):
    """Single-HBM-read row-wise ``float8_e4m3fn`` quantizer for ``cols <= 8192``; trailing padded rows receive exact
    zeros and unit scales."""
    r = tl.program_id(0).to(tl.int64)
    row_valid = r < rows
    c = tl.arange(0, BLOCK_C).to(tl.int64)
    c_mask = c < cols
    vals = tl.load(x_ptr + r * x_stride_r + c, mask=row_valid & c_mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(vals), axis=0)
    has_signal = row_valid & (amax > 0.0)
    amax_safe = tl.maximum(amax, AMIN)
    scale = tl.where(has_signal, amax_safe / E4M3_MAX_VAL, 1.0)
    inv_scale = tl.where(has_signal, E4M3_MAX_VAL / amax_safe, 0.0)
    tl.store(scale_ptr + r, scale)
    scaled = vals * inv_scale
    clamped = tl.minimum(tl.maximum(scaled, -E4M3_MAX_VAL), E4M3_MAX_VAL)
    q = tl.where(scaled == scaled, clamped, scaled).to(tl.float8e4nv)
    tl.store(out_ptr + r * out_stride_r + c, q, mask=c_mask)


@triton.jit
def _rowwise_quant_e4m3_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    rows,
    cols,
    x_stride_r,
    out_stride_r,
    BLOCK_C: tl.constexpr,
    E4M3_MAX_VAL: tl.constexpr,
    AMIN: tl.constexpr,
):
    """Multi-tile row-wise ``float8_e4m3fn`` quantizer for wide matrices (``cols > 8192``); trailing padded rows
    receive exact zeros and unit scales."""
    r = tl.program_id(0).to(tl.int64)
    row_valid = r < rows
    amax_vec = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for c0 in range(0, cols, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
        vals = tl.load(x_ptr + r * x_stride_r + c, mask=row_valid & (c < cols), other=0.0).to(tl.float32)
        amax_vec = tl.maximum(amax_vec, tl.abs(vals))
    amax = tl.max(amax_vec, axis=0)
    has_signal = row_valid & (amax > 0.0)
    amax_safe = tl.maximum(amax, AMIN)
    scale = tl.where(has_signal, amax_safe / E4M3_MAX_VAL, 1.0)
    inv_scale = tl.where(has_signal, E4M3_MAX_VAL / amax_safe, 0.0)
    tl.store(scale_ptr + r, scale)
    for c0 in range(0, cols, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c < cols
        vals = tl.load(x_ptr + r * x_stride_r + c, mask=row_valid & c_mask, other=0.0).to(tl.float32)
        scaled = vals * inv_scale
        clamped = tl.minimum(tl.maximum(scaled, -E4M3_MAX_VAL), E4M3_MAX_VAL)
        q = tl.where(scaled == scaled, clamped, scaled).to(tl.float8e4nv)
        tl.store(out_ptr + r * out_stride_r + c, q, mask=c_mask)


@triton.jit
def _col_amax_kernel(
    x_ptr,
    partial_ptr,
    rows,
    cols,
    x_stride_r,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Per-column abs-max over a ``BLOCK_R x BLOCK_C`` coalesced tile of ``x[rows, cols]``."""
    STEP_R: tl.constexpr = 32
    pid_c = tl.program_id(0).to(tl.int64)
    pid_r = tl.program_id(1).to(tl.int64)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    c_mask = c < cols
    col_max = tl.zeros((BLOCK_C,), dtype=tl.float32)
    r_base = pid_r * BLOCK_R
    for r_off in tl.static_range(0, BLOCK_R, STEP_R):
        r = r_base + r_off + tl.arange(0, STEP_R).to(tl.int64)
        mask = (r < rows)[:, None] & c_mask[None, :]
        tile = tl.load(x_ptr + r[:, None] * x_stride_r + c[None, :], mask=mask, other=0.0).to(tl.float32)
        col_max = tl.maximum(col_max, tl.max(tl.abs(tile), axis=0))
    tl.store(partial_ptr + pid_r * cols + c, col_max, mask=c_mask)


@triton.jit
def _transpose_quant_from_partial_kernel(
    x_ptr,
    partial_ptr,
    scale_ptr,
    out_ptr,
    rows,
    cols,
    out_cols,
    x_stride_r,
    num_r_blocks,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    E4M3_MAX_VAL: tl.constexpr,
    AMIN: tl.constexpr,
):
    """Reduces L2-hot partial column maxima into scales, quantizes a ``BLOCK_R x BLOCK_C`` tile of ``x``, transposes in
    registers, and stores coalesced into ``out[cols, out_cols]`` with trailing columns ``>= rows`` zeroed."""
    pid_c = tl.program_id(0).to(tl.int64)
    pid_r = tl.program_id(1).to(tl.int64)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    c_mask = c < cols

    amax = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for rb in range(0, num_r_blocks):
        amax = tl.maximum(amax, tl.load(partial_ptr + rb * cols + c, mask=c_mask, other=0.0))
    has_signal = amax > 0.0
    amax_safe = tl.maximum(amax, AMIN)
    scale = tl.where(has_signal, amax_safe / E4M3_MAX_VAL, 1.0)
    inv_scale = tl.where(has_signal, E4M3_MAX_VAL / amax_safe, 0.0)
    if pid_r == 0:
        tl.store(scale_ptr + c, scale, mask=c_mask)

    tile = tl.load(
        x_ptr + r[:, None] * x_stride_r + c[None, :],
        mask=(r < rows)[:, None] & c_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    scaled = tile * inv_scale[None, :]
    clamped = tl.minimum(tl.maximum(scaled, -E4M3_MAX_VAL), E4M3_MAX_VAL)
    q = tl.where(scaled == scaled, clamped, scaled).to(tl.float8e4nv)
    qt = tl.trans(q)
    tl.store(out_ptr + c[:, None] * out_cols + r[None, :], qt, mask=c_mask[:, None] & (r < out_cols)[None, :])


def _rowwise_quant_e4m3_eager(
    x: Tensor, *, pad_rows: bool = False, out: Tensor | None = None, scale_out: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    rows, cols = x.shape
    out_rows = _pad16(rows) if pad_rows else rows
    xf = x.float()
    if out_rows > rows:
        xf = F.pad(xf, (0, 0, 0, out_rows - rows))
    amax = xf.abs().amax(dim=1)
    has_signal = amax > 0.0
    amax_safe = amax.clamp(min=_AMAX_MIN)
    scale = torch.where(has_signal, amax_safe / E4M3_MAX, torch.ones_like(amax_safe))
    inv_scale = torch.where(has_signal, E4M3_MAX / amax_safe, torch.zeros_like(amax_safe))
    scaled = xf * inv_scale.unsqueeze(1)
    clamped = scaled.clamp(-E4M3_MAX, E4M3_MAX)
    q = torch.where(scaled == scaled, clamped, scaled).to(torch.float8_e4m3fn)
    if out is not None:
        out.copy_(q)
        q_res = out
    else:
        q_res = q.contiguous()
    if scale_out is not None:
        scale_out.copy_(scale.reshape(out_rows, 1))
        s_res = scale_out
    else:
        s_res = scale.reshape(out_rows, 1).contiguous()
    return q_res, s_res


def _transpose_rowwise_quant_e4m3_eager(x: Tensor, *, pad_cols: bool = False) -> tuple[Tensor, Tensor]:
    rows, cols = x.shape
    out_cols = _pad16(rows) if pad_cols else rows
    xt = x.t().contiguous().float()
    if out_cols > rows:
        xt = F.pad(xt, (0, out_cols - rows))
    amax = xt.abs().amax(dim=1)
    has_signal = amax > 0.0
    amax_safe = amax.clamp(min=_AMAX_MIN)
    scale = torch.where(has_signal, amax_safe / E4M3_MAX, torch.ones_like(amax_safe))
    inv_scale = torch.where(has_signal, E4M3_MAX / amax_safe, torch.zeros_like(amax_safe))
    scaled = xt * inv_scale.unsqueeze(1)
    clamped = scaled.clamp(-E4M3_MAX, E4M3_MAX)
    q = torch.where(scaled == scaled, clamped, scaled).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.reshape(cols, 1).contiguous()


def rowwise_quant_e4m3(
    x: Tensor,
    *,
    pad_rows: bool = False,
    out: Tensor | None = None,
    scale_out: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Quantize 2-D ``x[R, C]`` row-wise to contiguous ``float8_e4m3fn`` ``[R_out, C]`` and fp32 ``scale[R_out, 1]``.
    Uses a single-HBM-read Triton kernel when ``C <= 8192`` and supports writing directly into ``out``/``scale_out``."""
    x = x.contiguous()
    if not x.is_cuda:
        return _rowwise_quant_e4m3_eager(x, pad_rows=pad_rows, out=out, scale_out=scale_out)
    rows, cols = x.shape
    out_rows = _pad16(rows) if pad_rows else rows
    q_dst = x.new_empty((out_rows, cols), dtype=torch.float8_e4m3fn) if out is None else out
    s_dst = x.new_empty((out_rows,), dtype=torch.float32) if scale_out is None else scale_out.view(out_rows)
    if cols <= _SINGLE_PASS_MAX_COLS:
        block_c = triton.next_power_of_2(cols)
        num_warps = 8 if block_c >= 2048 else 4
        _rowwise_quant_e4m3_single_pass_kernel[(out_rows,)](
            x,
            q_dst,
            s_dst,
            rows,
            cols,
            x.stride(0),
            q_dst.stride(0),
            BLOCK_C=block_c,
            E4M3_MAX_VAL=E4M3_MAX,
            AMIN=_AMAX_MIN,
            num_warps=num_warps,
        )
    else:
        _rowwise_quant_e4m3_kernel[(out_rows,)](
            x,
            q_dst,
            s_dst,
            rows,
            cols,
            x.stride(0),
            q_dst.stride(0),
            BLOCK_C=_ROW_BLOCK_C,
            E4M3_MAX_VAL=E4M3_MAX,
            AMIN=_AMAX_MIN,
            num_warps=8,
        )
    return q_dst, s_dst.reshape(out_rows, 1)


def transpose_rowwise_quant_e4m3(x: Tensor, *, pad_cols: bool = False) -> tuple[Tensor, Tensor]:
    """Quantize ``x.t()`` of 2-D ``x[R, C]`` row-wise into contiguous ``float8_e4m3fn`` ``[C, R_out]`` and fp32
    ``scale[C, 1]`` in two Triton launches (no separate scale-finalization launch)."""
    x = x.contiguous()
    if not x.is_cuda:
        return _transpose_rowwise_quant_e4m3_eager(x, pad_cols=pad_cols)
    rows, cols = x.shape
    out_cols = _pad16(rows) if pad_cols else rows
    num_r_blocks = triton.cdiv(rows, _COL_AMAX_BR)
    partial = x.new_empty((num_r_blocks, cols), dtype=torch.float32)
    _col_amax_kernel[(triton.cdiv(cols, _COL_AMAX_BC), num_r_blocks)](
        x,
        partial,
        rows,
        cols,
        x.stride(0),
        BLOCK_R=_COL_AMAX_BR,
        BLOCK_C=_COL_AMAX_BC,
        num_warps=4,
    )
    scale = x.new_empty((cols,), dtype=torch.float32)
    out = x.new_empty((cols, out_cols), dtype=torch.float8_e4m3fn)
    _transpose_quant_from_partial_kernel[(triton.cdiv(cols, _TRANS_BC), triton.cdiv(out_cols, _TRANS_BR))](
        x,
        partial,
        scale,
        out,
        rows,
        cols,
        out_cols,
        x.stride(0),
        num_r_blocks,
        BLOCK_R=_TRANS_BR,
        BLOCK_C=_TRANS_BC,
        E4M3_MAX_VAL=E4M3_MAX,
        AMIN=_AMAX_MIN,
        num_warps=4,
    )
    return out, scale.reshape(cols, 1)


def _fp8_scaled_mm(
    a_q: Tensor,
    b_q: Tensor,
    sa: Tensor,
    sb: Tensor,
    *,
    out_dtype: torch.dtype,
    use_fast_accum: bool = False,
    out: Tensor | None = None,
) -> Tensor:
    """Compute ``(a_q * sa) @ (b_q * sb).T`` where ``a_q [M, K]`` and ``b_q [N, K]`` are row-major ``float8_e4m3fn``,
    ``sa [M, 1]`` and ``sb [N, 1]`` are fp32, and ``M, K, N`` are multiples of 16."""
    if a_q.is_cuda:
        if out is not None:
            return torch._scaled_mm(
                a_q,
                b_q.t(),
                scale_a=sa,
                scale_b=sb.t(),
                out_dtype=out_dtype,
                use_fast_accum=use_fast_accum,
                out=out,
            )
        return torch._scaled_mm(
            a_q,
            b_q.t(),
            scale_a=sa,
            scale_b=sb.t(),
            out_dtype=out_dtype,
            use_fast_accum=use_fast_accum,
        )
    res = ((a_q.float() * sa) @ (b_q.float() * sb).t()).to(out_dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


class WeightVersionCache:
    """Per-module FP8 weight cache keyed by ``(data_ptr, _version)``. Automatically bypassed during CUDA graph
    capture or when ``fp8_weight_cache_disabled`` is active."""

    def __init__(self) -> None:
        self._fwd: tuple[int, int, Tensor, Tensor] | None = None
        self._bwd: tuple[int, int, Tensor, Tensor] | None = None
        _weight_caches.add(self)

    def get_rowwise(self, weight: Tensor) -> tuple[Tensor, Tensor]:
        if _fp8_weight_cache_suppressed or _is_stream_capturing():
            return rowwise_quant_e4m3(weight, pad_rows=False)
        key = (weight.data_ptr(), weight._version)
        cached = self._fwd
        if cached is not None and cached[0] == key[0] and cached[1] == key[1]:
            return cached[2], cached[3]
        w_q, sw = rowwise_quant_e4m3(weight, pad_rows=False)
        self._fwd = (key[0], key[1], w_q, sw)
        return w_q, sw

    def get_colwise(self, weight: Tensor) -> tuple[Tensor, Tensor]:
        if _fp8_weight_cache_suppressed or _is_stream_capturing():
            return transpose_rowwise_quant_e4m3(weight, pad_cols=False)
        key = (weight.data_ptr(), weight._version)
        cached = self._bwd
        if cached is not None and cached[0] == key[0] and cached[1] == key[1]:
            return cached[2], cached[3]
        wt_q, swt = transpose_rowwise_quant_e4m3(weight, pad_cols=False)
        self._bwd = (key[0], key[1], wt_q, swt)
        return wt_q, swt

    def clear(self) -> None:
        self._fwd = None
        self._bwd = None


class _FullFP8LinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        cache: WeightVersionCache,
        direct_grad_buf: Tensor | None,
        fast_accum: tuple[bool, bool, bool],
    ) -> Tensor:
        orig_shape = x.shape
        k = orig_shape[-1]
        m = x.numel() // k
        x_2d = x.reshape(m, k)
        out_dtype = x.dtype
        fwd_fast, dx_fast, dw_fast = fast_accum

        x_q, sx = rowwise_quant_e4m3(x_2d, pad_rows=True)
        w_q, sw = cache.get_rowwise(weight)
        y_2d = _fp8_scaled_mm(x_q, w_q, sx, sw, out_dtype=out_dtype, use_fast_accum=fwd_fast)
        if y_2d.size(0) != m:
            y_2d = y_2d[:m]
        if bias is not None:
            y_2d = y_2d + bias

        # Save compact 1-byte transposed FP8 activations for dW (halves activation memory and skips x re-quant in bwd).
        if ctx.needs_input_grad[1]:
            x_t_q, sx_t = transpose_rowwise_quant_e4m3(x_2d, pad_cols=True)
            ctx.save_for_backward(x_t_q, sx_t, weight)
        else:
            ctx.save_for_backward(weight)
        ctx.orig_shape = orig_shape
        ctx.has_bias = bias is not None
        ctx.out_dtype = out_dtype
        ctx.cache = cache
        ctx.direct_grad_buf = direct_grad_buf
        ctx.dx_fast = dx_fast
        ctx.dw_fast = dw_fast
        return y_2d.reshape(*orig_shape[:-1], weight.size(0))

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        saved = ctx.saved_tensors
        if len(saved) == 3:
            x_t_q, sx_t, weight = saved
        else:
            x_t_q = sx_t = None
            (weight,) = saved
        orig_shape = ctx.orig_shape
        m = grad_output.numel() // weight.size(0)
        dy_2d = grad_output.reshape(m, weight.size(0))
        out_dtype = ctx.out_dtype

        dx = None
        if ctx.needs_input_grad[0]:
            dy_q, sdy = rowwise_quant_e4m3(dy_2d, pad_rows=True)
            wt_q, swt = ctx.cache.get_colwise(weight)
            dx_2d = _fp8_scaled_mm(dy_q, wt_q, sdy, swt, out_dtype=out_dtype, use_fast_accum=ctx.dx_fast)
            if dx_2d.size(0) != m:
                dx_2d = dx_2d[:m]
            dx = dx_2d.reshape(orig_shape)

        dw = None
        if ctx.needs_input_grad[1]:
            dy_t_q, sdy_t = transpose_rowwise_quant_e4m3(dy_2d, pad_cols=True)
            grad_buf = ctx.direct_grad_buf
            if grad_buf is not None:
                _fp8_scaled_mm(
                    dy_t_q, x_t_q, sdy_t, sx_t, out_dtype=weight.dtype, use_fast_accum=ctx.dw_fast, out=grad_buf
                )
            else:
                dw = _fp8_scaled_mm(dy_t_q, x_t_q, sdy_t, sx_t, out_dtype=weight.dtype, use_fast_accum=ctx.dw_fast)

        dbias = dy_2d.sum(dim=0).to(weight.dtype) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
        return dx, dw, dbias, None, None, None


class _DirectBF16FallbackFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, bias: Tensor | None, grad_buf: Tensor) -> Tensor:
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        ctx.x_dtype = x.dtype
        ctx.grad_buf = grad_buf
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        x, weight = ctx.saved_tensors
        orig_shape = x.shape
        k = orig_shape[-1]
        n = weight.size(0)
        x_2d = x.reshape(-1, k)
        dy_2d = grad_output.reshape(-1, n)
        if x_2d.dtype != weight.dtype:
            x_2d = x_2d.to(weight.dtype)
        if dy_2d.dtype != weight.dtype:
            dy_2d = dy_2d.to(weight.dtype)
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.matmul(dy_2d, weight)
            if dx.dtype != ctx.x_dtype:
                dx = dx.to(ctx.x_dtype)
            dx = dx.reshape(orig_shape)
        if ctx.needs_input_grad[1]:
            torch.mm(dy_2d.t(), x_2d, out=ctx.grad_buf)
        dbias = dy_2d.sum(dim=0).to(weight.dtype) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
        return dx, None, dbias, None


class FullFP8Linear(nn.Module):
    """Drop-in trainable ``nn.Linear`` using row-wise ``float8_e4m3fn`` tensor-core matmuls when ``M >= min_tokens``.
    Keeps ``weight``/``bias`` parameter names identical to ``nn.Linear`` for checkpoints and optimizers."""

    def __init__(self, weight: nn.Parameter, bias: nn.Parameter | None, *, min_tokens: int) -> None:
        super().__init__()
        self.in_features = weight.size(1)
        self.out_features = weight.size(0)
        self.weight = weight
        self.bias = bias
        self.min_tokens = min_tokens
        self.cache = WeightVersionCache()
        self._direct_grad_buf: Tensor | None = None
        self._direct_call_counts: dict[nn.Module, int] | None = None

    @classmethod
    def from_linear(cls, linear: nn.Linear, *, min_tokens: int) -> FullFP8Linear:
        return cls(linear.weight, linear.bias, min_tokens=min_tokens)

    @classmethod
    def convert_(cls, linear: nn.Linear, *, min_tokens: int) -> FullFP8Linear:
        return cls.from_linear(linear, min_tokens=min_tokens)

    def _set_direct_grad_buf(self, grad_buf: Tensor | None, call_counts: dict[nn.Module, int] | None = None) -> None:
        self._direct_grad_buf = grad_buf
        self._direct_call_counts = call_counts

    def forward(self, x: Tensor) -> Tensor:
        grad_enabled = torch.is_grad_enabled()
        direct_buf = self._direct_grad_buf if grad_enabled else None
        if grad_enabled and self._direct_call_counts is not None:
            self._direct_call_counts[self] = self._direct_call_counts.get(self, 0) + 1
        m = x.numel() // self.in_features
        if m < self.min_tokens or x.dtype != torch.bfloat16 or self.weight.dtype != torch.bfloat16:
            if direct_buf is not None:
                return _DirectBF16FallbackFn.apply(x, self.weight, self.bias, direct_buf)
            return F.linear(x, self.weight, self.bias)
        return _FullFP8LinearFunction.apply(
            x, self.weight, self.bias, self.cache, direct_buf, full_fp8_fast_accum_flags()
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, min_tokens={self.min_tokens}"
        )


_default_functional_cache = WeightVersionCache()


def full_fp8_linear(x: Tensor, weight: Tensor, bias: Tensor | None = None, *, min_tokens: int = 0) -> Tensor:
    """Functional row-wise e4m3 linear matching :class:`FullFP8Linear`, falling back to ``F.linear`` below
    ``min_tokens`` or off bf16."""
    m = x.numel() // weight.size(1)
    if m < min_tokens or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return F.linear(x, weight, bias)
    return _FullFP8LinearFunction.apply(x, weight, bias, _default_functional_cache, None, full_fp8_fast_accum_flags())


class _FusedFP8MultiLinearFn(torch.autograd.Function):
    """Horizontally fused FP8 projections sharing input ``x`` (QKV or Gate+Up): quantizes ``x`` once (saving compact
    1-byte ``x_t_q``), writes ``W_i`` directly into one contiguous FP8 weight buffer with zero bf16 concat, runs one
    merged forward GEMM and one merged ``dx`` GEMM, and writes each ``dW_i`` straight to its persistent grad buffer."""

    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        out_sizes: tuple[int, ...],
        direct_grad_bufs: tuple[Tensor | None, ...],
        fast_accum: tuple[bool, bool, bool],
        *weights: Tensor,
    ) -> tuple[Tensor, ...]:
        orig_shape = x.shape
        k = orig_shape[-1]
        m = x.numel() // k
        x_2d = x.reshape(m, k)
        out_dtype = x.dtype
        fwd_fast, dx_fast, dw_fast = fast_accum
        total_n = sum(out_sizes)

        x_q, sx = rowwise_quant_e4m3(x_2d, pad_rows=True)
        w_q = x.new_empty((total_n, k), dtype=torch.float8_e4m3fn)
        sw = x.new_empty((total_n, 1), dtype=torch.float32)
        offset = 0
        for weight, n_i in zip(weights, out_sizes, strict=True):
            rowwise_quant_e4m3(
                weight, pad_rows=False, out=w_q[offset : offset + n_i], scale_out=sw[offset : offset + n_i]
            )
            offset += n_i

        y_all = _fp8_scaled_mm(x_q, w_q, sx, sw, out_dtype=out_dtype, use_fast_accum=fwd_fast)
        if y_all.size(0) != m:
            y_all = y_all[:m]

        need_any_dw = any(ctx.needs_input_grad[4 + i] for i in range(len(weights)))
        if need_any_dw:
            x_t_q, sx_t = transpose_rowwise_quant_e4m3(x_2d, pad_cols=True)
            ctx.save_for_backward(x_t_q, sx_t, *weights)
        else:
            ctx.save_for_backward(*weights)
        ctx.has_xt = need_any_dw
        ctx.orig_shape = orig_shape
        ctx.out_sizes = out_sizes
        ctx.out_dtype = out_dtype
        ctx.direct_grad_bufs = direct_grad_bufs
        ctx.dx_fast = dx_fast
        ctx.dw_fast = dw_fast
        leading = orig_shape[:-1]
        return tuple(
            part.reshape(*leading, n_i) for part, n_i in zip(y_all.split(out_sizes, dim=-1), out_sizes, strict=True)
        )

    @staticmethod
    def backward(ctx, *grad_outputs: Tensor):
        saved = ctx.saved_tensors
        if ctx.has_xt:
            x_t_q, sx_t = saved[0], saved[1]
            weights = saved[2:]
        else:
            x_t_q = sx_t = None
            weights = saved
        orig_shape = ctx.orig_shape
        out_sizes = ctx.out_sizes
        out_dtype = ctx.out_dtype
        m = grad_outputs[0].numel() // out_sizes[0]
        dys = [dy.reshape(m, n_i) for dy, n_i in zip(grad_outputs, out_sizes, strict=True)]

        dx = None
        if ctx.needs_input_grad[0]:
            dy_all = torch.cat(dys, dim=-1)
            dy_q, sdy = rowwise_quant_e4m3(dy_all, pad_rows=True)
            w_all = torch.cat(weights, dim=0)
            wt_q, swt = transpose_rowwise_quant_e4m3(w_all, pad_cols=False)
            dx_2d = _fp8_scaled_mm(dy_q, wt_q, sdy, swt, out_dtype=out_dtype, use_fast_accum=ctx.dx_fast)
            if dx_2d.size(0) != m:
                dx_2d = dx_2d[:m]
            dx = dx_2d.reshape(orig_shape)

        dws: list[Tensor | None] = []
        for idx, (dy_i, weight_i, grad_buf) in enumerate(zip(dys, weights, ctx.direct_grad_bufs, strict=True)):
            if not ctx.needs_input_grad[4 + idx]:
                dws.append(None)
                continue
            dy_i_t_q, sdy_i_t = transpose_rowwise_quant_e4m3(dy_i, pad_cols=True)
            if grad_buf is not None:
                _fp8_scaled_mm(
                    dy_i_t_q, x_t_q, sdy_i_t, sx_t, out_dtype=weight_i.dtype, use_fast_accum=ctx.dw_fast, out=grad_buf
                )
                dws.append(None)
            else:
                dws.append(
                    _fp8_scaled_mm(
                        dy_i_t_q, x_t_q, sdy_i_t, sx_t, out_dtype=weight_i.dtype, use_fast_accum=ctx.dw_fast
                    )
                )
        return dx, None, None, None, *dws


class FusedFP8MultiLinear:
    """Horizontally fused caller over sibling bias-free :class:`FullFP8Linear` projections (QKV or Gate+Up). Holds
    no parameters of its own, preserving state_dict and optimizer groups."""

    def __init__(self, projections: Sequence[FullFP8Linear]) -> None:
        self.projections = tuple(projections)
        self.in_features = self.projections[0].in_features
        self.out_sizes = tuple(proj.out_features for proj in self.projections)
        self.min_tokens = max(proj.min_tokens for proj in self.projections)

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        m = x.numel() // self.in_features
        if (
            m < self.min_tokens
            or x.dtype != torch.bfloat16
            or any(proj.weight.dtype != torch.bfloat16 or proj.bias is not None for proj in self.projections)
        ):
            return tuple(proj(x) for proj in self.projections)
        grad_enabled = torch.is_grad_enabled()
        direct_bufs: list[Tensor | None] = []
        for proj in self.projections:
            if grad_enabled and proj._direct_call_counts is not None:
                proj._direct_call_counts[proj] = proj._direct_call_counts.get(proj, 0) + 1
            direct_bufs.append(proj._direct_grad_buf if grad_enabled else None)
        return _FusedFP8MultiLinearFn.apply(
            x,
            self.out_sizes,
            tuple(direct_bufs),
            full_fp8_fast_accum_flags(),
            *(proj.weight for proj in self.projections),
        )


def _is_eligible_linear(leaf_name: str, module: nn.Module) -> bool:
    if type(module) is not nn.Linear or leaf_name not in _TARGET_LINEAR_NAMES:
        return False
    w = module.weight
    if not w.requires_grad or w.dtype != torch.bfloat16 or w.dim() != 2:
        return False
    out_f, in_f = w.shape
    return min(out_f, in_f) >= _MIN_DIM and out_f % _ALIGN == 0 and in_f % _ALIGN == 0


def _decoder_roots(model: nn.Module) -> list[nn.Module]:
    get_decoder = getattr(model, "get_decoder", None)
    if callable(get_decoder):
        decoder = get_decoder()
        if isinstance(decoder, nn.Module):
            return [decoder]
    backbone = getattr(model, "model", None)
    if isinstance(backbone, nn.Module):
        return [backbone]
    return [model]


def apply_full_fp8_linear(model: nn.Module, *, min_tokens: int | None = None) -> int:
    """Replace eligible trainable bf16 decoder ``nn.Linear`` projections (q/k/v/o/gate/up/down) with
    :class:`FullFP8Linear`. Embeddings, ``lm_head``, norms, and unaligned/narrow projections stay untouched."""
    threshold = full_fp8_min_tokens() if min_tokens is None else min_tokens
    converted = 0
    seen: set[int] = set()
    for root in _decoder_roots(model):
        for parent in root.modules():
            if id(parent) in seen:
                continue
            seen.add(id(parent))
            for child_name, child in list(parent.named_children()):
                if _is_eligible_linear(child_name, child):
                    setattr(parent, child_name, FullFP8Linear.from_linear(child, min_tokens=threshold))
                    converted += 1
    return converted


def warm_full_fp8_linear(model: nn.Module) -> None:
    """Compile the FP8 quantization Triton kernels on CUDA before training or graph capture starts."""
    if not torch.cuda.is_available():
        return
    device = next((p.device for p in model.parameters() if p.is_cuda), None)
    if device is None:
        return
    for cols in (2560, 4096, 6144, 9728, 19456):
        sample = torch.zeros((64, cols), device=device, dtype=torch.bfloat16)
        rowwise_quant_e4m3(sample, pad_rows=True)
    sample_t = torch.zeros((64, 2560), device=device, dtype=torch.bfloat16)
    transpose_rowwise_quant_e4m3(sample_t, pad_cols=True)
    torch.cuda.synchronize(device)
