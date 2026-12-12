"""Full-parameter Hopper/Blackwell row-wise FP8 (``float8_e4m3fn``) ``nn.Linear`` training over ``torch._scaled_mm``:
fused Triton row-wise quantization and tiled transpose-row-wise quantization for forward, ``dx`` and ``dW``, with
per-step weight caching outside CUDA graph capture and a dequantized CPU fallback."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor

from halo.env import env_flag, env_positive_int
from halo.hardware import supports_grouped_mm
from halo.kernels.lowp.quantization import E4M3_MAX, WeightVersionCache

logger = logging.getLogger(__name__)

# Projections eligible for in-place conversion; embeddings, lm_head, norms and routers stay bf16.
FULL_FP8_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
FULL_FP8_ALIGN = 16
FULL_FP8_MIN_DIM = 512
DEFAULT_FULL_FP8_MIN_TOKENS = 1024

_AMAX_MIN = 1e-12
_ROW_BLOCK_C = 1024
_COL_AMAX_BR = 256
_COL_AMAX_BC = 64
_FINALIZE_BC = 256
_TRANS_BR = 64
_TRANS_BC = 64

# Per-step quantized weight caches (weakref-finalized; skipped inside CUDA graph capture).
_fp8_weight_cache = WeightVersionCache()
_fp8_weight_t_cache = WeightVersionCache()


def full_fp8_linear_enabled() -> bool:
    return env_flag("HALO_FULL_FP8_LINEAR", False)


def full_fp8_min_tokens() -> int:
    return env_positive_int("HALO_FULL_FP8_MIN_TOKENS", DEFAULT_FULL_FP8_MIN_TOKENS)


def _is_stream_capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _pad16(n: int) -> int:
    return ((n + FULL_FP8_ALIGN - 1) // FULL_FP8_ALIGN) * FULL_FP8_ALIGN


@triton.jit
def _rowwise_quant_e4m3_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    rows,
    cols,
    x_stride_r,
    BLOCK_C: tl.constexpr,
    E4M3_MAX_VAL: tl.constexpr,
    AMIN: tl.constexpr,
):
    """Row-wise ``float8_e4m3fn`` quantize ``x[rows, cols]`` into ``out[out_rows, cols]``; trailing padded rows
    (``r >= rows``) receive exact zeros and scale ``1.0``."""
    r = tl.program_id(0).to(tl.int64)
    row_valid = r < rows
    amax_vec = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for c0 in range(0, cols, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        vals = tl.load(x_ptr + r * x_stride_r + c, mask=row_valid & (c < cols), other=0.0).to(tl.float32)
        amax_vec = tl.maximum(amax_vec, tl.abs(vals))
    amax = tl.max(amax_vec, axis=0)
    has_signal = row_valid & (amax > 0.0)
    amax_safe = tl.maximum(amax, AMIN)
    scale = tl.where(has_signal, amax_safe / E4M3_MAX_VAL, 1.0)
    inv_scale = tl.where(has_signal, E4M3_MAX_VAL / amax_safe, 0.0)
    tl.store(scale_ptr + r, scale)
    for c0 in range(0, cols, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        c_mask = c < cols
        vals = tl.load(x_ptr + r * x_stride_r + c, mask=row_valid & c_mask, other=0.0).to(tl.float32)
        scaled = vals * inv_scale
        clamped = tl.minimum(tl.maximum(scaled, -E4M3_MAX_VAL), E4M3_MAX_VAL)
        # Preserve NaN/Inf-derived NaN while preventing finite 1-ULP overshoot above 448 from turning into e4m3 NaN.
        q = tl.where(scaled == scaled, clamped, scaled).to(tl.float8e4nv)
        tl.store(out_ptr + r * cols + c, q, mask=c_mask)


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
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < cols
    col_max = tl.zeros((BLOCK_C,), dtype=tl.float32)
    r_base = pid_r * BLOCK_R
    for r_off in tl.static_range(0, BLOCK_R, STEP_R):
        r = r_base + r_off + tl.arange(0, STEP_R)
        mask = (r < rows)[:, None] & c_mask[None, :]
        tile = tl.load(x_ptr + r[:, None] * x_stride_r + c[None, :], mask=mask, other=0.0).to(tl.float32)
        col_max = tl.maximum(col_max, tl.max(tl.abs(tile), axis=0))
    tl.store(partial_ptr + pid_r * cols + c, col_max, mask=c_mask)


@triton.jit
def _finalize_col_scales_kernel(
    partial_ptr,
    scale_ptr,
    inv_scale_ptr,
    num_r_blocks,
    cols,
    BLOCK_C: tl.constexpr,
    E4M3_MAX_VAL: tl.constexpr,
    AMIN: tl.constexpr,
):
    """Reduce partial per-column maxima into fp32 ``scale`` and ``inv_scale`` vectors."""
    pid_c = tl.program_id(0).to(tl.int64)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < cols
    amax = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for rb in range(0, num_r_blocks):
        vals = tl.load(partial_ptr + rb * cols + c, mask=c_mask, other=0.0)
        amax = tl.maximum(amax, vals)
    has_signal = amax > 0.0
    amax_safe = tl.maximum(amax, AMIN)
    scale = tl.where(has_signal, amax_safe / E4M3_MAX_VAL, 1.0)
    inv_scale = tl.where(has_signal, E4M3_MAX_VAL / amax_safe, 0.0)
    tl.store(scale_ptr + c, scale, mask=c_mask)
    tl.store(inv_scale_ptr + c, inv_scale, mask=c_mask)


@triton.jit
def _transpose_quant_e4m3_kernel(
    x_ptr,
    inv_scale_ptr,
    out_ptr,
    rows,
    cols,
    out_cols,
    x_stride_r,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    E4M3_MAX_VAL: tl.constexpr,
):
    """Coalesced ``BLOCK_R x BLOCK_C`` read of ``x[rows, cols]``, per-column scale to e4m3, register transpose, and
    coalesced store into row-major ``out[cols, out_cols]`` with trailing columns ``>= rows`` zeroed."""
    pid_c = tl.program_id(0).to(tl.int64)
    pid_r = tl.program_id(1).to(tl.int64)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    c_mask = c < cols
    inv_scale = tl.load(inv_scale_ptr + c, mask=c_mask, other=0.0)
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


def _rowwise_quant_e4m3_eager(x: Tensor, *, pad_rows: bool = False) -> tuple[Tensor, Tensor]:
    """Reference row-wise e4m3 quantizer matching ``_rowwise_quant_e4m3_kernel`` on CPU/eager."""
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
    return q.contiguous(), scale.reshape(out_rows, 1).contiguous()


def _transpose_rowwise_quant_e4m3_eager(x: Tensor, *, pad_cols: bool = False) -> tuple[Tensor, Tensor]:
    """Reference column-wise (transposed row-wise) e4m3 quantizer matching the Triton transpose-quant path."""
    rows, cols = x.shape
    out_cols = _pad16(rows) if pad_cols else rows
    xt = x.t().contiguous().float()  # [cols, rows]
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


def rowwise_quant_e4m3(x: Tensor, *, pad_rows: bool = False) -> tuple[Tensor, Tensor]:
    """Quantize 2-D ``x[R, C]`` row-wise to contiguous ``float8_e4m3fn`` ``[R_out, C]`` and fp32 ``scale[R_out, 1]``.
    With ``pad_rows=True``, ``R_out`` rounds up to a multiple of 16 with zero rows and unit scales."""
    x = x.contiguous()
    if not x.is_cuda:
        return _rowwise_quant_e4m3_eager(x, pad_rows=pad_rows)
    rows, cols = x.shape
    out_rows = _pad16(rows) if pad_rows else rows
    out = x.new_empty((out_rows, cols), dtype=torch.float8_e4m3fn)
    scale = x.new_empty((out_rows,), dtype=torch.float32)
    _rowwise_quant_e4m3_kernel[(out_rows,)](
        x,
        out,
        scale,
        rows,
        cols,
        x.stride(0),
        BLOCK_C=_ROW_BLOCK_C,
        E4M3_MAX_VAL=E4M3_MAX,
        AMIN=_AMAX_MIN,
        num_warps=4,
    )
    return out, scale.reshape(out_rows, 1)


def transpose_rowwise_quant_e4m3(x: Tensor, *, pad_cols: bool = False) -> tuple[Tensor, Tensor]:
    """Quantize ``x.t()`` of 2-D ``x[R, C]`` row-wise into contiguous ``float8_e4m3fn`` ``[C, R_out]`` and fp32
    ``scale[C, 1]``. With ``pad_cols=True``, ``R_out`` rounds up to a multiple of 16 with zero columns."""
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
    inv_scale = x.new_empty((cols,), dtype=torch.float32)
    _finalize_col_scales_kernel[(triton.cdiv(cols, _FINALIZE_BC),)](
        partial,
        scale,
        inv_scale,
        num_r_blocks,
        cols,
        BLOCK_C=_FINALIZE_BC,
        E4M3_MAX_VAL=E4M3_MAX,
        AMIN=_AMAX_MIN,
        num_warps=4,
    )
    out = x.new_empty((cols, out_cols), dtype=torch.float8_e4m3fn)
    _transpose_quant_e4m3_kernel[(triton.cdiv(cols, _TRANS_BC), triton.cdiv(out_cols, _TRANS_BR))](
        x,
        inv_scale,
        out,
        rows,
        cols,
        out_cols,
        x.stride(0),
        BLOCK_R=_TRANS_BR,
        BLOCK_C=_TRANS_BC,
        E4M3_MAX_VAL=E4M3_MAX,
        num_warps=4,
    )
    return out, scale.reshape(cols, 1)


def _scaled_mm_rowwise(
    mat_a: Tensor, mat_b: Tensor, scale_a: Tensor, scale_b: Tensor, *, out_dtype: torch.dtype
) -> Tensor:
    """Row-wise FP8 GEMM: ``mat_a`` row-major ``[M, K]``, ``mat_b`` col-major ``[K, N]``, ``scale_a`` ``[M, 1]`` and
    ``scale_b`` ``[1, N]`` contiguous fp32. Uses ``torch._scaled_mm`` on CUDA and exact fp32 dequantized matmul off
    CUDA."""
    scale_a = scale_a.reshape(mat_a.size(0), 1).contiguous()
    scale_b = scale_b.reshape(1, mat_b.size(1)).contiguous()
    if mat_a.is_cuda:
        return torch._scaled_mm(
            mat_a, mat_b, scale_a=scale_a, scale_b=scale_b, out_dtype=out_dtype, use_fast_accum=False
        )
    return ((mat_a.float() * scale_a) @ (mat_b.float() * scale_b)).to(out_dtype)


def _cached_weight_row_fp8(weight: Tensor) -> tuple[Tensor, Tensor]:
    """Row-wise quantized ``weight[N, K]``, cached by ``(data_ptr, _version)`` outside CUDA graph capture."""
    cacheable = weight.is_leaf and env_flag("HALO_LOWP_WEIGHT_CACHE", True) and not _is_stream_capturing()
    if not cacheable:
        return rowwise_quant_e4m3(weight)
    fingerprint = (weight.data_ptr(), weight._version)
    hit = _fp8_weight_cache.get(weight, fingerprint)
    if hit is not None:
        return hit  # type: ignore[return-value]
    value = rowwise_quant_e4m3(weight)
    _fp8_weight_cache.put(weight, fingerprint, value)
    return value


def _cached_weight_col_fp8(weight: Tensor) -> tuple[Tensor, Tensor]:
    """Column-wise (transposed row-wise) quantized ``weight.t()[K, N]``, cached outside CUDA graph capture."""
    cacheable = weight.is_leaf and env_flag("HALO_LOWP_WEIGHT_CACHE", True) and not _is_stream_capturing()
    if not cacheable:
        return transpose_rowwise_quant_e4m3(weight)
    fingerprint = (weight.data_ptr(), weight._version)
    hit = _fp8_weight_t_cache.get(weight, fingerprint)
    if hit is not None:
        return hit  # type: ignore[return-value]
    value = transpose_rowwise_quant_e4m3(weight)
    _fp8_weight_t_cache.put(weight, fingerprint, value)
    return value


class _FullFP8LinearFunction(torch.autograd.Function):
    """Row-wise e4m3 ``torch._scaled_mm`` for forward (``x @ W.T``), ``dx`` (``dy @ W``) and ``dW`` (``dy.T @ x``),
    zero-padding non-16-aligned token counts ``M`` inside the quantization kernels."""

    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
        lead_shape = x.shape[:-1]
        k = x.shape[-1]
        n = weight.shape[0]
        x_2d = x.reshape(-1, k).contiguous()
        m = x_2d.size(0)
        pad_m = (m % FULL_FP8_ALIGN) != 0

        x_q, sx = rowwise_quant_e4m3(x_2d, pad_rows=pad_m)
        w_q, sw = _cached_weight_row_fp8(weight)
        out_pad = _scaled_mm_rowwise(x_q, w_q.t(), sx, sw.reshape(1, n), out_dtype=x.dtype)
        out = out_pad[:m] if pad_m else out_pad
        if bias is not None:
            out = out + bias

        ctx.save_for_backward(x_2d, weight)
        ctx.has_bias = bias is not None
        ctx.bias_dtype = None if bias is None else bias.dtype
        ctx.x_shape = x.shape
        return out.reshape(*lead_shape, n)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        x_2d, weight = ctx.saved_tensors
        needs_x, needs_w, needs_b = ctx.needs_input_grad
        m, k = x_2d.shape
        n = weight.shape[0]
        dy_2d = grad_output.reshape(m, n).contiguous()
        pad_m = (m % FULL_FP8_ALIGN) != 0

        grad_x = grad_w = grad_b = None
        if needs_x:
            dy_q, sdy = rowwise_quant_e4m3(dy_2d, pad_rows=pad_m)
            wt_q, swt = _cached_weight_col_fp8(weight)
            dx_pad = _scaled_mm_rowwise(dy_q, wt_q.t(), sdy, swt.reshape(1, k), out_dtype=x_2d.dtype)
            grad_x = (dx_pad[:m] if pad_m else dx_pad).reshape(ctx.x_shape)
        if needs_w:
            dyt_q, sdyt = transpose_rowwise_quant_e4m3(dy_2d, pad_cols=pad_m)
            xt_q, sxt = transpose_rowwise_quant_e4m3(x_2d, pad_cols=pad_m)
            grad_w = _scaled_mm_rowwise(dyt_q, xt_q.t(), sdyt, sxt.reshape(1, k), out_dtype=weight.dtype)
        if needs_b and ctx.has_bias:
            grad_b = dy_2d.sum(dim=0, dtype=torch.float32).to(ctx.bias_dtype)
        return grad_x, grad_w, grad_b


def full_fp8_linear(x: Tensor, weight: Tensor, bias: Tensor | None = None, *, min_tokens: int | None = None) -> Tensor:
    """Apply row-wise FP8 linear when ``x`` and ``weight`` are bf16, aligned to 16 on ``(K, N)``, and ``M >= min_tokens``;
    otherwise run standard ``F.linear``."""
    threshold = full_fp8_min_tokens() if min_tokens is None else min_tokens
    n, k = weight.shape
    m = x.numel() // k if k else 0
    if (
        m < threshold
        or m == 0
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or k % FULL_FP8_ALIGN != 0
        or n % FULL_FP8_ALIGN != 0
    ):
        return F.linear(x, weight, bias)
    return _FullFP8LinearFunction.apply(x, weight, bias)


class FullFP8Linear(nn.Linear):
    """In-place retyped ``nn.Linear`` running row-wise e4m3 ``_scaled_mm`` during training forwards above
    ``_fp8_min_tokens`` while keeping its bf16 master weight and ``nn.Linear`` state dict."""

    _fp8_min_tokens: int | None = None

    def forward(self, input: Tensor) -> Tensor:
        if not self.training or not torch.is_grad_enabled() or not self.weight.requires_grad:
            return F.linear(input, self.weight, self.bias)
        return full_fp8_linear(input, self.weight, self.bias, min_tokens=self._fp8_min_tokens)

    @classmethod
    def convert_(cls, linear: nn.Linear, *, min_tokens: int | None = None) -> FullFP8Linear:
        if "forward" in vars(linear):
            raise TypeError(
                f"{type(linear).__name__} carries an instance-level forward that would shadow {cls.__name__}.forward"
            )
        linear.__class__ = cls
        linear._fp8_min_tokens = min_tokens
        return linear


def _is_eligible_projection(name: str, module: nn.Module) -> bool:
    if type(module) is not nn.Linear or "forward" in vars(module):
        return False
    leaf = name.rsplit(".", 1)[-1]
    if leaf not in FULL_FP8_PROJECTIONS:
        return False
    weight = module.weight
    if not weight.requires_grad or weight.dtype != torch.bfloat16:
        return False
    if min(module.in_features, module.out_features) < FULL_FP8_MIN_DIM:
        return False
    return module.in_features % FULL_FP8_ALIGN == 0 and module.out_features % FULL_FP8_ALIGN == 0


def apply_full_fp8_linear(model: nn.Module, *, min_tokens: int | None = None) -> int:
    """Convert eligible trainable bf16 text-decoder projections of ``model`` to :class:`FullFP8Linear` in place.
    Skips ``embed_tokens``, ``lm_head``, norms, vision towers, frozen weights, small projections (<512) and
    non-16-aligned shapes. Returns the number of converted modules."""
    get_decoder = getattr(model, "get_decoder", None)
    root = get_decoder() if callable(get_decoder) else None
    if root is None:
        root = model
    converted = 0
    for name, module in root.named_modules():
        if _is_eligible_projection(name, module):
            FullFP8Linear.convert_(module, min_tokens=min_tokens)
            converted += 1
    return converted


def warm_full_fp8_linear(model: nn.Module) -> None:
    """Compile the four FP8 quantization Triton kernels and load cuBLASLt's row-wise ``_scaled_mm`` workspace once
    at model load on a tiny dummy tensor so no compilation occurs mid-run."""
    if not torch.cuda.is_available() or not supports_grouped_mm():
        return
    sample = next((m for m in model.modules() if isinstance(m, FullFP8Linear)), None)
    if sample is None or not sample.weight.is_cuda:
        return
    device = sample.weight.device
    with torch.inference_mode(False), torch.enable_grad():
        x = torch.randn(32, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(64, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
        out = _FullFP8LinearFunction.apply(x, w, None)
        out.sum().backward()
        # Also warm the non-16-aligned M padding branch.
        x_odd = torch.randn(19, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
        w_odd = torch.randn(64, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
        out_odd = _FullFP8LinearFunction.apply(x_odd, w_odd, None)
        out_odd.sum().backward()
    torch.cuda.synchronize(device)


def clear_fp8_weight_caches() -> None:
    """Clear both per-step FP8 weight caches."""
    _fp8_weight_cache._entries.clear()
    _fp8_weight_t_cache._entries.clear()
