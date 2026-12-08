"""A frozen base's e4m3 weight in one orientation, and the transpose its other GEMM reads.

``_scaled_mm`` reads a row-major ``mat1`` by a column-major ``mat2``, so a weight serves a projection's forward as
``[N, K]`` and its input gradient as ``[K, N]``; holding both costs the bytes bf16 did. One copy is held and the other
orientation is built from it in the backward pass. Every scale on a weight is a power of two, so that rebuild is an
exponent shift — ``q[n, k] * scale_fwd[n] / scale_dx[k]`` lands on e4m3's own grid — where a scale of ``amax / 448``
rounds the value a second time: measured over a Gaussian layer, the input gradient's relative error against bf16's runs
3.7% with the shift and 4.6% with the requantization.
"""

import torch
import triton
import triton.language as tl

from halo.kernels.lowp.fake_quant_triton import mul_rn
from halo.kernels.lowp.quantization import E4M3_MAX

# Rows (or columns) per program: a 64x64 e4m3 tile is 4 KB, split into loads and stores that stay coalesced on both
# sides of the transpose.
BLOCK = 64
INV_E4M3_MAX = 1.0 / E4M3_MAX
# A row of zeros still gets a finite scale.
_AMAX_FLOOR = 1e-12
_ONE = tl.constexpr(1.0)
_AMP = tl.constexpr(E4M3_MAX)
_NEG_AMP = tl.constexpr(-E4M3_MAX)

# (out_features, in_features) of the binaries the load-time warm-up compiled.
_warmed: set[tuple[int, int]] = set()


def _pow2_ceil(x: torch.Tensor) -> torch.Tensor:
    """The smallest power of two at or above each positive ``x``, read off the exponent bits: a rounded power of two is
    the same value on every device, where ``exp2(ceil(log2(x)))`` leans on the device's log2."""
    mantissa, exponent = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), exponent - (mantissa == 0.5).to(exponent.dtype))


def _row_scale(amax: torch.Tensor) -> torch.Tensor:
    return _pow2_ceil(amax.clamp_min(_AMAX_FLOOR) * INV_E4M3_MAX)


def quantize_weight_rows(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``weight`` ``[N, K]`` as e4m3 with one power-of-two fp32 scale per row, and that scale ``[N, 1]``. Its amax
    lands on e4m3's largest magnitude or up to an octave below it, which costs nothing: e4m3 is a float, so a row's
    elements keep their rounding whatever the octave, and only the rows whose elements span more than eight octaves
    below their amax reach the subnormals sooner. Runs once, at load."""
    scale = _row_scale(weight.detach().float().abs().amax(dim=1, keepdim=True))
    quantized = weight.detach().float() * scale.reciprocal()
    return quantized.to(torch.float8_e4m3fn).contiguous(), scale


def weight_column_scale(weight: torch.Tensor) -> torch.Tensor:
    """The power-of-two scale of ``weight``'s transpose, ``[K, 1]``, from the column amax: what
    :func:`transpose_quant` requantizes onto, without the full quantized transpose a load would throw away."""
    return _row_scale(weight.detach().float().abs().amax(dim=0, keepdim=True).t())


@triton.jit
def _transpose_quant_kernel(
    src_ptr,
    out_ptr,
    src_scale_ptr,
    dst_scale_ptr,
    out_features: tl.constexpr,
    in_features: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """This program's ``[BLOCK, BLOCK]`` tile of ``q [N, K]``, rescaled onto the destination's per-column grid and
    stored transposed into ``[K, N]``. Both scales are powers of two, so the two multiplies are an exponent shift and
    the cast rounds only what the source's own quantization rounded."""
    rows = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    columns = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rows_ok, columns_ok = rows < out_features, columns < in_features
    tile = tl.load(
        src_ptr + rows.to(tl.int64)[:, None] * in_features + columns[None, :],
        mask=rows_ok[:, None] & columns_ok[None, :],
        other=0.0,
    )
    src_scale = tl.load(src_scale_ptr + rows, mask=rows_ok, other=1.0)
    dst_scale = tl.load(dst_scale_ptr + columns, mask=columns_ok, other=1.0)
    weight = mul_rn(tile.to(tl.float32), tl.broadcast_to(src_scale[:, None], tile.shape))
    scaled = mul_rn(weight, tl.broadcast_to(tl.math.div_rn(_ONE, dst_scale)[None, :], tile.shape))
    clamped = tl.minimum(tl.maximum(scaled, _NEG_AMP), _AMP)
    quantized = clamped.to(tl.float8e4nv, fp_downcast_rounding="rtne")
    tl.store(
        out_ptr + columns.to(tl.int64)[:, None] * out_features + rows[None, :],
        tl.trans(quantized),
        mask=columns_ok[:, None] & rows_ok[None, :],
    )


def supports_transpose_quant(weight: torch.Tensor) -> bool:
    """Whether :func:`transpose_quant` takes ``weight`` on the fused kernel: a 2-D CUDA e4m3 tensor."""
    return weight.is_cuda and weight.dim() == 2 and weight.dtype is torch.float8_e4m3fn


def transpose_quant_eager(weight: torch.Tensor, src_scale: torch.Tensor, dst_scale: torch.Tensor) -> torch.Tensor:
    """``weight [N, K]``, quantized per row with ``src_scale``, as ``[K, N]`` quantized per column of the source — one
    scale per row of the output — with ``dst_scale``: the arithmetic the fused kernel reproduces bit for bit. A CPU
    build has no Triton, so it takes this form."""
    rows = weight.detach().float() * src_scale.detach().reshape(-1, 1)
    scaled = rows.t() * dst_scale.detach().reshape(-1, 1).reciprocal()
    clamped = scaled.clamp(-E4M3_MAX, E4M3_MAX)
    return clamped.to(torch.float8_e4m3fn).contiguous()


def transpose_quant(weight: torch.Tensor, src_scale: torch.Tensor, dst_scale: torch.Tensor) -> torch.Tensor:
    """The other orientation of a frozen base's e4m3 weight: ``[K, N]``, contiguous, quantized per input channel with
    the power-of-two ``dst_scale``. ``src_scale`` is the copy's own per-output-channel scale. Built once per backward
    pass, into a buffer the allocator hands back to the next layer."""
    if not supports_transpose_quant(weight):
        return transpose_quant_eager(weight, src_scale, dst_scale)
    out_features, in_features = weight.shape
    out = torch.empty((in_features, out_features), dtype=torch.float8_e4m3fn, device=weight.device)
    _transpose_quant_kernel[(triton.cdiv(in_features, BLOCK), triton.cdiv(out_features, BLOCK))](
        weight,
        out,
        src_scale.reshape(-1).float(),
        dst_scale.reshape(-1).float(),
        out_features,
        in_features,
        BLOCK=BLOCK,
    )
    return out


def warm_transpose_quant(out_features: int, in_features: int, device: torch.device) -> None:
    """Compile the kernel for these dimensions now, so the first backward pass's shapes are not the first launch: a
    kernel's first launch compiles it, and a rank that compiles mid-step stalls every peer at the next collective."""
    if (out_features, in_features) in _warmed or not torch.cuda.is_available() or device.type != "cuda":
        return
    _warmed.add((out_features, in_features))
    weight = torch.zeros((out_features, in_features), dtype=torch.float8_e4m3fn, device=device)
    scale = torch.ones((out_features, 1), dtype=torch.float32, device=device)
    other = torch.ones((in_features, 1), dtype=torch.float32, device=device)
    transpose_quant(weight, scale, other)
