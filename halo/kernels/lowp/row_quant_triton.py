"""The per-row e4m3 quantizer a frozen base's GEMMs read: one Triton kernel that reads each row once for its amax and
once to cast, and the eager form it matches bit for bit, which a CPU build takes instead.
"""

import torch
import triton
import triton.language as tl

from halo.kernels.lowp.fake_quant_triton import mul_rn

# A row's scale maps its amax onto e4m3's largest magnitude.
E4M3_MAX = 448.0
# The reciprocal both sides multiply an amax by. torch's `/ 448.0` on CUDA is that multiply, not an IEEE divide, so the
# eager form spells the multiply out and the kernel rounds the same way; a divide on either side lands the scale a ulp
# away from the other.
INV_E4M3_MAX = 1.0 / E4M3_MAX
# The floor under a row's amax, which only has to keep an all-zero row from dividing by zero. It is 1e-12 and not e4m3's
# own smallest normal (2**-6): a floor on the amax is a floor on the row's *magnitude*, and a cotangent's rows run at
# 1e-4 to 1e-8 under a mean-reduced loss, where a 2**-6 floor puts every element below e4m3's smallest subnormal and
# zeroes the input gradient.
SCALE_FLOOR = 1e-12
# One row's columns per program step: 2 KB of bf16, so a row of the widest projection (19,968) is twenty loads, and its
# second pass reads the row back out of L2.
BLOCK_K = 1024
# A kernel reads a module-level value only as a constexpr.
_INV_MAX = tl.constexpr(INV_E4M3_MAX)
_FLOOR = tl.constexpr(SCALE_FLOOR)
_ONE = tl.constexpr(1.0)

# (dtype, K) of the binaries the load-time warm-up compiled.
_warmed: set[tuple[torch.dtype, int]] = set()


@triton.jit
def _row_quant_kernel(x_ptr, out_ptr, scale_ptr, K: tl.constexpr, BLOCK_K: tl.constexpr):
    """Row ``row`` of ``[M, K]``: its amax onto e4m3's largest magnitude, the fp32 scale out, and every element scaled by
    that row's reciprocal and cast. The element loop is one multiply: a per-element divide costs more than the GEMM it
    feeds. ``K`` is a constexpr, so one binary serves a shape and no launch compiles."""
    row = tl.program_id(0).to(tl.int64)
    row_ptr = x_ptr + row * K
    amax = 0.0
    for start in tl.static_range(0, K, BLOCK_K):
        cols = start + tl.arange(0, BLOCK_K)
        block = tl.load(row_ptr + cols, mask=cols < K, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(block)))
    # mul_rn and div_rn, not Triton's `/`: its operator is the approximate div.full.f32, whose last bits the eager form
    # does not share, and the eager reciprocal is a correctly rounded 1/x.
    scale = mul_rn(tl.maximum(amax, _FLOOR), tl.full([], _INV_MAX, tl.float32))
    inv_scale = tl.math.div_rn(_ONE, scale)
    tl.store(scale_ptr + row, scale)
    for start in tl.static_range(0, K, BLOCK_K):
        cols = start + tl.arange(0, BLOCK_K)
        block = tl.load(row_ptr + cols, mask=cols < K, other=0.0).to(tl.float32)
        quantized = mul_rn(block, tl.broadcast_to(inv_scale, block.shape)).to(
            tl.float8e4nv, fp_downcast_rounding="rtne"
        )
        tl.store(out_ptr + row * K + cols, quantized, mask=cols < K)


def supports_row_quant(t: torch.Tensor) -> bool:
    """Whether :func:`quantize_rows` takes ``t`` on the fused kernel: a 2-D CUDA bf16 tensor."""
    return t.is_cuda and t.dim() == 2 and t.dtype is torch.bfloat16


def quantize_rows_eager(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """e4m3 ``[M, K]`` and the fp32 ``[M, 1]`` scale per row: the arithmetic the fused kernel reproduces bit for bit,
    one reciprocal and one multiply per row and one multiply per element."""
    amax = t.detach().float().abs().amax(dim=1, keepdim=True).clamp_min(SCALE_FLOOR)
    scale = amax * INV_E4M3_MAX
    return (t.detach().float() * scale.reciprocal()).to(torch.float8_e4m3fn).contiguous(), scale


def quantize_rows(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``t`` as e4m3 with the per-row scale that puts each row's amax on e4m3's largest magnitude, and that scale in
    fp32 — the two operands a scaled matmul takes. The output is row-major and contiguous, which is the layout the
    matmul reads; an autograd cotangent can arrive in any other, so ``t`` is made contiguous first."""
    if not supports_row_quant(t):
        return quantize_rows_eager(t)
    source = t if t.is_contiguous() else t.contiguous()
    rows, in_features = source.shape
    out = torch.empty((rows, in_features), dtype=torch.float8_e4m3fn, device=source.device)
    scale = torch.empty((rows, 1), dtype=torch.float32, device=source.device)
    _row_quant_kernel[(rows,)](source, out, scale, K=in_features, BLOCK_K=BLOCK_K)
    return out, scale


def warm_row_quant(in_features: int, dtype: torch.dtype, device: torch.device) -> None:
    """Compile the kernel for ``in_features`` now, so the first training step's shapes are not the first launch: a
    kernel's first launch compiles it, and a rank that compiles mid-step stalls every peer at the next collective."""
    if (dtype, in_features) in _warmed or not torch.cuda.is_available() or device.type != "cuda":
        return
    _warmed.add((dtype, in_features))
    quantize_rows(torch.zeros((2, in_features), dtype=dtype, device=device))
