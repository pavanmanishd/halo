"""One e4m3 copy of a frozen base's weight, and the exactness of the transpose the backward pass reads out of it.

A weight scale is a power of two, so requantizing the held copy onto the other orientation's grid is an exponent shift:
the bytes it writes are the bytes a quantization of the weight itself would have written, which is what lets the two
GEMMs share one copy without spending a second rounding of the weight. A scale of ``amax / 448`` cannot be shifted
that way, and the check at the end measures what it would cost.
"""

import pytest
import torch

from halo.kernels.lowp import weight_transpose_triton
from halo.kernels.lowp.quantization import E4M3_MAX
from halo.kernels.lowp.weight_transpose_triton import (
    BLOCK,
    quantize_weight_rows,
    transpose_quant,
    transpose_quant_eager,
    weight_column_scale,
)

# e4m3's spacing: three mantissa bits, so a value rounds onto a grid a sixteenth of its own magnitude wide.
_STEP = 2**-4


def _weight(out_features: int, in_features: int, seed: int = 0, spread: float = -2.3) -> torch.Tensor:
    """A frozen weight whose output channels differ in magnitude, as a checkpoint's do."""
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(out_features, in_features, dtype=torch.bfloat16, generator=generator)
    return weight * torch.exp(torch.linspace(spread, 0.0, out_features, dtype=torch.bfloat16))[:, None]


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def test_the_weight_scale_is_the_smallest_power_of_two_over_its_amax():
    weight = _weight(64, 512, seed=1)

    quantized, scale = quantize_weight_rows(weight)

    amax = weight.float().abs().amax(dim=1, keepdim=True)
    assert scale.shape == (64, 1) and scale.dtype is torch.float32
    assert (scale >= amax / E4M3_MAX).all(), "a row's amax overflowed e4m3"
    assert (scale < 2 * amax / E4M3_MAX).all(), "the octave was rounded up twice"
    assert (scale == weight_transpose_triton._pow2_ceil(scale)).all(), (
        "a scale that is not a power of two cannot shift"
    )
    assert quantized.dtype is torch.float8_e4m3fn and quantized.shape == weight.shape


def test_a_zero_row_still_gets_a_finite_scale():
    weight = _weight(8, 512, seed=2)
    weight[3] = 0.0

    quantized, scale = quantize_weight_rows(weight)

    assert torch.isfinite(scale).all() and (scale > 0).all()
    assert torch.count_nonzero(quantized[3].float()) == 0


def test_the_input_gradient_s_scale_is_the_scale_of_the_weight_s_transpose():
    """Read off the column amax, without quantizing the transpose a load would throw away, and equal to what
    quantizing the bound weight's transpose gives."""
    weight = _weight(96, 512, seed=3)

    column_scale = weight_column_scale(weight)
    _, transposed_scale = quantize_weight_rows(weight.t())

    assert torch.equal(column_scale, transposed_scale), "the two roads to the transpose's scale disagree"


def test_the_transpose_costs_half_the_weight_s_bytes():
    weight = _weight(128, 512, seed=4)

    quantized, _ = quantize_weight_rows(weight)

    assert quantized.numel() * quantized.element_size() * 2 == weight.numel() * weight.element_size()


@pytest.mark.parametrize(("out_features", "in_features"), [(64, 512), (512, 64), (128, BLOCK), (BLOCK + 16, 1024)])
def test_the_transpose_is_the_shape_and_order_the_matmul_reads(out_features, in_features):
    quantized, scale = quantize_weight_rows(_weight(out_features, in_features, seed=5))

    transposed = transpose_quant(quantized, scale, weight_column_scale(_weight(out_features, in_features, seed=5)))

    assert transposed.shape == (in_features, out_features)
    assert transposed.dtype is torch.float8_e4m3fn
    assert transposed.is_contiguous(), "the matmul reads the transpose row-major"
    assert transposed.stride(0) == out_features


@pytest.mark.parametrize("spread", [-2.3, -6.0])
def test_the_transpose_keeps_the_weight_s_rounding(spread):
    """The shift is exact, so the transposed copy dequantizes to the held copy's values rather than to a second
    rounding of them: the error against the weight is the one rounding e4m3 costs, not the two a requantization from
    an ``amax / 448`` grid would."""
    weight = _weight(512, 1024, seed=6, spread=spread)
    quantized, scale = quantize_weight_rows(weight)
    column_scale = weight_column_scale(weight)

    transposed = transpose_quant(quantized, scale, column_scale)

    dequantized = transposed.float() * column_scale
    held = (quantized.float() * scale).t()
    assert _relative_error(dequantized, held) <= 1e-3, "a power-of-two shift rounded a second time"
    assert _relative_error(dequantized, weight.float().t()) <= 0.05
    steps = (dequantized - held).abs() / column_scale
    assert steps.max() <= 1.0, "a shifted element sits more than one e4m3 step from the copy it came from"


def test_the_transpose_writes_the_bytes_a_quantization_of_the_weight_writes():
    """The check the scheme exists for: an exact shift reproduces the quantization the two-copy path did, all but the
    elements the destination's subnormals cannot hold."""
    weight = _weight(512, 1024, seed=7)
    quantized, scale = quantize_weight_rows(weight)
    column_scale = weight_column_scale(weight)
    direct, _ = quantize_weight_rows(weight.t())

    transposed = transpose_quant(quantized, scale, column_scale)

    same = (transposed.view(torch.uint8) == direct.view(torch.uint8)).float().mean().item()
    assert same >= 0.999, f"{1 - same:.3%} of the transposed bytes differ from quantizing the weight itself"


def test_a_scale_that_is_not_a_power_of_two_rounds_the_weight_twice():
    """Control: the same transpose off an ``amax / 448`` grid, the two-copy path's scale, rounds every element a
    second time and lands where the byte check above would fail."""
    weight = _weight(512, 1024, seed=8)
    quantized, _ = quantize_weight_rows(weight)
    amax = weight.float().abs().amax(dim=1, keepdim=True)
    exact_scale = amax * (1.0 / E4M3_MAX)
    held = (weight.float() * exact_scale.reciprocal()).to(torch.float8_e4m3fn)
    column_scale = weight_column_scale(weight)
    direct, _ = quantize_weight_rows(weight.t())

    transposed = transpose_quant_eager(held, exact_scale, column_scale)

    same = (transposed.view(torch.uint8) == direct.view(torch.uint8)).float().mean().item()
    assert same < 0.75, f"control: the double rounding kept {same:.1%} of the bytes"


def test_the_eager_form_is_the_kernel_s_arithmetic():
    """What the kernel reproduces: the held copy's fp32 value, rescaled by the source row's power of two and the
    destination row's reciprocal of one, clamped to e4m3's largest magnitude and cast once. Both multiplies are exact,
    so the element is the source's own e4m3 value wherever the destination grid holds it."""
    quantized, scale = quantize_weight_rows(_weight(64, 512, seed=9))
    column_scale = weight_column_scale(_weight(64, 512, seed=9))

    built = transpose_quant_eager(quantized, scale, column_scale)

    written_out = quantized.float() * scale
    written_out = written_out.t() * column_scale.reshape(-1, 1).reciprocal()
    expected = written_out.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    assert torch.equal(built.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(column_scale.reciprocal(), 1.0 / column_scale), "a power of two's reciprocal is exact"
    assert torch.equal(built, transpose_quant(quantized, scale, column_scale))


def test_a_cpu_tensor_takes_the_eager_transpose():
    quantized, scale = quantize_weight_rows(_weight(64, 512, seed=10))

    assert weight_transpose_triton.supports_transpose_quant(quantized) is False
    assert weight_transpose_triton.supports_transpose_quant(torch.zeros(4, 4, dtype=torch.float8_e4m3fn)) is False


def test_the_fused_launcher_tiles_both_edges(monkeypatch):
    """The launch a CUDA tensor gets, with the kernel stood in for by the eager form: one program per 64-wide tile of
    each edge, the dimensions as constants so the addressing folds, and contiguous operands."""
    launches = []

    class _Kernel:
        def __getitem__(self, grid):
            def launch(source, out, src_scale, dst_scale, out_features, in_features, *, BLOCK):
                launches.append(
                    {
                        "grid": grid,
                        "out_features": out_features,
                        "in_features": in_features,
                        "BLOCK": BLOCK,
                        "contiguous": source.is_contiguous(),
                        "scales": (tuple(src_scale.shape), tuple(dst_scale.shape)),
                    }
                )
                out.copy_(transpose_quant_eager(source, src_scale, dst_scale))

            return launch

    monkeypatch.setattr(weight_transpose_triton, "_transpose_quant_kernel", _Kernel())
    monkeypatch.setattr(weight_transpose_triton, "supports_transpose_quant", lambda t: t.dim() == 2)
    quantized, scale = quantize_weight_rows(_weight(160, 320, seed=11))
    column_scale = weight_column_scale(_weight(160, 320, seed=11))

    transposed = transpose_quant(quantized, scale, column_scale)

    assert launches == [
        {
            "grid": (320 // BLOCK, 3),
            "out_features": 160,
            "in_features": 320,
            "BLOCK": BLOCK,
            "contiguous": True,
            "scales": ((160,), (320,)),
        }
    ], launches
    assert torch.equal(transposed, transpose_quant_eager(quantized, scale, column_scale))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
