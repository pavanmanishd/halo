#!/usr/bin/env python
"""The real ``_scaled_mm`` path the FP8 frozen base runs on a training card: the rowwise-scaled call at both of a
layer's orientations, the fused row quantizer against the eager one byte for byte, the transpose that builds the input
gradient's orientation out of the one copy the layer holds against the eager form byte for byte, the forward and the
input gradient against ``F.linear`` at Muse Glimmer's dense widths in the ``[batch, seq, hidden]`` shape a model hands a
projection with a token row and a cotangent four to eight orders down, the one e4m3 copy costing half the bytes the bf16
weight did, and both GEMMs and the transpose between them beating bf16's."""

import torch
import torch.nn.functional as F

from halo.kernels.lowp.frozen_linear import FrozenBaseFP8Linear, _scaled_mm
from halo.kernels.lowp.row_quant_triton import quantize_rows, quantize_rows_eager, supports_row_quant
from halo.kernels.lowp.weight_transpose_triton import (
    quantize_weight_rows,
    supports_transpose_quant,
    transpose_quant,
    transpose_quant_eager,
    weight_column_scale,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
# Glimmer 30B's dense projections at 4,096 tokens: attention q/o [hidden, hidden], MLP gate/up [2I, hidden] and down
# [hidden, I], as ``(out_features, in_features)``.
SHAPES = ((6656, 6656), (19968, 6656), (6656, 19968))
TOKENS = 4096
# A transpose whose edges are not a whole 64-wide tile, where the kernel's masks carry the tile it cannot fill.
TRANSPOSE_EDGES = (640, 544)
# A model hands a projection [batch, seq, hidden]: two rows of TOKENS/2 keep the token count and the padding a batch can
# bring.
BATCH = 2
TOLERANCE = 0.05
MIN_COSINE = 0.999
# Glimmer's hidden size: the row length of its attention and MLP gate/up projections, and every activation the step
# quantizes on the way into them.
GLIMMER_HIDDEN = 6656
# The cotangent magnitudes a mean-reduced loss hands a projection: unit-scale in the check's own construction, then the
# 1e-4 to 1e-8 a loss built from thousands of tokens averages down to.
COTANGENT_SCALES = (1.0, 1e-4, 1e-6, 1e-8)
# How far below its neighbours one token row of the forward check is scaled: the magnitude a row of activations reaches
# on a short, low-energy prompt, and the smallest the check asks a row's own scale to serve.
SMALL_ROW = 1e-4
# The end-to-end forward-and-input-gradient rate the kit run's gate needs. A fused quantizer leaves the matmul as the
# only other term of the step's GEMM cost, and e4m3 doubles its throughput.
STEP_RATE_GATE = 1.3


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def _cosine(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return F.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0).item()


def _frozen_linear(out_features: int, in_features: int, seed: int = 0) -> torch.nn.Linear:
    generator = torch.Generator(device=DEV).manual_seed(seed)
    weight = torch.randn(out_features, in_features, dtype=torch.bfloat16, device=DEV, generator=generator)
    weight *= torch.exp(torch.linspace(-1.0, 0.0, out_features, dtype=torch.bfloat16, device=DEV))[:, None]
    linear = torch.nn.Linear(in_features, out_features, dtype=torch.bfloat16, device=DEV)
    with torch.no_grad():
        linear.weight.copy_(weight)
    linear.requires_grad_(False)
    return linear


def check_rowwise_scales() -> None:
    """The call shape the module makes, laid out as the kernel demands it: a row-major ``mat1``, a column-major
    ``mat2`` (the transpose of a row-major weight, as the module holds it), ``scale_a`` per row of ``mat1`` and
    ``scale_b`` per column of ``mat2``. A kernel that reads either on the wrong axis still runs, so both are checked
    against the dequantized product, and the row-major operand that raised on this card is checked too."""
    generator = torch.Generator(device=DEV).manual_seed(1)
    mat1 = torch.randn(64, 256, dtype=torch.float32, device=DEV, generator=generator)
    weight = torch.randn(128, 256, dtype=torch.float32, device=DEV, generator=generator)
    mat1 *= torch.logspace(-1.0, 0.0, 64, device=DEV)[:, None]
    weight *= torch.logspace(-1.0, 0.0, 128, device=DEV)[:, None]
    scale1 = mat1.abs().amax(dim=1, keepdim=True) / 448.0
    scale2 = weight.abs().amax(dim=1, keepdim=True) / 448.0
    quantized1 = (mat1 / scale1).to(torch.float8_e4m3fn)
    quantized_weight = (weight / scale2).to(torch.float8_e4m3fn)
    column_major = quantized_weight.t()
    assert column_major.stride(0) == 1

    actual = _scaled_mm(quantized1, column_major, scale1, scale2.reshape(1, -1))

    expected = (quantized1.float() * scale1) @ (quantized_weight.float() * scale2).t()
    error = _relative_error(actual, expected)
    assert error <= 0.01, f"the scaled matmul is {error:.3f} off the dequantized product: the scales are not read"
    row_major = _scaled_mm(quantized1, quantized_weight.t().contiguous(), scale1, scale2.reshape(1, -1))
    assert _relative_error(row_major, expected) <= 0.01, (
        "a row-major mat2 is refused instead of copied to column-major"
    )
    log(f"  rowwise scales: {error:.4f} on the dequantized product, both operand layouts")
    # The same scales in the rows' reverse order: the checks above must not pass on a call that ignores them.
    shuffled = _scaled_mm(quantized1, column_major, scale1.flip(0), scale2.reshape(1, -1).flip(1))
    assert _relative_error(shuffled, expected) > 0.01, "control: reversed scales still reproduce the product"


def check_glimmer_forward() -> None:
    """The forward against ``F.linear`` at Glimmer's dense widths, in the ``[batch, seq, hidden]`` a model hands a
    projection, with one token row at :data:`SMALL_ROW` of its neighbours: a scale taken from anything but that row's own
    amax leaves it below e4m3's smallest subnormal, so the row is judged on its own as well as the tensor."""
    generator = torch.Generator(device=DEV).manual_seed(2)
    for out_features, in_features in SHAPES:
        linear = _frozen_linear(out_features, in_features)
        act = torch.randn(BATCH, TOKENS // BATCH, in_features, dtype=torch.bfloat16, device=DEV, generator=generator)
        act[0, 0] *= SMALL_ROW
        expected = linear(act)

        actual = FrozenBaseFP8Linear(linear)(act)

        error, cosine = _relative_error(actual, expected), _cosine(actual, expected)
        small_error = _relative_error(actual[0, 0], expected[0, 0])
        small_cosine = _cosine(actual[0, 0], expected[0, 0])
        assert actual.shape == expected.shape, f"[{out_features}, {in_features}]: {actual.shape} for {expected.shape}"
        assert actual.dtype is torch.bfloat16, f"[{out_features}, {in_features}]: {actual.dtype} output"
        assert error <= TOLERANCE, f"[{out_features}, {in_features}] forward is {error:.4f} off bf16"
        assert cosine >= MIN_COSINE, f"[{out_features}, {in_features}] forward cosine {cosine:.6f}"
        assert small_error <= TOLERANCE, (
            f"[{out_features}, {in_features}] the {SMALL_ROW:g} row is {small_error:.4f} off"
        )
        assert small_cosine >= MIN_COSINE, f"[{out_features}, {in_features}] small row cosine {small_cosine:.6f}"
        log(
            f"  forward {BATCH}x{TOKENS // BATCH}x{in_features}x{out_features}: {error:.4f} relative, cosine "
            f"{cosine:.6f}; the {SMALL_ROW:g} row {small_error:.4f} and {small_cosine:.6f}"
        )


def check_glimmer_input_gradient() -> None:
    """The input gradient at Glimmer's dense widths and four cotangent magnitudes, the last three the range a
    mean-reduced loss hands a projection: a quantizer that floored the cotangent's amax above its own magnitude would
    zero every row of it, and the gradient's magnitude would still look plausible.
    """
    generator = torch.Generator(device=DEV).manual_seed(3)
    for out_features, in_features in SHAPES:
        linear = _frozen_linear(out_features, in_features)
        act = torch.randn(
            BATCH,
            TOKENS // BATCH,
            in_features,
            dtype=torch.bfloat16,
            device=DEV,
            generator=generator,
            requires_grad=True,
        )
        base_grad = torch.randn(
            BATCH, TOKENS // BATCH, out_features, dtype=torch.bfloat16, device=DEV, generator=generator
        )
        for magnitude in COTANGENT_SCALES:
            grad_output = base_grad * magnitude
            (expected,) = torch.autograd.grad(linear(act), act, grad_output, retain_graph=True)
            swapped_act = act.detach().clone().requires_grad_(True)

            (actual,) = torch.autograd.grad(FrozenBaseFP8Linear(linear)(swapped_act), swapped_act, grad_output)

            error, cosine = _relative_error(actual, expected), _cosine(actual, expected)
            assert actual.shape == expected.shape, f"[{out_features}, {in_features}]: {actual.shape}"
            assert actual.abs().max() > 0, (
                f"[{out_features}, {in_features}] a {magnitude:g} cotangent zeroed the gradient"
            )
            assert error <= TOLERANCE, f"[{out_features}, {in_features}] {magnitude:g} gradient is {error:.4f} off"
            assert cosine >= MIN_COSINE, f"[{out_features}, {in_features}] {magnitude:g} gradient cosine {cosine:.6f}"
            log(
                f"  input gradient {BATCH}x{TOKENS // BATCH}x{out_features}x{in_features} at a {magnitude:g} "
                f"cotangent: {error:.4f} relative, cosine {cosine:.6f}"
            )


def check_memory() -> None:
    """The one e4m3 copy takes half the bytes the bf16 weight did, and the transpose the backward pass reads takes no
    buffer of its own: a relaxed checkpointing plan spends exactly what the dropped copy freed."""
    linear = _frozen_linear(*SHAPES[1])
    bf16_bytes = linear.weight.numel() * linear.weight.element_size()

    swapped = FrozenBaseFP8Linear(linear)

    held = sum(
        buffer.numel() * buffer.element_size() for buffer in (swapped.weight_fwd, swapped.scale_fwd, swapped.scale_dx)
    )
    assert "weight_dx" not in dict(swapped.named_buffers()), "the input gradient's orientation is held again"
    assert held * 2 <= bf16_bytes, f"the copy takes {held} bytes where bf16 took {bf16_bytes}"
    # The scale vectors are fp32 and the weight e4m3, so the copy alone is exactly half.
    weight_only = swapped.weight_fwd.numel() * swapped.weight_fwd.element_size()
    assert weight_only * 2 == bf16_bytes, f"the e4m3 weight takes {weight_only} bytes of {bf16_bytes} of bf16"
    log(
        f"  [{SHAPES[1][0]}, {SHAPES[1][1]}]: {weight_only} bytes of e4m3 weight for {bf16_bytes} of bf16, "
        f"{held} with the scales, on {swapped.weight_fwd.device}"
    )


def _differences(source: torch.Tensor, fused: torch.Tensor, eager: torch.Tensor, count: int = 8) -> str:
    """The first ``count`` elements the two quantizers disagree on, with the value each rounded, so a failure says which
    side of the rounding or of the scale it fell on."""
    rows, cols = (fused.view(torch.uint8) != eager.view(torch.uint8)).nonzero(as_tuple=True)
    lines = [f"  {int(rows.numel())} of {fused.numel()} e4m3 bytes differ:"]
    for row, col in list(zip(rows.tolist(), cols.tolist(), strict=True))[:count]:
        lines.append(
            f"    [{row}, {col}] in {source[row, col].item():.6g}: fused {fused[row, col].float().item():.6g} "
            f"({int(fused.view(torch.uint8)[row, col])}), eager {eager[row, col].float().item():.6g} "
            f"({int(eager.view(torch.uint8)[row, col])})"
        )
    return "\n".join(lines)


def check_quantize_bitwise() -> None:
    """The fused quantizer against the eager form this card's matmuls are fed from: the same e4m3 bytes and the same
    fp32 scales, at a one-row launch, an odd row count, a wide row, and the two degenerate rows (1e-6 of the amax, all
    zeros). The kernel's fp32 divide and round-to-nearest cast are the eager form's, so this is exact, not close."""
    generator = torch.Generator(device=DEV).manual_seed(6)
    for rows, in_features in ((1, 1024), (7, GLIMMER_HIDDEN), (512, 19968)):
        tensor = torch.randn(rows, in_features, dtype=torch.bfloat16, device=DEV, generator=generator)
        tensor[0] *= 1e-6
        if rows > 1:
            tensor[rows - 1] = 0.0

        fused, fused_scale = quantize_rows(tensor)
        eager, eager_scale = quantize_rows_eager(tensor)

        differing = (fused.view(torch.uint8) != eager.view(torch.uint8)).nonzero()
        assert differing.shape[0] == 0, (
            f"[{rows}, {in_features}]: the fused form differs from eager:\n{_differences(tensor, fused, eager)}"
        )
        assert torch.equal(fused_scale, eager_scale), (
            f"[{rows}, {in_features}]: the per-row scales differ, fused {fused_scale.flatten()[:4].tolist()} against "
            f"eager {eager_scale.flatten()[:4].tolist()}"
        )
        log(f"  quantize [{rows}, {in_features}]: bit-identical to eager")


def check_transpose_bitwise() -> None:
    """The transpose that builds the input gradient's orientation, against the eager form: the same e4m3 bytes at
    Glimmer's dense widths, and at an edge that is not a whole tile. The kernel's two fp32 multiplies are a power of two
    each, so this is exact rather than close, and the copy it writes is what a quantization of the bound weight's
    transpose writes, all but the elements the destination's subnormals cannot hold."""
    for out_features, in_features in (*SHAPES, TRANSPOSE_EDGES):
        weight = _frozen_linear(out_features, in_features).weight
        quantized, scale = quantize_weight_rows(weight)
        column_scale = weight_column_scale(weight)
        assert supports_transpose_quant(quantized), "the transpose fell back to the eager form on a training card"

        fused = transpose_quant(quantized, scale, column_scale)
        eager = transpose_quant_eager(quantized, scale, column_scale)
        direct, _ = quantize_weight_rows(weight.t())

        differing = (fused.view(torch.uint8) != eager.view(torch.uint8)).nonzero()
        assert differing.shape[0] == 0, (
            f"[{out_features}, {in_features}]: the fused transpose differs from eager on {differing.shape[0]} elements"
        )
        same = (fused.view(torch.uint8) == direct.view(torch.uint8)).float().mean().item()
        assert same >= 0.999, (
            f"[{out_features}, {in_features}]: {1 - same:.3%} of the transposed bytes differ from quantizing the "
            f"weight itself"
        )
        log(f"  transpose [{out_features}, {in_features}]: bit-identical to eager, {same:.4%} of the direct bytes")


def _time(fn) -> float:
    fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(3):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 3


def check_speed(metrics: dict[str, float]) -> None:
    """A step's arithmetic per shape, split so a slow run names its own cause. The forward's two halves: the quantizer
    alone and the scaled matmul alone, against bf16's ``F.linear``. The backward's, likewise: the transpose that builds
    the input gradient's orientation out of the one copy the layer holds, the cotangent's quantizer, the dx GEMM, the
    copy a cotangent in the other order would pay, against bf16's own ``grad @ weight``. And the two end to end: the
    module's forward, and the forward plus the input gradient a checkpointed LoRA step's recompute and backward run,
    which is the pair the gate reads at the two shapes whose rows a 4,096-token step spends most of its time
    multiplying. Every shape is measured before the gate is read, so one slow shape still reports the others."""
    generator = torch.Generator(device=DEV).manual_seed(4)
    gated: list[str] = []
    for out_features, in_features in SHAPES:
        linear = _frozen_linear(out_features, in_features)
        swapped = FrozenBaseFP8Linear(linear)
        act = torch.randn(BATCH, TOKENS // BATCH, in_features, dtype=torch.bfloat16, device=DEV, generator=generator)
        grad_output = torch.randn(
            BATCH, TOKENS // BATCH, out_features, dtype=torch.bfloat16, device=DEV, generator=generator
        )
        rows = act.reshape(-1, in_features)
        flat_grad = grad_output.reshape(-1, out_features)
        # The backward's cotangent has to take the fused quantizer: the eager form casts 27M elements through four
        # kernels and would show up as a step 0.2 ms slower than its pieces add up to.
        assert supports_row_quant(flat_grad), (
            f"the backward's cotangent ({tuple(flat_grad.shape)}, {flat_grad.dtype}, contiguous "
            f"{flat_grad.is_contiguous()}) takes the eager quantizer, not the kernel"
        )
        quantized, act_scale = quantize_rows(rows)
        quantized_grad, grad_scale = quantize_rows(flat_grad)
        # A cotangent in any other order, the case the quantizer copies before its kernel runs: timed so the copy names
        # itself instead of hiding inside the step.
        strided_grad = torch.randn(TOKENS, out_features * 2, dtype=torch.bfloat16, device=DEV, generator=generator)[
            :, ::2
        ]
        bf16_act = rows.detach().clone().requires_grad_(True)
        fp8_act = rows.detach().clone().requires_grad_(True)

        transposed = transpose_quant(swapped.weight_fwd, swapped.scale_fwd, swapped.scale_dx)
        times = {
            "quantize": _time(lambda: quantize_rows(rows)),
            "transpose": _time(lambda: transpose_quant(swapped.weight_fwd, swapped.scale_fwd, swapped.scale_dx)),
            "scaled_mm": _time(lambda: _scaled_mm(quantized, swapped.weight_fwd.t(), act_scale, swapped.scale_fwd)),
            "bf16_forward": _time(lambda: F.linear(rows, linear.weight)),
            "fp8_forward": _time(lambda: swapped(act)),
            "cotangent_quantize": _time(lambda: quantize_rows(flat_grad)),
            "cotangent_copy": _time(lambda: strided_grad.contiguous()),
            "dx_matmul": _time(lambda: _scaled_mm(quantized_grad, transposed.t(), grad_scale, swapped.scale_dx)),
            "bf16_dx": _time(lambda: flat_grad @ linear.weight),
            "bf16_step": _time(lambda: torch.autograd.grad(linear(bf16_act), bf16_act, flat_grad)),
            "fp8_step": _time(lambda: torch.autograd.grad(swapped(fp8_act), fp8_act, flat_grad)),
        }
        prefix = f"{TOKENS}x{in_features}x{out_features}"
        for name, value in times.items():
            metrics[f"{prefix}_{name}_ms"] = value
        step_rate = times["bf16_step"] / times["fp8_step"]
        metrics[f"{prefix}_step_rate"] = step_rate
        log(
            f"  {prefix}: forward quantize {times['quantize']:.3f} ms + matmul {times['scaled_mm']:.3f} ms, bf16 "
            f"F.linear {times['bf16_forward']:.3f} ms; backward transpose {times['transpose']:.3f} ms + quantize "
            f"{times['cotangent_quantize']:.3f} ms + dx matmul {times['dx_matmul']:.3f} ms, bf16 dx "
            f"{times['bf16_dx']:.3f} ms, a strided cotangent's copy {times['cotangent_copy']:.3f} ms; forward "
            f"{times['bf16_forward']:.3f}/{times['fp8_forward']:.3f} ms, forward+input gradient "
            f"{times['bf16_step']:.3f}/{times['fp8_step']:.3f} ms = {step_rate:.2f}x"
        )
        if in_features == GLIMMER_HIDDEN and step_rate < STEP_RATE_GATE:
            gated.append(f"{prefix} at {step_rate:.2f}x")

    assert not gated, (
        f"e4m3 is under the {STEP_RATE_GATE}x gate on a forward plus input gradient at {'; '.join(gated)}; the split "
        f"above names the piece that cost it"
    )


@gpu_test_main(exact_world_size=1, prefix="fp8_frozen_linear", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    record_check(checks, "rowwise_scales", check_rowwise_scales)
    record_check(checks, "quantize_bitwise", check_quantize_bitwise)
    record_check(checks, "transpose_bitwise", check_transpose_bitwise)
    record_check(checks, "glimmer_forward", check_glimmer_forward)
    record_check(checks, "glimmer_input_gradient", check_glimmer_input_gradient)
    record_check(checks, "memory", check_memory)
    record_check(checks, "speed", lambda: check_speed(metrics))
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
