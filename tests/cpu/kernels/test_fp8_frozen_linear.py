"""The FP8 frozen base: only an adapter's frozen linear is swapped, only where a micro-batch carries the tokens the
swap pays for, the one copy it holds takes half the weight's bytes and the input gradient's orientation is transposed
out of it in the backward pass, and on the CPU emulation of the scaled matmul its output and input gradient stay within
5% of bf16's while the weight takes no gradient."""

import logging
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, inject_adapter_in_model

from halo.kernels.lowp import frozen_linear, row_quant_triton, weight_transpose_triton
from halo.kernels.lowp.frozen_linear import (
    FP8_FROZEN_BASE_ENV,
    FP8_MIN_TOKENS_ENV,
    FrozenBaseFP8Linear,
    swap_frozen_base_linears,
)

# Relative Frobenius error an e4m3 weight and activation scale leaves against a bf16 GEMM on a Gaussian layer, measured
# at 3.6-3.9% over these shapes and magnitudes.
TOLERANCE = 0.05
# Rounding is uncorrelated, so the direction of a GEMM's output survives it far better than its magnitude.
MIN_COSINE = 0.999


class _Tiny(nn.Module):
    """A wide frozen projection, a narrow one, and a head no adapter reaches."""

    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(640, 640, bias=True, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(640, 256, bias=False, dtype=torch.bfloat16)
        self.lm_head = nn.Linear(640, 704, bias=False, dtype=torch.bfloat16)


class _Square(nn.Module):
    """A wide projection and a narrower one, both under an adapter, for the load-time warm-up's shapes."""

    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(640, 640, bias=False, dtype=torch.bfloat16)
        self.head = nn.Linear(640, 512, bias=False, dtype=torch.bfloat16)


class _Untileable(nn.Module):
    """A 600-wide projection: ``_scaled_mm`` tiles its operands by 16."""

    def __init__(self) -> None:
        super().__init__()
        self.odd = nn.Linear(600, 600, bias=False, dtype=torch.bfloat16)


def _adapted(model: nn.Module | None = None, **config) -> nn.Module:
    return inject_adapter_in_model(LoraConfig(r=4, init_lora_weights=False, **config), model or _Tiny())


def _random_linear(in_features: int, out_features: int, seed: int = 0, *, bias: bool = True) -> nn.Linear:
    """A frozen bf16 layer whose output channels differ in magnitude, as a checkpoint's do."""
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(out_features, in_features, dtype=torch.bfloat16, generator=generator)
    weight *= torch.exp(torch.linspace(-2.3, 0.0, out_features, dtype=torch.bfloat16))[:, None]
    linear = nn.Linear(in_features, out_features, bias=bias, dtype=torch.bfloat16)
    with torch.no_grad():
        linear.weight.copy_(weight)
    linear.requires_grad_(False)
    return linear


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def _cosine(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return F.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0).item()


def test_the_flag_off_leaves_every_layer_untouched(monkeypatch):
    monkeypatch.delenv(FP8_FROZEN_BASE_ENV, raising=False)
    model = _adapted(target_modules=["q_proj"])
    before = model.q_proj.base_layer

    assert swap_frozen_base_linears(model) == 0
    assert model.q_proj.base_layer is before
    assert isinstance(model.q_proj.base_layer, nn.Linear)


def test_only_the_adapters_frozen_base_is_swapped(monkeypatch):
    monkeypatch.setenv(FP8_FROZEN_BASE_ENV, "1")
    model = _adapted(target_modules=["q_proj", "k_proj"])

    assert swap_frozen_base_linears(model) == 1
    assert isinstance(model.q_proj.base_layer, FrozenBaseFP8Linear)
    assert isinstance(model.k_proj.base_layer, nn.Linear)
    assert model.lm_head.weight.dtype is torch.bfloat16


def test_the_one_copy_takes_half_the_weight_s_bytes(monkeypatch):
    """The other orientation is built in the backward pass instead of held, which is the whole of what a relaxed
    checkpointing plan has to spend."""
    monkeypatch.setenv(FP8_FROZEN_BASE_ENV, "1")
    model = _adapted(target_modules=["q_proj"])
    bf16_bytes = model.q_proj.base_layer.weight.numel() * 2

    swap_frozen_base_linears(model)
    base = model.q_proj.base_layer
    assert base.weight_fwd.numel() * base.weight_fwd.element_size() == bf16_bytes // 2
    assert "weight_dx" not in dict(base.named_buffers())
    assert not [name for name, _ in base.named_parameters() if name == "weight"]


def test_the_backward_s_transpose_is_compiled_before_the_weights_are_quantized(monkeypatch):
    """A binary compiled at the first training step stalls every peer at the next collective, so each swapped shape is
    launched once at load, in the orientation the backward asks for, before any layer is quantized."""
    monkeypatch.setenv(FP8_FROZEN_BASE_ENV, "1")
    model = _adapted(target_modules=["q_proj", "head"], model=_Square())
    order: list[tuple] = []

    class _Recorded(FrozenBaseFP8Linear):
        def __init__(self, linear: nn.Linear):
            order.append(("swap",))
            super().__init__(linear)

    monkeypatch.setattr(
        frozen_linear, "warm_transpose_quant", lambda out, inp, device: order.append(("warm", out, inp))
    )
    monkeypatch.setattr(frozen_linear, "FrozenBaseFP8Linear", _Recorded)

    assert swap_frozen_base_linears(model) == 2

    assert order == [("warm", 640, 640), ("warm", 512, 640), ("swap",), ("swap",)], order


def test_a_second_call_swaps_nothing(monkeypatch):
    monkeypatch.setenv(FP8_FROZEN_BASE_ENV, "1")
    model = _adapted(target_modules=["q_proj"])

    assert swap_frozen_base_linears(model) == 1
    assert swap_frozen_base_linears(model) == 0


def test_a_trainable_base_is_refused():
    linear = _random_linear(640, 640)
    linear.weight.requires_grad_(True)

    with pytest.raises(ValueError, match="frozen base layer"):
        FrozenBaseFP8Linear(linear)


def test_a_base_that_is_not_bf16_is_refused():
    linear = _random_linear(640, 640).to(torch.float32)

    with pytest.raises(ValueError, match="bf16"):
        FrozenBaseFP8Linear(linear)


def test_a_layer_the_kernel_cannot_tile_stays_in_bf16(monkeypatch):
    monkeypatch.setenv(FP8_FROZEN_BASE_ENV, "1")
    model = _adapted(target_modules=["odd"], model=_Untileable())

    assert swap_frozen_base_linears(model) == 0
    assert isinstance(model.odd.base_layer, nn.Linear)


def test_a_layer_too_narrow_to_pay_for_its_activation_cast_stays_in_bf16(monkeypatch):
    monkeypatch.setenv(FP8_FROZEN_BASE_ENV, "1")
    model = _adapted(target_modules=["k_proj"])

    assert swap_frozen_base_linears(model) == 0
    assert isinstance(model.k_proj.base_layer, nn.Linear)


def test_a_dora_layer_is_refused(monkeypatch):
    monkeypatch.setenv(FP8_FROZEN_BASE_ENV, "1")
    model = _adapted(target_modules=["q_proj"], use_dora=True)

    with pytest.raises(ValueError, match="DoRA"):
        swap_frozen_base_linears(model)


def test_a_model_without_an_adapter_says_so(monkeypatch, caplog):
    monkeypatch.setenv(FP8_FROZEN_BASE_ENV, "1")

    with caplog.at_level(logging.WARNING, logger="halo.kernels.lowp.frozen_linear"):
        assert swap_frozen_base_linears(_Tiny()) == 0

    assert FP8_FROZEN_BASE_ENV in caplog.text


@pytest.mark.parametrize(("rows", "in_features", "out_features"), [(8, 1024, 512), (32, 256, 1024), (64, 640, 640)])
def test_the_forward_matches_bf16_within_tolerance(rows, in_features, out_features):
    linear = _random_linear(in_features, out_features, seed=rows)
    act = torch.randn(rows, in_features, dtype=torch.bfloat16)
    expected = linear(act)

    actual = FrozenBaseFP8Linear(linear)(act)

    assert actual.dtype is torch.bfloat16
    assert _relative_error(actual, expected) <= TOLERANCE
    assert _cosine(actual, expected) >= MIN_COSINE


@pytest.mark.parametrize(("rows", "in_features", "out_features"), [(8, 1024, 512), (32, 256, 1024), (64, 640, 640)])
def test_the_input_gradient_matches_bf16_within_tolerance(rows, in_features, out_features):
    linear = _random_linear(in_features, out_features, seed=rows)
    act = torch.randn(rows, in_features, dtype=torch.bfloat16, requires_grad=True)
    grad_output = torch.randn(rows, out_features, dtype=torch.bfloat16)
    (expected,) = torch.autograd.grad(linear(act), act, grad_output)
    swapped_act = act.detach().clone().requires_grad_(True)

    (actual,) = torch.autograd.grad(FrozenBaseFP8Linear(linear)(swapped_act), swapped_act, grad_output)

    assert _relative_error(actual, expected) <= TOLERANCE
    assert _cosine(actual, expected) >= MIN_COSINE


def _recording_matmul(monkeypatch) -> list[tuple[int, tuple[int, ...]]]:
    """Every call the module makes to its matmul, as ``(mat1 rank, scale1 shape)``; the real one still runs."""
    calls = []
    real = frozen_linear._scaled_mm

    def recording(mat1, mat2, scale1, scale2):
        calls.append((mat1.dim(), tuple(scale1.shape)))
        return real(mat1, mat2, scale1, scale2)

    monkeypatch.setattr(frozen_linear, "_scaled_mm", recording)
    return calls


def test_a_batched_input_is_scaled_per_token_row(monkeypatch):
    """A model hands a projection ``[batch, seq, hidden]``: the matmul reads 2-D only, and a scale taken across the
    sequence axis would both miss its own operand's shape on CUDA and quantize the wrong rows."""
    linear = _random_linear(1024, 512)
    swapped = FrozenBaseFP8Linear(linear)
    calls = _recording_matmul(monkeypatch)
    act = torch.randn(2, 8, 1024, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(7))

    actual = swapped(act)

    assert actual.shape == linear(act).shape == (2, 8, 512)
    assert calls == [(2, (16, 1))], f"the matmul saw {calls}"
    assert _relative_error(actual, linear(act)) <= TOLERANCE


def test_a_batched_input_gradient_comes_back_in_the_input_shape(monkeypatch):
    linear = _random_linear(1024, 512)
    swapped = FrozenBaseFP8Linear(linear)
    calls = _recording_matmul(monkeypatch)
    act = torch.randn(2, 8, 1024, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(8), requires_grad=True)
    grad_output = torch.randn(2, 8, 512, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(9))
    (expected,) = torch.autograd.grad(linear(act), act, grad_output)
    swapped_act = act.detach().clone().requires_grad_(True)

    (actual,) = torch.autograd.grad(swapped(swapped_act), swapped_act, grad_output)

    assert actual.shape == expected.shape == (2, 8, 1024)
    assert calls == [(2, (16, 1)), (2, (16, 1))], f"the two matmuls saw {calls}"
    assert _relative_error(actual, expected) <= TOLERANCE


def test_a_second_call_says_nothing_when_the_model_already_holds_the_copies(monkeypatch, caplog):
    monkeypatch.setenv(FP8_FROZEN_BASE_ENV, "1")
    model = _adapted(target_modules=["q_proj"])
    assert swap_frozen_base_linears(model) == 1

    with caplog.at_level(logging.WARNING, logger="halo.kernels.lowp.frozen_linear"):
        assert swap_frozen_base_linears(model) == 0

    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


def _run_config(**fields) -> SimpleNamespace:
    """A run's arguments, as far as the swap reads them: its sequence length, its per-device micro-batch, and the token
    budget a ``batch: max`` point is capped at."""
    return SimpleNamespace(**fields)


def _info_lines(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno == logging.INFO]


def test_a_micro_batch_under_the_floor_is_left_in_bf16_and_says_so(monkeypatch, caplog):
    """The quantizer is a flat pass over the activation while the GEMM's gain grows with the rows, so a 1,024-token
    micro-batch was measured slower with the swap than without: under ``HALO_FP8_MIN_TOKENS`` the base stays bf16, and
    one info line names the count and the knob."""
    monkeypatch.setenv(FP8_FROZEN_BASE_ENV, "1")
    model = _adapted(target_modules=["q_proj"])

    with caplog.at_level(logging.INFO, logger="halo.kernels.lowp.frozen_linear"):
        swapped = swap_frozen_base_linears(
            model, training_config=_run_config(max_length=1024, per_device_train_batch_size=1)
        )

    assert swapped == 0
    assert isinstance(model.q_proj.base_layer, nn.Linear)
    (line,) = [text for text in _info_lines(caplog) if "micro-batch" in text]
    assert "1024 tokens" in line and "HALO_FP8_MIN_TOKENS=2048" in line


def test_the_floor_itself_swaps(monkeypatch, caplog):
    """2,048 tokens is the boundary the measurement put the crossover at, and a micro-batch of exactly that swaps."""
    monkeypatch.setenv(FP8_FROZEN_BASE_ENV, "1")
    model = _adapted(target_modules=["q_proj"])

    with caplog.at_level(logging.INFO, logger="halo.kernels.lowp.frozen_linear"):
        swapped = swap_frozen_base_linears(
            model, training_config=_run_config(max_length=2048, per_device_train_batch_size=1)
        )

    assert swapped == 1
    assert isinstance(model.q_proj.base_layer, FrozenBaseFP8Linear)
    (line,) = [text for text in _info_lines(caplog) if "Quantized" in text]
    assert "2048 tokens" in line


def test_the_floor_is_an_env_knob(monkeypatch):
    """A run that measured its own crossover at a shorter row sets the floor down, and the same 1,024-token
    micro-batch then swaps."""
    monkeypatch.setenv(FP8_FROZEN_BASE_ENV, "1")
    monkeypatch.setenv(FP8_MIN_TOKENS_ENV, "1024")
    model = _adapted(target_modules=["q_proj"])

    assert (
        swap_frozen_base_linears(model, training_config=_run_config(max_length=1024, per_device_train_batch_size=1))
        == 1
    )
    assert isinstance(model.q_proj.base_layer, FrozenBaseFP8Linear)


def test_a_batch_stated_as_a_token_budget_is_judged_on_the_budget(monkeypatch):
    """A ``batch: max`` point states no row count — the kit caps the search at the row's ``max_batch_tokens`` — so the
    budget is the count the gate reads, and both sides of it follow."""
    monkeypatch.setenv(FP8_FROZEN_BASE_ENV, "1")
    budgeted = _run_config(per_device_train_batch_size="max", max_batch_tokens=1024)

    assert swap_frozen_base_linears(_adapted(target_modules=["q_proj"]), training_config=budgeted) == 0
    budgeted.max_batch_tokens = 4096
    assert swap_frozen_base_linears(_adapted(target_modules=["q_proj"]), training_config=budgeted) == 1


def test_a_config_that_states_no_sequence_length_is_not_judged(monkeypatch):
    """A caller with no length to multiply (a hand-built model, a policy on its own rows) keeps the swap: the flag is
    an explicit ask, and a count the config does not state is no evidence of a small micro-batch."""
    monkeypatch.setenv(FP8_FROZEN_BASE_ENV, "1")
    model = _adapted(target_modules=["q_proj"])

    assert swap_frozen_base_linears(model, training_config=_run_config(per_device_train_batch_size=1)) == 1
    assert swap_frozen_base_linears(_adapted(target_modules=["q_proj"])) == 1


def test_the_weight_takes_no_gradient():
    swapped = FrozenBaseFP8Linear(_random_linear(640, 640))
    act = torch.randn(8, 640, dtype=torch.bfloat16, requires_grad=True)

    swapped(act).sum().backward()

    assert act.grad is not None
    assert not [name for name, parameter in swapped.named_parameters() if parameter.grad is not None]


def test_a_frozen_bias_carries_no_gradient_and_a_trainable_one_does():
    linear = _random_linear(640, 640)
    linear.bias.requires_grad_(True)
    swapped = FrozenBaseFP8Linear(linear)

    swapped(torch.randn(8, 640, dtype=torch.bfloat16)).sum().backward()

    assert torch.equal(swapped.bias.grad, torch.full_like(swapped.bias.grad, 8.0))


@pytest.mark.parametrize("magnitude", [1.0, 1e-4, 1e-6, 1e-8])
def test_a_row_of_any_magnitude_keeps_its_own_scale(magnitude):
    """A row's scale comes from its own amax, so a token whose activations are 1e-8 of its neighbours' quantizes onto
    e4m3's full range instead of onto a floor. A floor on the amax would put every one of its elements below e4m3's
    smallest subnormal and zero the row."""
    linear = _random_linear(1024, 512, bias=False)
    act = torch.randn(8, 1024, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(10))
    act[0] *= magnitude
    expected = linear(act)

    actual = FrozenBaseFP8Linear(linear)(act)

    assert _relative_error(actual[0], expected[0]) <= TOLERANCE
    assert _cosine(actual[0], expected[0]) >= MIN_COSINE


@pytest.mark.parametrize("magnitude", [1.0, 1e-4, 1e-6, 1e-8])
def test_a_cotangent_of_any_magnitude_keeps_its_input_gradient(magnitude):
    """A mean-reduced loss hands the base a cotangent at 1e-4 to 1e-8: the input gradient has to survive that, and a
    floor on the amax at e4m3's own smallest normal would zero it outright."""
    linear = _random_linear(1024, 512)
    act = torch.randn(8, 1024, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(11), requires_grad=True)
    grad_output = torch.randn(8, 512, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(12))
    grad_output *= magnitude
    (expected,) = torch.autograd.grad(linear(act), act, grad_output)
    swapped_act = act.detach().clone().requires_grad_(True)

    (actual,) = torch.autograd.grad(FrozenBaseFP8Linear(linear)(swapped_act), swapped_act, grad_output)

    assert actual.abs().max() > 0, "the input gradient was zeroed"
    assert _relative_error(actual, expected) <= TOLERANCE
    assert _cosine(actual, expected) >= MIN_COSINE


def test_a_cpu_tensor_takes_the_eager_quantizer():
    tensor = torch.randn(3, 512, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(4))

    assert row_quant_triton.supports_row_quant(tensor) is False
    quantized, scale = row_quant_triton.quantize_rows(tensor)

    assert quantized.shape == tensor.shape and quantized.dtype is torch.float8_e4m3fn
    assert quantized.is_contiguous(), "the matmul reads a row-major operand"
    assert scale.shape == (3, 1) and scale.dtype is torch.float32


def test_the_fused_launcher_hands_the_kernel_rows_and_k(monkeypatch):
    """The launch a CUDA tensor gets, with the kernel stood in for by the eager form: the grid is one program per row,
    ``K`` is the row length, and the operand handed over is contiguous, which is what the kernel's addressing assumes."""
    launches = []
    quantize_eager = row_quant_triton.quantize_rows_eager

    class _Kernel:
        def __getitem__(self, grid):
            def launch(source, out, scale, *, K, BLOCK_K):
                launches.append({"grid": grid, "K": K, "BLOCK_K": BLOCK_K, "contiguous": source.is_contiguous()})
                eager, eager_scale = quantize_eager(source)
                out.copy_(eager)
                scale.copy_(eager_scale)

            return launch

    monkeypatch.setattr(row_quant_triton, "_row_quant_kernel", _Kernel())
    monkeypatch.setattr(row_quant_triton, "supports_row_quant", lambda t: t.dim() == 2)
    # A strided view, the shape a cotangent can arrive in: the kernel addresses a row as one contiguous run.
    strided = torch.randn(9, 1280, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(5))[:, ::2]
    assert not strided.is_contiguous()

    quantized, scale = row_quant_triton.quantize_rows(strided)

    expected, expected_scale = quantize_eager(strided)
    assert launches == [{"grid": (9,), "K": 640, "BLOCK_K": row_quant_triton.BLOCK_K, "contiguous": True}]
    assert torch.equal(quantized.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(scale, expected_scale)


def test_the_eager_quantizer_matches_its_written_out_arithmetic():
    """The arithmetic the kernel reproduces: amax per row, the scale as an fp32 multiply by the reciprocal of e4m3's
    largest magnitude (what torch's own `/ 448.0` is on CUDA), one reciprocal per row, and one multiply per element.
    Dividing by 448 instead puts the scale a ulp off the multiply by the reciprocal, which is the difference the GPU
    check sees; the e4m3 cast then absorbs it, so the bytes alone cannot tell the two forms apart."""
    tensor = torch.randn(4, 512, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(6))
    tensor[1] *= 1e-6
    tensor[3] = 0.0

    quantized, scale = row_quant_triton.quantize_rows_eager(tensor)

    amax = tensor.float().abs().amax(dim=1, keepdim=True).clamp_min(row_quant_triton.SCALE_FLOOR)
    written_out = amax * row_quant_triton.INV_E4M3_MAX
    assert torch.equal(scale, written_out)
    # The row's reciprocal the elements multiply by is one correctly rounded 1/x, the kernel's div_rn.
    assert torch.equal(written_out.reciprocal(), 1.0 / written_out)
    assert torch.equal(quantized, (tensor.float() * written_out.reciprocal()).to(torch.float8_e4m3fn))
    assert not torch.equal(written_out, amax / 448.0), (
        "a divide must not reproduce the multiply form, or this pins nothing"
    )


def test_a_channel_a_global_scale_would_flush_survives_the_row_scale():
    tensor = torch.randn(4, 512, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(3))
    tensor[1] *= 1e-6
    tensor[3] = 0.0

    quantized, scale = row_quant_triton.quantize_rows(tensor)

    assert _cosine(quantized[1].float() * scale[1], tensor[1]) > 0.99
    assert torch.count_nonzero(quantized[3].float()) == 0
    assert torch.isfinite(scale).all() and (scale > 0).all()
    global_scale = tensor.abs().amax() / 448.0
    assert torch.count_nonzero((tensor[1] / global_scale).to(torch.float8_e4m3fn).float()) == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_the_input_gradient_transposes_the_copy_the_forward_reads(monkeypatch):
    """One copy is held, in the forward's orientation. The backward hands the transposer that copy with its own scale
    and the input gradient's, and reads the orientation it returns."""
    linear = _random_linear(1024, 512)
    swapped = FrozenBaseFP8Linear(linear)
    calls = []
    real = frozen_linear.transpose_quant

    def recording(weight, src_scale, dst_scale):
        built = real(weight, src_scale, dst_scale)
        calls.append({"weight": (tuple(weight.shape), weight.dtype), "out": (tuple(built.shape), built.dtype)})
        return built

    monkeypatch.setattr(frozen_linear, "transpose_quant", recording)
    act = torch.randn(16, 1024, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(15), requires_grad=True)

    swapped(act).sum().backward()

    assert calls == [{"weight": ((512, 1024), torch.float8_e4m3fn), "out": ((1024, 512), torch.float8_e4m3fn)}], calls
    assert act.grad is not None and act.grad.abs().max() > 0


def test_the_transposed_operand_is_a_quantization_of_the_bound_weight():
    """The transpose rescales by a power of two, so the e4m3 bytes it writes are the bytes a quantization of the bound
    weight's transpose would have written, all but the elements the destination's subnormals cannot hold."""
    linear = _random_linear(768, 1024, seed=17)
    swapped = FrozenBaseFP8Linear(linear)
    direct, _ = weight_transpose_triton.quantize_weight_rows(linear.weight.t())

    built = frozen_linear.transpose_quant(swapped.weight_fwd, swapped.scale_fwd, swapped.scale_dx)

    same = (built.view(torch.uint8) == direct.view(torch.uint8)).float().mean().item()
    assert same >= 0.999, f"{1 - same:.3%} of the transposed bytes differ from quantizing the weight itself"
    dequantized = built.float() * swapped.scale_dx.t()
    held = (swapped.weight_fwd.float() * swapped.scale_fwd.t()).t()
    steps = ((dequantized - held) / swapped.scale_dx.t()).abs()
    assert steps.max() <= 1.0, f"a differing element is {steps.max():.2f} e4m3 steps from the copy it came from"
