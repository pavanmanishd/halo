"""A frozen LoRA base's dense linears on e4m3 weights: the forward and the input gradient through ``_scaled_mm``.

The weight is quantized once, into the orientation the forward reads, and the bf16 copy is dropped: a swapped layer
takes half the bytes it did. The input gradient's orientation — the transpose, which ``_scaled_mm`` will not read out
of the copy the forward holds — is rebuilt from it in the backward pass, exactly, because every weight scale is a power
of two (:mod:`~halo.kernels.lowp.weight_transpose_triton`). Every layer that is not an adapter's frozen base, and every
trainable parameter, stays in the run's dtype.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from peft.tuners.lora.layer import LoraLayer
from torch.autograd import Function

from halo.env import env_flag, env_int
from halo.kernels.lowp.row_quant_triton import quantize_rows, warm_row_quant
from halo.kernels.lowp.weight_transpose_triton import (
    quantize_weight_rows,
    transpose_quant,
    warm_transpose_quant,
    weight_column_scale,
)

logger = logging.getLogger(__name__)

FP8_FROZEN_BASE_ENV = "HALO_FP8_FROZEN_BASE"
FP8_MIN_TOKENS_ENV = "HALO_FP8_MIN_TOKENS"

# ``_scaled_mm`` reads its operands in 16-wide tiles and refuses an unaligned edge.
_TILE = 16
# Narrower than this, the GEMM is one long weight read with too little arithmetic to pay for casting the activation.
# Glimmer's k/v projections are 256 wide, its dense MLP and attention projections 6,656 or 19,968.
_MIN_CHANNELS = 512
# The token rows a micro-batch needs before the swap pays. Its two terms move in opposite directions: e4m3's GEMM runs
# about twice bf16's, while the per-row quantization is a flat pass over the activation, so at 1,024 tokens a step the
# quantizer costs more than the GEMM saves — measured on one H200 with the checkpointing plan stacked on top,
# 1,024x1 read 2.07x plan alone against 1.95x with the swap, and 4,096x1 read 1.38x against 1.49x. From 2,048 up the
# GEMM wins.
DEFAULT_MIN_TOKENS = 2048


def enabled() -> bool:
    return env_flag(FP8_FROZEN_BASE_ENV)


def min_tokens() -> int:
    """The micro-batch token count under which the swap is left off: ``HALO_FP8_MIN_TOKENS``, 2,048 by default."""
    return env_int(FP8_MIN_TOKENS_ENV, DEFAULT_MIN_TOKENS)


def tokens_per_micro_batch(training_config: object | None) -> int | None:
    """The token rows one micro-batch of this run carries: its sequence length times its per-device micro-batch, or,
    where the batch is stated as a budget instead of a row count (a ``batch: max`` point, which the kit caps at the
    row's ``max_batch_tokens``), that budget. ``None`` where the config states neither, a caller the gate cannot judge."""
    if training_config is None:
        return None
    length = getattr(training_config, "max_length", None)
    batch = getattr(training_config, "per_device_train_batch_size", None)
    if isinstance(length, int) and isinstance(batch, int):
        return length * batch
    budget = getattr(training_config, "max_batch_tokens", None)
    return budget if isinstance(budget, int) else None


def _scaled_mm(mat1: torch.Tensor, mat2: torch.Tensor, scale1: torch.Tensor, scale2: torch.Tensor) -> torch.Tensor:
    """e4m3 ``mat1 @ mat2`` times ``scale1`` per row of ``mat1`` and ``scale2`` per column of ``mat2``, rounded once to
    bf16. A CPU build has no scaled matmul, so it dequantizes and multiplies in fp32, which is the arithmetic a tensor
    core's fp32 accumulator runs."""
    if not mat1.is_cuda:
        return ((mat1.float() * scale1) @ (mat2.float() * scale2)).to(torch.bfloat16)
    # The kernel multiplies a row-major ``mat1`` by a column-major ``mat2`` and refuses any other pair, so a buffer or a
    # cotangent that arrived in the other order is copied here rather than raising mid-step.
    if mat1.stride(1) != 1:
        mat1 = mat1.contiguous()
    if mat2.stride(0) != 1:
        mat2 = mat2.t().contiguous().t()
    return torch._scaled_mm(mat1, mat2, scale_a=scale1, scale_b=scale2, out_dtype=torch.bfloat16)


class _FrozenBaseFP8LinearFn(Function):
    @staticmethod
    def forward(ctx, act, weight_fwd, scale_fwd, scale_dx, bias) -> torch.Tensor:
        ctx.save_for_backward(weight_fwd, scale_fwd, scale_dx)
        quantized, scale = quantize_rows(act)
        out = _scaled_mm(quantized, weight_fwd.t(), scale, scale_fwd)
        return out if bias is None else out + bias

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        weight_fwd, scale_fwd, scale_dx = ctx.saved_tensors
        weight_dx = transpose_quant(weight_fwd, scale_fwd, scale_dx)
        quantized, scale = quantize_rows(grad_output)
        grad_act = _scaled_mm(quantized, weight_dx.t(), scale, scale_dx)
        grad_bias = grad_output.sum(dim=0) if ctx.needs_input_grad[4] else None
        return grad_act, None, None, None, grad_bias


class FrozenBaseFP8Linear(nn.Module):
    """A frozen ``nn.Linear``'s weight as one e4m3 copy: ``weight_fwd`` is ``[N, K]`` with a power-of-two scale per
    output channel, which is the orientation the forward reads, and it takes half the bytes the bf16 weight did. The
    input gradient's orientation, ``[K, N]`` with a scale per input channel (``scale_dx``, held either way), is
    transposed out of it in the backward pass. Only the input's gradient comes back out, which is what a frozen base
    owes. A batched input's leading dimensions flatten into token rows for the GEMMs and come back on the way out."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        if linear.weight.requires_grad:
            raise ValueError(
                "FrozenBaseFP8Linear holds a weight it never quantizes again, so a trainable base would train "
                "against a gradient nothing computes. Quantize only a frozen base layer."
            )
        if linear.weight.dtype is not torch.bfloat16:
            raise ValueError(
                f"FrozenBaseFP8Linear returns bf16, which a {linear.weight.dtype} base's consumer would not expect; "
                f"the flag serves a bf16 run."
            )
        weight = linear.weight.detach()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        weight_fwd, scale_fwd = quantize_weight_rows(weight)
        scale_dx = weight_column_scale(weight)
        self.register_buffer("weight_fwd", weight_fwd)
        self.register_buffer("scale_fwd", scale_fwd.reshape(1, -1))
        self.register_buffer("scale_dx", scale_dx.reshape(1, -1))
        self.bias = None
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().clone(), requires_grad=linear.bias.requires_grad)

    def forward(self, act: torch.Tensor) -> torch.Tensor:
        rows = act.reshape(-1, self.in_features)
        out = _FrozenBaseFP8LinearFn.apply(rows, self.weight_fwd, self.scale_fwd, self.scale_dx, self.bias)
        return out.reshape(*act.shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.extra_repr()}, weight=e4m3)"


def _refusal(base: nn.Linear) -> str | None:
    """Why ``base`` cannot take the swap, or ``None`` where it can."""
    if base.weight.requires_grad:
        return "its weight trains"
    if base.weight.is_meta:
        return "its weight is unloaded"
    if getattr(base.weight, "device_mesh", None) is not None:
        return "a sharded weight has no single tensor to quantize"
    if base.in_features % _TILE or base.out_features % _TILE:
        return f"{base.in_features}x{base.out_features} is not a multiple of {_TILE}"
    if min(base.in_features, base.out_features) < _MIN_CHANNELS:
        return f"{base.in_features}x{base.out_features} is too narrow to pay for its activation cast"
    return None


def _reject_adapted_weight(module: LoraLayer, name: str) -> None:
    """DoRA rescales ``base_layer.weight`` by its magnitude vector, which a swapped base no longer holds."""
    magnitudes = getattr(module, "lora_magnitude_vector", None) or {}
    if any(vector is not None for vector in magnitudes.values()):
        raise ValueError(
            f"{name or '<model>'} is a DoRA layer, whose magnitude vector rescales the frozen base weight that "
            f"{FP8_FROZEN_BASE_ENV} replaces with an e4m3 copy. Run one or the other."
        )


def swap_frozen_base_linears(model: nn.Module, *, training_config: object | None = None) -> int:
    """Replace every frozen linear a PEFT adapter sits on with :class:`FrozenBaseFP8Linear`; returns how many. A linear
    outside an adapter — the head, an embedding, the vision tower, a norm — is not a base and is left alone, as is a
    layer whose geometry ``_scaled_mm`` cannot tile. Reads the flag at call time, so it is inert unless the run asks,
    and leaves the base alone under :func:`min_tokens` token rows a micro-batch, where the per-row quantization costs
    more than the GEMM saves. ``training_config`` is the run's own arguments, read for that count alone."""
    if not enabled():
        return 0
    floor, tokens = min_tokens(), tokens_per_micro_batch(training_config)
    if tokens is not None and tokens < floor:
        logger.info(
            "%s is set, but a micro-batch carries %d tokens, under %s=%d, where the per-row quantization costs more "
            "than the e4m3 GEMM saves: the frozen base stays in the run dtype. Lower %s to swap at this shape.",
            FP8_FROZEN_BASE_ENV,
            tokens,
            FP8_MIN_TOKENS_ENV,
            floor,
            FP8_MIN_TOKENS_ENV,
        )
        return 0
    set_aside: dict[str, int] = {}
    targets: list[tuple[str, nn.Module, nn.Linear]] = []
    swapped = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, LoraLayer):
            continue
        _reject_adapted_weight(module, name)
        base = module.base_layer
        if isinstance(base, FrozenBaseFP8Linear):
            swapped += 1
            continue
        if not isinstance(base, nn.Linear):
            continue
        reason = _refusal(base)
        if reason is None:
            targets.append((name, module, base))
        else:
            set_aside[reason] = set_aside.get(reason, 0) + 1
    if not targets:
        # Every trainer's path installs here once; a model that already holds the copies is a second entry point, not a
        # run the flag could not serve.
        if not swapped:
            logger.warning(
                "%s is set but no frozen linear under a PEFT adapter was quantized: %s.",
                FP8_FROZEN_BASE_ENV,
                ", ".join(f"{count} {reason}" for reason, count in sorted(set_aside.items()))
                or "the model holds no adapter on a plain nn.Linear",
            )
        return 0
    # Before the weights are quantized: the row lengths the step's activations take, then the shapes its backward
    # transposes. A binary compiled at the first training step stalls every peer at the next collective.
    device = targets[0][2].weight.device
    for size in sorted({size for _, _, base in targets for size in (base.in_features, base.out_features)}):
        warm_row_quant(size, torch.bfloat16, device)
    for _, _, base in targets:
        warm_transpose_quant(base.out_features, base.in_features, device)
    for _, module, base in targets:
        module.base_layer = FrozenBaseFP8Linear(base)
    logger.info(
        "Quantized %d frozen base linears to e4m3, one copy each, since %s; left in the run dtype: %s.",
        len(targets),
        f"a micro-batch carries {tokens} tokens, at or over {FP8_MIN_TOKENS_ENV}={floor}"
        if tokens is not None
        else f"the config states no micro-batch size to hold against {FP8_MIN_TOKENS_ENV}",
        ", ".join(f"{count} {reason}" for reason, count in sorted(set_aside.items())) or "none",
    )
    return len(targets)
