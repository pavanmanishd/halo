"""The gradient-checkpointing plan: which text decoder layers a run checkpoints, chosen from one fully checkpointed
step. A policy is a count of layers left out of a checkpoint, placed on transformers' every-n-th grid or exactly under
the top of the stack. Policies replay the same forward, so losses and gradients match full checkpointing on
deterministic kernels."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 2
# A record written before the plan counted its layers: one policy of the every-n-th grid, in ``every_n_layers``.
LEGACY_RUN_PLAN_VERSION = 1
CHECKPOINTING_OFF = 0
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed.
DENSE_BUDGET_FRACTION = 0.85
EP_BUDGET_FRACTION = 0.75
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off (with gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)


@dataclass(frozen=True)
class StepMemory:
    """Bytes. ``head_phase_peak`` is the peak before the first backward recompute, ``backward_peak`` before the
    optimizer step; ``layer_recompute_bytes`` is what one layer's recompute leaves allocated (its uncheckpointed saved
    set) and ``non_torch_bytes`` the memory outside the allocator (CUDA context, DeepEP and NCCL buffers)."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    layer_recompute_bytes: int
    layer_input_bytes: int
    reserved_peak: int
    non_torch_bytes: int


@dataclass(frozen=True)
class PlanContext:
    """The rank-uniform facts the refusal rules read, and the fingerprint a recorded plan is valid for."""

    num_layers: int
    gradient_checkpointing: bool
    every_n_layers_configured: bool
    offload: bool
    pp_size: int
    torch_compile: bool
    trains_on_generated_rollouts: bool
    auto_find_batch_size: bool
    packed_rows: bool
    fixed_length_rows: bool
    multimodal_rows: bool
    ep_group_size: int
    looped_layers: bool
    fingerprint: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GradientCheckpointingPlan:
    """``unchecked_layers`` is how many text decoder layers this run leaves out of a checkpoint, the one number the
    next run's floor reads; ``every_n_layers`` is the grid that placed them, or None for the exact placement under the
    top of the stack."""

    unchecked_layers: int
    fingerprint: dict[str, Any]
    every_n_layers: int | None = None
    finished: bool = False
    version: int = RUN_PLAN_VERSION


def refusal_reasons(ctx: PlanContext) -> list[str]:
    reasons = []
    if not ctx.gradient_checkpointing:
        reasons.append("gradient_checkpointing is off: there is no recompute to relax")
    if ctx.num_layers == 0:
        reasons.append(
            "the text decoder layers are not GradientCheckpointingLayer (the model checkpoints at the model level), "
            "so no per-layer policy applies"
        )
    if ctx.every_n_layers_configured:
        reasons.append("gradient_checkpointing_kwargs sets every_n_layers: an explicit policy is never overridden")
    if ctx.offload:
        reasons.append("activation offload holds the checkpoints on the host, so device readings do not price them")
    if ctx.pp_size > 1:
        reasons.append(
            "pipeline parallelism: a stage holds one activation set per in-flight microbatch, so one step's "
            "reading prices no schedule position, and the stage builder owns its checkpointing"
        )
    if ctx.torch_compile:
        reasons.append("torch_compile: flipping a layer's checkpointing retraces its graph on every rank")
    if ctx.trains_on_generated_rollouts:
        reasons.append(
            "the trainer re-enables checkpointing around each generation (TRL), which resets every layer's flag"
        )
    if ctx.auto_find_batch_size:
        reasons.append(
            "auto_find_batch_size answers an OOM by halving the batch mid-run, under a plan measured for the full one"
        )
    if not ctx.packed_rows and not ctx.fixed_length_rows:
        reasons.append(
            "the collator does not pack the rows and they do not all hold one token count, so micro-batches vary in "
            "size and the measured step need not be the largest (SFT packs them under packing: true or from a corpus "
            "pre-processed packed, and a corpus whose rows all hold one length needs no packing)"
        )
    if ctx.multimodal_rows:
        reasons.append("multimodal rows: vision activations do not scale with the measured text shape")
    if ctx.looped_layers:
        reasons.append(
            "the model loops some of its layers (Inkling-2-Mini): an unchecked looped layer keeps one activation set "
            "per pass, where the plan prices one per layer"
        )
    return reasons


def refusal_message(reasons: list[str]) -> str:
    """One refusal line naming every reason and the way out of all of them."""
    return (
        f"gradient_checkpointing_plan is refused for this run: {'; '.join(reasons)}. {PLAN_OFF_REMEDY}, "
        "or change what a reason names."
    )


def reject_unplannable_run(ctx: PlanContext) -> None:
    reasons = refusal_reasons(ctx)
    if reasons:
        raise ValueError(refusal_message(reasons))


def checkpointed_layer_count(num_layers: int, every_n_layers: int) -> int:
    """Under transformers' ``index % k == 0`` rule; 0 for off."""
    if every_n_layers == CHECKPOINTING_OFF:
        return 0
    return -(-num_layers // every_n_layers)


def unchecked_layer_count(num_layers: int, every_n_layers: int) -> int:
    """How many of ``num_layers`` that rule leaves out of a checkpoint."""
    return num_layers - checkpointed_layer_count(num_layers, every_n_layers)


def predict_peak(step: StepMemory, num_layers: int, unchecked_layers: int) -> int:
    """A layer left out of a checkpoint holds its whole saved set through the forward and the backward in place of its
    input, and with none checkpointed the backward loses its recompute; the optimizer phase, after the activations are
    freed, is the same under every policy."""
    extra = unchecked_layers * (step.layer_recompute_bytes - step.layer_input_bytes)
    head_phase = step.head_phase_peak + extra
    backward = step.backward_peak + extra - (step.layer_recompute_bytes if unchecked_layers == num_layers else 0)
    return max(head_phase, backward, step.peak)


def candidate_policies(num_layers: int) -> list[int]:
    """From least to most recompute. Every step checkpoints more layers than the last, so a restart whose floor rises
    one step (:func:`recompute_floor_layers`) always moves activations into recompute."""
    policies, checkpointed = [CHECKPOINTING_OFF], 0
    for k in (8, 4, 3, 2):
        count = checkpointed_layer_count(num_layers, k)
        if k <= num_layers and count > checkpointed:
            policies.append(k)
            checkpointed = count
    return [*policies, 1]


def plan_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """The budget fraction net of the memory outside the allocator, scaled by the measured allocated-to-reserved ratio,
    since the device holds what the allocator reserves, fragmentation included."""
    fraction = EP_BUDGET_FRACTION if ep_group_size > 1 else DENSE_BUDGET_FRACTION
    device_share = int(total_device_bytes * fraction) - step.non_torch_bytes
    return device_share * step.peak // max(step.reserved_peak, step.peak)


def resolve_policy(
    step: StepMemory, num_layers: int, budget_bytes: int, min_checkpointed_layers: int = 0
) -> tuple[int, int]:
    """The least-recompute every-n-th policy that keeps at least ``min_checkpointed_layers`` layers in a checkpoint and
    whose predicted peak fits, with that prediction."""
    for every_n in candidate_policies(num_layers):
        checkpointed = checkpointed_layer_count(num_layers, every_n)
        if checkpointed < min_checkpointed_layers:
            continue
        predicted = predict_peak(step, num_layers, num_layers - checkpointed)
        if predicted <= budget_bytes or every_n == 1:
            return every_n, predicted
    raise AssertionError("unreachable: full checkpointing is always a candidate")


def resolve_unchecked_layers(
    step: StepMemory, num_layers: int, budget_bytes: int, min_checkpointed_layers: int = 0
) -> tuple[int, int]:
    """The most layers the budget leaves out of a checkpoint, from ``num_layers - min_checkpointed_layers`` down, with
    that prediction. Scanned rather than bisected: leaving the last layer unchecked drops the backward's recompute, so
    the prediction can step down where the count steps up."""
    predicted = predict_peak(step, num_layers, 0)
    for unchecked in range(num_layers - min_checkpointed_layers, 0, -1):
        candidate = predict_peak(step, num_layers, unchecked)
        if candidate <= budget_bytes:
            return unchecked, candidate
    return 0, predicted


def fingerprint_mismatches(saved: dict[str, Any], live: dict[str, Any]) -> list[str]:
    return [
        f"{key}: saved={saved.get(key, '<absent>')!r} live={live.get(key, '<absent>')!r}"
        for key in sorted(set(saved) | set(live))
        if saved.get(key) != live.get(key)
    ]


def recompute_floor_layers(
    record: GradientCheckpointingPlan | None, fingerprint: dict[str, Any], num_layers: int
) -> int:
    """The fewest text decoder layers a plan must keep in a checkpoint: one more than a plan the previous run ended
    before finishing on (an OOM, a crash or a preemption), so a plan never replays into the same OOM. 0 without a
    record for these inputs or a finished run."""
    if record is None or record.finished or fingerprint_mismatches(record.fingerprint, fingerprint):
        return 0
    if not 0 <= record.unchecked_layers <= num_layers:
        raise ValueError(
            f"The checkpointing plan record leaves {record.unchecked_layers} of {num_layers} text decoder layers out "
            "of a checkpoint, which no plan of these layers does."
        )
    return min(num_layers - record.unchecked_layers + 1, num_layers)


def plan_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    """The text decoder list, or none when its layers are not all ``GradientCheckpointingLayer``. A multimodal
    checkpoint's vision blocks keep their flags, as a text run never calls them."""
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    return layers if all(isinstance(layer, GradientCheckpointingLayer) for layer in layers) else []


def _require_plan_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    return layers


def _set_checkpointed_layers(layers: list[GradientCheckpointingLayer], is_checkpointed: Callable[[int], bool]) -> int:
    """Only the flags move, as ``gradient_checkpointing_disable``/``enable`` would replace the installed scoped
    checkpoint function. Returns the count checkpointed."""
    for index, layer in enumerate(layers):
        layer.gradient_checkpointing = is_checkpointed(index)
    return sum(layer.gradient_checkpointing for layer in layers)


def apply_checkpointing_policy(model: torch.nn.Module, every_n_layers: int) -> int:
    """The every-n-th placement. Returns the count checkpointed."""
    return _set_checkpointed_layers(
        _require_plan_layers(model),
        lambda index: every_n_layers != CHECKPOINTING_OFF and index % every_n_layers == 0,
    )


def apply_unchecked_layer_policy(model: torch.nn.Module, unchecked_layers: int) -> int:
    """Leave the top ``unchecked_layers`` of the stack out of a checkpoint, whose whole saved set the backward frees
    first. Returns the count checkpointed."""
    layers = _require_plan_layers(model)
    checkpointed = len(layers) - unchecked_layers
    return _set_checkpointed_layers(layers, lambda index: index < checkpointed)
