"""Offline GRPO's checkpointing plan: which decoder layers keep their activations, from the training split's worst
micro-batch and one probe forward. A layer left plain replays nothing in the backward, and the objective and the
gradients are the same either way, so the plan runs before the first step's row graphs are captured."""

import logging
from collections.abc import Sequence

from halo.env import env_flag
from halo.models.gradient_checkpointing_plan import (
    candidate_policies,
    checkpointed_layer_count,
    plan_layers,
)

logger = logging.getLogger(__name__)

# Headroom on the predicted peak: the split's widest rows bound a micro-batch only while the sampler deals them alike.
SAFETY = 1.25
# Tokens the probe forwards; the prediction scales from here to the worst micro-batch's.
PROBE_TOKEN_CAP = 2048
# Two fp32 moments per trainable parameter, the largest optimizer state a run of ours is estimated at.
OPTIMIZER_STATE_BYTES_PER_PARAMETER = 8


def worst_microbatch_tokens(
    row_lengths: Sequence[int], batch_size: int, bucket: int | None, *, padded: bool = False
) -> int:
    """The tokens one training micro-batch carries at its widest: the ``batch_size`` longest joined rows of the split,
    each padded up to ``bucket`` where the one-row step replays a graph captured at that length. ``padded`` prices a
    forward that keeps its padding, every row of the batch taking the longest one's width."""
    longest = sorted(row_lengths, reverse=True)[:batch_size]
    if padded and longest:
        longest = longest[:1] * batch_size
    if bucket is not None:
        longest = [-(-length // bucket) * bucket for length in longest]
    return sum(longest)


def _predicted_peak(
    num_layers: int,
    worst_tokens: int,
    activation_bytes_per_token: float,
    static_bytes: int,
    every_n_layers: int,
) -> int:
    """Bytes the run holds at its peak under a policy: the probe's per-token activations for the layers left plain,
    scaled by ``SAFETY``, over the static set."""
    plain = num_layers - checkpointed_layer_count(num_layers, every_n_layers)
    return int(static_bytes + worst_tokens * activation_bytes_per_token * plain / num_layers * SAFETY)


def resolve_offline_policy(
    num_layers: int, worst_tokens: int, activation_bytes_per_token: float, static_bytes: int, budget_bytes: int
) -> tuple[int, int]:
    """The least-recompute policy whose predicted peak fits ``budget_bytes``, with that peak: every layer checkpointed
    is the fallback, as it is the run this one may not outgrow."""
    if num_layers < 1:
        raise ValueError(f"An offline checkpointing plan needs a decoder layer to price, got {num_layers} layers.")
    policies = candidate_policies(num_layers)
    for every_n_layers in policies:
        predicted = _predicted_peak(num_layers, worst_tokens, activation_bytes_per_token, static_bytes, every_n_layers)
        if predicted <= budget_bytes or every_n_layers == policies[-1]:
            return every_n_layers, predicted
    raise AssertionError("unreachable: full checkpointing is always a candidate")


def checkpoint_plan_refusal(args, model, parallelism_config, *, world_size: int, cuda_available: bool) -> str | None:
    """Why this run keeps its configured checkpointing, or ``None`` when the plan can price its own step: one CUDA
    process whose rows all reach this rank's allocator, over a text decoder that takes a per-layer flag."""
    if not args.gradient_checkpointing:
        return "gradient_checkpointing is off: no layer recomputes to relax"
    if not env_flag("HALO_OFFLINE_GC_PLAN", True):
        return "HALO_OFFLINE_GC_PLAN=0"
    if not cuda_available:
        return "the plan reads CUDA allocator memory"
    if world_size != 1:
        return "a multi-rank job's rows are not one rank's to price"
    if parallelism_config.is_pp_mode:
        return "pipeline parallelism holds one activation set per in-flight microbatch"
    if parallelism_config.is_cp_mode:
        return "context parallelism shards each row across the ranks"
    if parallelism_config.is_tp_mode or parallelism_config.is_expert_tp_mode:
        return "tensor parallelism shards the layers this plan prices"
    if parallelism_config.ep_group_size > 1:
        return "expert parallelism holds dispatch buffers this rank's reading does not price"
    if "every_n_layers" in (args.gradient_checkpointing_kwargs or {}):
        return "gradient_checkpointing_kwargs sets every_n_layers: an explicit policy is never overridden"
    if not plan_layers(model):
        return "the text decoder layers are not GradientCheckpointingLayer, so no per-layer policy applies"
    return None
