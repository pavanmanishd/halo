"""A one-device dense load streamed by the weight planner, in place of ``from_pretrained``'s weight loop.

``from_pretrained`` sorts the checkpoint's keys, builds a conversion object per key and copies each tensor through a
pageable buffer, which on a 30B checkpoint is several seconds of work the load does not need. The planner already
materializes the same keys for the expert-, tensor- and pipeline-parallel loads
(:mod:`halo.model_loading.parallel.lazy_plan`), and its whole-checkpoint plan is the dense case: every tensor
replicated onto this rank's device. Reading through it divides the start-up by roughly two, and the plan's own gates
(coverage, shape, oversize) run either way.
"""

from __future__ import annotations

import logging
from collections import Counter

from transformers import PreTrainedModel

from halo.checkpoint.reading import has_whole_model_weight_file
from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import env_flag
from halo.model_loading.dtype import resolve_load_dtype
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.lazy_safetensors.materialization import WeightAction, WeightPlan, stranded_on_meta
from halo.model_loading.lazy_safetensors.meta_shell import instantiate_on_meta
from halo.model_loading.parallel.lazy_load import load_planned_weights
from halo.model_loading.parallel.lazy_plan import lazy_load_blocker, lazy_load_prologue
from halo.model_loading.parallel.model_source import ModelSource
from halo.runtime.ranks import get_global_rank, get_local_world_size, is_global_main_process

logger = logging.getLogger(__name__)

FAST_START_ENV = "HALO_FAST_START"

# What a load names besides these either converts the checkpoint's tensors or is a build argument of its own.
_LOAD_KWARGS = frozenset({"config", "dtype", "trust_remote_code", "attn_implementation", "revision"})
# ``instantiate_on_meta`` forwards these to the meta build; the rest of a load's arguments name a read.
_SHELL_KWARGS = ("revision", "attn_implementation")


def streamed_load_blocker(
    source: ModelSource,
    pc: ParallelismConfig,
    *,
    from_pretrained_kwargs: dict,
    preserve_checkpoint_precision: bool,
    wraps_experts: bool,
) -> str | None:
    """Why this load cannot be streamed, or ``None``. Every refusal falls back to ``from_pretrained``, so a checkpoint
    the planner cannot read costs the old path's seconds and nothing else."""
    if not env_flag(FAST_START_ENV):
        return f"{FAST_START_ENV} is not set"
    if source.random_init_seed is not None:
        return "a random init draws its weights instead of reading them"
    unexpected = sorted(set(from_pretrained_kwargs) - _LOAD_KWARGS)
    if unexpected:
        return f"the load passes {unexpected} to from_pretrained, which this path would drop"
    if preserve_checkpoint_precision:
        return "a resume reads a checkpoint at its own precision and keeps fp32 masters of it"
    if pc.fp32_non_ep_params:
        return "this run keeps fp32 masters beside the checkpoint's tensors"
    if wraps_experts:
        return "this run wraps the model's experts, which the load has to see before it materializes them"
    if get_local_world_size() > 1:
        return (
            "every rank of a node would read the whole checkpoint at once, which only the node-throttled "
            "from_pretrained load bounds"
        )
    if not has_whole_model_weight_file(source.local_dir, safetensors_only=True):
        return "the checkpoint is not a whole model in safetensors shards"
    return lazy_load_blocker(source.local_dir)


def _report(plans: list[WeightPlan], fused_keys: set[str]) -> None:
    counts = Counter(plan.action for plan in plans)
    logger.info(
        f"[Rank {get_global_rank()}] Streamed load: {counts[WeightAction.REPLICATE]} whole tensors, "
        f"{counts[WeightAction.IGNORE]} left out"
    )


def load_streamed_model(
    model_class,
    source: ModelSource,
    from_pretrained_kwargs: dict,
    *,
    load_phase: str = "Model load",
) -> PreTrainedModel:
    """COLLECTIVE: build the model on the meta device and stream the checkpoint onto this rank's device through the
    planner's whole-checkpoint plan, then run the repairs every load ends in. Raises rather than returning a shell with
    a tensor left on the meta device, which would train as garbage."""
    kwargs = dict(from_pretrained_kwargs)
    config = kwargs["config"]
    dtype = resolve_load_dtype(kwargs.get("dtype"), config)
    shell_kwargs = {key: kwargs[key] for key in _SHELL_KWARGS if key in kwargs}
    trust_remote_code = kwargs.get("trust_remote_code", True)
    rank = get_global_rank()
    if is_global_main_process():
        logger.info(f"{load_phase}: streaming {source.name} onto device from its safetensors shards")

    base = lazy_load_prologue(
        source.local_dir,
        config,
        None,
        dtype=dtype,
        meta_init_phase="streamed_load_meta_init",
        build_meta_shell=lambda _incomplete: instantiate_on_meta(
            source.name,
            model_class,
            config,
            dtype,
            trust_remote_code=trust_remote_code,
            **shell_kwargs,
        ),
    )
    load_planned_weights(
        base,
        base.plans,
        model_path=source.local_dir,
        ep_config=None,
        keep_fp32_params=False,
        preserve_checkpoint_precision=False,
        what=f"{load_phase} from {source.name}",
        label=f"{load_phase} (rank {rank})",
        report=_report,
    )
    # A tied head the checkpoint does not hold is still on the meta device until the tie rebinds it.
    finalize_loaded_model(base.model, weights_dir=source.local_dir)
    stranded = stranded_on_meta(base.model, f"{load_phase} from {source.name}")
    if stranded is not None:
        raise RuntimeError(
            f"{stranded} The streamed load leaves the tensor on the meta device, so training it would read garbage. "
            f"Unset {FAST_START_ENV} to load this checkpoint through from_pretrained."
        )
    return base.model
