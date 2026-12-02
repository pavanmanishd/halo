"""Offline GRPO's packed training micro-batches: which runs flatten a micro-batch into one varlen call, the families and
backends that refuse it, and the mask a dense backend builds for one."""

import logging

from halo.data.collators.collator_rules import reject_multi_document_rows
from halo.models.attention.gpt_oss_sinks import has_live_attention_sinks
from halo.models.attention.selection import (
    DOCUMENT_ISOLATING_ATTN_IMPLEMENTATIONS,
    effective_attn_implementation,
)
from halo.runtime.ranks import is_global_main_process
from halo.trainers.grpo.logprob_scoring import rows_forward_densely

logger = logging.getLogger(__name__)

# The one setting that takes a run off the packed forward, shared by every refusal.
_ONE_ROW_REMEDY = (
    "set per_device_train_batch_size: 1 and raise gradient_accumulation_steps to keep the optimizer step's rows, "
    "which scores each row through its own forward"
)


def resolve_packed_train_rows(args, parallelism_config, model) -> bool:
    """Whether this run's training micro-batches flatten into one varlen call, decided once at construction. A one-row
    micro-batch has no padding to skip and CP and PP drive their own forwards, so neither packs. A family that cannot
    pack keeps the per-row forward it already takes where it forwards each row alone anyway, and raises where the
    padded rectangle is the only alternative."""
    if args.per_device_train_batch_size <= 1 or parallelism_config.is_cp_mode or parallelism_config.is_pp_mode:
        return False
    refusal = _train_row_refusal(model)
    if refusal is None:
        _warn_wide_dense_mask(model)
        return True
    if rows_forward_densely(model, args.per_device_train_batch_size):
        return False
    raise ValueError(refusal)


def _train_row_refusal(model) -> str | None:
    """Why a several-row micro-batch of ``model`` cannot be flattened, or ``None``. Reads the loaded model's resolved
    backend, so every rank reaches the same verdict."""
    config = model.config
    model_type = getattr(config, "model_type", None)
    attn_impl = effective_attn_implementation(config)
    try:
        reject_multi_document_rows(
            config,
            "packing",
            attn_impl=attn_impl,
            allow_cross_document_linear_attention=False,
            keeps_packed_rows=False,
            varlen_rows=True,
        )
    except ValueError as exc:
        return f"{exc} Offline GRPO packs every training micro-batch of several rows by default: {_ONE_ROW_REMEDY}."
    if has_live_attention_sinks(model) and attn_impl != "flash_attention_4":
        return (
            f"Offline GRPO's packed training micro-batch runs attn_implementation={attn_impl!r}, whose varlen call "
            f"carries no attention sinks, so model_type={model_type!r}'s live sinks would leave every score. Set "
            f"reset_sinks: true, use flash_attention_4, or {_ONE_ROW_REMEDY}."
        )
    return None


def _warn_wide_dense_mask(model) -> None:
    """A dense backend builds a packed row's causal mask from its ``position_ids``; the mask's side is the flattened
    micro-batch, so a long batch pays a wide mask instead of a kernel that consumes the boundaries."""
    attn_impl = effective_attn_implementation(model.config)
    if attn_impl in DOCUMENT_ISOLATING_ATTN_IMPLEMENTATIONS or not is_global_main_process():
        return
    logger.warning(
        "Packed training micro-batches on attn_implementation=%r: the backend builds each flattened row's causal "
        "mask from its position_ids, so the mask is as wide as the whole micro-batch, up to "
        "per_device_train_batch_size x max_length tokens. Keep the batch's rows short, or take a flash backend "
        "where model_type=%r has one.",
        attn_impl,
        getattr(model.config, "model_type", None),
    )
