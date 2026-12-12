"""Offline GRPO's packed multi-row training step, replayed from CUDA graphs with flat completion packing and pinned
host staging so each micro-batch pays only real completion tokens in the head and incurs zero D2H syncs."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import pyarrow.compute as pc
import torch
from torch import nn

from halo.env import env_flag
from halo.models.attention.backend_setup import packed_mask_without_host_read
from halo.models.gradient_checkpointing import model_consumes_rng
from halo.runtime.ranks import get_global_world_size
from halo.trainers.grpo.logprob_scoring import dense_row_spans
from halo.trainers.grpo.objective.offline_loss import LOSS_TYPES
from halo.trainers.grpo.offline.group_sampler import MultiGroupSampler
from halo.trainers.grpo.offline.step_graphs import CapturedStepGraphs, ReplayedStep
from halo.trainers.grpo.packed_forward import PackedRows
from halo.trainers.loop.dataloaders import resolve_data_seed

# Packed totals round up to this with room for a trailing padding segment; flat completion tokens round up separately.
PACKED_TOKEN_BUCKET = 512
PACKED_COMPLETION_BUCKET = 256
# Cap on the flat direct-head logits plane (4 bytes/logit for bf16 logits + saved log-softmax) before falling back to
# the vocab-chunked head sweep.
PACKED_DIRECT_HEAD_MAX_BYTES = 4 * 1024**3
_HOST_STAGING_SLOTS = 2


def packed_step_direct_head_enabled() -> bool:
    return env_flag("HALO_PACKED_STEP_DIRECT_HEAD", True)


@dataclass(frozen=True)
class PackedBucket:
    """A captured layout: real packed tokens padded to ``tokens`` (including a trailing padding segment), and the flat
    completion token capacity ``comp_tokens`` passed to the output head."""

    tokens: int
    comp_tokens: int

    def __repr__(self) -> str:
        return f"{self.tokens}x{self.comp_tokens}"


@dataclass
class _PackedHostSlot:
    """One pinned host staging buffer in a bucket's ring, synced by its DMA event before reuse."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    segments: torch.Tensor
    seq_idx: torch.Tensor | None
    hidden_index: torch.Tensor
    targets: torch.Tensor
    token_advantages: torch.Tensor
    token_weights: torch.Tensor
    token_mask: torch.Tensor
    token_row: torch.Tensor
    advantages: torch.Tensor
    ready_event: torch.cuda.Event | None
    in_flight: bool = False


@dataclass
class PackedStepInputs:
    """A captured packed step's static inputs: flattened varlen layout, flat completion gather indices and per-token
    loss weights/advantages/masks, plus a 2-slot pinned host ring for race-free async H2D copies."""

    rows: PackedRows
    targets: torch.Tensor
    token_advantages: torch.Tensor
    token_weights: torch.Tensor
    token_mask: torch.Tensor
    token_row: torch.Tensor
    advantages: torch.Tensor
    normalizer: torch.Tensor
    min_log_prob: torch.Tensor | None
    _staging: tuple[_PackedHostSlot, ...] = field(default=(), repr=False)
    _arange: torch.Tensor | None = field(default=None, repr=False)
    _slot_cursor: int = field(default=0, repr=False)


def resolve_packed_step_graphs(args, model: nn.Module, beta: float, packs_microbatches: bool) -> str | None:
    """Why this run keeps the eager packed step, or ``None`` when every packed micro-batch can be replayed from its
    bucket: a single process on CUDA, no accumulation window, no KL reference forward and no draw from the RNG."""
    if not packs_microbatches:
        return "the micro-batches do not pack"
    if not env_flag("HALO_PACKED_STEP_GRAPHS", True):
        return "HALO_PACKED_STEP_GRAPHS=0"
    if not torch.cuda.is_available() or get_global_world_size() != 1:
        return "the run is not a single CUDA process"
    if args.gradient_accumulation_steps != 1:
        return "gradient_accumulation_steps is above 1"
    if beta != 0.0:
        return "kl_beta scores a reference inside the step"
    if model_consumes_rng(model):
        return "the forward draws random numbers"
    return None


def split_row_lengths(dataset) -> tuple[list[int], list[int]]:
    """Every row of a tokenized offline split as the layout packs it: its real prompt and completion tokens (empty
    completion counting the one pad token the collator substitutes), and its real completion token count."""
    table = dataset.data
    prompt = pc.list_value_length(table.column("prompt_input_ids"))
    completion = pc.list_value_length(table.column("completion_input_ids"))
    return pc.add(prompt, pc.max_element_wise(completion, 1)).to_pylist(), completion.to_pylist()


def split_micro_batch_layouts(args, group_ids: Sequence[int], dataset, batch_size: int) -> list[tuple[int, int]]:
    """``(packed tokens, total completion tokens)`` of every micro-batch the sampler deals for the run, across as many
    epochs as ``max_steps`` reaches (or epoch 0 when ``max_steps <= 0``)."""
    tokens, completions = split_row_lengths(dataset)
    sampler = MultiGroupSampler(group_ids, rank=0, world_size=1, shuffle=True, seed=resolve_data_seed(args))
    batches_per_epoch = len(sampler) // batch_size
    if batches_per_epoch == 0:
        return []
    total_batches = args.max_steps if args.max_steps > 0 else batches_per_epoch
    layouts: list[tuple[int, int]] = []
    epoch = 0
    while len(layouts) < total_batches:
        sampler.set_epoch(epoch)
        order = list(iter(sampler))
        take = min(batches_per_epoch, total_batches - len(layouts))
        for start in range(0, take * batch_size, batch_size):
            window = order[start : start + batch_size]
            layouts.append(
                (
                    sum(tokens[index] for index in window),
                    sum(completions[index] for index in window),
                )
            )
        epoch += 1
    return layouts


def packed_buckets(
    layouts: Iterable[tuple[int, int]],
    *,
    token_bucket: int = PACKED_TOKEN_BUCKET,
    completion_bucket: int = PACKED_COMPLETION_BUCKET,
) -> list[PackedBucket]:
    """The layouts to capture: each micro-batch's packed tokens rounded up with room for a trailing padding segment,
    carrying the widest total completion count seen in that token bucket."""
    completions: dict[int, int] = {}
    for tokens, comp in layouts:
        padded = -(-(tokens + 1) // token_bucket) * token_bucket
        comp_cap = -(-max(comp, 1) // completion_bucket) * completion_bucket
        completions[padded] = max(completions.get(padded, 0), comp_cap)
    return [PackedBucket(tokens, completions[tokens]) for tokens in sorted(completions)]


def _make_host_slot(
    tokens: int,
    comp_tokens: int,
    rows: int,
    ids_dtype: torch.dtype,
    segment_index: bool,
    *,
    pin: bool,
) -> _PackedHostSlot:
    return _PackedHostSlot(
        input_ids=torch.empty((1, tokens), dtype=ids_dtype, pin_memory=pin),
        position_ids=torch.empty((1, tokens), dtype=torch.long, pin_memory=pin),
        segments=torch.empty(rows + 2, dtype=torch.int32, pin_memory=pin),
        seq_idx=torch.empty((1, tokens), dtype=torch.int32, pin_memory=pin) if segment_index else None,
        hidden_index=torch.empty(comp_tokens, dtype=torch.long, pin_memory=pin),
        targets=torch.empty(comp_tokens, dtype=ids_dtype, pin_memory=pin),
        token_advantages=torch.empty(comp_tokens, dtype=torch.float32, pin_memory=pin),
        token_weights=torch.empty(comp_tokens, dtype=torch.float32, pin_memory=pin),
        token_mask=torch.empty(comp_tokens, dtype=torch.float32, pin_memory=pin),
        token_row=torch.empty(comp_tokens, dtype=torch.long, pin_memory=pin),
        advantages=torch.empty(rows, dtype=torch.float32, pin_memory=pin),
        ready_event=torch.cuda.Event() if pin else None,
    )


def build_packed_step_inputs(
    bucket: PackedBucket,
    pad_token_id: int,
    rows: int,
    batch: Mapping[str, torch.Tensor],
    normalizer: torch.Tensor,
    scheduled: bool,
    segment_index: bool,
) -> PackedStepInputs:
    """Static inputs for one bucket, typed and placed like ``batch``. Initial segments span ``rows`` 1-token documents
    plus the trailing padding segment so warmup and graph capture exercise the full multi-document varlen path."""
    tokens, comp_tokens = bucket.tokens, bucket.comp_tokens
    if tokens <= rows:
        raise ValueError(f"Packed bucket tokens ({tokens}) must exceed rows ({rows}) to hold a padding segment.")
    ids = batch["completion_input_ids"]
    device = ids.device
    ids_dtype = batch["prompt_input_ids"].dtype
    longest = tokens - rows

    init_segments = torch.cat(
        [
            torch.arange(rows + 1, dtype=torch.int32, device=device),
            torch.tensor([tokens], dtype=torch.int32, device=device),
        ]
    )
    init_positions = torch.zeros((1, tokens), dtype=torch.long, device=device)
    init_positions[0, rows:] = torch.arange(tokens - rows, dtype=torch.long, device=device)
    kwargs: dict[str, torch.Tensor | int] = {
        "cu_seq_lens_q": init_segments,
        "cu_seq_lens_k": init_segments,
        "max_length_q": longest,
        "max_length_k": longest,
    }
    if segment_index:
        init_seq_idx = torch.full((1, tokens), rows, dtype=torch.int32, device=device)
        init_seq_idx[0, :rows] = torch.arange(rows, dtype=torch.int32, device=device)
        kwargs["seq_idx"] = init_seq_idx

    staging = tuple(
        _make_host_slot(tokens, comp_tokens, rows, ids_dtype, segment_index, pin=ids.is_cuda)
        for _ in range(_HOST_STAGING_SLOTS)
    )
    return PackedStepInputs(
        rows=PackedRows(
            input_ids=torch.full((1, tokens), pad_token_id, dtype=ids_dtype, device=device),
            position_ids=init_positions,
            kwargs=kwargs,
            hidden_index=torch.zeros(comp_tokens, dtype=torch.long, device=device),
        ),
        targets=torch.full((comp_tokens,), pad_token_id, dtype=ids.dtype, device=device),
        token_advantages=torch.zeros(comp_tokens, dtype=torch.float32, device=device),
        token_weights=torch.zeros(comp_tokens, dtype=torch.float32, device=device),
        token_mask=torch.zeros(comp_tokens, dtype=torch.float32, device=device),
        token_row=torch.zeros(comp_tokens, dtype=torch.long, device=device),
        advantages=torch.zeros(rows, dtype=torch.float32, device=device),
        normalizer=torch.ones_like(normalizer),
        min_log_prob=torch.zeros((), dtype=torch.float32, device=device) if scheduled else None,
        _staging=staging,
        _arange=torch.arange(tokens, dtype=torch.long),
    )


def load_packed_step(
    inputs: PackedStepInputs,
    pad_token_id: int,
    batch: Mapping[str, torch.Tensor],
    spans: Sequence[tuple[int, int]],
    completions: Sequence[int],
    normalizer: torch.Tensor,
    min_log_prob: float | None,
    *,
    loss_type: str,
) -> None:
    """Pack a collated micro-batch into the bucket's pinned host staging slot and issue async H2D copies into the
    static GPU buffers. Real completion tokens pack flat into ``[comp_tokens]`` with exact per-token loss weights."""
    if loss_type not in LOSS_TYPES:
        raise ValueError(f"Unknown loss type: {loss_type!r}. Supported types: {list(LOSS_TYPES)}")
    if (min_log_prob is None) != (inputs.min_log_prob is None):
        raise RuntimeError(
            f"min_log_prob is {min_log_prob!r} but the packed step was captured "
            f"{'without' if inputs.min_log_prob is None else 'with'} one; it cannot switch on or off mid-run."
        )
    static = inputs.rows
    bucket_tokens = static.input_ids.size(1)
    comp_bucket = inputs.targets.size(0)
    rows = len(spans)
    expected_rows = inputs.advantages.size(0)
    if rows != expected_rows:
        raise RuntimeError(
            f"A captured packed step over {expected_rows} rows was handed a micro-batch of {rows} rows."
        )
    total_tokens = sum(high - low for low, high in spans)
    if total_tokens >= bucket_tokens:
        raise RuntimeError(
            f"A micro-batch of {total_tokens} packed tokens needs at least {total_tokens + 1} bucket slots "
            f"(including the trailing padding segment), but the bucket holds {bucket_tokens}."
        )
    total_comp = sum(completions)
    if total_comp > comp_bucket:
        raise RuntimeError(
            f"A micro-batch of {total_comp} completion tokens exceeds the bucket's completion capacity {comp_bucket}."
        )

    if inputs._staging:
        slot = inputs._staging[inputs._slot_cursor]
        inputs._slot_cursor = (inputs._slot_cursor + 1) % len(inputs._staging)
        if slot.in_flight and slot.ready_event is not None:
            slot.ready_event.synchronize()
    else:
        slot = _make_host_slot(
            bucket_tokens,
            comp_bucket,
            rows,
            static.input_ids.dtype,
            "seq_idx" in static.kwargs,
            pin=False,
        )
    arange = inputs._arange if inputs._arange is not None else torch.arange(bucket_tokens, dtype=torch.long)

    prompt_ids = batch["prompt_input_ids"]
    comp_ids = batch["completion_input_ids"]
    comp_mask = batch["completion_attention_mask"]
    advantages = batch["advantage"]
    group_sizes = batch["group_size"]
    if prompt_ids.is_cuda:
        prompt_ids = prompt_ids.cpu()
    if comp_ids.is_cuda:
        comp_ids = comp_ids.cpu()
    if comp_mask.is_cuda:
        comp_mask = comp_mask.cpu()
    if advantages.is_cuda:
        advantages = advantages.cpu()
    if group_sizes.is_cuda:
        group_sizes = group_sizes.cpu()

    prompt_width = prompt_ids.size(1)
    offset = 0
    comp_offset = 0
    slot.segments[0] = 0
    ids_dst = slot.input_ids[0]
    pos_dst = slot.position_ids[0]
    seq_dst = slot.seq_idx[0] if slot.seq_idx is not None else None

    for row_idx, (low, high) in enumerate(spans):
        length = high - low
        kept = max(min(high, prompt_width) - low, 0)
        if kept:
            ids_dst[offset : offset + kept].copy_(prompt_ids[row_idx, low : low + kept])
        if length > kept:
            comp_lo = max(low, prompt_width) - prompt_width
            ids_dst[offset + kept : offset + length].copy_(comp_ids[row_idx, comp_lo : high - prompt_width])
        pos_dst[offset : offset + length].copy_(arange[:length])
        if seq_dst is not None:
            seq_dst[offset : offset + length].fill_(row_idx)
        slot.segments[row_idx + 1] = offset + length

        comp_len = completions[row_idx]
        if comp_len > 0:
            base = offset + length - comp_len - 1
            if base < offset:
                raise RuntimeError(
                    f"Row {row_idx} has no prompt token before its {comp_len} completion tokens in packed layout."
                )
            end_c = comp_offset + comp_len
            slot.hidden_index[comp_offset:end_c].copy_(arange[base : base + comp_len])
            slot.targets[comp_offset:end_c].copy_(comp_ids[row_idx, :comp_len])
            row_mask = comp_mask[row_idx, :comp_len].to(torch.float32)
            slot.token_mask[comp_offset:end_c].copy_(row_mask)
            slot.token_advantages[comp_offset:end_c].fill_(float(advantages[row_idx]))
            group_size = float(group_sizes[row_idx])
            denom = group_size * max(float(row_mask.sum()), 1.0) if loss_type == "grpo" else group_size
            slot.token_weights[comp_offset:end_c].copy_(row_mask * (1.0 / denom))
            slot.token_row[comp_offset:end_c].fill_(row_idx)
            comp_offset = end_c
        offset += length

    ids_dst[offset:].fill_(pad_token_id)
    pos_dst[offset:].copy_(arange[: bucket_tokens - offset])
    if seq_dst is not None:
        seq_dst[offset:].fill_(rows)
    slot.segments[-1] = bucket_tokens

    if comp_offset < comp_bucket:
        slot.hidden_index[comp_offset:].fill_(bucket_tokens - 1)
        slot.targets[comp_offset:].fill_(pad_token_id)
        slot.token_advantages[comp_offset:].zero_()
        slot.token_weights[comp_offset:].zero_()
        slot.token_mask[comp_offset:].zero_()
        slot.token_row[comp_offset:].zero_()
    slot.advantages.copy_(advantages.to(torch.float32))

    static.input_ids.copy_(slot.input_ids, non_blocking=True)
    static.position_ids.copy_(slot.position_ids, non_blocking=True)
    static.kwargs["cu_seq_lens_q"].copy_(slot.segments, non_blocking=True)
    if slot.seq_idx is not None:
        static.kwargs["seq_idx"].copy_(slot.seq_idx, non_blocking=True)
    static.hidden_index.copy_(slot.hidden_index, non_blocking=True)
    inputs.targets.copy_(slot.targets, non_blocking=True)
    inputs.token_advantages.copy_(slot.token_advantages, non_blocking=True)
    inputs.token_weights.copy_(slot.token_weights, non_blocking=True)
    inputs.token_mask.copy_(slot.token_mask, non_blocking=True)
    inputs.token_row.copy_(slot.token_row, non_blocking=True)
    inputs.advantages.copy_(slot.advantages, non_blocking=True)
    inputs.normalizer.copy_(normalizer, non_blocking=True)
    if inputs.min_log_prob is not None:
        inputs.min_log_prob.fill_(min_log_prob)
    if slot.ready_event is not None:
        slot.ready_event.record()
        slot.in_flight = True


class PackedStepGraphs(CapturedStepGraphs):
    """One captured packed step per ``(tokens, comp_tokens)`` bucket. Micro-batches whose row count or token totals
    exceed every captured bucket fall through to the eager packed step."""

    _what = "the packed training step"
    _unit = "padded layouts"
    accepts_host_inputs = True

    def __init__(
        self,
        buckets: Iterable[PackedBucket],
        pad_token_id: int,
        rows: int,
        scheduled_min_log_prob: bool,
        segment_index: bool,
        loss_type: str,
    ):
        super().__init__(buckets)
        self._pad_token_id = pad_token_id
        self._rows = rows
        self._scheduled_min_log_prob = scheduled_min_log_prob
        self._segment_index = segment_index
        self._loss_type = loss_type

    def _bucket_inputs(self, bucket: PackedBucket, batch, normalizer) -> PackedStepInputs:
        return build_packed_step_inputs(
            bucket,
            self._pad_token_id,
            self._rows,
            batch,
            normalizer,
            self._scheduled_min_log_prob,
            self._segment_index,
        )

    def capture(self, step, model: nn.Module, batch, normalizer) -> None:
        with packed_mask_without_host_read():
            super().capture(step, model, batch, normalizer)

    def replay(
        self,
        batch: Mapping[str, torch.Tensor],
        normalizer: torch.Tensor,
        min_log_prob: float | None,
        *,
        optimizer=None,
    ) -> ReplayedStep | None:
        """Run one micro-batch's captured packed step, or ``None`` for a batch no bucket covers."""
        rows = batch["prompt_input_ids"].size(0)
        if rows != self._rows:
            self._warn_uncovered(
                ("rows", rows),
                f"A {rows}-row training micro-batch replays none of the captured packed steps, which hold "
                f"per_device_train_batch_size={self._rows} rows; it runs the eager step.",
            )
            return None
        mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1)
        spans, completions = dense_row_spans(mask, batch["completion_input_ids"].size(1))
        tokens = sum(high - low for low, high in spans)
        comp_tokens = sum(completions)
        bucket = next(
            (b for b in self.buckets if b.tokens >= tokens + 1 and b.comp_tokens >= max(comp_tokens, 1)),
            None,
        )
        if bucket is None:
            self._warn_uncovered(
                ("layout", tokens, comp_tokens),
                f"A training micro-batch of {tokens} packed tokens and {comp_tokens} completion tokens fits none of the "
                f"captured layouts, which come from the training split's own rows; it runs the eager step.",
            )
            return None
        load_packed_step(
            self._steps[bucket].inputs,
            self._pad_token_id,
            batch,
            spans,
            completions,
            normalizer,
            min_log_prob,
            loss_type=self._loss_type,
        )
        captured = self._replay_step(bucket, optimizer=optimizer)
        return ReplayedStep(
            loss=captured.loss,
            sample_values=captured.sample_values,
            advantages=captured.inputs.advantages,
            loss_mask=captured.inputs.token_mask,
            token_row=captured.inputs.token_row,
        )
