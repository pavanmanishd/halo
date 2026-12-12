"""Offline GRPO's one-row training forward and backward, replayed from CUDA graphs. A one-row micro-batch is bound by
the host's few thousand launches, so each row pads on the right to a length bucket captured once before the first
step, and the host copies the row in and issues one replay."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import pyarrow.compute as pc
import torch
from torch import nn

from halo.env import env_flag
from halo.models.gradient_checkpointing import model_consumes_rng
from halo.models.segment_markers import padded_row_varlen_kwargs
from halo.runtime.ranks import get_global_world_size
from halo.trainers.grpo.offline.step_graphs import (
    CapturedStepGraphMixin,
    CapturedStepGraphs,
    ReplayedStep,
    _CapturedStep,
)

ROW_LENGTH_BUCKET = 128
ROW_COMPLETION_BUCKET = 256
_HOST_INDEX_SLOTS = 2

_CapturedRow = _CapturedStep


def row_step_completion_head_enabled() -> bool:
    return env_flag("HALO_ROW_STEP_COMPLETION_HEAD", True)


@dataclass
class _HostIndexSlot:
    indices: torch.Tensor
    ready_event: torch.cuda.Event | None
    in_flight: bool = False


@dataclass
class RowStepInputs:
    """A captured step's static inputs: the row right-padded to its bucket, which shifted positions score a completion
    token (or the gathered completion indices and targets when the completion-only head is active), and the varlen set
    a flash backend takes over that row (empty on SDPA, which runs the padded row dense)."""

    input_ids: torch.Tensor
    loss_mask: torch.Tensor
    advantages: torch.Tensor
    group_sizes: torch.Tensor
    normalizer: torch.Tensor
    min_log_prob: torch.Tensor | None
    varlen_kwargs: dict[str, torch.Tensor | int] = field(default_factory=dict)
    completion_indices: torch.Tensor | None = None
    completion_targets: torch.Tensor | None = None
    _host_index_slots: tuple[_HostIndexSlot, ...] = field(default=(), repr=False)
    _slot_cursor: int = field(default=0, repr=False)


def row_length_buckets(row_lengths: Iterable[int], bucket: int = ROW_LENGTH_BUCKET) -> list[int]:
    """The padded lengths covering ``row_lengths``: each rounded up to a multiple of ``bucket``."""
    return sorted({-(-length // bucket) * bucket for length in row_lengths})


def row_shape_buckets(
    row_shapes: Iterable[tuple[int, int]],
    length_bucket: int = ROW_LENGTH_BUCKET,
    completion_bucket: int = ROW_COMPLETION_BUCKET,
) -> list[tuple[int, int]]:
    """The ``(padded_length, completion_width)`` buckets covering ``row_shapes``."""
    buckets: set[tuple[int, int]] = set()
    for length, completion in row_shapes:
        padded_len = -(-length // length_bucket) * length_bucket
        comp_width = min(-(-max(completion, 1) // completion_bucket) * completion_bucket, padded_len - 1)
        buckets.add((padded_len, comp_width))
    return sorted(buckets)


def dataset_row_lengths(dataset) -> list[int]:
    """Every distinct joined-row length of a tokenized offline split, an empty completion counting the one pad token
    the collator substitutes for it."""
    table = dataset.data
    prompt = pc.list_value_length(table.column("prompt_input_ids"))
    completion = pc.max_element_wise(pc.list_value_length(table.column("completion_input_ids")), 1)
    return pc.unique(pc.add(prompt, completion)).to_pylist()


def dataset_row_shapes(dataset) -> list[tuple[int, int]]:
    """Every distinct ``(joined_length, completion_length)`` pair of a tokenized offline split."""
    table = dataset.data
    prompt = pc.list_value_length(table.column("prompt_input_ids"))
    completion = pc.max_element_wise(pc.list_value_length(table.column("completion_input_ids")), 1)
    joined = pc.add(prompt, completion)
    return sorted(set(zip(joined.to_pylist(), completion.to_pylist(), strict=True)))


def resolve_row_step_config(args, beta: float, packs_microbatches: bool) -> str | None:
    """Why the config alone rules the graphs out, or ``None``: the conditions the model load reads before it picks an
    attention backend for the rows a captured step forwards."""
    if args.per_device_train_batch_size != 1 or packs_microbatches:
        return "the micro-batch holds more than one row"
    if not env_flag("HALO_ROW_STEP_GRAPHS", True):
        return "HALO_ROW_STEP_GRAPHS=0"
    if args.gradient_accumulation_steps != 1:
        return "gradient_accumulation_steps is above 1"
    if beta != 0.0:
        return "kl_beta scores a reference inside the step"
    if getattr(args, "use_chunked_grpo_logprobs", False):
        return "use_chunked_grpo_logprobs scores the row from an attention mask the mask-free captured row has none of"
    return None


def resolve_row_step_graphs(args, model: nn.Module, beta: float, packs_microbatches: bool) -> str | None:
    """Why this run keeps the eager one-row step, or ``None`` when every training micro-batch is one row the graphs can
    replay: a single process on CUDA, no accumulation window, no KL reference forward and no draw from the RNG, whose
    checkpoint would read its state mid-capture."""
    refusal = resolve_row_step_config(args, beta, packs_microbatches)
    if refusal is not None:
        return refusal
    if not torch.cuda.is_available() or get_global_world_size() != 1:
        return "the run is not a single CUDA process"
    if model_consumes_rng(model):
        return "the forward draws random numbers"
    return None


def build_row_inputs(
    length: int,
    pad_token_id: int,
    batch: Mapping[str, torch.Tensor],
    normalizer: torch.Tensor,
    scheduled: bool,
    *,
    flash: bool = False,
    completion_width: int | None = None,
) -> RowStepInputs:
    """Static inputs for one bucket, typed and placed like ``batch``, a collated one-row training batch. A flash backend
    also takes a varlen set over the padded row: without one, every attention layer probes the row for packing, a host
    read a replay cannot make. When ``completion_width`` is set, only those gathered completion positions reach the
    output head."""
    ids = batch["completion_input_ids"]
    mask_width = length - 1 if completion_width is None else completion_width
    completion_indices = None
    completion_targets = None
    host_slots: tuple[_HostIndexSlot, ...] = ()
    if completion_width is not None:
        completion_indices = torch.full((completion_width,), length - 1, dtype=torch.long, device=ids.device)
        completion_targets = torch.full((1, completion_width), pad_token_id, dtype=ids.dtype, device=ids.device)
        host_slots = tuple(
            _HostIndexSlot(
                indices=torch.full((completion_width,), length - 1, dtype=torch.long, pin_memory=ids.is_cuda),
                ready_event=torch.cuda.Event() if ids.is_cuda else None,
            )
            for _ in range(_HOST_INDEX_SLOTS)
        )
    return RowStepInputs(
        input_ids=torch.full((1, length), pad_token_id, dtype=ids.dtype, device=ids.device),
        loss_mask=batch["completion_attention_mask"].new_zeros((1, mask_width)),
        advantages=torch.zeros_like(batch["advantage"]),
        group_sizes=torch.ones_like(batch["group_size"]),
        normalizer=torch.ones_like(normalizer),
        min_log_prob=torch.zeros((), dtype=torch.float32, device=ids.device) if scheduled else None,
        varlen_kwargs=padded_row_varlen_kwargs(length, ids.device) if flash else {},
        completion_indices=completion_indices,
        completion_targets=completion_targets,
        _host_index_slots=host_slots,
    )


def load_row(
    inputs: RowStepInputs,
    pad_token_id: int,
    batch: Mapping[str, torch.Tensor],
    normalizer: torch.Tensor,
    min_log_prob: float | None,
) -> None:
    """Copy a collated one-row batch into a bucket's static inputs: the prompt and completion joined, padding to the
    bucket's end, and the completion mask (and gather indices when using the completion-only head)."""
    prompt_length = batch["prompt_input_ids"].size(1)
    comp_length = batch["completion_input_ids"].size(1)
    length = prompt_length + comp_length
    if (min_log_prob is None) != (inputs.min_log_prob is None):
        raise RuntimeError(
            f"min_log_prob is {min_log_prob!r} but the row step was captured "
            f"{'without' if inputs.min_log_prob is None else 'with'} one; it cannot switch on or off mid-run."
        )
    inputs.input_ids[:, :prompt_length].copy_(batch["prompt_input_ids"], non_blocking=True)
    inputs.input_ids[:, prompt_length:length].copy_(batch["completion_input_ids"], non_blocking=True)
    inputs.input_ids[:, length:].fill_(pad_token_id)
    inputs.loss_mask.zero_()
    if inputs.completion_indices is not None:
        comp_width = inputs.completion_indices.size(0)
        if comp_length > comp_width:
            raise RuntimeError(
                f"A row with {comp_length} completion tokens exceeds the bucket's completion width {comp_width}."
            )
        if inputs._host_index_slots:
            slot = inputs._host_index_slots[inputs._slot_cursor]
            inputs._slot_cursor = (inputs._slot_cursor + 1) % len(inputs._host_index_slots)
            if slot.in_flight and slot.ready_event is not None:
                slot.ready_event.synchronize()
            host_idx = slot.indices
        else:
            slot = None
            host_idx = torch.empty(comp_width, dtype=torch.long)
        host_idx[:comp_length] = torch.arange(prompt_length - 1, length - 1, dtype=torch.long)
        if comp_length < comp_width:
            host_idx[comp_length:].fill_(inputs.input_ids.size(1) - 1)
        inputs.completion_indices.copy_(host_idx, non_blocking=True)
        if slot is not None and slot.ready_event is not None:
            slot.ready_event.record()
            slot.in_flight = True
        inputs.completion_targets.fill_(pad_token_id)
        inputs.completion_targets[:, :comp_length].copy_(batch["completion_input_ids"], non_blocking=True)
        inputs.loss_mask[:, :comp_length].copy_(batch["completion_attention_mask"], non_blocking=True)
    else:
        inputs.loss_mask[:, prompt_length - 1 : length - 1].copy_(
            batch["completion_attention_mask"], non_blocking=True
        )
    inputs.advantages.copy_(batch["advantage"], non_blocking=True)
    inputs.group_sizes.copy_(batch["group_size"], non_blocking=True)
    inputs.normalizer.copy_(normalizer, non_blocking=True)
    if inputs.min_log_prob is not None:
        inputs.min_log_prob.fill_(min_log_prob)


class RowStepGraphs(CapturedStepGraphs):
    """One captured forward and backward per length (or ``(length, completion_width)``) bucket."""

    _what = "the one-row training step"
    accepts_host_inputs = True

    def __init__(
        self,
        row_lengths: Iterable[int],
        pad_token_id: int,
        scheduled_min_log_prob: bool,
        *,
        flash: bool = False,
        row_shapes: Iterable[tuple[int, int]] | None = None,
    ):
        self.shapes: list[tuple[int, int]] | None = row_shape_buckets(row_shapes) if row_shapes is not None else None
        self.lengths = (
            sorted({length for length, _ in self.shapes})
            if self.shapes is not None
            else row_length_buckets(row_lengths)
        )
        if not self.lengths:
            raise ValueError("Row step graphs need at least one training row length to capture")
        buckets: list[int | tuple[int, int]] = list(self.shapes) if self.shapes is not None else list(self.lengths)
        self._unit = "padded (length, completion) shapes" if self.shapes is not None else "padded lengths"
        super().__init__(buckets)
        self._pad_token_id = pad_token_id
        self._scheduled_min_log_prob = scheduled_min_log_prob
        self._flash = flash
        # Alias kept for existing GPU/CPU tests that inspect captured row buckets directly.
        self._rows = self._steps

    def _bucket_inputs(self, bucket: int | tuple[int, int], batch, normalizer) -> RowStepInputs:
        if isinstance(bucket, tuple):
            length, comp_width = bucket
        else:
            length, comp_width = bucket, None
        return build_row_inputs(
            length,
            self._pad_token_id,
            batch,
            normalizer,
            self._scheduled_min_log_prob,
            flash=self._flash,
            completion_width=comp_width,
        )

    def replay(
        self,
        batch: Mapping[str, torch.Tensor],
        normalizer: torch.Tensor,
        min_log_prob: float | None,
        *,
        optimizer=None,
    ) -> ReplayedStep | None:
        """Run one row's captured step, or ``None`` for a row no captured bucket covers."""
        comp_length = batch["completion_input_ids"].size(1)
        length = batch["prompt_input_ids"].size(1) + comp_length
        if self.shapes is not None:
            key: int | tuple[int, int] | None = next(
                (
                    (padded_len, comp_width)
                    for padded_len, comp_width in self.shapes
                    if padded_len >= length and comp_width >= comp_length
                ),
                None,
            )
            uncovered_key: int | tuple[int, int] = (length, comp_length)
        else:
            key = next((bucket for bucket in self.lengths if bucket >= length), None)
            uncovered_key = length
        if key is None:
            self._warn_uncovered(
                uncovered_key,
                f"A {length}-token training row ({comp_length} completion tokens) fits none of the captured "
                f"buckets (up to length {self.lengths[-1]}), which come from the training split's own rows; "
                f"it runs the eager step.",
            )
            return None
        row = self._steps[key]
        load_row(row.inputs, self._pad_token_id, batch, normalizer, min_log_prob)
        captured = self._replay_step(key, optimizer=optimizer)
        return ReplayedStep(
            loss=captured.loss,
            sample_values=captured.sample_values,
            advantages=captured.inputs.advantages,
            loss_mask=captured.inputs.loss_mask,
        )


class RowStepGraphMixin(CapturedStepGraphMixin):
    """Compatibility alias over :class:`CapturedStepGraphMixin` exposing ``_row_step_graphs``."""

    @property
    def _row_step_graphs(self) -> RowStepGraphs | None:
        graphs = self._captured_step_graphs
        return graphs if isinstance(graphs, RowStepGraphs) else None

    @_row_step_graphs.setter
    def _row_step_graphs(self, graphs: RowStepGraphs | None) -> None:
        self._captured_step_graphs = graphs
        row_step = getattr(self, "_row_step", None)
        if graphs is not None and row_step is not None and getattr(self, "_captured_step", None) is None:
            self._captured_step = row_step
