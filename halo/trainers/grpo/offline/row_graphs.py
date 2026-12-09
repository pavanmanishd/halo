"""Offline GRPO's one-row training forward and backward, replayed from CUDA graphs. A one-row micro-batch is bound by
the host's few thousand launches, so each row pads on the right to a length bucket captured once before the first
step, and the host copies the row in and issues one replay."""

import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import pyarrow.compute as pc
import torch
from torch import nn

from halo.env import env_flag
from halo.models.gradient_checkpointing import model_consumes_rng
from halo.models.segment_markers import padded_row_varlen_kwargs
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

ROW_LENGTH_BUCKET = 128


@dataclass
class RowStepInputs:
    """A captured step's static inputs: the row right-padded to its bucket, which shifted positions score a completion
    token, and the varlen set a flash backend takes over that row (empty on SDPA, which runs the padded row dense)."""

    input_ids: torch.Tensor
    loss_mask: torch.Tensor
    advantages: torch.Tensor
    group_sizes: torch.Tensor
    normalizer: torch.Tensor
    min_log_prob: torch.Tensor | None
    varlen_kwargs: dict[str, torch.Tensor | int] = field(default_factory=dict)


RowStep = Callable[[RowStepInputs], tuple[torch.Tensor, dict[str, torch.Tensor]]]


@dataclass
class _CapturedRow:
    graph: torch.cuda.CUDAGraph
    inputs: RowStepInputs
    loss: torch.Tensor
    sample_values: dict[str, torch.Tensor]


def row_length_buckets(row_lengths: Iterable[int], bucket: int = ROW_LENGTH_BUCKET) -> list[int]:
    """The padded lengths covering ``row_lengths``: each rounded up to a multiple of ``bucket``."""
    return sorted({-(-length // bucket) * bucket for length in row_lengths})


def dataset_row_lengths(dataset) -> list[int]:
    """Every distinct joined-row length of a tokenized offline split, an empty completion counting the one pad token
    the collator substitutes for it."""
    table = dataset.data
    prompt = pc.list_value_length(table.column("prompt_input_ids"))
    completion = pc.max_element_wise(pc.list_value_length(table.column("completion_input_ids")), 1)
    return pc.unique(pc.add(prompt, completion)).to_pylist()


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
) -> RowStepInputs:
    """Static inputs for one bucket, typed and placed like ``batch``, a collated one-row training batch. A flash backend
    also takes a varlen set over the padded row: without one, every attention layer probes the row for packing, a host
    read a replay cannot make."""
    ids = batch["completion_input_ids"]
    return RowStepInputs(
        input_ids=torch.full((1, length), pad_token_id, dtype=ids.dtype, device=ids.device),
        loss_mask=batch["completion_attention_mask"].new_zeros((1, length - 1)),
        advantages=torch.zeros_like(batch["advantage"]),
        group_sizes=torch.ones_like(batch["group_size"]),
        normalizer=torch.ones_like(normalizer),
        min_log_prob=torch.zeros((), dtype=torch.float32, device=ids.device) if scheduled else None,
        varlen_kwargs=padded_row_varlen_kwargs(length, ids.device) if flash else {},
    )


def load_row(
    inputs: RowStepInputs,
    pad_token_id: int,
    batch: Mapping[str, torch.Tensor],
    normalizer: torch.Tensor,
    min_log_prob: float | None,
) -> None:
    """Copy a collated one-row batch into a bucket's static inputs: the prompt and completion joined, padding to the
    bucket's end, and the completion mask at the positions whose next token it covers."""
    prompt_length = batch["prompt_input_ids"].size(1)
    length = prompt_length + batch["completion_input_ids"].size(1)
    if (min_log_prob is None) != (inputs.min_log_prob is None):
        raise RuntimeError(
            f"min_log_prob is {min_log_prob!r} but the row step was captured "
            f"{'without' if inputs.min_log_prob is None else 'with'} one; it cannot switch on or off mid-run."
        )
    inputs.input_ids[:, :prompt_length].copy_(batch["prompt_input_ids"])
    inputs.input_ids[:, prompt_length:length].copy_(batch["completion_input_ids"])
    inputs.input_ids[:, length:].fill_(pad_token_id)
    inputs.loss_mask.zero_()
    inputs.loss_mask[:, prompt_length - 1 : length - 1].copy_(batch["completion_attention_mask"])
    inputs.advantages.copy_(batch["advantage"])
    inputs.group_sizes.copy_(batch["group_size"])
    inputs.normalizer.copy_(normalizer)
    if inputs.min_log_prob is not None:
        inputs.min_log_prob.fill_(min_log_prob)


class RowStepGraphs:
    """One captured forward and backward per length bucket. The graphs share one memory pool and accumulate into the
    same gradient tensors, so they replay one at a time on the current stream, and a replay after the optimizer dropped
    the gradients reattaches and zeroes them first, as autograd would start them fresh."""

    def __init__(
        self, row_lengths: Iterable[int], pad_token_id: int, scheduled_min_log_prob: bool, *, flash: bool = False
    ):
        self.lengths = row_length_buckets(row_lengths)
        if not self.lengths:
            raise ValueError("Row step graphs need at least one training row length to capture")
        self._pad_token_id = pad_token_id
        self._scheduled_min_log_prob = scheduled_min_log_prob
        self._flash = flash
        self._rows: dict[int, _CapturedRow] = {}
        self._grads: list[tuple[nn.Parameter, torch.Tensor]] = []
        self._uncovered: set[int] = set()

    @property
    def captured(self) -> bool:
        return bool(self._rows)

    def capture(
        self, step: RowStep, model: nn.Module, batch: Mapping[str, torch.Tensor], normalizer: torch.Tensor
    ) -> None:
        """Warm every bucket eagerly on a side stream, then capture each in turn. The warm-up's first backward allocates
        the gradients every graph accumulates into; they are zeroed once all buckets are captured."""
        buffers = {
            length: build_row_inputs(
                length, self._pad_token_id, batch, normalizer, self._scheduled_min_log_prob, flash=self._flash
            )
            for length in self.lengths
        }
        device = batch["completion_input_ids"].device
        side = torch.cuda.Stream(device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            for inputs in buffers.values():
                step(inputs)
        torch.cuda.current_stream(device).wait_stream(side)
        self._grads = [(param, param.grad) for param in model.parameters() if param.grad is not None]
        pool = None
        for length, inputs in buffers.items():
            graph = torch.cuda.CUDAGraph()
            # The loader's pin-memory thread allocates host memory while a capture runs.
            with torch.cuda.graph(graph, pool=pool, capture_error_mode="thread_local"):
                loss, sample_values = step(inputs)
            pool = graph.pool()
            self._rows[length] = _CapturedRow(graph, inputs, loss, sample_values)
        torch._foreach_zero_([grad for _, grad in self._grads])
        torch.cuda.synchronize(device)
        if is_global_main_process():
            logger.info(f"Captured the one-row training step at {len(self.lengths)} padded lengths: {self.lengths}")

    def replay(
        self, batch: Mapping[str, torch.Tensor], normalizer: torch.Tensor, min_log_prob: float | None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor] | None:
        """Run one row's captured step. Returns the loss, the per-token sample values and the mask that scores them,
        all static buffers the next replay overwrites, or ``None`` for a row longer than every captured length, which
        the eager step takes instead."""
        length = batch["prompt_input_ids"].size(1) + batch["completion_input_ids"].size(1)
        bucket = next((bucket for bucket in self.lengths if bucket >= length), None)
        if bucket is None:
            if length not in self._uncovered:
                self._uncovered.add(length)
                if is_global_main_process():
                    logger.warning(
                        f"A {length}-token training row is longer than every captured length (up to "
                        f"{self.lengths[-1]}), which come from the training split's own rows; it runs the eager "
                        f"step."
                    )
            return None
        row = self._rows[bucket]
        load_row(row.inputs, self._pad_token_id, batch, normalizer, min_log_prob)
        self._attach_grads()
        row.graph.replay()
        return row.loss, row.sample_values, row.inputs.loss_mask

    def _attach_grads(self) -> None:
        if all(param.grad is grad for param, grad in self._grads):
            return
        for param, grad in self._grads:
            param.grad = grad
        torch._foreach_zero_([grad for _, grad in self._grads])


class RowStepGraphMixin:
    """Replays the captured one-row step in place of ``Trainer.training_step``'s forward and backward, and hands a row
    no captured length covers to that step. It sits below ``DistributedTrainerMixin``, whose token accounting and FSDP2
    completion wrap the replay as they wrap the eager step; the trainer supplies ``_row_step``, ``_live_min_log_prob``
    and the sign metrics."""

    _row_step_graphs: RowStepGraphs | None = None

    def training_step(self, model, inputs, num_items_in_batch=None):
        graphs = self._row_step_graphs
        if graphs is None:
            return super().training_step(model, inputs, num_items_in_batch)
        model.train()
        if callable(getattr(self.optimizer, "train", None)):
            self.optimizer.train()
        inputs = self._prepare_inputs(inputs)
        if not graphs.captured:
            graphs.capture(lambda row: self._row_step(model, row), model, inputs, num_items_in_batch)
        replayed = graphs.replay(inputs, num_items_in_batch, self._live_min_log_prob)
        if replayed is None:
            return super().training_step(model, inputs, num_items_in_batch)
        loss, sample_values, loss_mask = replayed
        self._record_sign_metrics(sample_values, inputs["advantage"], loss_mask)
        return loss.clone()
