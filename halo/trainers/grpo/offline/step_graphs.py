"""CUDA-graph capture and replay shared by offline GRPO's one-row and packed multi-row training steps: side-stream
warm-up, one shared memory pool, direct linear dW overwrite, persistent gradient reattachment, and fallthrough."""

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from halo.kernels.direct_grad_linear import (
    collect_direct_grad_linears,
    direct_grad_linear_writes,
    graph_direct_grad_write_enabled,
)
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

CapturedStep = Callable[[nn.Module, Any], tuple[torch.Tensor, dict[str, torch.Tensor]]]


@dataclass
class _CapturedStep:
    graph: torch.cuda.CUDAGraph
    inputs: Any
    loss: torch.Tensor
    sample_values: dict[str, torch.Tensor]


@dataclass
class ReplayedStep:
    """Outputs of a replayed training graph: all static buffers overwritten by the next replay."""

    loss: torch.Tensor
    sample_values: dict[str, torch.Tensor]
    advantages: torch.Tensor
    loss_mask: torch.Tensor
    token_row: torch.Tensor | None = None


class CapturedStepGraphs:
    """One captured forward and backward per bucket, sharing one memory pool and accumulating into the same gradient
    tensors. Subclasses choose the buckets, allocate static inputs, and load each micro-batch before replay."""

    _what = "the training step"
    _unit = "buckets"
    accepts_host_inputs = False

    def __init__(self, buckets: Iterable[Any]):
        self.buckets = list(buckets)
        if not self.buckets:
            raise ValueError(f"{type(self).__name__} needs at least one bucket to capture")
        self._steps: dict[Any, _CapturedStep] = {}
        self._grads: list[tuple[nn.Parameter, torch.Tensor]] = []
        self._grads_to_zero: list[torch.Tensor] = []
        self._direct_grad_count: int = 0
        self._uncovered: set[Any] = set()

    @property
    def captured(self) -> bool:
        return bool(self._steps)

    @property
    def direct_grad_count(self) -> int:
        return self._direct_grad_count

    def capture(self, step: CapturedStep, model: nn.Module, batch, normalizer) -> None:
        """Warm every bucket eagerly on a side stream, then capture each in turn. When ``HALO_GRAPH_DIRECT_GRAD_WRITE``
        is enabled, verified single-use untied linear layers overwrite their persistent gradient buffers directly in
        the GEMM epilogue, eliminating ``AccumulateGrad`` adds and gradient zeroing for those weights."""
        buffers = {bucket: self._bucket_inputs(bucket, batch, normalizer) for bucket in self.buckets}
        device = batch["completion_input_ids"].device
        side = torch.cuda.Stream(device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            for inputs in buffers.values():
                step(model, inputs)
        torch.cuda.current_stream(device).wait_stream(side)
        self._grads = [(param, param.grad) for param in model.parameters() if param.grad is not None]

        direct_targets: dict[nn.Module, torch.Tensor] = {}
        if graph_direct_grad_write_enabled() and self._grads:
            grad_by_id = {id(param): grad for param, grad in self._grads}
            candidates = collect_direct_grad_linears(model, grad_by_id)
            if candidates:
                call_counts: dict[nn.Module, int] = {}
                first_inputs = next(iter(buffers.values()))
                side.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(side), direct_grad_linear_writes(candidates, call_counts=call_counts):
                    step(model, first_inputs)
                torch.cuda.current_stream(device).wait_stream(side)
                direct_targets = {mod: buf for mod, buf in candidates.items() if call_counts.get(mod) == 1}

        direct_grad_ids = {id(buf) for buf in direct_targets.values()}
        self._direct_grad_count = len(direct_targets)
        self._grads_to_zero = [grad for _, grad in self._grads if id(grad) not in direct_grad_ids]

        pool = None
        with direct_grad_linear_writes(direct_targets):
            for bucket, inputs in buffers.items():
                graph = torch.cuda.CUDAGraph()
                # The loader's pin-memory thread allocates host memory while a capture runs.
                with torch.cuda.graph(graph, pool=pool, capture_error_mode="thread_local"):
                    loss, sample_values = step(model, inputs)
                pool = graph.pool()
                self._steps[bucket] = _CapturedStep(graph, inputs, loss, sample_values)
        torch._foreach_zero_([grad for _, grad in self._grads])
        torch.cuda.synchronize(device)
        if is_global_main_process():
            direct_note = (
                f" (direct dW overwrite on {self._direct_grad_count} linears)" if self._direct_grad_count else ""
            )
            logger.info(f"Captured {self._what} at {len(self.buckets)} {self._unit}: {self.buckets}{direct_note}")

    def _bucket_inputs(self, bucket, batch, normalizer) -> Any:
        """The static inputs of ``bucket``, typed and placed like ``batch``."""
        raise NotImplementedError

    def _replay_step(self, bucket, *, optimizer=None) -> _CapturedStep:
        """Attach gradients, replay ``bucket``'s captured step, and return its static outputs."""
        self._attach_grads(optimizer=optimizer)
        captured = self._steps[bucket]
        captured.graph.replay()
        return captured

    def _attach_grads(self, *, optimizer=None) -> None:
        if all(param.grad is grad for param, grad in self._grads):
            return
        for param, grad in self._grads:
            param.grad = grad
        to_zero = self._grads_to_zero if self._direct_grad_count else [grad for _, grad in self._grads]
        if not to_zero:
            return
        stepped = getattr(optimizer, "optimizer", optimizer)
        consume = getattr(stepped, "consume_zeroed_grads", None)
        if callable(consume) and consume(to_zero):
            return
        torch._foreach_zero_(to_zero)

    def _warn_uncovered(self, key: Any, message: str) -> None:
        """Log ``message`` once for ``key``, which names a micro-batch the buckets do not cover."""
        if key in self._uncovered:
            return
        self._uncovered.add(key)
        if is_global_main_process():
            logger.warning(message)


class CapturedStepGraphMixin:
    """Replays the captured step in place of ``Trainer.training_step``'s forward and backward, and hands a micro-batch
    no captured bucket covers to that step. Sits below ``DistributedTrainerMixin``, whose token accounting and FSDP2
    completion wrap the replay as they wrap the eager step."""

    _captured_step_graphs: CapturedStepGraphs | None = None
    _captured_step: CapturedStep

    def training_step(self, model, inputs, num_items_in_batch=None):
        graphs = self._captured_step_graphs
        if graphs is None:
            return super().training_step(model, inputs, num_items_in_batch)
        model.train()
        if callable(getattr(self.optimizer, "train", None)):
            self.optimizer.train()
        if not graphs.captured:
            prepared = self._prepare_inputs(inputs)
            graphs.capture(self._captured_step, model, prepared, num_items_in_batch)
            replay_inputs = inputs if graphs.accepts_host_inputs else prepared
        else:
            replay_inputs = inputs if graphs.accepts_host_inputs else self._prepare_inputs(inputs)
        replayed = graphs.replay(replay_inputs, num_items_in_batch, self._live_min_log_prob, optimizer=self.optimizer)
        if replayed is None:
            return super().training_step(model, inputs, num_items_in_batch)
        if graphs.direct_grad_count == 0:
            stepped = getattr(self.optimizer, "optimizer", self.optimizer)
            defer_zero = getattr(stepped, "defer_zero_grad", None)
            if callable(defer_zero):
                defer_zero()
        if replayed.token_row is not None:
            self._record_flat_sign_metrics(
                replayed.sample_values, replayed.advantages, replayed.loss_mask, replayed.token_row
            )
        else:
            self._record_sign_metrics(replayed.sample_values, replayed.advantages, replayed.loss_mask)
        return replayed.loss.clone()
