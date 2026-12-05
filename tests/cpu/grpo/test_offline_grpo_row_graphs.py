#!/usr/bin/env python
"""Offline GRPO's graphed one-row step on a CPU model: a row right-padded to its bucket trains and scores exactly as the
eager step does, the buckets cover the split's rows, and the runs the graphs cannot replay keep the eager step."""

from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.offline import row_graphs
from halo.trainers.grpo.offline.row_graphs import (
    RowStepGraphMixin,
    RowStepGraphs,
    build_row_inputs,
    dataset_row_lengths,
    load_row,
    resolve_row_step_graphs,
    row_length_buckets,
)
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.metrics.world_metrics import WorldMetrics
from tests.common.length_deal import single_process_accelerator, tiny_llama

_VOCAB = 64
_PAD = 0
_TOL = {"rtol": 2e-5, "atol": 2e-6}


def _host(min_log_prob: float | None) -> OfflineGRPOTrainer:
    """The surface ``compute_loss`` and ``_row_step`` read, over a CPU model, without a run."""
    host = object.__new__(OfflineGRPOTrainer)
    host.model = tiny_llama(_VOCAB, seed=0)
    host.args = SimpleNamespace(policy_gradient_formulation="prob_weighted")
    host.accelerator = SimpleNamespace(**vars(single_process_accelerator()), backward=lambda loss: loss.backward())
    host.parallelism_config = ParallelismConfig()
    host.temperature = 1.0
    host.beta = 0.0
    host.loss_type = "dapo"
    host.max_completion_length = 16
    host.min_log_prob = min_log_prob
    host._use_chunked_grpo_logprobs = False
    host._packs_microbatches = False
    host._pp_runner = None
    host._precompute_reference = False
    host._peft_has_been_casted_to_bf16 = False
    host._sign_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    return host


def _row(advantage: float, completion: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    feature = {
        "prompt_input_ids": torch.randint(1, _VOCAB, (5,), generator=generator).tolist(),
        "completion_input_ids": torch.randint(1, _VOCAB, (completion,), generator=generator).tolist(),
        "group_id": 0,
        "group_size": 2,
        "advantage": advantage,
    }
    return OfflineGRPODataCollatorWithPadding(pad_token_id=_PAD)([feature])


def _grads(model) -> list[torch.Tensor]:
    grads = [param.grad.clone() for param in model.parameters()]
    model.zero_grad(set_to_none=True)
    return grads


@pytest.mark.parametrize("advantage", [1.0, -1.0], ids=["positive", "negative"])
@pytest.mark.parametrize("min_log_prob", [None, -4.15], ids=["unclamped", "clamped"])
def test_a_padded_row_trains_and_scores_as_the_eager_step(advantage, min_log_prob):
    host = _host(min_log_prob)
    batch = _row(advantage, completion=6)
    normalizer = torch.tensor(9.0)

    eager = host.compute_loss(host.model, batch, num_items_in_batch=normalizer)
    eager.backward()
    eager_grads = _grads(host.model)
    eager_logps = host._get_per_token_logps(host.model, *host._joined_rows(batch)).detach()

    inputs = build_row_inputs(24, _PAD, batch, normalizer, scheduled=min_log_prob is not None)
    load_row(inputs, _PAD, batch, normalizer, min_log_prob)
    loss, sample_values = host._row_step(host.model, inputs)

    torch.testing.assert_close(loss, eager.detach(), **_TOL)
    for got, want in zip(_grads(host.model), eager_grads, strict=True):
        torch.testing.assert_close(got, want, **_TOL)
    assert eager_grads[0].abs().sum() > 0
    scored = sample_values["logps_unclamped"][inputs.loss_mask.bool()]
    torch.testing.assert_close(scored, eager_logps.flatten(), **_TOL)
    assert inputs.input_ids[0, 11:].eq(_PAD).all()


def test_a_reloaded_bucket_drops_the_longer_row_before_it():
    batch_long, batch_short = _row(1.0, completion=9), _row(1.0, completion=2)
    normalizer = torch.tensor(1.0)
    inputs = build_row_inputs(16, _PAD, batch_long, normalizer, scheduled=False)
    load_row(inputs, _PAD, batch_long, normalizer, None)
    load_row(inputs, _PAD, batch_short, normalizer, None)

    assert inputs.loss_mask.sum() == 2
    assert inputs.loss_mask[0, 4:6].eq(1).all()
    assert inputs.input_ids[0, 7:].eq(_PAD).all()


def test_a_min_log_prob_that_switches_on_after_capture_raises():
    batch = _row(-1.0, completion=3)
    inputs = build_row_inputs(16, _PAD, batch, torch.tensor(1.0), scheduled=False)
    with pytest.raises(RuntimeError, match="cannot switch on or off"):
        load_row(inputs, _PAD, batch, torch.tensor(1.0), -1.0)


def test_buckets_round_each_row_length_up_to_a_multiple():
    assert row_length_buckets([1, 128, 129, 300, 7]) == [128, 256, 384]


def test_a_split_counts_its_substituted_empty_completion():
    split = Dataset.from_dict(
        {"prompt_input_ids": [[1, 2], [3], [4, 5]], "completion_input_ids": [[6, 7, 8], [], [9]]}
    )
    assert sorted(dataset_row_lengths(split)) == [2, 3, 5]


class _FakeGraph:
    """A captured graph stood in for on a CPU: replay is a device launch, and a bucket's own buffers are what the path
    reads."""

    def __init__(self):
        self.replays = 0

    def replay(self) -> None:
        self.replays += 1


def _captured(batch) -> tuple[RowStepGraphs, _FakeGraph]:
    """The graphs of one bucket, as ``capture`` leaves them."""
    graphs = RowStepGraphs([batch["completion_input_ids"].size(1)], _PAD, scheduled_min_log_prob=False)
    graph = _FakeGraph()
    bucket = graphs.lengths[0]
    inputs = build_row_inputs(bucket, _PAD, batch, torch.tensor(1.0), scheduled=False)
    graphs._rows[bucket] = row_graphs._CapturedRow(graph, inputs, torch.zeros(()), {})
    return graphs, graph


class _EagerStep:
    """The eager one-row step the mixin falls through to, standing in for ``Trainer.training_step``."""

    def __init__(self):
        self.eager: list[dict[str, torch.Tensor]] = []
        self.sign_metrics: list[torch.Tensor] = []

    def training_step(self, model, inputs, num_items_in_batch=None):
        self.eager.append(inputs)
        return torch.tensor(1.0)


class _GraphsHost(RowStepGraphMixin, _EagerStep):
    def __init__(self, graphs: RowStepGraphs):
        super().__init__()
        self._row_step_graphs = graphs
        self._live_min_log_prob = None
        self.optimizer = SimpleNamespace()

    def _prepare_inputs(self, inputs):
        return inputs

    def _record_sign_metrics(self, sample_values, advantages, loss_mask):
        self.sign_metrics.append(loss_mask)


def test_a_row_the_buckets_do_not_cover_takes_the_eager_step():
    """A loader that lengthens a row past every captured length must not crash or replay another row's graph."""
    graphs, graph = _captured(_row(1.0, completion=3))
    host = _GraphsHost(graphs)

    loss = host.training_step(tiny_llama(_VOCAB, seed=0), _row(1.0, completion=124), torch.tensor(1.0))

    torch.testing.assert_close(loss, torch.tensor(1.0))
    assert len(host.eager) == 1
    assert graph.replays == 0 and host.sign_metrics == []


def test_a_row_a_bucket_covers_replays_the_graph():
    graphs, graph = _captured(_row(1.0, completion=3))
    host = _GraphsHost(graphs)

    loss = host.training_step(tiny_llama(_VOCAB, seed=0), _row(1.0, completion=2), torch.tensor(1.0))

    torch.testing.assert_close(loss, torch.zeros(()))
    assert graph.replays == 1 and host.eager == []
    assert int(host.sign_metrics[0].sum()) == 2


def _args(**overrides) -> SimpleNamespace:
    return SimpleNamespace(**({"per_device_train_batch_size": 1, "gradient_accumulation_steps": 1} | overrides))


@pytest.mark.parametrize(
    ("overrides", "beta", "dropout", "env", "reason"),
    [
        ({}, 0.0, 0.0, None, None),
        ({"per_device_train_batch_size": 2}, 0.0, 0.0, None, "more than one row"),
        ({}, 0.0, 0.0, "0", "HALO_ROW_STEP_GRAPHS=0"),
        ({"gradient_accumulation_steps": 2}, 0.0, 0.0, None, "gradient_accumulation_steps"),
        ({}, 0.1, 0.0, None, "kl_beta"),
        ({}, 0.0, 0.1, None, "draws random numbers"),
    ],
    ids=["replays", "two-rows", "switched-off", "accumulation", "kl", "dropout"],
)
def test_the_runs_the_graphs_cannot_replay_keep_the_eager_step(monkeypatch, overrides, beta, dropout, env, reason):
    monkeypatch.setattr(row_graphs.torch.cuda, "is_available", lambda: True)
    if env is not None:
        monkeypatch.setenv("HALO_ROW_STEP_GRAPHS", env)
    model = tiny_llama(_VOCAB, seed=0)
    model.config.attention_dropout = dropout
    refusal = resolve_row_step_graphs(_args(**overrides), model, beta, packs_microbatches=False)
    assert refusal is None if reason is None else reason in refusal


def test_a_host_without_cuda_keeps_the_eager_step(monkeypatch):
    monkeypatch.setattr(row_graphs.torch.cuda, "is_available", lambda: False)
    refusal = resolve_row_step_graphs(_args(), tiny_llama(_VOCAB, seed=0), 0.0, packs_microbatches=False)
    assert "single CUDA process" in refusal


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
