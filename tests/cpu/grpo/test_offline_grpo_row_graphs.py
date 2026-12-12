#!/usr/bin/env python
"""Offline GRPO's graphed one-row step on a CPU model: a row right-padded to its bucket trains and scores exactly as the
eager step does, a flash backend's varlen set over that row leaves it training the same step with no host read, the
buckets cover the split's rows, and the runs the graphs cannot replay keep the eager step."""

from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from transformers import modeling_flash_attention_utils as flash_utils

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.model_preparation import apply_family_patches
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.grpo.offline import row_graphs
from halo.trainers.grpo.offline.row_graphs import (
    RowStepGraphMixin,
    RowStepGraphs,
    build_row_inputs,
    dataset_row_lengths,
    dataset_row_shapes,
    load_row,
    resolve_row_step_config,
    resolve_row_step_graphs,
    row_length_buckets,
    row_shape_buckets,
    row_step_completion_head_enabled,
)
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.metrics.world_metrics import WorldMetrics
from tests.common.length_deal import single_process_accelerator, tiny_llama
from tests.common.packed_flash_varlen import AttentionHostReads, hide_kernels, install_reference_flash
from tests.common.segment_isolation import tiny_model

_VOCAB = 64
_PAD = 0
_TOL = {"rtol": 2e-5, "atol": 2e-6}
_FLASH = "flash_attention_2"
# The transformers module globals the reference kernels and the derivation counters rebind.
_FLASH_STATE = (
    "_loaded_implementation",
    "_flash_fn",
    "_flash_varlen_fn",
    "_flash_with_kvcache_fn",
    "_process_flash_kwargs_fn",
    "_is_packed_sequence",
    "_prepare_from_posids",
    "_upad_input",
)
_BUCKET = 24


@pytest.fixture
def flash_model(monkeypatch):
    """A tiny Qwen3 on a flash backend, patched as the load patches it, with the flash path restored after."""
    for name in _FLASH_STATE:
        monkeypatch.setattr(flash_utils, name, getattr(flash_utils, name))
    model = tiny_model("qwen3", _FLASH)
    apply_family_patches(model.config, _FLASH)
    return model


def _host(min_log_prob: float | None, model=None) -> OfflineGRPOTrainer:
    """The surface ``compute_loss`` and ``_row_step`` read, over a CPU model, without a run."""
    host = object.__new__(OfflineGRPOTrainer)
    host.model = tiny_llama(_VOCAB, seed=0) if model is None else model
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


def test_the_flash_row_inputs_carry_a_varlen_set_over_the_padded_row():
    """One segment over the bucket, whose padding follows every real token, at host-int max lengths."""
    batch = _row(1.0, completion=6)
    normalizer = torch.tensor(9.0)

    inputs = build_row_inputs(_BUCKET, _PAD, batch, normalizer, scheduled=False, flash=True)

    varlen = inputs.varlen_kwargs
    assert varlen["cu_seq_lens_q"].tolist() == [0, _BUCKET]
    assert varlen["cu_seq_lens_k"] is varlen["cu_seq_lens_q"]
    assert varlen["cu_seq_lens_q"].dtype == torch.int32
    assert (varlen["max_length_q"], varlen["max_length_k"]) == (_BUCKET, _BUCKET)
    assert build_row_inputs(_BUCKET, _PAD, batch, normalizer, scheduled=False).varlen_kwargs == {}


def _flash_row_step(host: OfflineGRPOTrainer, model, flash: bool) -> tuple[torch.Tensor, list, dict, list[str]]:
    """One row step over the reference flash kernels: the loss, the kernels' calls, the per-layer derivations and the
    reads of device state the attention interface made."""
    batch = _row(1.0, completion=6)
    normalizer = torch.tensor(9.0)
    inputs = build_row_inputs(_BUCKET, _PAD, batch, normalizer, scheduled=False, flash=flash)
    load_row(inputs, _PAD, batch, normalizer, None)
    model.zero_grad(set_to_none=True)
    kernels, counts = install_reference_flash(attn_implementation=_FLASH)
    reads = AttentionHostReads()
    reads.attending(_FLASH)
    hide_kernels(reads)
    with reads:
        loss, _ = host._row_step(model, inputs)
    return loss, kernels.calls, counts, reads.reads


def test_a_graphed_flash_row_step_reads_no_device_state(flash_model):
    """The handed-over set is what keeps a replay legal: left to derive one, every layer reads the device. It spans the
    whole padded row, whose padding sits after every real token, so the step trains what SDPA's does."""
    host = _host(None, model=flash_model)
    layers = flash_model.config.num_hidden_layers

    handed_loss, handed_calls, handed_counts, handed_reads = _flash_row_step(host, flash_model, flash=True)
    derived_loss, derived_calls, derived_counts, derived_reads = _flash_row_step(host, flash_model, flash=False)
    flash_model.config._attn_implementation = "sdpa"
    try:
        sdpa_loss, _, _, _ = _flash_row_step(host, flash_model, flash=False)
    finally:
        flash_model.config._attn_implementation = _FLASH

    assert handed_reads == []
    assert handed_counts["_is_packed_sequence"] == 0
    assert derived_counts["_is_packed_sequence"] == len(derived_reads) == layers
    assert [call[0] for call in handed_calls] == ["varlen"] * layers
    assert [list(bounds) for bounds in handed_calls[0][1:3]] == [[0, _BUCKET], [0, _BUCKET]]
    assert handed_calls[0][3:5] == (_BUCKET, _BUCKET)
    assert [call[0] for call in derived_calls] == ["dense"] * layers
    torch.testing.assert_close(handed_loss, derived_loss, **_TOL)
    torch.testing.assert_close(handed_loss, sdpa_loss, **_TOL)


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


def test_the_config_alone_names_the_refusals_the_model_load_reads(monkeypatch):
    """The pre-load check reads no device and no model, so a script can pick an attention backend from it."""
    monkeypatch.setattr(row_graphs.torch.cuda, "is_available", lambda: False)
    assert resolve_row_step_config(_args(), 0.0, packs_microbatches=False) is None
    monkeypatch.setenv("HALO_ROW_STEP_GRAPHS", "0")
    assert resolve_row_step_config(_args(), 0.0, False) == "HALO_ROW_STEP_GRAPHS=0"
    monkeypatch.setenv("HALO_ROW_STEP_GRAPHS", "1")
    assert "kl_beta" in resolve_row_step_config(_args(), 0.1, False)
    assert "more than one row" in resolve_row_step_config(_args(per_device_train_batch_size=2), 0.0, False)
    assert "more than one row" in resolve_row_step_config(_args(), 0.0, True)


@pytest.mark.parametrize("advantage", [1.0, -1.0], ids=["positive", "negative"])
@pytest.mark.parametrize("min_log_prob", [None, -4.15], ids=["unclamped", "clamped"])
def test_completion_only_row_head_matches_eager_and_projects_only_completion_width(
    monkeypatch, advantage, min_log_prob
):
    """The completion-only head gathers only ``completion_width`` hidden states into ``lm_head``, matching the eager
    step's loss, parameter gradients and completion log-probs while skipping prompt and right-pad projections."""
    host = _host(min_log_prob)
    batch = _row(advantage, completion=6)
    normalizer = torch.tensor(9.0)

    eager = host.compute_loss(host.model, batch, num_items_in_batch=normalizer)
    eager.backward()
    eager_grads = _grads(host.model)
    eager_logps = host._get_per_token_logps(host.model, *host._joined_rows(batch)).detach()

    projected_widths: list[int] = []
    head_proj = host._head_projector(host.model)
    orig_project = type(head_proj).project

    def spy_project(self, scaled, *dropped):
        projected_widths.append(scaled.size(1))
        return orig_project(self, scaled, *dropped)

    monkeypatch.setattr(type(head_proj), "project", spy_project)

    inputs = build_row_inputs(24, _PAD, batch, normalizer, scheduled=min_log_prob is not None, completion_width=8)
    load_row(inputs, _PAD, batch, normalizer, min_log_prob)
    loss, sample_values = host._row_step(host.model, inputs)

    assert projected_widths == [8], f"expected head to project only 8 completion slots, got {projected_widths}"
    torch.testing.assert_close(loss, eager.detach(), **_TOL)
    for got, want in zip(_grads(host.model), eager_grads, strict=True):
        torch.testing.assert_close(got, want, **_TOL)
    scored = sample_values["logps_unclamped"][inputs.loss_mask.bool()]
    torch.testing.assert_close(scored, eager_logps.flatten(), **_TOL)


def test_completion_only_flash_row_step_reads_no_device_state(flash_model):
    host = _host(None, model=flash_model)
    batch = _row(1.0, completion=6)
    normalizer = torch.tensor(9.0)
    inputs = build_row_inputs(_BUCKET, _PAD, batch, normalizer, scheduled=False, flash=True, completion_width=8)
    load_row(inputs, _PAD, batch, normalizer, None)
    flash_model.zero_grad(set_to_none=True)
    _, counts = install_reference_flash(attn_implementation=_FLASH)
    reads = AttentionHostReads()
    reads.attending(_FLASH)
    hide_kernels(reads)
    with reads:
        loss, _ = host._row_step(flash_model, inputs)

    full_loss, _, _, _ = _flash_row_step(host, flash_model, flash=True)
    assert reads.reads == []
    assert counts["_is_packed_sequence"] == 0
    torch.testing.assert_close(loss, full_loss, **_TOL)


def test_row_shape_buckets_and_env_switch(monkeypatch):
    split = Dataset.from_dict(
        {"prompt_input_ids": [[1] * 200, [1] * 100, [1] * 50], "completion_input_ids": [[2] * 50, [2] * 300, []]}
    )
    shapes = dataset_row_shapes(split)
    assert shapes == [(51, 1), (250, 50), (400, 300)]
    assert row_shape_buckets(shapes, length_bucket=128, completion_bucket=256) == [
        (128, 127),
        (256, 255),
        (512, 511),
    ]
    assert row_shape_buckets([(700, 200)], length_bucket=128, completion_bucket=256) == [(768, 256)]
    assert row_step_completion_head_enabled() is True
    monkeypatch.setenv("HALO_ROW_STEP_COMPLETION_HEAD", "0")
    assert row_step_completion_head_enabled() is False


def test_row_graphs_skip_foreach_zero_when_adamw_bf16_zeroed_grads_in_step(monkeypatch):
    model = tiny_llama(_VOCAB, seed=0).to(torch.bfloat16)
    opt = AdamWBF16(model.named_parameters(), lr=1e-2)
    batch = _row(1.0, completion=3)
    graphs, _ = _captured(batch)
    grads = [torch.ones_like(p) for p in model.parameters()]
    graphs._grads = list(zip(model.parameters(), grads, strict=True))
    host = _GraphsHost(graphs)
    host.optimizer = opt

    # Step 1: replay attaches & zeroes grads, arms defer_zero_grad; optimizer.step() zeros them in step.
    host.training_step(model, batch, torch.tensor(1.0))
    for g in grads:
        g.fill_(2.0)
    opt.step()
    model.zero_grad(set_to_none=True)

    foreach_calls = []
    orig_foreach_zero = torch._foreach_zero_

    def spy_foreach_zero(tensors):
        foreach_calls.append(len(tensors))
        return orig_foreach_zero(tensors)

    monkeypatch.setattr(torch, "_foreach_zero_", spy_foreach_zero)
    # Step 2: grads were zeroed in AdamWBF16.step -> _attach_grads must NOT call _foreach_zero_.
    host.training_step(model, batch, torch.tensor(1.0))
    assert foreach_calls == []
    assert all(p.grad is g for p, g in graphs._grads)

    # Without an intervening fused zero-grad step, detaching grads forces _foreach_zero_ on replay.
    model.zero_grad(set_to_none=True)
    host.training_step(model, batch, torch.tensor(1.0))
    assert foreach_calls == [len(grads)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
