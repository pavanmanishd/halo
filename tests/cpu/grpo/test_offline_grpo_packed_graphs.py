#!/usr/bin/env python
"""Offline GRPO's flat-packed multi-row CUDA-graph step on CPU: exact loss, gradient and sign-metric parity against
eager across loss types and formulations, zero host reads on flash and SDPA, pinned ring reuse, and refusals."""

from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from transformers import masking_utils
from transformers import modeling_flash_attention_utils as flash_utils

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.attention.backend_setup import (
    packed_mask_without_host_read,
    patch_transformers_packed_sequence_probe,
)
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.grpo.logprob_scoring import dense_row_spans
from halo.trainers.grpo.objective.offline_loss import offline_loss_normalizer
from halo.trainers.grpo.offline import packed_graphs
from halo.trainers.grpo.offline.packed_graphs import (
    PackedBucket,
    PackedStepGraphs,
    build_packed_step_inputs,
    load_packed_step,
    packed_buckets,
    packed_step_direct_head_enabled,
    resolve_packed_step_graphs,
    split_micro_batch_layouts,
    split_row_lengths,
)
from halo.trainers.grpo.offline.step_graphs import CapturedStepGraphMixin, _CapturedStep
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.metrics.world_metrics import WorldMetrics
from tests.common.length_deal import single_process_accelerator, tiny_llama
from tests.common.packed_flash_varlen import AttentionHostReads, hide_kernels, install_reference_flash
from tests.common.segment_isolation import tiny_model

_VOCAB = 64
_PAD = 0
_TOL = {"rtol": 2e-5, "atol": 2e-6}
_FLASH = "flash_attention_2"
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


@pytest.fixture
def flash_model(monkeypatch):
    for name in _FLASH_STATE:
        monkeypatch.setattr(flash_utils, name, getattr(flash_utils, name))
    monkeypatch.setattr(masking_utils, "_preprocess_mask_arguments", masking_utils._preprocess_mask_arguments)
    model = tiny_model("qwen3", _FLASH)
    apply_family_patches(model.config, _FLASH)
    return model


def _host(
    *,
    min_log_prob: float | None = None,
    loss_type: str = "dapo",
    pg: str = "prob_weighted",
    model=None,
) -> OfflineGRPOTrainer:
    host = object.__new__(OfflineGRPOTrainer)
    host.model = tiny_llama(_VOCAB, seed=0) if model is None else model
    host.args = SimpleNamespace(policy_gradient_formulation=pg)
    host.accelerator = SimpleNamespace(**vars(single_process_accelerator()), backward=lambda loss: loss.backward())
    host.parallelism_config = ParallelismConfig()
    host.temperature = 1.0
    host.beta = 0.0
    host.loss_type = loss_type
    host.max_completion_length = 16
    host.min_log_prob = min_log_prob
    host._use_chunked_grpo_logprobs = False
    host._packs_microbatches = True
    host._pp_runner = None
    host._precompute_reference = False
    host._peft_has_been_casted_to_bf16 = False
    host._sign_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    return host


def _batch(
    rows: list[tuple[int, int, float, int]],
    *,
    seed: int = 11,
) -> dict[str, torch.Tensor]:
    """Collated micro-batch from ``(prompt_len, comp_len, advantage, group_size)`` rows."""
    gen = torch.Generator().manual_seed(seed)
    features = [
        {
            "prompt_input_ids": torch.randint(1, _VOCAB, (p_len,), generator=gen).tolist(),
            "completion_input_ids": torch.randint(1, _VOCAB, (c_len,), generator=gen).tolist() if c_len else [],
            "group_id": idx // 2,
            "group_size": g_size,
            "advantage": adv,
        }
        for idx, (p_len, c_len, adv, g_size) in enumerate(rows)
    ]
    return OfflineGRPODataCollatorWithPadding(pad_token_id=_PAD)(features)


def _normalizer(batch: dict[str, torch.Tensor], loss_type: str, max_comp: int = 16) -> torch.Tensor:
    counts = batch["completion_attention_mask"].sum(dim=1, dtype=torch.float32)
    return offline_loss_normalizer(counts, batch["group_size"], loss_type=loss_type, max_completion_length=max_comp)


def _grads(model) -> list[torch.Tensor]:
    grads = [param.grad.clone() for param in model.parameters()]
    model.zero_grad(set_to_none=True)
    return grads


@pytest.mark.parametrize("loss_type", ["dapo", "grpo", "dr_grpo"])
@pytest.mark.parametrize("pg", ["prob_weighted", "reinforce"])
@pytest.mark.parametrize("min_log_prob", [None, -4.15], ids=["unclamped", "clamped"])
@pytest.mark.parametrize("direct_head", [True, False], ids=["direct-head", "chunked-head"])
def test_flat_packed_step_matches_eager_loss_grads_and_sign_metrics(
    monkeypatch, loss_type, pg, min_log_prob, direct_head
):
    monkeypatch.setenv("HALO_PACKED_STEP_DIRECT_HEAD", "1" if direct_head else "0")
    batch = _batch([(4, 6, 1.2, 2), (6, 2, -0.8, 4), (3, 0, 0.5, 2), (5, 5, -1.5, 4)])
    normalizer = _normalizer(batch, loss_type)

    eager_host = _host(min_log_prob=min_log_prob, loss_type=loss_type, pg=pg)
    eager_loss = eager_host.compute_loss(eager_host.model, batch, num_items_in_batch=normalizer)
    eager_loss.backward()
    eager_grads = _grads(eager_host.model)
    eager_metrics = eager_host._sign_metrics["train"].flush()

    packed_host = _host(min_log_prob=min_log_prob, loss_type=loss_type, pg=pg)
    head_proj = packed_host._head_projector(packed_host.model)
    projected_tokens: list[int] = []
    orig_project = type(head_proj).project

    def spy_project(self, scaled, *dropped):
        projected_tokens.append(scaled.size(1))
        return orig_project(self, scaled, *dropped)

    monkeypatch.setattr(type(head_proj), "project", spy_project)

    mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1)
    spans, completions = dense_row_spans(mask, batch["completion_input_ids"].size(1))
    # Total packed tokens = 10 + 8 + 3 + 10 = 31; total completions = 6 + 2 + 0 + 5 = 13.
    # Notice 16 flat completion slots << 4 * 6 = 24 rectangular slots!
    bucket = PackedBucket(tokens=40, comp_tokens=16)
    inputs = build_packed_step_inputs(
        bucket, _PAD, len(spans), batch, normalizer, scheduled=min_log_prob is not None, segment_index=False
    )
    load_packed_step(inputs, _PAD, batch, spans, completions, normalizer, min_log_prob, loss_type=loss_type)

    loss, sample_values = packed_host._packed_step(packed_host.model, inputs)
    packed_host._record_flat_sign_metrics(sample_values, inputs.advantages, inputs.token_mask, inputs.token_row)
    packed_metrics = packed_host._sign_metrics["train"].flush()

    if direct_head:
        assert projected_tokens == [16]
    else:
        assert projected_tokens == []

    torch.testing.assert_close(loss, eager_loss.detach(), **_TOL)
    for got, want in zip(_grads(packed_host.model), eager_grads, strict=True):
        torch.testing.assert_close(got, want, **_TOL)
    assert eager_grads[0].abs().sum() > 0
    assert packed_metrics.keys() == eager_metrics.keys()
    for key in eager_metrics:
        assert packed_metrics[key] == pytest.approx(eager_metrics[key], rel=2e-5, abs=2e-6), key


def test_packed_step_on_flash_reads_no_device_state_and_matches_sdpa(flash_model):
    batch = _batch([(5, 4, 1.0, 2), (4, 6, -1.0, 2), (6, 3, 0.5, 2)])
    normalizer = _normalizer(batch, "dapo")
    mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1)
    spans, completions = dense_row_spans(mask, batch["completion_input_ids"].size(1))

    host = _host(model=flash_model)
    bucket = PackedBucket(tokens=36, comp_tokens=16)
    inputs = build_packed_step_inputs(bucket, _PAD, 3, batch, normalizer, scheduled=False, segment_index=False)
    load_packed_step(inputs, _PAD, batch, spans, completions, normalizer, None, loss_type="dapo")

    flash_model.zero_grad(set_to_none=True)
    kernels, counts = install_reference_flash(attn_implementation=_FLASH)
    reads = AttentionHostReads()
    reads.attending(_FLASH)
    hide_kernels(reads)
    with packed_mask_without_host_read(), reads:
        flash_loss, _ = host._packed_step(flash_model, inputs)
    flash_grads = _grads(flash_model)

    flash_model.config._attn_implementation = "sdpa"
    try:
        with packed_mask_without_host_read():
            sdpa_loss, _ = host._packed_step(flash_model, inputs)
        sdpa_grads = _grads(flash_model)
    finally:
        flash_model.config._attn_implementation = _FLASH

    layers = flash_model.config.num_hidden_layers
    assert reads.reads == []
    assert counts["_is_packed_sequence"] == 0
    assert [call[0] for call in kernels.calls] == ["varlen"] * layers
    assert kernels.calls[0][3:5] == (36 - 3, 36 - 3)
    torch.testing.assert_close(flash_loss, sdpa_loss, **_TOL)
    for got, want in zip(flash_grads, sdpa_grads, strict=True):
        torch.testing.assert_close(got, want, **_TOL)


def test_packed_mask_without_host_read_works_under_probe_wrapper(monkeypatch):
    """Regression guard: ``patch_transformers_packed_sequence_probe`` wraps ``_preprocess_mask_arguments``, and
    ``packed_mask_without_host_read`` must unwrap it before inspecting ``co_names``."""
    monkeypatch.setattr(masking_utils, "_preprocess_mask_arguments", masking_utils._preprocess_mask_arguments)
    patch_transformers_packed_sequence_probe()
    orig = masking_utils.find_packed_sequence_indices
    with packed_mask_without_host_read():
        assert masking_utils.find_packed_sequence_indices is not orig
    assert masking_utils.find_packed_sequence_indices is orig


def test_reloaded_packed_bucket_drops_previous_microbatch_across_ring_slots():
    batch_long = _batch([(5, 6, 1.0, 2), (6, 5, -1.0, 2)], seed=1)
    batch_short = _batch([(3, 2, 0.5, 2), (4, 1, -0.5, 2)], seed=2)
    norm = torch.tensor(1.0)
    bucket = PackedBucket(tokens=32, comp_tokens=16)
    inputs = build_packed_step_inputs(bucket, _PAD, 2, batch_long, norm, scheduled=False, segment_index=True)

    # Initial warmup segments must be strictly increasing with trailing padding segment.
    assert inputs.rows.kwargs["cu_seq_lens_q"].tolist() == [0, 1, 2, 32]
    assert inputs.rows.kwargs["max_length_q"] == 30

    for batch in (batch_long, batch_short, batch_short):
        mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1)
        spans, completions = dense_row_spans(mask, batch["completion_input_ids"].size(1))
        load_packed_step(inputs, _PAD, batch, spans, completions, norm, None, loss_type="dapo")

    # After batch_short: row 0 = 5 tokens (2 comp), row 1 = 5 tokens (1 comp), total = 10 tokens, 3 comp.
    assert inputs.rows.kwargs["cu_seq_lens_q"].tolist() == [0, 5, 10, 32]
    assert inputs.rows.input_ids[0, 10:].eq(_PAD).all()
    assert inputs.rows.kwargs["seq_idx"][0, 10:].eq(2).all()
    assert int(inputs.token_mask.sum()) == 3
    assert inputs.token_mask[3:].eq(0).all()
    assert inputs.token_weights[3:].eq(0).all()
    assert inputs.token_row[:3].tolist() == [0, 0, 1]
    assert inputs.token_row[3:].eq(0).all()


def test_packed_buckets_and_multi_epoch_split_layouts():
    split = Dataset.from_dict(
        {
            "prompt_input_ids": [[1] * 100, [1] * 200, [1] * 150, [1] * 120],
            "completion_input_ids": [[2] * 50, [], [2] * 80, [2] * 40],
        }
    )
    row_tokens, row_comps = split_row_lengths(split)
    assert row_tokens == [150, 201, 230, 160]
    assert row_comps == [50, 0, 80, 40]

    args = SimpleNamespace(seed=7, data_seed=7, max_steps=5)
    layouts = split_micro_batch_layouts(args, [0, 0, 1, 1], split, batch_size=2)
    # 4 rows / batch_size 2 = 2 batches per epoch -> 5 steps spans 3 epochs.
    assert len(layouts) == 5

    buckets = packed_buckets([(511, 200), (512, 300), (510, 400)], token_bucket=512, completion_bucket=256)
    # 511 + 1 = 512 -> 512; 512 + 1 = 513 -> 1024.
    assert buckets == [PackedBucket(512, 512), PackedBucket(1024, 512)]


class _FakeGraph:
    def __init__(self):
        self.replays = 0

    def replay(self) -> None:
        self.replays += 1


class _EagerStep:
    def __init__(self):
        self.eager: list[dict[str, torch.Tensor]] = []
        self.flat_metrics: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.prepare_calls = 0

    def training_step(self, model, inputs, num_items_in_batch=None):
        self.eager.append(inputs)
        return torch.tensor(1.0)


class _PackedHost(CapturedStepGraphMixin, _EagerStep):
    def __init__(self, graphs: PackedStepGraphs):
        super().__init__()
        self._captured_step_graphs = graphs
        self._live_min_log_prob = None
        self.optimizer = SimpleNamespace()

    def _prepare_inputs(self, inputs):
        self.prepare_calls += 1
        return inputs

    def _record_flat_sign_metrics(self, sample_values, advantages, mask, token_row):
        self.flat_metrics.append((mask.clone(), token_row.clone()))


def _captured_packed(batch, *, bucket: PackedBucket) -> tuple[PackedStepGraphs, _FakeGraph]:
    rows = batch["prompt_input_ids"].size(0)
    graphs = PackedStepGraphs(
        [bucket], _PAD, rows, scheduled_min_log_prob=False, segment_index=False, loss_type="dapo"
    )
    graph = _FakeGraph()
    inputs = build_packed_step_inputs(
        bucket, _PAD, rows, batch, torch.tensor(1.0), scheduled=False, segment_index=False
    )
    graphs._steps[bucket] = _CapturedStep(graph, inputs, torch.zeros(()), {})
    return graphs, graph


def test_packed_graphs_skip_prepare_inputs_on_replay_and_fall_through_uncovered():
    batch = _batch([(4, 3, 1.0, 2), (5, 2, -1.0, 2)])
    graphs, graph = _captured_packed(batch, bucket=PackedBucket(tokens=24, comp_tokens=8))
    host = _PackedHost(graphs)
    model = tiny_llama(_VOCAB, seed=0)

    # Covered micro-batch replays directly from host inputs without calling _prepare_inputs.
    loss = host.training_step(model, batch, torch.tensor(1.0))
    torch.testing.assert_close(loss, torch.zeros(()))
    assert graph.replays == 1
    assert host.prepare_calls == 0
    assert host.eager == []
    assert int(host.flat_metrics[0][0].sum()) == 5

    # Uncovered row count (3 rows vs 2) falls through to eager.
    three_rows = _batch([(4, 2, 1.0, 2), (4, 2, -1.0, 2), (4, 2, 0.5, 2)])
    loss = host.training_step(model, three_rows, torch.tensor(1.0))
    torch.testing.assert_close(loss, torch.tensor(1.0))
    assert len(host.eager) == 1 and graph.replays == 1

    # Uncovered token count (24 tokens leaves no room for trailing pad in 24-token bucket) falls through to eager.
    too_long = _batch([(10, 2, 1.0, 2), (10, 2, -1.0, 2)])
    loss = host.training_step(model, too_long, torch.tensor(1.0))
    torch.testing.assert_close(loss, torch.tensor(1.0))
    assert len(host.eager) == 2 and graph.replays == 1


def test_packed_graphs_skip_foreach_zero_when_adamw_bf16_zeroed_grads_in_step(monkeypatch):
    model = tiny_llama(_VOCAB, seed=0).to(torch.bfloat16)
    opt = AdamWBF16(model.named_parameters(), lr=1e-2)
    batch = _batch([(4, 3, 1.0, 2), (5, 2, -1.0, 2)])
    graphs, _ = _captured_packed(batch, bucket=PackedBucket(tokens=24, comp_tokens=8))
    grads = [torch.ones_like(p) for p in model.parameters()]
    graphs._grads = list(zip(model.parameters(), grads, strict=True))
    host = _PackedHost(graphs)
    host.optimizer = opt

    host.training_step(model, batch, torch.tensor(1.0))
    for g in grads:
        g.fill_(1.5)
    opt.step()
    model.zero_grad(set_to_none=True)

    foreach_calls = []
    orig = torch._foreach_zero_

    def spy_foreach_zero(tensors):
        foreach_calls.append(len(tensors))
        return orig(tensors)

    monkeypatch.setattr(torch, "_foreach_zero_", spy_foreach_zero)
    host.training_step(model, batch, torch.tensor(1.0))
    assert foreach_calls == []
    assert all(p.grad is g for p, g in graphs._grads)


@pytest.mark.parametrize(
    ("packs", "accum", "beta", "dropout", "env", "reason"),
    [
        (True, 1, 0.0, 0.0, None, None),
        (False, 1, 0.0, 0.0, None, "do not pack"),
        (True, 1, 0.0, 0.0, "0", "HALO_PACKED_STEP_GRAPHS=0"),
        (True, 2, 0.0, 0.0, None, "gradient_accumulation_steps"),
        (True, 1, 0.1, 0.0, None, "kl_beta"),
        (True, 1, 0.0, 0.1, None, "draws random numbers"),
    ],
    ids=["replays", "unpacked", "switched-off", "accumulation", "kl", "dropout"],
)
def test_packed_step_refusals_and_env_switches(monkeypatch, packs, accum, beta, dropout, env, reason):
    monkeypatch.setattr(packed_graphs.torch.cuda, "is_available", lambda: True)
    if env is not None:
        monkeypatch.setenv("HALO_PACKED_STEP_GRAPHS", env)
    model = tiny_llama(_VOCAB, seed=0)
    model.config.attention_dropout = dropout
    args = SimpleNamespace(gradient_accumulation_steps=accum)
    refusal = resolve_packed_step_graphs(args, model, beta, packs_microbatches=packs)
    assert refusal is None if reason is None else reason in refusal

    assert packed_step_direct_head_enabled() is True
    monkeypatch.setenv("HALO_PACKED_STEP_DIRECT_HEAD", "0")
    assert packed_step_direct_head_enabled() is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
