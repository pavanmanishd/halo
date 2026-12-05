#!/usr/bin/env python
"""Offline GRPO's packed training micro-batch on a CPU model: the scorer that flattens a batch scores and trains each
row as the padded forward does, the gathered positions come off the collated mask, and a run whose family cannot pack
keeps the padded forward with one rank-0 line saying why."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import modeling_flash_attention_utils as flash_utils

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.attention.selection import uses_fa4_dedicated_head_dim
from halo.models.segment_markers import SegmentMarkers
from halo.trainers.grpo.logprob_scoring import dense_row_spans
from halo.trainers.grpo.offline.packed_rows import resolve_packed_train_rows
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.packed_forward import build_packed_rows
from tests.common.length_deal import ragged_round, single_process_accelerator, stacked, tiny_llama
from tests.common.offline_grpo import ROW_POSITION_FAMILIES, make_offline_tokenizer, offline_grpo_dataset
from tests.common.tiny_models import (
    TINY_DENSE_ATTENTION_FAMILIES,
    TINY_DENSE_FAMILIES,
    TINY_MOE_FAMILIES,
    tiny_family_model,
)

_VOCAB = 64
_PROMPTS = (3, 1, 5, 2, 4)
_COMPLETIONS = (4, 2, 1, 5, 3)
_TOL = {"rtol": 2e-4, "atol": 2e-5}


def _round() -> tuple[torch.Tensor, torch.Tensor, int]:
    return stacked(ragged_round(list(_PROMPTS), list(_COMPLETIONS), vocab=_VOCAB, seed=3))


def _host(packed: bool, model=None) -> OfflineGRPOTrainer:
    """Offline GRPO's scorer over a CPU model, without a run: ``_get_per_token_logps`` reads only these."""
    host = object.__new__(OfflineGRPOTrainer)
    host.model = tiny_llama(_VOCAB, seed=0) if model is None else model
    host.accelerator = single_process_accelerator()
    host.temperature = 1.0
    host._use_chunked_grpo_logprobs = False
    host._packs_microbatches = packed
    host._pp_runner = None
    return host


def _features() -> list[dict]:
    """Two groups of completions over prompts of different lengths, as the dataset's rows reach the collator."""
    prompts = (3, 5, 2)
    completions = (4, 2, 5)
    generator = torch.Generator().manual_seed(5)
    return [
        {
            "prompt_input_ids": torch.randint(1, _VOCAB, (prompt,), generator=generator).tolist(),
            "completion_input_ids": torch.randint(1, _VOCAB, (completion,), generator=generator).tolist(),
            "group_id": index % 2,
            "group_size": 2,
            "advantage": 1.0 if index % 2 == 0 else -1.0,
        }
        for index, (prompt, completion) in enumerate(zip(prompts, completions, strict=True))
    ]


def test_a_packed_micro_batch_scores_every_row_as_the_padded_forward_does():
    ids, mask, keep = _round()
    dense_host, packed_host = _host(False), _host(True)
    calls = []
    backbone = packed_host.model.model.forward
    packed_host.model.model.forward = lambda *args, **kwargs: calls.append(
        tuple(kwargs["input_ids"].shape)
    ) or backbone(*args, **kwargs)
    with torch.no_grad():
        dense = dense_host._get_per_token_logps(dense_host.model, ids, mask, keep)
        packed = packed_host._get_per_token_logps(packed_host.model, ids, mask, keep)
    assert len(calls) == 1 and calls[0][0] == 1, f"the rows must reach the backbone as one flattened call, got {calls}"
    scored = mask[:, -keep:].bool()
    torch.testing.assert_close(packed[scored], dense[scored], **_TOL)
    assert dense.abs().sum() > 0


def test_a_packed_micro_batch_trains_as_the_padded_forward_does():
    ids, mask, keep = _round()
    grads = {}
    for packed in (False, True):
        host = _host(packed)
        logps = host._get_per_token_logps(host.model, ids, mask, keep)
        (logps * mask[:, -keep:]).sum().backward()
        grads[packed] = [p.grad.clone() for p in host.model.parameters() if p.grad is not None]
    assert grads[True] and len(grads[True]) == len(grads[False])
    for got, want in zip(grads[True], grads[False], strict=True):
        torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-5)


class _FlashCalls:
    """transformers' flash seam on CPU: per-document causal SDPA, recording the kernel and the determinism each call
    was handed."""

    def __init__(self):
        self.calls: list[tuple[str, bool | None]] = []

    def dense(self, q, k, v, causal=False, softmax_scale=None, deterministic=None):
        self.calls.append(("dense", deterministic))
        out = F.scaled_dot_product_attention(
            *(x.transpose(1, 2) for x in (q, k, v)), is_causal=causal, scale=softmax_scale, enable_gqa=True
        )
        return out.transpose(1, 2)

    def varlen(
        self,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q=None,
        max_seqlen_k=None,
        causal=False,
        softmax_scale=None,
        deterministic=None,
    ):
        self.calls.append(("varlen", deterministic))
        bounds = cu_seqlens_q.tolist()
        return torch.cat(
            [
                F.scaled_dot_product_attention(
                    *(x[start:end].transpose(0, 1)[None] for x in (q, k, v)),
                    is_causal=causal,
                    scale=softmax_scale,
                    enable_gqa=True,
                )[0].transpose(0, 1)
                for start, end in zip(bounds[:-1], bounds[1:], strict=True)
            ]
        )


@pytest.fixture
def flash_calls(monkeypatch):
    """The kernels transformers' flash path imports, as CPU stand-ins recording the ``deterministic`` they are handed."""
    calls = _FlashCalls()
    monkeypatch.setattr(
        flash_utils,
        "_lazy_imports",
        lambda *_args, **_kwargs: (
            calls.dense,
            calls.varlen,
            None,
            flash_utils._pad_input,
            flash_utils._unpad_input,
        ),
    )
    monkeypatch.setattr(flash_utils, "_loaded_implementation", None)
    monkeypatch.delenv("FLASH_ATTENTION_DETERMINISTIC", raising=False)
    return calls


@pytest.mark.parametrize("deterministic", [False, True], ids=["default", "deterministic-run"])
def test_a_packed_micro_batch_takes_the_runs_determinism_switch(flash_calls, monkeypatch, deterministic):
    """The varlen backward accumulates dq with atomics unless asked for the deterministic mode. The packed call reads
    ``FLASH_ATTENTION_DETERMINISTIC`` as the padded forward does, so a deterministic run keeps its fixed order and a
    default one scatters the step's loss between identical launches as the base does."""
    if deterministic:
        monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", "1")
    ids, mask, keep = _round()
    for packed in (False, True):
        model = tiny_llama(_VOCAB, seed=0)
        model.config._attn_implementation = "flash_attention_2"
        host = _host(packed, model)
        host._use_chunked_grpo_logprobs = True
        flash_calls.calls.clear()
        with torch.no_grad():
            host._get_per_token_logps(model, ids, mask, keep)
        assert flash_calls.calls, f"the {'packed' if packed else 'padded'} forward reached no flash kernel"
        assert all(asked is deterministic for _, asked in flash_calls.calls), flash_calls.calls


def test_a_fa4_head_dim_256_packed_call_leaves_the_deterministic_mode_unasked():
    """FA4's dedicated head_dim-256 backward has no validated deterministic mode, so the packed call leaves it unasked."""
    model = tiny_family_model(
        TINY_DENSE_ATTENTION_FAMILIES["gemma3_text"], overrides={"layer_types": ["full_attention"] * 8}
    )
    model.config._attn_implementation = "flash_attention_4"
    assert uses_fa4_dedicated_head_dim(model.config)
    ids, mask, keep = _round()
    spans, n_comps = dense_row_spans(mask, keep)
    rows = build_packed_rows(ids, spans, [max(count, 1) for count in n_comps], SegmentMarkers())
    calls = []
    total = rows.input_ids.shape[1]
    model.model.forward = lambda *args, **kwargs: calls.append(kwargs) or SimpleNamespace(
        last_hidden_state=torch.zeros(1, total, model.config.hidden_size)
    )
    _host(True, model)._packed_hidden_state(model, rows)
    assert calls and "deterministic" not in calls[0]


def test_the_collated_mask_gathers_each_rows_completion_into_the_flattened_row():
    """The spans, positions and scored hidden positions the packed call builds from the collator's own mask."""
    batch = OfflineGRPODataCollatorWithPadding(pad_token_id=0)(_features())
    ids, mask, keep = OfflineGRPOTrainer._joined_rows(batch)
    spans, completions = dense_row_spans(mask, keep)
    widths = [max(count, 1) for count in completions]
    rows = build_packed_rows(ids, spans, widths, SegmentMarkers())

    real = [ids[row][mask[row].bool()].tolist() for row in range(ids.size(0))]
    assert rows.input_ids.tolist() == [[token for row in real for token in row]]
    assert rows.position_ids.tolist() == [[position for row in real for position in range(len(row))]]
    lengths = torch.tensor([len(row) for row in real]).cumsum(0).tolist()
    assert rows.hidden_index.tolist() == [
        position for end, width in zip(lengths, widths, strict=True) for position in range(end - 1 - width, end - 1)
    ]
    offsets = torch.tensor(widths).cumsum(0).tolist()
    for row, width in enumerate(widths):
        block = rows.hidden_index[offsets[row] - width : offsets[row]].tolist()
        assert [int(rows.input_ids[0, index]) for index in block] == real[row][-width - 1 : -1]


def test_a_packed_call_scores_a_position_scaled_tower_as_its_per_row_path_does():
    """The llama-4 query scale reads position_ids, so a row whose left pad crosses the scale's step must score in the
    flattened call as it does forwarded alone."""
    family, overrides, _prompts, attn = ROW_POSITION_FAMILIES["mistral4"]
    model = tiny_family_model(family, overrides=overrides)
    model.config._attn_implementation = attn
    vocab = model.config.get_text_config().vocab_size
    generator = torch.Generator().manual_seed(1)
    features = [
        {
            "prompt_input_ids": torch.randint(1, vocab, (prompt,), generator=generator).tolist(),
            "completion_input_ids": torch.randint(1, vocab, (completion,), generator=generator).tolist(),
            "group_id": index,
            "group_size": 1,
            "advantage": 1.0,
        }
        for index, (prompt, completion) in enumerate(((40, 6), (4, 3)))
    ]
    batch = OfflineGRPODataCollatorWithPadding(pad_token_id=0)(features)
    ids, mask, keep = OfflineGRPOTrainer._joined_rows(batch)
    dense_host, packed_host = _host(False, model), _host(True, model)
    dense_host._use_chunked_grpo_logprobs = packed_host._use_chunked_grpo_logprobs = True
    with torch.no_grad():
        per_row = dense_host._get_per_token_logps(model, ids, mask, keep)
        packed = packed_host._get_per_token_logps(model, ids, mask, keep)
    scored = mask[:, -keep:].bool()
    torch.testing.assert_close(packed[scored], per_row[scored], rtol=1e-4, atol=1e-5)


def _args(**overrides) -> OfflineGRPOConfig:
    fields = {
        "output_dir": "unused",
        "use_cpu": True,
        "bf16": False,
        "report_to": "none",
        "per_device_train_batch_size": 2,
        "max_completion_length": 8,
    }
    return OfflineGRPOConfig(**(fields | overrides))


def _family_model(name: str):
    family, overrides, _prompts, attn = ROW_POSITION_FAMILIES[name]
    model = tiny_family_model(family, overrides=overrides)
    model.config._attn_implementation = attn
    return model


def _parallel(mode: str) -> SimpleNamespace:
    """The two modes the decision reads, without a process group."""
    return SimpleNamespace(is_cp_mode=mode == "cp", is_pp_mode=mode == "pp")


def test_a_multi_row_batch_packs_and_a_dense_backend_only_warns_about_its_mask(caplog):
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"])
    model.config._attn_implementation = "sdpa"
    with caplog.at_level("WARNING", logger="halo.trainers.grpo.offline.packed_rows"):
        assert resolve_packed_train_rows(_args(), ParallelismConfig(), model)
    assert "as wide as the whole micro-batch" in caplog.text


def test_a_flash_backend_packs_without_the_wide_dense_mask_warning(caplog):
    """The backend the script requests for a packed run reads the rows' boundaries off position_ids and builds no
    dense mask, so the decision packs with no warning."""
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"])
    model.config._attn_implementation = "flash_attention_3"
    with caplog.at_level("WARNING", logger="halo.trainers.grpo.offline.packed_rows"):
        assert resolve_packed_train_rows(_args(), ParallelismConfig(), model)
    assert "as wide as the whole micro-batch" not in caplog.text


def test_a_family_whose_dense_rows_cross_documents_keeps_the_padded_forward(caplog):
    """gpt-oss builds its mask without position_ids, so a flattened row attends across its documents on a dense
    backend; FA4 reads them off its varlen set. The packed path is an optimization, so the run goes on padded."""
    model = tiny_family_model(TINY_MOE_FAMILIES["gpt_oss"])
    model.config._attn_implementation = "sdpa"
    with caplog.at_level("INFO", logger="halo.trainers.grpo.offline.packed_rows"):
        assert not resolve_packed_train_rows(_args(), ParallelismConfig(), model)
    assert "Keeping the padded multi-row training forward" in caplog.text
    model.config._attn_implementation = "flash_attention_4"
    assert resolve_packed_train_rows(_args(), ParallelismConfig(), model)


def test_a_dense_leak_family_constructs_with_the_padded_forward(tmp_path, monkeypatch):
    model = tiny_family_model(TINY_MOE_FAMILIES["gpt_oss"])
    model.config._attn_implementation = "sdpa"
    args = _args(output_dir=str(tmp_path), max_prompt_length=16, dataset_num_proc=1, remove_unused_columns=False)
    monkeypatch.setattr(OfflineGRPOTrainer, "_configure_distributed_modes", lambda self: None)
    trainer = OfflineGRPOTrainer(
        model=model,
        args=args,
        train_dataset=offline_grpo_dataset(2),
        processing_class=make_offline_tokenizer(),
        parallelism_config=ParallelismConfig(),
    )

    assert not trainer._packs_microbatches


@pytest.mark.parametrize("name", ["mistral4", "deepseek_v4"], ids=["position_scaled", "row_indexed"])
def test_a_row_index_family_keeps_the_per_row_forward_and_a_position_scaled_one_packs(name):
    """A llama-4 query scale reads each token's position_ids, which a packed row restarts per row; DeepSeek-V4's
    compressors cut KV windows at row indices, which no flatten keeps apart."""
    model = _family_model(name)
    assert resolve_packed_train_rows(_args(), ParallelismConfig(), model) == (name == "mistral4")


@pytest.mark.parametrize(("rows", "mode"), [(1, None), (2, "cp"), (2, "pp")], ids=["one_row", "context", "pipeline"])
def test_a_run_that_has_nothing_to_flatten_keeps_its_own_forward(rows, mode):
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"])
    parallel = ParallelismConfig() if mode is None else _parallel(mode)
    assert not resolve_packed_train_rows(_args(per_device_train_batch_size=rows), parallel, model)


def test_a_packed_run_builds_no_full_logits_plane():
    host = _host(packed=True)
    host.args = _args(eval_strategy="no", eval_on_start=False)
    host.max_completion_length = 8
    host.beta, host._precompute_reference = 0.0, False
    assert host._loss_logits_width() is None
    host._precompute_reference = True
    assert host._loss_logits_width().tokens == 9


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
