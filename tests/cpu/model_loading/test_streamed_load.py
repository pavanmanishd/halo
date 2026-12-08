#!/usr/bin/env python
"""The one-device streamed load: the same tensors ``from_pretrained`` produces, from Halo's own planner, and only where
every condition that would change what it produces is absent."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

import halo.model_loading.parallel.loader as model_loading
import halo.model_loading.parallel.streamed as streamed
from halo.model_loading.parallel.loader import _load_undistributed_model
from halo.model_loading.parallel.model_source import ModelSource
from halo.model_loading.parallel.streamed import (
    FAST_START_ENV,
    load_streamed_model,
    streamed_load_blocker,
)
from tests.common.parallelism import make_parallelism_config

PINNED_COMMIT = "0123456789abcdef0123456789abcdef01234567"
_PC_MOD = "halo.distributed.parallelism_config"


@pytest.fixture
def config() -> LlamaConfig:
    return LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        dtype=torch.bfloat16,
    )


@pytest.fixture
def checkpoint(tmp_path, config) -> str:
    torch.manual_seed(0)
    LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(tmp_path, safe_serialization=True)
    return str(tmp_path)


@pytest.fixture
def gate(monkeypatch):
    def set_gate(value: str) -> None:
        monkeypatch.setenv(FAST_START_ENV, value)

    return set_gate


def _pc(**kwargs):
    with patch(f"{_PC_MOD}.validate_nvlink_domain_against_fabric"):
        return make_parallelism_config(world_size=1, gpus_per_node=1, **kwargs)


def _source(directory: str) -> ModelSource:
    """A local checkpoint, resolved the way `resolve_model_source` reports one."""
    return ModelSource(directory, PINNED_COMMIT, directory)


def _kwargs(config) -> dict:
    return {
        "config": config,
        "dtype": torch.bfloat16,
        "trust_remote_code": False,
        "attn_implementation": "sdpa",
        "revision": PINNED_COMMIT,
    }


def test_a_streamed_load_reproduces_from_pretrained(checkpoint, config):
    reference = LlamaForCausalLM.from_pretrained(
        checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).state_dict()

    streamed = load_streamed_model(LlamaForCausalLM, _source(checkpoint), _kwargs(config)).state_dict()

    assert list(streamed) == list(reference), "the same tensors, in the same order"
    for name, tensor in reference.items():
        assert torch.equal(streamed[name].view(torch.uint8), tensor.view(torch.uint8)), (
            f"{name} is not bit-identical to the from_pretrained load"
        )


def test_the_gate_is_what_turns_it_on(checkpoint, config, gate):
    blocked = streamed_load_blocker(
        _source(checkpoint),
        _pc(),
        from_pretrained_kwargs=_kwargs(config),
        preserve_checkpoint_precision=False,
        wraps_experts=False,
    )
    assert blocked is not None and FAST_START_ENV in blocked, "off by default, naming the switch"

    gate("1")
    assert (
        streamed_load_blocker(
            _source(checkpoint),
            _pc(),
            from_pretrained_kwargs=_kwargs(config),
            preserve_checkpoint_precision=False,
            wraps_experts=False,
        )
        is None
    )


@pytest.mark.parametrize(
    "refusal",
    [
        {"from_pretrained_kwargs": {"quantization_config": object()}},
        {"preserve_checkpoint_precision": True},
        {"from_pretrained_kwargs": {"module_to_save": 1}},
        {"ranks_per_node": 8},
    ],
)
def test_a_load_that_changes_tensors_while_reading_keeps_from_pretrained(
    checkpoint, config, gate, refusal, monkeypatch
):
    gate("1")
    ranks = refusal.pop("ranks_per_node", 1)
    monkeypatch.setattr(streamed, "get_local_world_size", lambda: ranks)

    kwargs = {"from_pretrained_kwargs": _kwargs(config), "preserve_checkpoint_precision": False} | refusal
    assert streamed_load_blocker(_source(checkpoint), _pc(), wraps_experts=False, **kwargs) is not None


def test_a_checkpoint_without_whole_model_shards_keeps_from_pretrained(checkpoint, config, gate):
    gate("1")
    Path(checkpoint, "model.safetensors").unlink()

    assert streamed_load_blocker(
        _source(checkpoint),
        _pc(),
        from_pretrained_kwargs=_kwargs(config),
        preserve_checkpoint_precision=False,
        wraps_experts=False,
    )


def test_the_load_dispatches_on_the_blocker(monkeypatch, checkpoint, config, gate):
    """One routing decision, in one place: the streamed load where the blocker allows it, ``from_pretrained`` else."""
    called: list[str] = []
    streamed_model = LlamaForCausalLM(config)
    whole_model = LlamaForCausalLM(config)
    monkeypatch.setattr(
        model_loading, "load_streamed_model", lambda *a, **k: called.append("streamed") or streamed_model
    )
    monkeypatch.setattr(model_loading, "load_whole_model", lambda *a, **k: called.append("pinned") or whole_model)

    gate("1")
    loaded = _load_undistributed_model(
        _source(checkpoint),
        _pc(),
        LlamaForCausalLM,
        _kwargs(config),
        preserve_checkpoint_precision=False,
        wraps_experts=False,
    )
    assert loaded is streamed_model, called

    gate("0")
    loaded = _load_undistributed_model(
        _source(checkpoint),
        _pc(),
        LlamaForCausalLM,
        _kwargs(config),
        preserve_checkpoint_precision=False,
        wraps_experts=False,
    )
    assert loaded is whole_model, called
    assert called == ["streamed", "pinned"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
