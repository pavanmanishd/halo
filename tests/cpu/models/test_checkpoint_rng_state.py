#!/usr/bin/env python
"""A checkpoint's RNG-state save is skipped exactly where the recompute cannot need it: no dropout module and no
config field that makes a forward draw a random number. A model that drops out keeps it."""

from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

import halo.kernels.logprobs as logprobs
from halo.models.gradient_checkpointing import model_consumes_rng, rng_free_checkpoint_kwargs


def _model(attention_dropout: float = 0.0) -> LlamaForCausalLM:
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            attention_dropout=attention_dropout,
        )
    )


def _config_only(**config) -> torch.nn.Module:
    """A model whose only random-number field is a config one, as SDPA's dropout and a tower's stochastic depth are."""
    model = torch.nn.Linear(4, 4)
    model.config = SimpleNamespace(hidden_act="silu", **config)
    return model


def test_a_dropout_free_model_checks_out_without_saving_rng_state():
    assert rng_free_checkpoint_kwargs(_model(), {"use_reentrant": False}) == {
        "use_reentrant": False,
        "preserve_rng_state": False,
    }


def test_a_dropout_module_keeps_the_rng_save():
    model = _model()
    model.add_module("dropout_probe", torch.nn.Dropout(0.1))

    assert model_consumes_rng(model)
    assert rng_free_checkpoint_kwargs(model, {"use_reentrant": False}) == {"use_reentrant": False}


@pytest.mark.parametrize(
    "field", ["attention_dropout", "drop_path_rate", "router_jitter_noise", "attn_pdrop", "resid_pdrop"]
)
def test_a_config_field_that_draws_a_random_number_keeps_the_rng_save(field):
    model = _config_only(**{field: 0.1})

    assert model_consumes_rng(model)
    assert rng_free_checkpoint_kwargs(model, {"use_reentrant": True}) == {"use_reentrant": True}


@pytest.mark.parametrize(
    "module",
    [
        torch.nn.Dropout2d(0.1),
        torch.nn.AlphaDropout(0.1),
        torch.nn.FeatureAlphaDropout(0.1),
        torch.nn.MultiheadAttention(embed_dim=8, num_heads=2, dropout=0.1),
        torch.nn.RReLU(),
    ],
    ids=["dropout2d", "alpha", "feature_alpha", "multihead_attention", "rrelu"],
)
def test_a_random_module_type_keeps_the_rng_save(module):
    model = _model()
    model.add_module("random_probe", module)

    assert model_consumes_rng(model)


def test_an_rrelu_out_of_training_mode_draws_nothing():
    model = _model()
    model.add_module("random_probe", torch.nn.RReLU().eval())

    assert not model_consumes_rng(model)


@pytest.mark.parametrize(
    "module",
    [
        torch.nn.Dropout(0.0),
        torch.nn.AlphaDropout(0.0),
        torch.nn.MultiheadAttention(embed_dim=8, num_heads=2, dropout=0.0),
    ],
    ids=["dropout", "alpha", "multihead_attention"],
)
def test_a_zeroed_dropout_module_leaves_the_rng_save_off(module):
    model = _model()
    model.add_module("random_probe", module)

    assert not model_consumes_rng(model)


def test_a_remote_code_dropout_module_is_read_by_its_p_attribute():
    class RemoteDropout(torch.nn.Module):
        def __init__(self, p: float):
            super().__init__()
            self.p = p

        def forward(self, hidden: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.dropout(hidden, self.p, self.training)

    model = _model()
    model.add_module("random_probe", RemoteDropout(0.1))
    assert model_consumes_rng(model)
    model.random_probe.p = 0.0
    assert not model_consumes_rng(model)


def test_a_nested_config_object_is_read_too():
    # A remote-code tower keeps its dropout on a config object to_dict() does not serialize into a mapping.
    assert model_consumes_rng(_config_only(vision_config=SimpleNamespace(attention_dropout=0.1)))
    assert not model_consumes_rng(_config_only(vision_config=SimpleNamespace(attention_dropout=0.0)))


def test_a_config_nested_two_levels_down_is_read_too():
    tower = SimpleNamespace(attention_dropout=0.1)
    assert model_consumes_rng(_config_only(vision_config=SimpleNamespace(encoder=SimpleNamespace(layer=tower))))


def test_a_model_that_is_not_a_module_counts_as_consuming():
    assert model_consumes_rng("Qwen/Qwen3-4B")


def test_a_tower_sub_config_is_read_too():
    # A composite's vision tower keeps its dropout in the nested config, as Gemma 3's does.
    assert model_consumes_rng(_config_only(vision_config={"attention_dropout": 0.1}))
    assert not model_consumes_rng(_config_only(vision_config={"attention_dropout": 0.0}))


def test_a_zeroed_config_field_or_an_explicit_choice_changes_nothing():
    assert not model_consumes_rng(_config_only(attention_dropout=0.0))
    assert rng_free_checkpoint_kwargs(_model(), {"preserve_rng_state": True}) == {"preserve_rng_state": True}


def test_chunked_log_probs_checkpoint_without_the_rng_save(monkeypatch):
    calls = []

    def recording(fn, *tensors, **kwargs):
        calls.append(kwargs)
        return fn(*tensors)

    monkeypatch.setattr(logprobs, "checkpoint", recording)
    logps = logprobs.selective_logprobs(torch.randn(3, 5, 7), torch.zeros(3, 5, dtype=torch.long))

    assert logps.shape == (3, 5)
    assert calls and all(call == {"use_reentrant": False, "preserve_rng_state": False} for call in calls)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
