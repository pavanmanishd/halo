#!/usr/bin/env python
"""Offline GRPO's checkpointing plan on a CPU model: the widest micro-batch a split's own rows make, the policy a
budget allows, and the runs that keep their configured checkpointing instead of planning."""

from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset

from halo.callbacks.gradient_checkpointing_plan import GradientCheckpointingPlanCallback
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.gradient_checkpointing_plan import apply_checkpointing_policy, plan_layers
from halo.trainers.grpo.offline import trainer as trainer_module
from halo.trainers.grpo.offline.checkpoint_plan import (
    checkpoint_plan_refusal,
    resolve_offline_policy,
    worst_microbatch_tokens,
)
from halo.trainers.grpo.offline.row_graphs import dataset_row_lengths
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.length_deal import tiny_llama

_GIB = 2**30
_VOCAB = 64
# 1024 tokens at 8 MiB each: 8 GiB of activations before ``SAFETY``, against a run that costs 24 GiB static.
_TOKENS = 1024
_BYTES_PER_TOKEN = 8 * _GIB // _TOKENS
_STATIC = 24 * _GIB


def test_the_worst_micro_batch_is_the_longest_rows() -> None:
    assert worst_microbatch_tokens([5, 300, 129, 128], 2, None) == 429


def test_a_graphed_row_counts_at_its_padded_bucket_length() -> None:
    assert worst_microbatch_tokens([5, 300, 129, 128], 2, 128) == 640


def test_a_padded_forward_prices_every_row_at_the_longest_width() -> None:
    assert worst_microbatch_tokens([5, 300, 129], 2, None, padded=True) == 600


def test_a_batch_wider_than_the_split_holds_every_row() -> None:
    assert worst_microbatch_tokens([5, 7], 8, None) == 12
    assert worst_microbatch_tokens([], 8, None) == 0


def test_a_split_prices_an_empty_completion_as_one_token() -> None:
    split = Dataset.from_dict({"prompt_input_ids": [[1, 2], [3, 4, 5]], "completion_input_ids": [[], [6, 7]]})
    assert worst_microbatch_tokens(dataset_row_lengths(split), 1, None) == 5


def test_a_policy_that_fits_the_budget_keeps_every_layer_plain() -> None:
    every_n, predicted = resolve_offline_policy(32, _TOKENS, _BYTES_PER_TOKEN, _STATIC, 40 * _GIB)
    assert every_n == 0
    assert predicted <= 40 * _GIB


def test_a_tight_budget_checkpoints_only_the_layers_it_must() -> None:
    every_n, predicted = resolve_offline_policy(32, _TOKENS, _BYTES_PER_TOKEN, _STATIC, 30 * _GIB)
    assert every_n == 2
    assert predicted <= 30 * _GIB


def test_a_budget_below_the_static_set_checkpoints_every_layer() -> None:
    every_n, predicted = resolve_offline_policy(32, _TOKENS, _BYTES_PER_TOKEN, _STATIC, 20 * _GIB)
    assert every_n == 1
    assert predicted == _STATIC


def test_a_plan_with_no_layer_to_price_raises() -> None:
    with pytest.raises(ValueError, match="a decoder layer to price"):
        resolve_offline_policy(0, _TOKENS, _BYTES_PER_TOKEN, _STATIC, 40 * _GIB)


def _configured_model():
    model = tiny_llama(_VOCAB, seed=0)
    apply_checkpointing_policy(model, 1)
    return model


def _flags(model) -> list[bool]:
    flags = [layer.gradient_checkpointing for layer in plan_layers(model)]
    assert flags, "the fixture model holds no decoder layer for a policy to set"
    return flags


def _split() -> Dataset:
    return Dataset.from_dict({"prompt_input_ids": [[1, 2], [3]], "completion_input_ids": [[4, 5, 6], []]})


def _args(**overrides) -> SimpleNamespace:
    return SimpleNamespace(
        **(
            {
                "gradient_checkpointing": True,
                "gradient_checkpointing_kwargs": None,
                "per_device_train_batch_size": 1,
            }
            | overrides
        )
    )


def _layout(**axes) -> SimpleNamespace:
    """``ParallelismConfig``'s parallel-axis surface, the only part the gate reads: a real config refuses CP and PP at
    one rank, where the plan is the only place they are priced."""
    declared = {
        "is_pp_mode": False,
        "is_cp_mode": False,
        "is_tp_mode": False,
        "is_expert_tp_mode": False,
        "ep_group_size": 1,
    }
    return SimpleNamespace(**(declared | axes))


def _host(model, args, parallelism_config=None) -> OfflineGRPOTrainer:
    """The surface ``_plan_offline_checkpointing`` reads before it measures anything."""
    host = object.__new__(OfflineGRPOTrainer)
    host.model = model
    host.args = args
    host.parallelism_config = _layout() if parallelism_config is None else parallelism_config
    host._row_step_graphs = None
    host.callback_handler = SimpleNamespace(callbacks=[])
    return host


@pytest.mark.parametrize(
    ("overrides", "world_size", "layout", "env", "reason"),
    [
        ({"gradient_checkpointing": False}, 1, {}, None, "gradient_checkpointing is off"),
        ({}, 1, {}, "0", "HALO_OFFLINE_GC_PLAN=0"),
        ({}, 2, {}, None, "a multi-rank job"),
        ({}, 1, {"is_cp_mode": True}, None, "context parallelism"),
        ({}, 1, {"is_pp_mode": True}, None, "pipeline parallelism"),
        ({}, 1, {"is_tp_mode": True}, None, "tensor parallelism"),
        ({}, 1, {"ep_group_size": 8}, None, "expert parallelism"),
        (
            {"gradient_checkpointing_kwargs": {"every_n_layers": 2}},
            1,
            {},
            None,
            "every_n_layers",
        ),
    ],
    ids=["checkpointing-off", "switched-off", "multi-rank", "cp", "pp", "tp", "ep", "explicit-policy"],
)
def test_the_runs_that_keep_their_configured_checkpointing(
    monkeypatch, overrides, world_size, layout, env, reason
) -> None:
    monkeypatch.setattr(trainer_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(trainer_module, "get_global_world_size", lambda: world_size)
    if env is not None:
        monkeypatch.setenv("HALO_OFFLINE_GC_PLAN", env)
    model = _configured_model()
    args = _args(**overrides)
    parallelism_config = _layout(**layout)

    refusal = checkpoint_plan_refusal(args, model, parallelism_config, world_size=world_size, cuda_available=True)
    _host(model, args, parallelism_config)._plan_offline_checkpointing(_split())

    assert reason in refusal
    assert _flags(model) == [True] * len(plan_layers(model))


def test_a_host_without_cuda_keeps_its_configured_checkpointing(monkeypatch) -> None:
    monkeypatch.setattr(trainer_module.torch.cuda, "is_available", lambda: False)
    model = _configured_model()

    _host(model, _args())._plan_offline_checkpointing(_split())

    assert (
        checkpoint_plan_refusal(_args(), model, _layout(), world_size=1, cuda_available=False)
        == "the plan reads CUDA allocator memory"
    )
    assert _flags(model) == [True] * len(plan_layers(model))


def test_a_run_whose_callback_owns_the_plan_is_left_alone(monkeypatch) -> None:
    monkeypatch.setattr(trainer_module.torch.cuda, "is_available", lambda: True)
    model = _configured_model()
    host = _host(model, _args())
    host.callback_handler = SimpleNamespace(callbacks=[object.__new__(GradientCheckpointingPlanCallback)])

    host._plan_offline_checkpointing(_split())

    assert _flags(model) == [True] * len(plan_layers(model))


def test_a_default_layout_is_not_a_parallel_axis() -> None:
    """A grouped-GEMM run alone names its mode 'gmm', which neither shards a row nor splits a layer's activations."""
    assert ParallelismConfig().mode_string == "gmm"
    assert (
        checkpoint_plan_refusal(_args(), _configured_model(), ParallelismConfig(), world_size=1, cuda_available=True)
        is None
    )


def test_a_model_without_decoder_layers_is_not_planned() -> None:
    refusal = checkpoint_plan_refusal(_args(), torch.nn.Linear(4, 4), _layout(), world_size=1, cuda_available=True)
    assert "not GradientCheckpointingLayer" in refusal


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
