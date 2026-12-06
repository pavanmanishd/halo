#!/usr/bin/env python
"""Both places the e4m3 frozen base is installed: ``prepare_policy_model``, which every trainer that builds its own
adapter goes through, and ``DistributedSFTTrainer.__init__``, where TRL builds the adapter instead. The swap itself is
covered in ``tests/cpu/kernels/test_fp8_frozen_linear.py``; these check it reaches the model at all, which no
width-based assertion can see — every layer of these tiny models is refused as too narrow."""

import logging
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig

from halo.kernels.lowp.frozen_linear import (
    FP8_FROZEN_BASE_ENV,
    FrozenBaseFP8Linear,
    swap_frozen_base_linears,
)
from halo.model_loading.parallel import peft_setup
from halo.trainers import sft as sft_module
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_models import TINY_DENSE_FAMILY, tiny_family_model, word_level_tokenizer

WORDS = ("hello", "world", "again")


def _args(**fields) -> SimpleNamespace:
    """A run's arguments: the two knobs ``prepare_policy_model`` reads, and the shape the swap's token gate reads."""
    return SimpleNamespace(gradient_checkpointing=False, bf16=False, **fields)


def _swap_calls(monkeypatch, module) -> list[tuple[nn.Module, object]]:
    """Record what each install point hands the swap: the model, and the run arguments its token gate reads."""
    seen: list[tuple[nn.Module, object]] = []

    def record(model, *, training_config=None):
        seen.append((model, training_config))

    monkeypatch.setattr(module, "swap_frozen_base_linears", record)
    return seen


def test_prepare_policy_model_hands_the_wrapped_model_and_the_run_s_args_to_the_swap(monkeypatch):
    args = _args(max_length=2048, per_device_train_batch_size=1)
    seen = _swap_calls(monkeypatch, peft_setup)
    tokenizer = word_level_tokenizer(WORDS)
    model = tiny_family_model(TINY_DENSE_FAMILY, tokenizer)

    wrapped, _ = peft_setup.prepare_policy_model(
        model, LoraConfig(r=2, target_modules=["q_proj"]), args, disable_dropout=True
    )

    assert seen == [(wrapped, args)], (
        "the swap must see the adapter-wrapped model, where the frozen base is a base_layer, and the arguments its "
        "micro-batch token gate reads"
    )


class _Wide(nn.Module):
    """One projection wide enough to swap, so a hook test sees the swap happen."""

    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(640, 640, dtype=torch.bfloat16)


def test_the_second_install_point_stays_silent_after_the_first_quantized(monkeypatch, caplog):
    """A trainer that builds its adapter through ``prepare_policy_model`` reaches the swap again in the SFT
    constructor, where every base is already a copy: that second call must not warn that nothing was quantized."""
    monkeypatch.setenv(FP8_FROZEN_BASE_ENV, "1")
    model, _ = peft_setup.prepare_policy_model(
        _Wide(), LoraConfig(r=2, target_modules=["q_proj"]), _args(), disable_dropout=False
    )
    assert isinstance(model.q_proj.base_layer, FrozenBaseFP8Linear)

    with caplog.at_level(logging.WARNING, logger="halo.kernels.lowp.frozen_linear"):
        assert swap_frozen_base_linears(model) == 0

    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


def test_the_sft_trainer_hands_the_model_trl_wrapped_to_the_swap(monkeypatch):
    tokenizer = word_level_tokenizer(WORDS)
    ids = tokenizer("hello world again")["input_ids"]
    args = SFTConfig(
        output_dir="unused",
        use_cpu=True,
        bf16=False,
        max_length=len(ids),
        max_steps=1,
        per_device_train_batch_size=1,
        gradient_checkpointing=False,
        use_liger_kernel=False,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
    )
    seen = _swap_calls(monkeypatch, sft_module)

    trainer = DistributedSFTTrainer(
        model=tiny_family_model(TINY_DENSE_FAMILY, tokenizer),
        args=args,
        train_dataset=Dataset.from_dict({"input_ids": [ids] * 2, "labels": [ids] * 2}),
        processing_class=tokenizer,
        peft_config=LoraConfig(r=2, target_modules=["q_proj"]),
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1),
        moe_balancing="none",
    )

    assert seen == [(trainer.model, args)], (
        "the swap must see the trainer's model, which TRL has wrapped by now, and the arguments it read the "
        "micro-batch size from"
    )
    assert trainer.model is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
