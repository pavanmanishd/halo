#!/usr/bin/env python
"""The checkpoint's RNG save is decided on the model that trains. TRL and PEFT wrap the model inside the base
constructor, and PEFT's LoRA dropout sits in the checkpointed layers, so a decision taken from the bare model would
skip the save the recompute needs."""

import pytest
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM, Trainer, TrainingArguments

from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.gradient_checkpointing import model_consumes_rng
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from tests.common.models import TINY_QWEN3_CONFIG

ROW = {"input_ids": [2, 3, 4], "labels": [2, 3, 4]}


class _InitStopped(Exception):
    """Carries control out of the trainer's shared init before the base constructor."""


class _EnableReached(Exception):
    """Carries the kwargs ``Trainer.train`` hands the model out of ``train()``."""


class _InitHost:
    def _snapshot_model_config_state(self, model_config):
        pass

    def _apply_training_args_overrides(self, training_args, model):
        DistributedTrainerMixin._apply_training_args_overrides(self, training_args, model)
        raise _InitStopped


class _PostWrapHost:
    def __init__(self, args, model):
        self.args = args
        self.model = model


def _decided_kwargs(tmp_path, lora_dropout: float) -> dict | None:
    """The full lifecycle: pre-constructor overrides on the bare model, the adapter wrap, then the post-wrap
    decision, read through the ``activation_checkpointing_enable`` call ``Trainer.train`` makes."""
    args = TrainingArguments(
        output_dir=str(tmp_path),
        max_steps=1,
        report_to="none",
        use_cpu=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    base = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, pad_token_id=0, eos_token_id=1))
    # The bare base draws nothing, so a decision taken here would strip the save PEFT's dropout needs.
    assert not model_consumes_rng(base)
    with pytest.raises(_InitStopped):
        DistributedTrainerMixin._init_distributed_config(
            _InitHost(), {"parallelism_config": ParallelismConfig(), "model": base, "args": args}
        )
    assert "preserve_rng_state" not in args.gradient_checkpointing_kwargs
    wrapped = get_peft_model(
        base,
        LoraConfig(r=2, lora_alpha=4, lora_dropout=lora_dropout, target_modules=["q_proj"]),
    )
    DistributedTrainerMixin._apply_rng_free_checkpointing(_PostWrapHost(args, wrapped))

    def record(activation_checkpointing_kwargs=None, **_):
        raise _EnableReached(activation_checkpointing_kwargs)

    base.activation_checkpointing_enable = record
    with pytest.raises(_EnableReached) as reached:
        Trainer(model=wrapped, args=args, train_dataset=[ROW]).train()
    return reached.value.args[0]


def test_a_live_lora_dropout_keeps_the_checkpoint_rng_save(tmp_path):
    reached = _decided_kwargs(tmp_path, lora_dropout=0.05)

    assert reached["use_reentrant"] is False
    assert "preserve_rng_state" not in reached


def test_a_zero_lora_dropout_takes_the_rng_save_off(tmp_path):
    reached = _decided_kwargs(tmp_path, lora_dropout=0.0)

    assert reached == {"use_reentrant": False, "preserve_rng_state": False}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
