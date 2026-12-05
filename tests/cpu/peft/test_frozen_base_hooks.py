#!/usr/bin/env python
"""Both places the e4m3 frozen base is installed: ``prepare_policy_model``, which every trainer that builds its own
adapter goes through, and ``DistributedSFTTrainer.__init__``, where TRL builds the adapter instead. The swap itself is
covered in ``tests/cpu/kernels/test_fp8_frozen_linear.py``; these check it reaches the model at all, which no
width-based assertion can see — every layer of these tiny models is refused as too narrow."""

from types import SimpleNamespace

import pytest
from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig

from halo.model_loading.parallel import peft_setup
from halo.trainers import sft as sft_module
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_models import TINY_DENSE_FAMILY, tiny_family_model, word_level_tokenizer

WORDS = ("hello", "world", "again")


def _args() -> SimpleNamespace:
    return SimpleNamespace(gradient_checkpointing=False, bf16=False)


def test_prepare_policy_model_hands_the_wrapped_model_to_the_swap(monkeypatch):
    seen = []
    monkeypatch.setattr(peft_setup, "swap_frozen_base_linears", seen.append)
    tokenizer = word_level_tokenizer(WORDS)
    model = tiny_family_model(TINY_DENSE_FAMILY, tokenizer)

    wrapped, _ = peft_setup.prepare_policy_model(
        model, LoraConfig(r=2, target_modules=["q_proj"]), _args(), disable_dropout=True
    )

    assert seen == [wrapped], "the swap must see the adapter-wrapped model, where the frozen base is a base_layer"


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
    seen = []
    monkeypatch.setattr(sft_module, "swap_frozen_base_linears", seen.append)

    trainer = DistributedSFTTrainer(
        model=tiny_family_model(TINY_DENSE_FAMILY, tokenizer),
        args=args,
        train_dataset=Dataset.from_dict({"input_ids": [ids] * 2, "labels": [ids] * 2}),
        processing_class=tokenizer,
        peft_config=LoraConfig(r=2, target_modules=["q_proj"]),
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1),
        moe_balancing="none",
    )

    assert seen == [trainer.model], "the swap must see the trainer's model, which TRL has wrapped by now"
    assert trainer.model is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
