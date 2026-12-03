#!/usr/bin/env python
"""Offline GRPO's checkpoint saves the RNG state only when the policy can draw a random number, so a dropout-free run
pays no per-layer device read for state its recompute reproduces anyway."""

import pytest
from transformers import LlamaConfig, LlamaForCausalLM

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.offline_grpo import make_offline_tokenizer, offline_grpo_dataset


def _policy(attention_dropout: float) -> LlamaForCausalLM:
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


def _trainer(tmp_path, monkeypatch, attention_dropout: float) -> OfflineGRPOTrainer:
    args = OfflineGRPOConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        use_liger_kernel=False,
        report_to="none",
        max_prompt_length=16,
        max_completion_length=16,
        dataset_num_proc=1,
        remove_unused_columns=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    monkeypatch.setattr(
        OfflineGRPOTrainer, "_configure_distributed_modes", lambda self: self._apply_rng_free_checkpointing()
    )
    return OfflineGRPOTrainer(
        model=_policy(attention_dropout),
        args=args,
        train_dataset=offline_grpo_dataset(2),
        processing_class=make_offline_tokenizer(),
        parallelism_config=ParallelismConfig(),
    )


def test_a_dropout_free_policy_checks_out_without_saving_rng_state(tmp_path, monkeypatch):
    trainer = _trainer(tmp_path, monkeypatch, attention_dropout=0.0)

    assert trainer.args.gradient_checkpointing_kwargs["use_reentrant"] is False
    assert trainer.args.gradient_checkpointing_kwargs["preserve_rng_state"] is False
    assert trainer.args.activation_checkpointing_kwargs["preserve_rng_state"] is False


def test_a_policy_that_drops_out_keeps_the_rng_save(tmp_path, monkeypatch):
    trainer = _trainer(tmp_path, monkeypatch, attention_dropout=0.1)

    assert "preserve_rng_state" not in trainer.args.gradient_checkpointing_kwargs


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
