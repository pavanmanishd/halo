#!/usr/bin/env python
"""The SFT trainer requests the supervised fused head only where it can run: an unset flag, a CPU box or a head path
the fused kernel cannot reproduce keeps the full-logits loss and logs why, without failing construction."""

import logging

import pytest
import torch
from datasets import Dataset
from transformers import Qwen3Config, Qwen3ForCausalLM
from trl import SFTConfig

from halo.model_loading.liger.cross_entropy import SUPERVISED_HEAD_LOSS_ENV, FusedHeadLossUnavailable
from halo.trainers import sft
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.offline_grpo import OFFLINE_VOCAB, make_offline_tokenizer
from tests.common.parallelism import make_parallelism_config

SEQ_LEN = 16


def _trainer(tmp_path):
    torch.manual_seed(0)
    vocab = len(OFFLINE_VOCAB)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=vocab,
            pad_token_id=0,
            eos_token_id=1,
        )
    )
    rows = [[3 + (i + j) % (vocab - 3) for j in range(SEQ_LEN)] for i in range(8)]
    args = SFTConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        max_length=SEQ_LEN,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        max_steps=1,
        logging_steps=1,
        gradient_checkpointing=False,
        dataloader_num_workers=0,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
    )
    return DistributedSFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_dict({"input_ids": rows}),
        processing_class=make_offline_tokenizer(),
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1),
    )


def _warnings(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if SUPERVISED_HEAD_LOSS_ENV in record.getMessage()]


def test_an_unset_flag_keeps_the_full_logits_loss(tmp_path, caplog, monkeypatch):
    monkeypatch.delenv(SUPERVISED_HEAD_LOSS_ENV, raising=False)
    with caplog.at_level(logging.WARNING):
        trainer = _trainer(tmp_path)
    assert trainer._supervised_head_loss is False
    assert not _warnings(caplog)


def test_a_cpu_run_keeps_the_full_logits_loss_and_names_the_reason(tmp_path, caplog, monkeypatch):
    monkeypatch.setenv(SUPERVISED_HEAD_LOSS_ENV, "1")
    with caplog.at_level(logging.WARNING):
        trainer = _trainer(tmp_path)
    assert trainer._supervised_head_loss is False
    warnings = _warnings(caplog)
    assert len(warnings) == 1 and "CUDA-only" in warnings[0]


def test_the_install_runs_where_the_environment_allows_it(tmp_path, caplog, monkeypatch):
    monkeypatch.setenv(SUPERVISED_HEAD_LOSS_ENV, "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    installed = []
    monkeypatch.setattr(sft, "install_supervised_head_loss", installed.append)
    with caplog.at_level(logging.INFO):
        trainer = _trainer(tmp_path)
    assert trainer._supervised_head_loss is True and len(installed) == 1
    assert installed[0] is trainer._top_level_model()


def test_a_head_path_the_kernel_cannot_reproduce_keeps_the_full_logits_loss(tmp_path, caplog, monkeypatch):
    monkeypatch.setenv(SUPERVISED_HEAD_LOSS_ENV, "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def refuse(_model):
        raise FusedHeadLossUnavailable("a PEFT tuner wraps the output embedding")

    monkeypatch.setattr(sft, "install_supervised_head_loss", refuse)
    with caplog.at_level(logging.WARNING):
        trainer = _trainer(tmp_path)
    assert trainer._supervised_head_loss is False
    warnings = _warnings(caplog)
    assert len(warnings) == 1 and "a PEFT tuner wraps the output embedding" in warnings[0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
