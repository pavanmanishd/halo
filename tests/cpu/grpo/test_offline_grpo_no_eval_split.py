#!/usr/bin/env python
"""A launch that never evaluates reads no row of its test split, so the script renders and tokenizes that split only when
an evaluation or the run-start reference sweep reads it; the training split's rows must be identical either way."""

from __future__ import annotations

from functools import partial

import pytest
from accelerate import PartialState
from datasets import Dataset, DatasetDict
from transformers import AutoConfig, AutoModelForCausalLM

import scripts.training.grpo.offline as offline_grpo_script
from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.data.pipeline.coordinated_map import coordinated_map
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.offline_grpo import make_offline_tokenizer, offline_grpo_dataset

PartialState(cpu=True)


def _config(output_dir, **overrides) -> OfflineGRPOConfig:
    fields = {
        "output_dir": str(output_dir),
        "kl_beta": 0.0,
        "bf16": False,
        "use_liger_kernel": False,
        "report_to": "none",
        "max_prompt_length": 16,
        "max_completion_length": 16,
        "dataset_num_proc": 1,
        "remove_unused_columns": False,
    }
    return OfflineGRPOConfig(**(fields | overrides))


def test_a_launch_that_only_trains_prepares_no_eval_split(tmp_path):
    args = _config(tmp_path, eval_strategy="no")

    assert not offline_grpo_script.prepares_eval_split(args, sweeps_reference=False)


@pytest.mark.parametrize("overrides", [{"eval_strategy": "steps"}, {"eval_on_start": True}], ids=["steps", "on-start"])
def test_an_evaluating_launch_prepares_the_eval_split(tmp_path, overrides):
    args = _config(tmp_path, **{"eval_strategy": "no", **overrides})

    assert offline_grpo_script.prepares_eval_split(args, sweeps_reference=False)


def test_the_run_start_reference_sweep_prepares_the_eval_split(tmp_path):
    args = _config(tmp_path, eval_strategy="no")

    assert offline_grpo_script.prepares_eval_split(args, sweeps_reference=True)


def _tiny_llama():
    config = AutoConfig.for_model(
        "llama",
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
    )
    return AutoModelForCausalLM.from_config(config)


def _templated_tokenizer():
    tokenizer = make_offline_tokenizer()
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n{% endfor %}"
        "{% if add_generation_prompt %}assistant:{% endif %}"
    )
    return tokenizer


def _message_groups(groups: int, offset: int = 0) -> Dataset:
    return Dataset.from_list(
        [
            {
                "prompt": [{"role": "user", "content": f"question {index + offset} answer"}],
                "completions": [[{"role": "assistant", "content": "yes"}], [{"role": "assistant", "content": "no"}]],
                "rewards": [1.0, -1.0],
            }
            for index in range(groups)
        ]
    )


def test_rendering_only_the_training_split_leaves_its_rows_identical(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("HALO_DATASET_NUM_PROC", "1")
    splits = DatasetDict({"train": _message_groups(3), "test": _message_groups(2, offset=7)})
    render = partial(
        offline_grpo_script.render_offline_grpo_row,
        tokenizer=_templated_tokenizer(),
        tools_field=None,
        reasoning_effort_field=None,
    )

    both = coordinated_map(splits, render, desc="Applying chat templates")
    train_only = coordinated_map(DatasetDict({"train": splits["train"]}), render, desc="Applying chat templates")

    assert list(train_only) == ["train"]
    assert train_only["train"].to_dict() == both["train"].to_dict()


def test_the_training_split_tokenizes_identically_without_an_eval_split(tmp_path, monkeypatch):
    monkeypatch.setattr(OfflineGRPOTrainer, "_configure_distributed_modes", lambda self: None)
    train = offline_grpo_dataset(3)

    def build(name, eval_dataset):
        (tmp_path / name).mkdir()
        return OfflineGRPOTrainer(
            model=_tiny_llama(),
            args=_config(tmp_path / name),
            train_dataset=train,
            eval_dataset=eval_dataset,
            processing_class=make_offline_tokenizer(),
            parallelism_config=ParallelismConfig(),
        )

    without_eval = build("no-eval", None)
    with_eval = build("eval", offline_grpo_dataset(2, offset=3))

    assert without_eval.eval_dataset is None
    assert with_eval.eval_dataset is not None
    assert without_eval.train_dataset.to_dict() == with_eval.train_dataset.to_dict()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
