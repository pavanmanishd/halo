#!/usr/bin/env python3
"""The two loads a bake starts with: the tokenizer and the input dataset, read at the same time. A bake waits for the
longer of the two instead of their sum, and a load that fails fails the bake with its own error."""

import threading
import types

import pytest
from datasets import Dataset, DatasetDict

from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import load_bake_inputs


def _args() -> prepare_dataset_tool.PrepareDatasetArguments:
    return prepare_dataset_tool.PrepareDatasetArguments(input="in.parquet", output="out")


def _config(**overrides) -> PreprocessingConfig:
    return PreprocessingConfig(**{"model_name_or_path": "model", "mode": "text", **overrides})


def _both_meet(monkeypatch, results: dict):
    """Loaders that only finish if the other load has started: a serial load pair meets no one and times out."""
    meeting = threading.Barrier(2, timeout=10)

    def tokenizer_loader(config):
        meeting.wait()
        return results["tokenizer"]

    def dataset_loader(args):
        meeting.wait()
        return results["dataset"]

    monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", tokenizer_loader)
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", dataset_loader)


def test_the_tokenizer_and_the_input_load_at_the_same_time(monkeypatch):
    dataset = DatasetDict({"train": Dataset.from_dict({"text": ["a document"]})})
    _both_meet(monkeypatch, {"tokenizer": "a tokenizer", "dataset": dataset})

    assert load_bake_inputs(_args(), _config()) == ("a tokenizer", dataset)


def test_a_vlm_bake_loads_its_processor_at_the_same_time(monkeypatch):
    dataset = DatasetDict({"train": Dataset.from_dict({"text": ["a document"]})})
    _both_meet(monkeypatch, {"tokenizer": "a processor", "dataset": dataset})
    monkeypatch.setattr(prepare_dataset_tool, "load_vlm_processor", prepare_dataset_tool.load_tokenizer)

    assert load_bake_inputs(_args(), _config(is_vlm=True)) == ("a processor", dataset)


def test_a_failing_tokenizer_load_fails_the_bake_and_the_input_load_ends(monkeypatch):
    finished = threading.Event()

    def tokenizer_loader(config):
        raise OSError("no tokenizer.json")

    def dataset_loader(args):
        try:
            return DatasetDict({"train": Dataset.from_dict({"text": ["a document"]})})
        finally:
            finished.set()

    monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", tokenizer_loader)
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", dataset_loader)

    with pytest.raises(OSError, match="no tokenizer.json"):
        load_bake_inputs(_args(), _config())
    assert finished.is_set(), "the input load outlived the failing bake"


def test_a_failing_input_load_fails_the_bake(monkeypatch):
    monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", lambda config: "a tokenizer")
    monkeypatch.setattr(
        prepare_dataset_tool, "load_input_dataset", lambda args: (_ for _ in ()).throw(ValueError("no rows"))
    )

    with pytest.raises(ValueError, match="no rows"):
        load_bake_inputs(_args(), _config())


class _TokenizerStub:
    pad_token = ""
    eos_token = "a token"

    def __init__(self) -> None:
        self.backend_tokenizer = object()

    def __len__(self) -> int:
        return 2


def _stub_the_full_load(monkeypatch, started: list) -> _TokenizerStub:
    """``load_tokenizer`` over a stubbed ``AutoTokenizer``, recording the encoder builds it starts."""
    tokenizer = _TokenizerStub()
    monkeypatch.setattr(prepare_dataset_tool, "_loaded_tokenizer", None)
    monkeypatch.setattr(
        prepare_dataset_tool, "AutoTokenizer", types.SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer)
    )
    monkeypatch.setattr(prepare_dataset_tool, "apply_tokenizer_overrides", lambda tokenizer, config: None)
    monkeypatch.setattr(prepare_dataset_tool, "text_tokenizer_builder", lambda t: started.append(t))
    return tokenizer


def test_a_text_bake_starts_the_rust_encoder_while_it_loads_the_input(monkeypatch):
    started = []
    tokenizer = _stub_the_full_load(monkeypatch, started)

    assert prepare_dataset_tool.load_tokenizer(_config()) is tokenizer
    assert started == [tokenizer]
    prepare_dataset_tool.load_tokenizer(_config())
    assert started == [tokenizer], "a cached tokenizer must not start a second build"


@pytest.mark.parametrize("config", [{"mode": "chat"}, {"mode": "text", "is_vlm": True}])
def test_a_bake_that_encodes_no_raw_text_starts_no_rust_encoder(monkeypatch, config):
    started = []
    _stub_the_full_load(monkeypatch, started)

    prepare_dataset_tool.load_tokenizer(_config(**config))
    assert started == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
