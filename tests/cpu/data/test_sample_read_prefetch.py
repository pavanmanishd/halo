#!/usr/bin/env python3
"""A bake's local parquet input is read on a thread the tokenizer load starts, over the columns the bake consumes, and
the input load adopts that read instead of reading the file again."""

import threading
import types

import pytest
from datasets import Dataset

from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.sources import sample_prefetch


@pytest.fixture
def sample(tmp_path):
    path = tmp_path / "sample.parquet"
    Dataset.from_list([{"id": str(i), "text": f"document {i}"} for i in range(3)]).to_parquet(str(path))
    return str(path)


@pytest.fixture(autouse=True)
def _cold(tmp_path, monkeypatch):
    monkeypatch.setattr(sample_prefetch, "_armed", None)
    monkeypatch.setattr(prepare_dataset_tool, "_loaded_tokenizer", None)


def _config(**overrides) -> PreprocessingConfig:
    return PreprocessingConfig(**{"model_name_or_path": "model", "mode": "text", **overrides})


def _args(sample: str) -> prepare_dataset_tool.PrepareDatasetArguments:
    return prepare_dataset_tool.PrepareDatasetArguments(input=sample, output="out")


class _TokenizerStub:
    pad_token = ""
    eos_token = "a token"

    def __init__(self) -> None:
        self.backend_tokenizer = object()

    def __len__(self) -> int:
        return 2


def _stub_the_parse(monkeypatch, on_parse=lambda: None) -> _TokenizerStub:
    tokenizer = _TokenizerStub()

    def from_pretrained(*args, **kwargs):
        on_parse()
        return tokenizer

    monkeypatch.setattr(prepare_dataset_tool, "AutoTokenizer", types.SimpleNamespace(from_pretrained=from_pretrained))
    monkeypatch.setattr(prepare_dataset_tool, "apply_tokenizer_overrides", lambda tokenizer, config: None)
    monkeypatch.setattr(prepare_dataset_tool, "text_tokenizer_builder", lambda tokenizer: None)
    return tokenizer


def test_the_read_starts_inside_the_tokenizer_load(monkeypatch, sample):
    """The tokenizer parse is Python work; only a read already inside Arrow overlaps it, so the load waits for that."""
    into_arrow = threading.Event()
    read_table = sample_prefetch.pq.read_table

    def recording_read(*args, **kwargs):
        into_arrow.set()
        return read_table(*args, **kwargs)

    monkeypatch.setattr(sample_prefetch.pq, "read_table", recording_read)
    _stub_the_parse(monkeypatch, on_parse=lambda: into_arrow.wait(5))
    _args(sample)

    prepare_dataset_tool.load_tokenizer(_config())
    assert into_arrow.is_set(), "the sample read started after the tokenizer parse"


def test_the_input_load_adopts_the_read_the_tokenizer_load_started(monkeypatch, sample):
    reads = []
    read_table = sample_prefetch.pq.read_table

    def counting_read(*args, **kwargs):
        reads.append(args[0])
        return read_table(*args, **kwargs)

    monkeypatch.setattr(sample_prefetch.pq, "read_table", counting_read)
    _stub_the_parse(monkeypatch)
    _args(sample)
    prepare_dataset_tool.load_tokenizer(_config())

    dataset = prepare_dataset_tool.load_input_dataset(_args(sample))

    assert dataset["train"]["text"] == ["document 0", "document 1", "document 2"]
    assert reads == [sample], "the input was read a second time"


def test_a_text_bake_reads_only_its_text_column(monkeypatch, sample):
    read = []
    read_table = sample_prefetch.pq.read_table

    def recording_read(*args, **kwargs):
        read.append(kwargs.get("columns"))
        return read_table(*args, **kwargs)

    monkeypatch.setattr(sample_prefetch.pq, "read_table", recording_read)
    _stub_the_parse(monkeypatch)
    _args(sample)

    prepare_dataset_tool.load_tokenizer(_config())

    assert read == [["text"]], "a text bake's read must skip the columns it never tokenizes"


def test_a_bake_rendering_conversations_reads_every_column(monkeypatch, sample):
    read = []
    read_table = sample_prefetch.pq.read_table

    def recording_read(*args, **kwargs):
        read.append(kwargs.get("columns"))
        return read_table(*args, **kwargs)

    monkeypatch.setattr(sample_prefetch.pq, "read_table", recording_read)
    _stub_the_parse(monkeypatch)
    _args(sample)

    prepare_dataset_tool.load_tokenizer(_config(mode="chat"))

    assert read == [None]


def test_a_projected_column_the_file_lacks_reads_every_column(monkeypatch, sample):
    read_table = sample_prefetch.pq.read_table
    monkeypatch.setattr(sample_prefetch.pq, "read_table", read_table)
    _stub_the_parse(monkeypatch)
    prepare_dataset_tool.load_tokenizer(_config())
    sample_prefetch._armed = sample_prefetch.SampleRead(sample, None)

    sample_prefetch.start_sample_read(["absent"])

    assert sample_prefetch.take_sample_read(sample).column_names == ["id", "text"]


def test_an_input_that_is_no_local_parquet_arms_no_read(monkeypatch):
    calls = []
    monkeypatch.setattr(sample_prefetch.pq, "read_table", lambda *a, **k: calls.append(a))

    sample_prefetch.arm_sample_read("HuggingFaceFW/fineweb-edu")
    sample_prefetch.start_sample_read(["text"])

    assert calls == []
    assert sample_prefetch.take_sample_read("HuggingFaceFW/fineweb-edu") is None


def test_a_file_edited_after_its_read_is_read_again(monkeypatch, sample):
    """The adopted table stands in for the rows, so an edit at the same path must not be baked from the old rows."""
    _stub_the_parse(monkeypatch)
    _args(sample)
    prepare_dataset_tool.load_tokenizer(_config())
    Dataset.from_list([{"id": "0", "text": "rewritten"}]).to_parquet(sample)

    assert prepare_dataset_tool.load_input_dataset(_args(sample))["train"]["text"] == ["rewritten"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
