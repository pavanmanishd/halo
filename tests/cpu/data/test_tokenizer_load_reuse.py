"""``load_tokenizer`` keeps the last load for the process: a second call with the same path and overrides must not read
the file again, and another override set must get an instance of its own."""

import pytest

from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from tests.common.tiny_models import word_level_tokenizer


@pytest.fixture
def model_dir(tmp_path):
    directory = tmp_path / "tokenizer"
    word_level_tokenizer(["alpha", "beta", "gamma"]).save_pretrained(directory)
    return str(directory)


def _config(model_dir: str, **overrides) -> PreprocessingConfig:
    return PreprocessingConfig(model_name_or_path=model_dir, mode="text", **overrides)


@pytest.fixture(autouse=True)
def _cold_memo(monkeypatch):
    monkeypatch.setattr(prepare_dataset_tool, "_loaded_tokenizer", None)


def test_the_same_load_reads_the_tokenizer_once(monkeypatch, model_dir):
    reads = []
    from_pretrained = prepare_dataset_tool.AutoTokenizer.from_pretrained

    def counting(*args, **kwargs):
        reads.append(args[0])
        return from_pretrained(*args, **kwargs)

    monkeypatch.setattr(prepare_dataset_tool.AutoTokenizer, "from_pretrained", counting)

    first = prepare_dataset_tool.load_tokenizer(_config(model_dir))
    second = prepare_dataset_tool.load_tokenizer(_config(model_dir))

    assert first is second
    assert reads == [model_dir]


def test_a_different_override_set_gets_its_own_tokenizer(model_dir):
    first = prepare_dataset_tool.load_tokenizer(_config(model_dir))
    second = prepare_dataset_tool.load_tokenizer(_config(model_dir, pad_token="alpha"))

    assert second is not first
    assert second.pad_token == "alpha"
    assert first.pad_token != "alpha"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
