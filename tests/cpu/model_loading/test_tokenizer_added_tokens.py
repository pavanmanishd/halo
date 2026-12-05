#!/usr/bin/env python3
"""The added-token table handed to ``AutoTokenizer`` reproduces the tokenizer transformers loads by parsing the whole
``tokenizer.json`` in Python: same serialized backend, same vocabulary, same ids. A tokenizer whose config states its own
table, and any input this cannot read, keeps today's call."""

import hashlib
import json
import random
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import BPE
from transformers import AddedToken, AutoTokenizer, PreTrainedTokenizerFast

from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.model_loading import tokenizer_added_tokens
from halo.model_loading.tokenizer_added_tokens import added_tokens_kwargs

SPECIALS = [f"<extra_{index}>" for index in range(200)]
WORDS = [f"word{index}" for index in range(300)]
STRINGS = 2000


@pytest.fixture(scope="module")
def tokenizer_dir(tmp_path_factory):
    """A fast tokenizer whose ``tokenizer.json`` carries 200 added tokens and whose config, like Mistral Small 4's,
    states none of them: transformers rebuilds that table from the file in Python."""
    directory = tmp_path_factory.mktemp("tokenizer")
    vocab = {
        **{word: index for index, word in enumerate(WORDS)},
        **{f"{word}</w>": 300 + i for i, word in enumerate(WORDS)},
    }
    backend = Tokenizer(BPE(vocab=vocab, merges=[], unk_token=None, fuse_unk=True))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="word0", pad_token="word0")
    tokenizer.add_tokens([AddedToken(token, normalized=False, special=True) for token in SPECIALS])
    tokenizer.save_pretrained(str(directory))
    config_path = directory / "tokenizer_config.json"
    config = json.loads(config_path.read_text())
    config.pop("added_tokens_decoder", None)
    config_path.write_text(json.dumps(config))
    return str(directory)


def _copy(source: str, destination):
    destination.mkdir()
    for file in ("tokenizer.json", "tokenizer_config.json"):
        (destination / file).write_bytes((Path(source) / file).read_bytes())
    return destination


def _serialized(tokenizer) -> str:
    return hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()


def _texts() -> list[str]:
    """Fineweb-like strings plus every special token and the mixture a corpus holds."""
    rng = random.Random(0)
    texts = [SPECIALS[0], SPECIALS[-1], " ".join(SPECIALS[:5]), "a word1 word2 sentence", "", " word7"]
    texts += [" ".join(rng.choices(WORDS, k=rng.randint(1, 40))) for _ in range(STRINGS)]
    texts += [f"{rng.choice(WORDS)} {rng.choice(SPECIALS)} {rng.choice(WORDS)}" for _ in range(200)]
    return texts


def test_the_table_is_the_files_own(tokenizer_dir):
    table = added_tokens_kwargs(tokenizer_dir)["added_tokens_decoder"]
    written = Tokenizer.from_file(f"{tokenizer_dir}/tokenizer.json").get_added_tokens_decoder()

    assert sorted(table) == sorted(written)
    assert {index: str(token) for index, token in table.items()} == {
        index: token.content for index, token in written.items()
    }
    assert set(SPECIALS) <= {str(token) for token in table.values()}


def test_the_tokenizer_loads_the_same_with_the_table_handed_over(tokenizer_dir):
    texts = _texts()
    parsed = AutoTokenizer.from_pretrained(tokenizer_dir)
    handed = AutoTokenizer.from_pretrained(tokenizer_dir, **added_tokens_kwargs(tokenizer_dir))

    assert _serialized(handed) == _serialized(parsed)
    assert handed.get_vocab() == parsed.get_vocab()
    assert handed.added_tokens_decoder == parsed.added_tokens_decoder
    assert handed.all_special_tokens == parsed.all_special_tokens
    assert handed.all_special_ids == parsed.all_special_ids
    assert handed(texts)["input_ids"] == parsed(texts)["input_ids"]


def test_the_bake_load_parses_no_tokenizer_json_in_python(tokenizer_dir, monkeypatch):
    """The table is the whole reason transformers reads that file in Python: the bake must not pay for the parse."""
    parsed = []
    load_json = json.load

    def recording_load(handle, *args, **kwargs):
        parsed.append(getattr(handle, "name", ""))
        return load_json(handle, *args, **kwargs)

    monkeypatch.setattr(prepare_dataset_tool, "_loaded_tokenizer", None)
    monkeypatch.setattr(json, "load", recording_load)
    config = PreprocessingConfig(model_name_or_path=tokenizer_dir, mode="text")
    monkeypatch.setattr(prepare_dataset_tool, "apply_tokenizer_overrides", lambda tokenizer, config: None)
    monkeypatch.setattr(prepare_dataset_tool, "text_tokenizer_builder", lambda tokenizer: None)

    prepare_dataset_tool.load_tokenizer(config)

    assert [name for name in parsed if name.endswith("tokenizer.json")] == []


def test_a_config_that_states_its_own_table_keeps_todays_call(tokenizer_dir, tmp_path):
    """transformers reads that table straight from the config, so handing another one over is work for nothing."""
    stated = _copy(tokenizer_dir, tmp_path / "stated")
    config = json.loads((stated / "tokenizer_config.json").read_text())
    config["added_tokens_decoder"] = {index: {"content": token} for index, token in enumerate(SPECIALS)}
    (stated / "tokenizer_config.json").write_text(json.dumps(config))

    assert added_tokens_kwargs(str(stated)) == {}


def test_another_transformers_release_keeps_todays_call(tokenizer_dir, monkeypatch):
    monkeypatch.setattr(tokenizer_added_tokens, "_installed_major", lambda: 4)

    assert added_tokens_kwargs(tokenizer_dir) == {}


@pytest.mark.parametrize("path", ["org/model", "/nonexistent/model"])
def test_an_input_that_is_no_local_directory_keeps_todays_call(path):
    assert added_tokens_kwargs(path) == {}


def test_a_directory_without_a_tokenizer_json_keeps_todays_call(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"pad_token": "<pad>"}))

    assert added_tokens_kwargs(str(tmp_path)) == {}


@pytest.mark.parametrize("name", ["special_tokens_map.json", "added_tokens.json"])
def test_a_directory_shipping_a_merged_table_file_keeps_todays_call(tokenizer_dir, tmp_path, name):
    """The legacy branch merges ``added_tokens.json`` and ``special_tokens_map.json`` into the table; a supplied one
    would drop them."""
    directory = _copy(tokenizer_dir, tmp_path / "merged")
    (directory / name).write_text(json.dumps({"<added>": 900}))

    assert added_tokens_kwargs(str(directory)) == {}


def test_a_file_without_the_array_keeps_todays_call(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"pad_token": "<pad>"}))
    (tmp_path / "tokenizer.json").write_text(json.dumps({"version": "1.0", "model": {"type": "BPE", "vocab": {}}}))

    assert added_tokens_kwargs(str(tmp_path)) == {}


def test_a_file_whose_array_is_no_table_keeps_todays_call(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"pad_token": "<pad>"}))
    (tmp_path / "tokenizer.json").write_text(json.dumps({"added_tokens": {"<a>": 0}}))

    assert added_tokens_kwargs(str(tmp_path)) == {}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
