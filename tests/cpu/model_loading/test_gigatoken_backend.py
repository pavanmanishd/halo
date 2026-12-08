#!/usr/bin/env python3
"""The gigatoken tokenizer backend. Equivalence-probe tests drive a fake backend, so the guard is pinned without the
optional extra."""

import logging
import pickle
from pathlib import Path

import numpy as np
import pytest
from datasets import Dataset
from PIL import Image

from halo.data.pipeline import text_encode
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.distributed.tensor_parallel.hf_plan import is_input_embedding_tp_sharded
from halo.model_loading import gigatoken_text
from halo.model_loading import tokenizer_backend as tb
from halo.model_loading.tokenizer_backend import (
    TOKENIZER_BACKENDS,
    GigatokenTokenizerProxy,
    install_processor_backend,
    resolve_tokenizer_backend,
)
from halo.model_loading.tokenizer_setup import configure_run_tokenizer
from tests.common.models import PINNED_REVISIONS, QWEN2_5_VL_3B, QWEN3_0_6B
from tests.common.tokenizers import load_cached_processor, load_cached_tokenizer

MODEL_NAME = QWEN3_0_6B
VLM_MODEL_NAME = QWEN2_5_VL_3B
VLM_MODEL_REVISION = PINNED_REVISIONS[QWEN2_5_VL_3B]


class PreprocessingArgsStub:
    pad_token = bos_token = eos_token = chat_template = added_special_tokens = reasoning_effort_field = None
    force_chat_template = False

    def __init__(self, tokenizer_backend: str) -> None:
        self.tokenizer_backend = tokenizer_backend


CONVERSATIONS = [
    [
        {"role": "user", "content": "Hello, how are you?"},
        {"role": "assistant", "content": "I'm doing well, thank you! Ünïcodé 🚀"},
    ],
    [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "2+2 equals 4."},
    ],
]


def test_unknown_backend_rejected():
    with pytest.raises(ValueError, match="tokenizer_backend"):
        resolve_tokenizer_backend(object(), "typo")


def test_hf_backend_is_passthrough():
    """No wrapping, no probes."""
    sentinel = object()
    assert resolve_tokenizer_backend(sentinel, "hf") is sentinel


def test_vlm_processor_backend_parity():
    """Image pads included, with pixel_values and grid identical."""
    pytest.importorskip("gigatoken")

    processor = load_cached_processor(VLM_MODEL_NAME, revision=VLM_MODEL_REVISION)

    img = Image.fromarray(np.full((64, 64, 3), [100, 150, 200], dtype=np.uint8))
    conv = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What color? Ünïcodé 🚀"}]},
        {"role": "assistant", "content": "Blue-ish."},
    ]
    text = processor.apply_chat_template(conv, tokenize=False)
    base = processor(text=[text], images=[img], return_tensors="pt")

    install_processor_backend(processor, "gigatoken")
    swapped = processor(text=[text], images=[img], return_tensors="pt")

    assert swapped["input_ids"].tolist() == base["input_ids"].tolist()
    assert (swapped["pixel_values"] == base["pixel_values"]).all()
    assert swapped["image_grid_thw"].tolist() == base["image_grid_thw"].tolist()


def test_proxy_matches_hf_tokenizer():
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    proxy = resolve_tokenizer_backend(tokenizer, "gigatoken")

    rendered = tokenizer.apply_chat_template(CONVERSATIONS[0], tokenize=False)
    for text in (rendered, "plain text with numbers 12345", "Ünïcodé — em—dash… 🚀🔥"):
        for add_special_tokens in (False, True):
            expected = tokenizer(text, add_special_tokens=add_special_tokens)["input_ids"]
            actual = list(proxy(text, add_special_tokens=add_special_tokens)["input_ids"])
            assert actual == expected, f"proxy diverges on {text[:40]!r}"

    expected = tokenizer(rendered, truncation=True, max_length=16)["input_ids"]
    actual = list(proxy(rendered, truncation=True, max_length=16)["input_ids"])
    assert actual == expected, "proxy diverges under truncation"

    # The dataset cache fingerprint reads these off the tokenizer.
    assert proxy.name_or_path == tokenizer.name_or_path
    assert proxy.vocab_size == tokenizer.vocab_size
    assert len(proxy) == len(tokenizer)
    assert proxy.chat_template == tokenizer.chat_template
    assert proxy.eos_token_id == tokenizer.eos_token_id


def test_proxy_pickle_roundtrip():
    """datasets.map workers pickle the processor closure; the Rust backend is dropped and rebuilt lazily."""
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    proxy = resolve_tokenizer_backend(tokenizer, "gigatoken")

    restored = pickle.loads(pickle.dumps(proxy))
    text = tokenizer.apply_chat_template(CONVERSATIONS[1], tokenize=False)
    assert list(restored(text)["input_ids"]) == tokenizer(text)["input_ids"]


def test_proxy_transparency():
    """Attribute writes must reach the wrapped tokenizer so its bound methods see them."""
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    proxy = resolve_tokenizer_backend(tokenizer, "gigatoken")

    assert isinstance(proxy, type(tokenizer))

    original_side = tokenizer.padding_side
    proxy.padding_side = "left"
    assert tokenizer.padding_side == "left"
    tokenizer.padding_side = original_side

    assert resolve_tokenizer_backend(proxy, "gigatoken") is proxy


def test_configure_run_tokenizer_resolves_backend():
    """The single seam through which every training script gets the proxy."""
    pytest.importorskip("gigatoken")

    tokenizer = load_cached_tokenizer(MODEL_NAME)
    hf_args = PreprocessingArgsStub("hf")
    assert (
        configure_run_tokenizer(hf_args, None, tokenizer, 512, embeddings_sharded=is_input_embedding_tp_sharded)
        is tokenizer
    )

    proxy = configure_run_tokenizer(
        PreprocessingArgsStub("gigatoken"), None, tokenizer, 512, embeddings_sharded=is_input_embedding_tp_sharded
    )
    assert type(proxy) is GigatokenTokenizerProxy
    text = tokenizer.apply_chat_template(CONVERSATIONS[0], tokenize=False)
    assert list(proxy(text)["input_ids"]) == tokenizer(text)["input_ids"]


@pytest.mark.parametrize("mode", ["chat", "text"])
def test_tokenize_dataset_backend_parity(mode):
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)

    if mode == "chat":
        dataset = Dataset.from_dict({"conversation": CONVERSATIONS})
        # The config default is the training-side "prompt"; this fixture names its column otherwise.
        extra = {"conversation_field": "conversation"}
    else:
        dataset = Dataset.from_dict({"text": ["A raw pretraining document.\n\nWith newlines.", "Another one. 🚀"]})
        extra = {"mode": "text"}

    results = {}
    for backend in TOKENIZER_BACKENDS:
        config = PreprocessingConfig(
            model_name_or_path=MODEL_NAME,
            max_length=512,
            tokenizer_backend=backend,
            **extra,
        )
        tokenized = tokenize_dataset(dataset, tokenizer, config)
        results[backend] = tokenized[:]

    assert results["gigatoken"]["input_ids"] == results["hf"]["input_ids"]
    assert results["gigatoken"] == results["hf"], "the backends baked different columns"


class _FakeGigatoken:
    """``corrupt=None`` is a faithful backend."""

    def __init__(self, corrupt=None, load_error=None, bulk_corrupt=None):
        self._corrupt = corrupt
        self._load_error = load_error
        self._bulk_corrupt = bulk_corrupt
        outer = self

        class Tokenizer:
            def __init__(self, hf):
                if outer._load_error is not None:
                    raise outer._load_error
                self._hf = hf

            def as_hf(self):
                def _encode(text, **kwargs):
                    out = dict(self._hf(text, **kwargs))
                    if outer._corrupt is not None:
                        out["input_ids"] = outer._corrupt(list(out["input_ids"]), kwargs)
                    return out

                return _encode

            def encode_batch_list(self, texts, parallel=False):
                rows = [self._hf(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts]
                if outer._bulk_corrupt is not None:
                    rows = [outer._bulk_corrupt(ids) for ids in rows]
                return rows

        self.Tokenizer = Tokenizer


def test_a_faithful_backend_is_accepted_without_the_package(monkeypatch):
    """Anti-vacuity: a verifier rejecting everything could not pass both tests."""
    monkeypatch.setattr(tb, "find_gigatoken", lambda: _FakeGigatoken())
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    resolved = tb.resolve_tokenizer_backend(tokenizer, "gigatoken")
    assert type(resolved) is tb.GigatokenTokenizerProxy


def test_a_backend_that_diverges_only_under_truncation_is_rejected(monkeypatch):
    """One token off at the ``max_length`` boundary silently shifts every label in a packed dataset."""
    monkeypatch.setattr(
        tb,
        "find_gigatoken",
        lambda: _FakeGigatoken(corrupt=lambda ids, kw: ids[:-1] if kw.get("truncation") and ids else ids),
    )
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    with pytest.raises(ValueError, match="diverges"):
        tb.resolve_tokenizer_backend(tokenizer, "gigatoken")


def test_a_backend_that_diverges_on_special_tokens_is_rejected(monkeypatch):
    """Mishandled BOS/EOS shifts every sequence by one token."""
    monkeypatch.setattr(
        tb,
        "find_gigatoken",
        lambda: _FakeGigatoken(corrupt=lambda ids, kw: ([0] + ids) if kw.get("add_special_tokens") else ids),
    )
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    with pytest.raises(ValueError, match="diverges"):
        tb.resolve_tokenizer_backend(tokenizer, "gigatoken")


def test_the_startup_probes_leave_the_backend_untruncated():
    """The truncation probe enables the backend's own truncation; a batch encoder afterwards would silently cut every
    document at the probe length."""
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    tb.resolve_tokenizer_backend(tokenizer, "gigatoken")
    assert tokenizer.backend_tokenizer.truncation is None
    long_text = "word " * 40
    assert len(tb.tokenize_text_batch(tokenizer, [long_text])[0]) == len(
        tokenizer(long_text, add_special_tokens=False, truncation=False)["input_ids"]
    )


class _TokenizerDirectoryStub:
    """The surface the builder reads: a backend it could serialize, and the directory it was loaded from."""

    def __init__(self, directory) -> None:
        self.name_or_path = str(directory)
        self.backend_tokenizer = object()


class _RecordingGigatoken:
    """A gigatoken whose load always fails, so the builder falls back and the test reads what it was handed."""

    def __init__(self) -> None:
        self.sources = []
        recorder = self

        class Tokenizer:
            def __init__(self, source) -> None:
                recorder.sources.append(source)
                raise ValueError("no Rust encoder here")

        self.Tokenizer = Tokenizer


def test_the_encoder_reads_the_tokenizer_file_when_the_directory_holds_one(monkeypatch, tmp_path):
    """The JSON the tokenizer would serialize to, read as bytes: no Python string of it in between, so the build
    overlaps the caller's own load instead of holding the interpreter."""
    written = tmp_path / "tokenizer.json"
    written.write_text("{}")
    recorder = _RecordingGigatoken()
    monkeypatch.setattr(tb, "find_gigatoken", lambda: recorder)
    tokenizer = _TokenizerDirectoryStub(tmp_path)

    assert gigatoken_text.tokenizer_file(tokenizer.name_or_path) == str(written)
    assert gigatoken_text.TextTokenizerBuilder(tokenizer, str(written)).resolve() is tokenizer
    assert recorder.sources == [str(written)]


@pytest.mark.parametrize("name_or_path", ["Qwen/Qwen3-0.6B", "/nowhere/at/all"])
def test_a_source_that_names_no_tokenizer_file_leaves_the_encoder_on_the_tokenizer(monkeypatch, name_or_path):
    """A Hub id, or a directory holding only a sentencepiece model, is serialized from the tokenizer instead."""
    assert gigatoken_text.tokenizer_file(name_or_path) is None
    recorder = _RecordingGigatoken()
    monkeypatch.setattr(tb, "find_gigatoken", lambda: recorder)
    tokenizer = _TokenizerDirectoryStub(name_or_path)

    assert gigatoken_text.TextTokenizerBuilder(tokenizer).resolve() is tokenizer
    assert recorder.sources == [tokenizer]


def test_one_builder_is_started_per_tokenizer_and_kept(monkeypatch, tmp_path):
    """The load that has just built the tokenizer starts the encoder's build there, and the encode that needs it joins
    that builder rather than starting a second load of the same files."""
    (tmp_path / "tokenizer.json").write_text("{}")
    monkeypatch.setattr(gigatoken_text, "_started", None)
    started = []
    monkeypatch.setattr(
        gigatoken_text,
        "TextTokenizerBuilder",
        lambda tokenizer, source: started.append((tokenizer, source)) or tokenizer,
    )
    first, second = _TokenizerDirectoryStub(tmp_path), _TokenizerDirectoryStub(tmp_path)

    assert gigatoken_text.text_tokenizer_builder(first) is first
    assert gigatoken_text.text_tokenizer_builder(first) is first
    assert gigatoken_text.text_tokenizer_builder(second) is second
    assert started == [(first, str(tmp_path / "tokenizer.json")), (second, str(tmp_path / "tokenizer.json"))]


def test_a_tokenizer_the_bulk_encoder_cannot_load_keeps_the_hf_path(monkeypatch, caplog):
    """An accelerator that cannot load the tokenizer is skipped, not fatal."""
    monkeypatch.setattr(tb, "find_gigatoken", lambda: _FakeGigatoken(load_error=ValueError("unsupported tokenizer")))
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    with caplog.at_level(logging.WARNING, logger=gigatoken_text.__name__):
        assert gigatoken_text.TextTokenizerBuilder(tokenizer).resolve() is tokenizer
    assert "HF tokenizer" in caplog.text


def test_a_bulk_encoder_that_diverges_on_the_startup_probes_keeps_the_hf_path(monkeypatch, caplog):
    """The startup probe runs the encoder a bake will use, so a Rust encoder that shifts one id never becomes the
    tokenizer's batch encoder."""
    monkeypatch.setattr(tb, "find_gigatoken", lambda: _FakeGigatoken(bulk_corrupt=lambda ids: ids[:-1]))
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    with caplog.at_level(logging.WARNING, logger=gigatoken_text.__name__):
        assert gigatoken_text.TextTokenizerBuilder(tokenizer).resolve() is tokenizer
    assert "bulk encoder diverges" in caplog.text


def test_a_resolved_text_tokenizer_encodes_each_batch_through_the_bulk_encoder():
    """The ids are the wrapped tokenizer's, batch for batch, including the shapes the probes do not reach."""
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    resolved = gigatoken_text.TextTokenizerBuilder(tokenizer).resolve()
    assert type(resolved) is GigatokenTokenizerProxy
    texts = [
        "A raw pretraining document.\n\nWith newlines, 12345 and 1,000.5.",
        "",
        "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥 中文 العربية",
        "<|endoftext|> a literal special-token string <|im_start|>assistant",
        "word " * 300,
    ]
    expected = [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts]
    assert tb.tokenize_text_batch(resolved, texts) == expected
    lengths, values = resolved.encode_texts_arrays(texts)
    starts = np.concatenate(([0], np.cumsum(lengths)))
    assert [values[start:end].tolist() for start, end in zip(starts[:-1], starts[1:], strict=True)] == expected
    assert values.dtype == np.int32


def test_a_bulk_encoder_that_diverges_is_dropped_for_the_hf_batch_encoder(caplog):
    """The HF ids are what a bake emits, so a bulk encoder that would change one must lose to them."""
    pytest.importorskip("gigatoken")
    ak = pytest.importorskip("awkward")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    resolved = gigatoken_text.TextTokenizerBuilder(tokenizer).resolve()

    class _CorruptBulk:
        def encode_batch_list(self, texts, parallel=False):
            return [[] for _ in texts]

        def encode_batch(self, texts, parallel=False):
            return ak.Array([[] for _ in texts])

    object.__setattr__(resolved, "_bulk", _CorruptBulk())
    texts = ["Two plus two is four.", "A second document with more words in it."]
    with caplog.at_level(logging.WARNING, logger=tb.__name__):
        rows = tb.tokenize_text_batch(resolved, texts)
        arrays = resolved.encode_texts_arrays(texts)
    assert rows == [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts]
    assert arrays is None
    assert resolved._bulk_disabled
    assert "diverges" in caplog.text


def test_a_text_bake_takes_the_bulk_arrays(monkeypatch, tmp_path):
    """The default hf backend upgrades when the extra verifies, and a text bake takes the flat arrays with no id
    change."""
    pytest.importorskip("gigatoken")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    original = GigatokenTokenizerProxy.encode_texts_arrays
    seen = []

    def recording(self, texts):
        seen.append(len(texts))
        return original(self, texts)

    monkeypatch.setattr(GigatokenTokenizerProxy, "encode_texts_arrays", recording)
    dataset = Dataset.from_dict({"text": ["A raw pretraining document.", "Another one. 🚀"]})
    config = PreprocessingConfig(model_name_or_path=MODEL_NAME, max_length=512, mode="text", num_proc=1)
    tokenized = tokenize_dataset(dataset, tokenizer, config)
    assert seen, "a text bake did not reach the bulk arrays"
    expected = [
        tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] + [tokenizer.eos_token_id]
        for text in dataset["text"]
    ]
    assert tokenized["input_ids"] == expected


DIVERGING_TEXT = "A document the bulk encoder gets wrong."


class _DivergingBulk:
    """Faithful on every document but ``DIVERGING_TEXT``, which gains one id, so only the check that meets that document
    can catch it."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self.calls = []

    def _ids(self, text):
        ids = self._tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        return [*ids, 0] if text == DIVERGING_TEXT else ids

    def encode_batch_list(self, texts, parallel=False):
        return [self._ids(text) for text in texts]

    def encode_batch(self, texts, parallel=False):
        import awkward as ak  # noqa: PLC0415  the optional extra, which this fake stands in for

        self.calls.append(len(texts))
        # Typed like the Rust call's own empty batch, which an untyped empty array is not.
        return ak.Array([self._ids(text) for text in texts] or np.empty((0, 0), dtype=np.int64))


def _bake_texts(tokenizer_backend: object, texts: list[str], tmp_path: Path, monkeypatch) -> list[list[int]]:
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))
    dataset = Dataset.from_dict({"text": texts})
    config = PreprocessingConfig(model_name_or_path=MODEL_NAME, max_length=512, mode="text", num_proc=1)
    return tokenize_dataset(dataset, tokenizer_backend, config)["input_ids"]


def _hf_rows(tokenizer, texts: list[str]) -> list[list[int]]:
    return [
        tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] + [tokenizer.eos_token_id]
        for text in texts
        if text
    ]


def test_a_text_bake_keeps_the_hf_rows_when_the_bulk_arrays_diverge(monkeypatch, tmp_path):
    """A bulk encoder that shifts an id is dropped on the batch that reaches the divergent document; the bake still
    emits HF's."""
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    resolved = gigatoken_text.TextTokenizerBuilder(tokenizer).resolve()
    texts = ["A raw pretraining document.", DIVERGING_TEXT, "Another one with a few more words. 🚀"]

    object.__setattr__(resolved, "_bulk", _DivergingBulk(tokenizer))
    baked = _bake_texts(resolved, texts, tmp_path, monkeypatch)

    assert baked == _hf_rows(tokenizer, texts)
    assert resolved._bulk_disabled


def test_a_divergence_past_the_first_documents_of_a_batch_is_caught(monkeypatch, tmp_path):
    """A batch's sample must reach its last document: a divergence on document 32 of 32 shifts every id the bake
    emits for it while the batch's leading documents still match."""
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    resolved = gigatoken_text.TextTokenizerBuilder(tokenizer).resolve()
    texts = [f"Document {index} of a long batch." for index in range(31)] + [DIVERGING_TEXT]
    assert len(texts) > tb._BULK_EQUIVALENCE_PROBES, "the batch is too short to have documents outside the sample"

    object.__setattr__(resolved, "_bulk", _DivergingBulk(tokenizer))
    baked = _bake_texts(resolved, texts, tmp_path, monkeypatch)

    assert baked == _hf_rows(tokenizer, texts)
    assert resolved._bulk_disabled


def test_a_blank_first_batch_does_not_vouch_for_the_bulk_encoder(monkeypatch, tmp_path):
    """A batch of only blank documents encodes nothing, so it must leave the bulk encoder unproven: a bake whose second
    batch holds the first real document used to trust it there."""
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    resolved = gigatoken_text.TextTokenizerBuilder(tokenizer).resolve()
    texts = [""] * text_encode._BATCH_ROWS + [DIVERGING_TEXT]

    object.__setattr__(resolved, "_bulk", _DivergingBulk(tokenizer))
    baked = _bake_texts(resolved, texts, tmp_path, monkeypatch)

    assert baked == _hf_rows(tokenizer, texts)
    assert resolved._bulk_disabled


def test_a_user_selected_proxy_probes_its_bulk_encoder_before_the_bake(monkeypatch, tmp_path, caplog):
    """``--tokenizer_backend gigatoken`` builds the proxy itself, so the bake's builder must probe the handle it inherits
    rather than leave every forked worker to build and trust one."""
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    proxy = resolve_tokenizer_backend(tokenizer, "gigatoken")
    assert type(proxy) is GigatokenTokenizerProxy

    class _CorruptBulk(_DivergingBulk):
        def encode_batch_list(self, texts, parallel=False):
            return [list(range(3)) for _ in texts]

    object.__setattr__(proxy, "_bulk", _CorruptBulk(tokenizer))
    with caplog.at_level(logging.WARNING, logger=gigatoken_text.__name__):
        resolved = gigatoken_text.TextTokenizerBuilder(proxy).resolve()

    assert resolved is proxy, "the bake dropped the user's proxy instead of its bulk encoder"
    assert resolved._bulk_disabled, "a diverging bulk encoder survived the startup probe"
    assert "bulk encoder diverges" in caplog.text
    texts = [DIVERGING_TEXT, "A second document."]
    assert _bake_texts(resolved, texts, tmp_path, monkeypatch) == _hf_rows(tokenizer, texts)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
