"""The batched raw-text bake emits exactly the rows the per-row path did, for every fast tokenizer's traffic, and a
packed bake carries no mask. The per-row rules are restated here rather than kept as a second implementation: they
are what the bake emitted before it batched, so an equality with them is the no-change proof."""

import functools
import tempfile

import pyarrow as pa
import pytest
from datasets import Dataset, load_from_disk

from halo.data.pipeline.rejected_rows import REJECTION_MARKER
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.model_loading.tokenizer_backend import tokenize_text_batch, verify_text_batch_encoding
from tests.common.models import (
    GEMMA4_26B_A4B,
    GPT_OSS_20B,
    INKLING_SMALL,
    MISTRAL3_119B_MOE,
    NEMOTRON_3_5_LIGHTNING,
    QWEN3_0_6B,
    QWEN3_4B_INSTRUCT,
)
from tests.common.tokenizers import load_cached_tokenizer

TOKENIZERS = (
    GPT_OSS_20B,
    GEMMA4_26B_A4B,
    MISTRAL3_119B_MOE,
    NEMOTRON_3_5_LIGHTNING,
    INKLING_SMALL,
    QWEN3_4B_INSTRUCT,
    QWEN3_0_6B,
)

# Every shape the per-row rules branch on: blank text, text a normalizer may strip, both kinds of literal special
# token, a document past the cap, and an unmatched final special token.
TEXTS = [
    "Two plus two is four.",
    "",
    "   \n\t  ",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥 中文 العربية",
    "<|endoftext|> a literal special-token string <|im_start|>assistant <|im_end|>",
    "word " * 300,
    "Short.",
    "The quick brown fox jumps over the lazy dog, then naps in the warm afternoon sun.",
    "one two three four five six seven eight nine ten",
]

# (max_length, append_eos, pack_sequences); a packed bake leaves truncation to the strategy, as the bake does.
KNOBS = [
    (32, True, True),
    (32, False, True),
    (8, True, True),
    (32, True, False),
]


@functools.cache
def _tokenizer(model: str):
    """Loaded once per process: a bake test loads several tokenizers, and gpt-oss's alone takes seconds."""
    return load_cached_tokenizer(model)


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache per test: a warm hit would replay another test's map."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _per_row_ids(tokenizer, text: object, max_length: int, append_eos: bool, truncate: bool) -> list[int] | None:
    """The row map this batch map replaces, rule for rule; None where it emitted the rejection sentinel."""
    eos_id = tokenizer.eos_token_id
    if not isinstance(text, str) or not text:
        return None
    ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
    add_eos = append_eos and eos_id is not None
    if truncate:
        cap = max_length - 1 if add_eos else max_length
        ids = ids[:cap] if len(ids) > cap else ids
    if add_eos:
        ids = ids + [eos_id]
    return ids or None


def _config(max_length: int, append_eos: bool, pack: bool, num_proc: int = 1) -> PreprocessingConfig:
    return PreprocessingConfig(
        model_name_or_path=QWEN3_0_6B,
        max_length=max_length,
        mode="text",
        append_eos=append_eos,
        pack_sequences=pack,
        num_proc=num_proc,
    )


@pytest.mark.parametrize("model", TOKENIZERS)
@pytest.mark.parametrize("max_length,append_eos,pack", KNOBS)
def test_the_batched_bake_emits_the_per_row_rows(model, max_length, append_eos, pack):
    tokenizer = _tokenizer(model)
    config = _config(max_length, append_eos, pack)
    truncate = not pack
    dataset = Dataset.from_dict({"text": TEXTS})

    tokenized = tokenize_dataset(dataset, tokenizer, config)

    expected = [ids for text in TEXTS if (ids := _per_row_ids(tokenizer, text, max_length, append_eos, truncate))]
    assert tokenized["input_ids"] == expected, f"{model}: the batched bake changed a row's ids"
    assert REJECTION_MARKER not in tokenized.column_names, tokenized.column_names
    assert ("attention_mask" in tokenized.column_names) == (not pack), tokenized.column_names
    assert tokenized.features["input_ids"].feature.pa_type == pa.int32(), tokenized.features
    if not pack:
        assert tokenized["attention_mask"] == [[1] * len(ids) for ids in expected]
        assert tokenized.features["attention_mask"].feature.pa_type == pa.int8(), tokenized.features


@pytest.mark.parametrize("model", TOKENIZERS)
def test_the_batch_encoder_matches_the_tokenizer_per_text(model):
    """The seam itself, on the batch shapes the tokenizers' post-processors differ on."""
    tokenizer = _tokenizer(model)
    verify_text_batch_encoding(tokenizer)
    texts = [*TEXTS, "", " <|endoftext|> ", tokenizer.eos_token or ""]
    expected = [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts]
    assert tokenize_text_batch(tokenizer, texts) == expected
    assert tokenize_text_batch(tokenizer, []) == []


@pytest.mark.parametrize("model", TOKENIZERS)
def test_a_packed_bake_carries_no_mask(model):
    """The mask the packing step drops is never built: a packed artifact is input_ids and seq_lengths alone."""
    tokenizer = _tokenizer(model)
    config = _config(64, True, True)
    dataset = Dataset.from_dict({"text": TEXTS})

    tokenized = tokenize_dataset(dataset, tokenizer, config)
    assert "attention_mask" not in tokenized.column_names, "a packed bake built a mask its packing step drops"

    with tempfile.TemporaryDirectory() as output:
        preprocess_dataset(dataset, tokenizer, config, output)
        baked = load_from_disk(output)["train"]
    assert set(baked.column_names) == {"input_ids", "seq_lengths"}, baked.column_names
    assert baked.features["input_ids"].feature.pa_type == pa.int32(), baked.features


def test_only_blank_text_is_dropped():
    """Whitespace is text: the bake rejects an empty or non-string document, not one that tokenizes no words."""
    tokenizer = _tokenizer(QWEN3_0_6B)
    dataset = Dataset.from_dict({"text": ["", None, "only real row", "   "]})
    tokenized = tokenize_dataset(dataset, tokenizer, _config(16, True, False))
    eos = tokenizer.eos_token_id
    assert tokenized["input_ids"] == [
        tokenizer("only real row", add_special_tokens=False)["input_ids"] + [eos],
        tokenizer("   ", add_special_tokens=False)["input_ids"] + [eos],
    ]


def test_an_empty_split_bakes_to_an_empty_dataset():
    """``datasets`` calls no batch, so the map emits no column; dropping a marker that never existed must not raise."""
    tokenizer = _tokenizer(QWEN3_0_6B)
    tokenized = tokenize_dataset(Dataset.from_dict({"text": []}), tokenizer, _config(16, True, True))
    assert len(tokenized) == 0 and tokenized.column_names == []


def test_a_split_of_only_blank_text_fails_loud():
    tokenizer = _tokenizer(QWEN3_0_6B)
    dataset = Dataset.from_dict({"text": ["", "", None]})
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(dataset, tokenizer, _config(16, True, True))


def test_a_split_that_marked_no_row_is_not_filtered_again(monkeypatch):
    """The marker is the whole record of what the map dropped: only a split that marked a row pays the filter over
    its tokens, so a clean corpus keeps the rows the tokenize map wrote."""
    filters = []
    filtered = tokenization.coordinated_filter

    def counted(*args, **kwargs):
        filters.append(kwargs.get("desc"))
        return filtered(*args, **kwargs)

    monkeypatch.setattr(tokenization, "coordinated_filter", counted)
    tokenizer = _tokenizer(QWEN3_0_6B)
    clean = Dataset.from_dict({"text": ["a document", "another document"]})
    tokenize_dataset(clean, tokenizer, _config(16, True, True))
    assert filters == []
    marked = Dataset.from_dict({"text": ["a document", ""]})
    tokenize_dataset(marked, tokenizer, _config(16, True, True))
    assert filters == ["filtering train"]


def test_the_bake_matches_at_any_worker_count():
    tokenizer = _tokenizer(QWEN3_0_6B)
    dataset = Dataset.from_dict({"text": TEXTS * 8})
    single = tokenize_dataset(dataset, tokenizer, _config(32, True, True, num_proc=1))
    parallel = tokenize_dataset(dataset, tokenizer, _config(32, True, True, num_proc=4))
    assert parallel["input_ids"] == single["input_ids"]
    assert parallel.features == single.features


class _BatchTokenizer:
    """A slow-style tokenizer: no fast backend, so the bake encodes one text per call through ``__call__``."""

    name_or_path = "org/batch-tokenizer"
    eos_token = "<eos>"
    eos_token_id = 7
    vocab_size = 32
    chat_template = "{{ messages }}"

    def __len__(self):
        return self.vocab_size

    def __call__(self, text, add_special_tokens=True, truncation=False, padding=False, max_length=None, **kwargs):
        def encode(one):
            ids = [2 + (i % 29) for i, _ in enumerate(one.split())]
            return ids[:max_length] if truncation and max_length is not None else ids

        if isinstance(text, (list, tuple)):
            return {"input_ids": [encode(one) for one in text]}
        ids = encode(text)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def test_a_tokenizer_without_a_fast_backend_bakes_the_same_rows():
    """The fallback per-text call must preserve the per-row ids, so a slow or proxy tokenizer keeps working."""
    tokenizer = _BatchTokenizer()
    dataset = Dataset.from_dict({"text": TEXTS})
    config = _config(32, True, False)

    tokenized = tokenize_dataset(dataset, tokenizer, config)

    expected = [ids for text in TEXTS if (ids := _per_row_ids(tokenizer, text, 32, True, True))]
    assert tokenized["input_ids"] == expected


class _DivergingFastTokenizer(_BatchTokenizer):
    """A fast-shaped class whose own call adds a token the raw backend cannot see."""

    all_special_tokens = ["<eos>"]

    class _Backend:
        def encode_batch_fast(self, texts, add_special_tokens=True):
            return [type("Encoding", (), {"ids": [len(text)]}) for text in texts]

    backend_tokenizer = _Backend()

    def __call__(self, text, **kwargs):
        encoded = super().__call__(text, **kwargs)
        return {**encoded, "input_ids": [1, *encoded["input_ids"]]}


def test_a_tokenizer_that_diverges_from_its_backend_is_refused():
    """A subclass that renders ids the raw backend skips would silently change every baked row."""
    with pytest.raises(ValueError, match="batched text encoder diverges"):
        verify_text_batch_encoding(_DivergingFastTokenizer())


def test_the_batch_processor_pins_the_rejection_marker_and_no_wider_ids():
    tokenizer = _tokenizer(QWEN3_0_6B)
    process = build_text_batch_processor(tokenizer, 32, append_eos=True, truncate=True, keep_attention_mask=False)
    table = process({"text": ["", "a real document", None]})
    assert table.column_names == ["input_ids", REJECTION_MARKER]
    assert table.column(REJECTION_MARKER).to_pylist() == [True, False, True]
    assert table.schema.field("input_ids").type.value_type.bit_width == 32


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
