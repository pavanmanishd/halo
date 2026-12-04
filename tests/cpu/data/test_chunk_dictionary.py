"""The chunk dictionary encodes raw text to exactly the ids the tokenizer's batch encoder gives each text alone, on
every track tokenizer, and the load-time probe refuses a cut set the tokenizer does not admit."""

import copy
import functools
import logging

import pytest
from tokenizers import AddedToken, normalizers

from halo.data.pipeline import chunk_dictionary
from halo.data.pipeline.chunk_dictionary import (
    _find_separator,
    encode_by_chunk_dictionary,
    find_chunk_dictionary_mismatch,
    resolve_chunk_dictionary_encoder,
)
from tests.common.models import (
    GEMMA4_26B_A4B,
    GPT_OSS_20B,
    INKLING_SMALL,
    MISTRAL3_119B_MOE,
    NEMOTRON_3_5_LIGHTNING,
    QWEN3_0_6B,
)
from tests.common.tokenizers import load_cached_tokenizer

TOKENIZERS = (GPT_OSS_20B, GEMMA4_26B_A4B, MISTRAL3_119B_MOE, NEMOTRON_3_5_LIGHTNING, INKLING_SMALL, QWEN3_0_6B)

TEXTS = [
    "a\n \nb  c   d\t\te \t f\r\ng\n\nh",
    "   leading spaces, trailing spaces   ",
    "don't I'M we'll they'd it's 'quoted' 12345 6789 3.14 1,000,000",
    "non breaking space, ideographic　space and 中文 测试 日本語 한국어 العربية",
    "emoji 🚀🔥 👍🏽 👨‍👩‍👧 é é ño",
    "<a> </b> x> <y if (a > b) { return a; } // ok\n/* c */ http://x.y/z?q=1",
    "<|endoftext|> a literal special-token string <|im_start|>assistant <|im_end|> <eos> </s> <pad>",
    "Line one.\nLine two\n\n3 items:\n- a\n-b\nEnd",
    "word " * 300,
    " ",
    "",
    "\n",
    "x",
    "",
]


@functools.cache
def _tokenizer(model: str):
    return load_cached_tokenizer(model)


def _per_text_ids(tokenizer, texts: list[str]) -> list[list[int]]:
    return [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts]


def _split(lengths, ids) -> list[list[int]]:
    rows, start = [], 0
    for length in lengths:
        rows.append(ids[start : start + length].tolist())
        start += length
    return rows


@pytest.mark.parametrize("model", TOKENIZERS)
def test_every_track_tokenizer_encodes_the_same_ids_through_the_dictionary(model):
    tokenizer = _tokenizer(model)
    encoder = resolve_chunk_dictionary_encoder(tokenizer)
    assert encoder is not None, f"{model}: the chunk dictionary refused a track tokenizer"
    # Repeats put the same chunks in several documents, which the gather must expand once per occurrence.
    texts = TEXTS + TEXTS[::-1] + [f"{added} {text}" for added in tokenizer.all_special_tokens for text in TEXTS[:3]]
    assert _split(*encoder(tokenizer, texts)) == _per_text_ids(tokenizer, texts)
    assert [len(part) for part in encoder(tokenizer, [])] == [0, 0]
    assert encoder(tokenizer, ["", ""])[0].tolist() == [0, 0]
    # A bound tokenizer would be hashed a second time into every raw-text map's cache key.
    assert encoder.args == (), "the encoder binds the tokenizer"


def test_a_cut_before_every_space_is_caught_by_the_probe():
    """A space after a newline joins a whitespace run, so cutting there changes ids the probe must see."""
    tokenizer = _tokenizer(QWEN3_0_6B)
    encoder = resolve_chunk_dictionary_encoder(tokenizer)
    widened = functools.partial(
        encode_by_chunk_dictionary,
        cut_pairs=tuple({*encoder.keywords["cut_pairs"], *((left, 0x20) for left in range(256))}),
        separator=encoder.keywords["separator"],
    )
    assert _split(*widened(tokenizer, ["a\n \nb"])) != _per_text_ids(tokenizer, ["a\n \nb"])
    assert find_chunk_dictionary_mismatch(tokenizer, widened) is not None
    assert find_chunk_dictionary_mismatch(tokenizer, encoder) is None


def test_a_pair_a_vocabulary_token_spans_is_never_cut():
    """Gemma encodes each document as one BPE word, and its vocabulary merges ``>▁</`` across a space."""
    tokenizer = _tokenizer(GEMMA4_26B_A4B)
    encoder = resolve_chunk_dictionary_encoder(tokenizer)
    pairs = encoder.keywords["cut_pairs"]
    assert (ord(">"), ord(" ")) not in pairs and (ord("a"), ord(" ")) in pairs
    everything = functools.partial(
        encode_by_chunk_dictionary,
        cut_pairs=(*pairs, (ord(">"), ord(" "))),
        separator=encoder.keywords["separator"],
    )
    assert _split(*everything(tokenizer, ["<a> </b>"])) != _per_text_ids(tokenizer, ["<a> </b>"])


def test_an_added_token_holding_whitespace_is_refused():
    tokenizer = copy.deepcopy(_tokenizer(QWEN3_0_6B))
    tokenizer.add_tokens([AddedToken("two words", normalized=False)])
    assert resolve_chunk_dictionary_encoder(tokenizer) is None


def test_a_single_word_separator_cannot_join_chunks():
    """A ``single_word`` token only splits beside a non-word character, and a join puts it against whatever the chunk
    ends with; the backend then leaves it inside a token and the join's segment count stops matching."""
    tokenizer = copy.deepcopy(_tokenizer(QWEN3_0_6B))
    backend = tokenizer.backend_tokenizer
    added = backend.get_added_tokens_decoder()
    backend.add_tokens(
        [
            AddedToken(
                token.content,
                single_word=True,
                lstrip=token.lstrip,
                rstrip=token.rstrip,
                normalized=token.normalized,
                special=token.special,
            )
            for token in added.values()
        ]
    )

    assert _find_separator(backend) is None
    assert resolve_chunk_dictionary_encoder(tokenizer) is None


def test_a_probe_that_cannot_split_its_separator_falls_back(monkeypatch, caplog):
    """A join the backend no longer splits raises; resolving an encoder is a probe, so it must answer None rather than
    take the whole bake down with it."""
    tokenizer = _tokenizer(QWEN3_0_6B)

    def raise_on_join(*args, **kwargs):
        raise RuntimeError("Joining 3 chunks with '<|endoftext|>' split them into 2 segments")

    monkeypatch.setattr(chunk_dictionary, "find_chunk_dictionary_mismatch", raise_on_join)
    with caplog.at_level(logging.WARNING, logger=chunk_dictionary.__name__):
        assert resolve_chunk_dictionary_encoder(tokenizer) is None
    assert "cannot split" in caplog.text


def test_a_normalizer_outside_the_allowlist_is_refused():
    tokenizer = copy.deepcopy(_tokenizer(QWEN3_0_6B))
    tokenizer.backend_tokenizer.normalizer = normalizers.Lowercase()
    assert resolve_chunk_dictionary_encoder(tokenizer) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
