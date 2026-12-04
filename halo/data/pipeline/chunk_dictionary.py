"""Raw-text encoding through a chunk dictionary: a batch's documents are cut where the tokenizer provably starts a new
pre-token, each distinct chunk is encoded once, and every document's ids are gathered back from its chunks'. The ids
are the tokenizer's own, bit for bit; a pipeline the cut argument does not cover keeps the plain batch encoder."""

import functools
import json
import logging
import re
import string
from collections.abc import Callable, Sequence
from itertools import chain
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from tokenizers.pre_tokenizers import ByteLevel
from transformers import PreTrainedTokenizer

from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy

logger = logging.getLogger(__name__)

_GRAPHIC = "".join(map(chr, range(0x21, 0x7F)))
# The byte pairs a cut may fall between: a space after a graphic character opens a pre-token in every allowlisted
# split, and so does a letter or digit after a newline; no allowlisted normalizer acts across either pair.
_CANDIDATE_CUT_PAIRS = (
    *((left, " ") for left in _GRAPHIC),
    *(("\n", right) for right in string.ascii_letters + string.digits),
)
_ADVERSARIAL_PROBES = (
    "a\n \nb  c   d\t\te \t f\r\ng\n\nh",
    "don't I'M we'll they'd it's 'quoted' 12345 6789 3.14 1,000,000",
    "non\u00a0breaking\u00a0space and \u3000ideographic and 中文 测试 日本語 한국어 العربية",
    "emoji 🚀🔥 👍🏽 family 👨\u200d👩\u200d👧 \u00e9 e\u0301 n\u0303o",
    "<a> </b> x> <y if (a > b) { return a; } // ok\n/* c */ http://x.y/z?q=1",
    "trailing space \nline\n\n\n  indented\n\tTabbed\nA1 b2\n9lives",
)


def _component_steps(component: Any, key: str) -> list[dict]:
    """A normalizer's or pre-tokenizer's steps as their serialized dicts, a ``Sequence`` flattened."""
    if component is None:
        return []
    pending, steps = [json.loads(component.__getstate__())], []
    while pending:
        step = pending.pop(0)
        if step["type"] == "Sequence":
            pending[:0] = step[key]
        else:
            steps.append(step)
    return steps


def _pipeline_refusal(backend: Any, normalizers: list[dict], pre_tokenizers: list[dict]) -> str | None:
    """Why the cut argument does not cover this pipeline, or None: only components that act within a pre-token, or
    within a run of characters a cut never splits, are allowlisted."""
    if backend.truncation is not None or backend.padding is not None or backend.encode_special_tokens:
        return "the backend truncates, pads or encodes special tokens as text"
    if type(backend.model).__name__ != "BPE" or backend.model.dropout:
        return f"a {type(backend.model).__name__} model, dropout {getattr(backend.model, 'dropout', None)}"
    for token in backend.get_added_tokens_decoder().values():
        if token.lstrip or token.rstrip or any(char.isspace() for char in token.content):
            return f"added token {token.content!r} holds or strips whitespace"
    space_replaced = False
    for step in normalizers:
        if step["type"] == "Replace" and step["pattern"] == {"String": " "}:
            space_replaced = True
        elif step["type"] != "NFC":
            return f"normalizer {step['type']}"
    for step in pre_tokenizers:
        is_isolating_regex = (
            step["type"] == "Split" and "Regex" in step["pattern"] and step["behavior"] == "Isolated"
        ) and not step["invert"]
        # A split on the space a Replace normalizer already rewrote never fires.
        is_inert_split = step["type"] == "Split" and step["pattern"] == {"String": " "} and space_replaced
        is_plain_byte_level = step["type"] == "ByteLevel" and not step["add_prefix_space"] and not step["use_regex"]
        if not (is_isolating_regex or is_inert_split or is_plain_byte_level):
            return f"pre-tokenizer {step['type']} {step.get('pattern') or ''}"
    return None


def _surface_forms(normalizers: list[dict], pre_tokenizers: list[dict]) -> tuple[str, str]:
    """How the model's vocabulary spells a space and a newline."""
    if any(step["type"] == "ByteLevel" for step in pre_tokenizers):
        spelled = ByteLevel(add_prefix_space=False, use_regex=False).pre_tokenize_str(" \n")[0][0]
        return spelled[0], spelled[1]
    replaced = [step["content"] for step in normalizers if step["type"] == "Replace"]
    return (replaced[-1] if replaced else " "), "\n"


def _cut_pairs(backend: Any, normalizers: list[dict], pre_tokenizers: list[dict]) -> tuple[tuple[int, int], ...]:
    """The candidate pairs no vocabulary token spans: with no pre-token boundary between them (one BPE word), a merge
    could cross the cut only into a token that holds the pair."""
    space, newline = _surface_forms(normalizers, pre_tokenizers)
    vocabulary = "\0".join(backend.get_vocab(with_added_tokens=False))
    spanned = {(left, " ") for left in re.findall(f"(?=([!-~]){re.escape(space)})", vocabulary)}
    spanned |= {("\n", right) for right in re.findall(f"{re.escape(newline)}([A-Za-z0-9])", vocabulary)}
    return tuple((ord(left), ord(right)) for left, right in _CANDIDATE_CUT_PAIRS if (left, right) not in spanned)


def _overlaps(separator: str, other: str) -> bool:
    """Whether a match of ``other`` could swallow part of ``separator`` next to arbitrary text."""
    return separator in other or any(
        other.endswith(separator[:size]) or other.startswith(separator[-size:]) for size in range(1, len(separator))
    )


def _find_separator(backend: Any) -> tuple[str, int] | None:
    """A special token the backend splits text on before anything else runs, so each chunk between two of them encodes
    exactly as it would alone; None when every special token could merge into a neighbouring match or is the id an
    unknown character encodes to. A ``single_word`` token only splits beside a non-word character, which a join cannot
    promise, so it never separates chunks."""
    added = backend.get_added_tokens_decoder()
    contents = [token.content for token in added.values()]
    unknown = getattr(backend.model, "unk_token", None)
    return next(
        (
            (token.content, token_id)
            for token_id, token in added.items()
            if token.special
            and not token.single_word
            and not token.normalized
            and token.content.isascii()
            and token.content != unknown
            and not any(_overlaps(token.content, other) for other in contents if other != token.content)
        ),
        None,
    )


def _batch_encoder(backend: Any) -> Callable:
    return getattr(backend, "encode_batch_fast", None) or backend.encode_batch


def _cut_offsets(data: np.ndarray, starts: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """Chunk start offsets into ``data`` (plus its end): every document start and every byte pair ``cuts`` marks."""
    boundary = np.zeros(len(data) + 1, dtype=bool)
    if len(data) > 1:
        boundary[1:-1] = cuts[data[:-1], data[1:]]
    boundary[starts] = True
    return np.flatnonzero(boundary)


def _encode_joined(backend: Any, chunks: pa.Array, separator: tuple[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """Each chunk's id count and their ids, concatenated, from one encode of the chunks joined by ``separator``."""
    text, separator_id = separator
    joined = pc.binary_join(
        pa.LargeListArray.from_arrays(pa.array([0, len(chunks)], pa.int64()), chunks),
        pa.scalar(text, pa.large_string()),
    )[0].as_py()
    ids = np.array(_batch_encoder(backend)([joined], add_special_tokens=False)[0].ids, dtype=np.int32)
    is_separator = ids == separator_id
    bounds = np.flatnonzero(is_separator)
    if len(bounds) != len(chunks) - 1:
        raise RuntimeError(
            f"Joining {len(chunks)} chunks with {text!r} split them into {len(bounds) + 1} segments: the backend no "
            f"longer splits text on that special token first. Tokenize with the plain batch encoder."
        )
    return np.diff(bounds, prepend=-1, append=len(ids)) - 1, ids[~is_separator]


def _encode_distinct(
    backend: Any, chunks: pa.Array, separator: tuple[str, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each distinct chunk's id count and where its ids start in the returned ids. A chunk holding the separator's
    text encodes alone, since joined it would split where the separator does."""
    alone = pc.match_substring(chunks, separator[0]).to_numpy(zero_copy_only=False)
    lengths = np.zeros(len(chunks), dtype=np.int64)
    ids = np.zeros(0, dtype=np.int32)
    if not alone.all():
        lengths[~alone], ids = _encode_joined(backend, chunks.filter(pa.array(~alone)), separator)
    if alone.any():
        lone = [encoding.ids for encoding in _batch_encoder(backend)(chunks.filter(pa.array(alone)).to_pylist())]
        lengths[alone] = [len(chunk_ids) for chunk_ids in lone]
        ids = np.concatenate([ids, np.fromiter(chain.from_iterable(lone), dtype=np.int32)])
    order = np.concatenate([np.flatnonzero(~alone), np.flatnonzero(alone)])
    sources = np.empty(len(chunks), dtype=np.int64)
    sources[order] = np.cumsum(lengths[order]) - lengths[order]
    return lengths, sources, ids


def encode_by_chunk_dictionary(
    tokenizer: PreTrainedTokenizer,
    texts: Sequence[str],
    *,
    cut_pairs: tuple[tuple[int, int], ...],
    separator: tuple[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Each text's id count and the batch's ids, concatenated, as encoding every text alone with no added special
    tokens gives them."""
    column = pa.array(texts, type=pa.large_string())
    starts = np.frombuffer(column.buffers()[1], dtype=np.int64, count=len(column) + 1)
    data = np.frombuffer(column.buffers()[2], dtype=np.uint8, count=int(starts[-1]))
    cuts = np.zeros((256, 256), dtype=bool)
    cuts[tuple(np.array(cut_pairs).T)] = True
    offsets = _cut_offsets(data, starts, cuts)
    chunks = pa.Array.from_buffers(
        pa.large_string(), len(offsets) - 1, [None, pa.py_buffer(offsets), column.buffers()[2]]
    )
    dictionary = chunks.dictionary_encode()
    distinct_lengths, distinct_sources, distinct_ids = _encode_distinct(
        tokenizer.backend_tokenizer, dictionary.dictionary, separator
    )
    chunk = dictionary.indices.to_numpy()
    lengths = distinct_lengths[chunk]
    sources = distinct_sources[chunk]
    ends = np.concatenate([[0], np.cumsum(lengths)])
    ids = distinct_ids[np.repeat(sources - ends[:-1], lengths) + np.arange(ends[-1])]
    return np.diff(ends[np.searchsorted(offsets, starts)]), ids


def find_chunk_dictionary_mismatch(
    tokenizer: PreTrainedTokenizer,
    encoder: Callable[[PreTrainedTokenizer, Sequence[str]], tuple[np.ndarray, np.ndarray]],
) -> str | None:
    """The first probe text ``encoder`` encodes differently from the backend's batch encoder, or None. The probes
    put every candidate cut pair between letters, digits, punctuation and non-ASCII text, next to every added token."""
    pairs = [f"{left}{right}" for left, right in _CANDIDATE_CUT_PAIRS]
    added = tokenizer.backend_tokenizer.get_added_tokens_decoder().values()
    contexts = (("", ""), ("x", "y"), ("9", "\u00e9"), ("\n", " "))
    probes = [
        *(f"{left}{pair}{right}" for left, right in contexts for pair in pairs),
        " ".join(pairs),
        *_ADVERSARIAL_PROBES,
        *(f"a{token.content}b c {token.content} d\n{token.content}e" for token in added),
    ]
    expected = [
        encoding.ids for encoding in _batch_encoder(tokenizer.backend_tokenizer)(probes, add_special_tokens=False)
    ]
    lengths, ids = encoder(tokenizer, probes)
    position = 0
    for text, want, length in zip(probes, expected, lengths, strict=True):
        if ids[position : position + length].tolist() != want:
            return text
        position += length
    return None


def resolve_chunk_dictionary_encoder(
    tokenizer: PreTrainedTokenizer,
) -> Callable[[PreTrainedTokenizer, Sequence[str]], tuple[np.ndarray, np.ndarray]] | None:
    """:func:`encode_by_chunk_dictionary` bound to ``tokenizer``'s cut pairs and separator, or None where the cut
    argument does not cover its pipeline or a probe corpus encodes differently from the plain batch encoder. The
    tokenizer stays unbound: a map's cache key would hash it once more."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or type(tokenizer) is GigatokenTokenizerProxy:
        return None
    normalizers = _component_steps(backend.normalizer, "normalizers")
    pre_tokenizers = _component_steps(backend.pre_tokenizer, "pretokenizers")
    refusal = _pipeline_refusal(backend, normalizers, pre_tokenizers)
    separator = _find_separator(backend)
    if refusal is None and separator is None:
        refusal = "no special token is safe to join chunks with"
    if refusal is not None:
        logger.info("Raw-text batches encode without a chunk dictionary for %s: %s.", tokenizer.name_or_path, refusal)
        return None
    encoder = functools.partial(
        encode_by_chunk_dictionary,
        cut_pairs=_cut_pairs(backend, normalizers, pre_tokenizers),
        separator=separator,
    )
    try:
        mismatch = find_chunk_dictionary_mismatch(tokenizer, encoder)
    except RuntimeError as exc:
        logger.warning(
            "The chunk dictionary cannot split %s's text on its separator (%s); raw-text batches encode without it.",
            tokenizer.name_or_path,
            exc,
        )
        return None
    if mismatch is not None:
        logger.warning(
            "The chunk dictionary diverges from %s's batch encoder on %r; raw-text batches encode without it.",
            tokenizer.name_or_path,
            mismatch[:80],
        )
        return None
    return encoder
