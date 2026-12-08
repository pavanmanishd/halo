"""Pluggable text→ids backend for dataset tokenization: ``hf`` (default), or ``gigatoken`` (optional extra), a proxy
encoding through gigatoken's Rust encoder after verifying on a probe set that both produce identical ids. Both paths
encode a whole batch of documents in one call; a raw-text bake takes the Rust bulk encoder behind either backend once
it has verified (``halo.model_loading.gigatoken_text``)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)

TokenizerBackend = Literal["hf", "gigatoken"]
TOKENIZER_BACKENDS: tuple[str, ...] = get_args(TokenizerBackend)

_PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)
# Special and added tokens joined into one probe per this many, so a tokenizer declaring hundreds still probes short.
_SPECIALS_PER_PROBE = 64
# Shorter than every probe, so the comparison truncates; production paths encode with truncation=True.
_TRUNCATION_PROBE_LENGTH = 4
# The documents of each batch the bulk encoder re-encodes through HF before its ids are trusted: bounded, and spread
# over the batch, so the cost per batch stays flat however many documents the batch holds.
_BULK_EQUIVALENCE_PROBES = 8
# An accelerator that cannot load the tokenizer or diverges from it is skipped, not fatal: the bake can do without it.
GIGATOKEN_FALLBACK_ERRORS = (ValueError, TypeError, RuntimeError, OSError)


def find_gigatoken() -> Any:
    """The gigatoken package, or ``None`` where the optional extra is not installed."""
    try:
        import gigatoken  # noqa: PLC0415 — optional extra behind tokenizer_backend="gigatoken"
    except ImportError:
        return None
    return gigatoken


def _wrapped_tokenizer(tokenizer: PreTrainedTokenizer) -> PreTrainedTokenizer:
    """The HF tokenizer ``tokenizer`` encodes through; the proxy's own, not a second proxy."""
    return tokenizer._wrapped if type(tokenizer) is GigatokenTokenizerProxy else tokenizer


def _bulk_mismatch(
    tokenizer: PreTrainedTokenizer, texts: Sequence[str], lengths: np.ndarray, values: np.ndarray
) -> str | None:
    """The first sampled document whose Rust ids differ from the HF batch encoder's, or None. Every document of a batch
    small enough to probe whole is compared; a larger batch's evenly spaced sample, first and last included, is."""
    count = len(texts)
    if count <= _BULK_EQUIVALENCE_PROBES:
        sampled = list(range(count))
    else:
        spaced = {(index * count) // _BULK_EQUIVALENCE_PROBES for index in range(_BULK_EQUIVALENCE_PROBES)}
        sampled = sorted({0, count - 1} | spaced)
    expected = tokenize_text_batch(_wrapped_tokenizer(tokenizer), [texts[index] for index in sampled])
    starts = np.concatenate(([0], np.cumsum(lengths)))
    for index, want in zip(sampled, expected, strict=True):
        if want != values[starts[index] : starts[index + 1]].tolist():
            return texts[index]
    return None


def find_bulk_probe_mismatch(tokenizer: PreTrainedTokenizer, bulk: Any) -> str | None:
    """The first startup probe whose Rust batch ids differ from the HF batch encoder's, or None."""
    probes = equivalence_probes(tokenizer)
    expected = tokenize_text_batch(_wrapped_tokenizer(tokenizer), probes)
    rows = bulk.encode_batch_list(probes, parallel=False)
    for text, want, got in zip(probes, expected, rows, strict=True):
        if want != got:
            return text
    return None


def _rebuild_proxy(tokenizer: Any) -> GigatokenTokenizerProxy:
    """Unpickle hook: recreate the proxy with the Rust backend dropped (rebuilt lazily)."""
    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", tokenizer)
    object.__setattr__(proxy, "_compat", None)
    object.__setattr__(proxy, "_bulk", None)
    object.__setattr__(proxy, "_bulk_disabled", False)
    return proxy


class GigatokenTokenizerProxy:
    """Stand-in for an HF tokenizer encoding via gigatoken. ``__call__`` encodes one text, ``encode_texts`` a whole
    batch through the Rust encoder's own loop; ``__class__`` reports the wrapped type so ``isinstance`` checks behave.
    Both Rust handles are dropped on pickling and rebuilt lazily in map workers."""

    def __init__(self, tokenizer: PreTrainedTokenizer, bulk: Any = None) -> None:
        if find_gigatoken() is None:
            raise ImportError(
                "tokenizer_backend='gigatoken' requires the gigatoken package. "
                "Install the extra: uv pip install 'halo[gigatoken]'."
            )
        object.__setattr__(self, "_wrapped", tokenizer)
        object.__setattr__(self, "_compat", None)
        object.__setattr__(self, "_bulk", bulk)
        object.__setattr__(self, "_bulk_disabled", False)

    def __call__(self, text: Any = None, **kwargs: Any) -> Any:
        if self._compat is None:
            object.__setattr__(self, "_compat", self.resolve_bulk_encoder().as_hf())
        return self._compat(text, **kwargs)

    def encode_texts_arrays(self, texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray] | None:
        """Each text's id count and the batch's concatenated int32 ids, from one Rust batch call into numpy buffers;
        None where the bulk encoder failed to load or diverged from the HF tokenizer, whose ids the check compared
        against."""
        if self._bulk_disabled:
            return None
        if not len(texts):
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int32)
        try:
            bulk = self.resolve_bulk_encoder()
            import awkward as ak  # noqa: PLC0415 — only a gigatoken batch arrives as an awkward array

            # Sequential: a forked span worker inherits this handle, and the parent's rayon pool has no threads there.
            rows = bulk.encode_batch(list(texts), parallel=False)
            lengths = np.asarray(ak.to_numpy(ak.num(rows)), dtype=np.int64)
            values = np.ascontiguousarray(ak.to_numpy(ak.flatten(rows)), dtype=np.int32)
        except GIGATOKEN_FALLBACK_ERRORS as exc:
            self.disable_bulk_encoder()
            logger.warning(
                "Baking text rows with the HF tokenizer: the gigatoken bulk encoder does not reproduce %s (%s: %s)",
                self._wrapped.name_or_path,
                type(exc).__name__,
                exc,
            )
            return None
        mismatch = _bulk_mismatch(self._wrapped, texts, lengths, values)
        if mismatch is not None:
            self.disable_bulk_encoder()
            logger.warning(
                "The gigatoken bulk encoder diverges from %s on %r; this worker bakes text rows with the HF "
                "tokenizer.",
                self._wrapped.name_or_path,
                mismatch[:80],
            )
            return None
        return lengths, values

    def encode_texts(self, texts: Sequence[str]) -> list[list[int]] | None:
        """Each text's ids from one Rust batch call, or None where the bulk encoder failed to load or diverged from
        the HF tokenizer; the caller then keeps the HF path, whose ids the check compared against."""
        arrays = self.encode_texts_arrays(texts)
        if arrays is None:
            return None
        lengths, values = arrays
        ends = np.cumsum(lengths)
        starts = ends - lengths
        return [values[start:end].tolist() for start, end in zip(starts, ends, strict=True)]

    def resolve_bulk_encoder(self) -> Any:
        """The Rust encoder, built on first use."""
        if self._bulk is None:
            gigatoken = find_gigatoken()
            object.__setattr__(self, "_bulk", gigatoken.Tokenizer(self._wrapped))
        return self._bulk

    def disable_bulk_encoder(self) -> None:
        """Encode through the wrapped HF tokenizer from here on."""
        object.__setattr__(self, "_bulk_disabled", True)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return type(self._wrapped)

    def __getattr__(self, name: str) -> Any:
        if name in ("_wrapped", "_compat", "_bulk", "_bulk_disabled"):
            raise AttributeError(name)
        return getattr(self._wrapped, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_wrapped", "_compat", "_bulk", "_bulk_disabled"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._wrapped, name, value)

    def __len__(self) -> int:
        return len(self._wrapped)

    def __reduce__(self):
        return (_rebuild_proxy, (self._wrapped,))


def _special_token_probes(tokenizer: PreTrainedTokenizer) -> list[str]:
    """One text per group of the tokenizer's special and added tokens, so every token of either kind is probed."""
    added = tokenizer.get_added_vocab() if hasattr(tokenizer, "get_added_vocab") else ()
    unique = [token for token in dict.fromkeys([*tokenizer.all_special_tokens, *added]) if isinstance(token, str)]
    return [
        " text between ".join(unique[start : start + _SPECIALS_PER_PROBE])
        for start in range(0, len(unique), _SPECIALS_PER_PROBE)
    ]


def equivalence_probes(tokenizer: PreTrainedTokenizer) -> list[str]:
    """Texts every gigatoken path must reproduce the HF tokenizer on: scripts, whitespace, specials, rendered chat."""
    probes = list(_PROBE_TEXTS)
    probes.extend(_special_token_probes(tokenizer))
    if getattr(tokenizer, "chat_template", None):
        try:
            probes.append(
                tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": "backend probe?"},
                        {"role": "assistant", "content": "backend probe."},
                    ],
                    tokenize=False,
                )
            )
        except Exception as exc:  # a template needing extra kwargs is not a backend defect
            logger.debug("Skipping chat-template equivalence probe (render failed: %s)", exc)
    return probes


def _verify_backend_equivalence(tokenizer: PreTrainedTokenizer, proxy: GigatokenTokenizerProxy) -> None:
    """Raise if the proxy and the HF tokenizer disagree on any probe's token IDs, untruncated or truncated."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    truncation, padding = (backend.truncation, backend.padding) if backend is not None else (None, None)
    try:
        for text in equivalence_probes(tokenizer):
            for add_special_tokens in (False, True):
                for extra in ({}, {"truncation": True, "max_length": _TRUNCATION_PROBE_LENGTH}):
                    expected = tokenizer(text, add_special_tokens=add_special_tokens, **extra)["input_ids"]
                    actual = list(proxy(text, add_special_tokens=add_special_tokens, **extra)["input_ids"])
                    if expected != actual:
                        raise ValueError(
                            f"gigatoken backend diverges from the HF tokenizer "
                            f"({tokenizer.name_or_path}) on probe {text[:60]!r} "
                            f"(add_special_tokens={add_special_tokens}, {extra or 'untruncated'}): "
                            f"{expected[:10]}... != {actual[:10]}... "
                            f"This tokenizer is not gigatoken-compatible; use tokenizer_backend='hf'."
                        )
    finally:
        # The truncation probe leaves the backend's own truncation enabled at the probe length, which a batch encoder
        # reads; the padding state goes back too, so probing leaves the tokenizer exactly as it found it.
        if backend is not None:
            if truncation is None:
                backend.no_truncation()
            else:
                backend.enable_truncation(**truncation)
            if padding is None:
                backend.no_padding()
            else:
                backend.enable_padding(**padding)


def resolve_tokenizer_backend(tokenizer: PreTrainedTokenizer, backend: str) -> PreTrainedTokenizer:
    """Return the tokenizer to encode with under ``backend`` ("hf" passes through)."""
    if backend == "hf":
        return tokenizer
    if backend != "gigatoken":
        raise ValueError(f"Unknown tokenizer_backend {backend!r}; expected one of {TOKENIZER_BACKENDS}.")
    # type(), not isinstance(): the proxy spoofs __class__ to the wrapped type.
    if type(tokenizer) is GigatokenTokenizerProxy:
        return tokenizer
    proxy = GigatokenTokenizerProxy(tokenizer)
    _verify_backend_equivalence(tokenizer, proxy)
    logger.info("Tokenizing with the gigatoken backend (IDs verified against %s).", tokenizer.name_or_path)
    return proxy


def install_processor_backend(processor: Any, backend: str) -> Any:
    """Install the ``backend`` tokenizer as ``processor.tokenizer`` on a VLM processor, which tokenizes internally."""
    if backend == "hf":
        return processor
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError(f"tokenizer_backend={backend!r} requires a processor with a .tokenizer attribute.")
    processor.tokenizer = resolve_tokenizer_backend(tokenizer, backend)
    return processor


def tokenize_text_batch(tokenizer: PreTrainedTokenizer, texts: Sequence[str]) -> list[list[int]]:
    """Each text's ids, untruncated and with no added special tokens: one bulk encoder call per batch, else one
    fast-backend call, else one call per text, since a duck-typed tokenizer need not accept a batch."""
    # type(), not isinstance(): the proxy spoofs __class__ and its backend is the wrapped HF one, not its own encoder.
    if type(tokenizer) is GigatokenTokenizerProxy:
        rows = tokenizer.encode_texts(texts)
        if rows is not None:
            return rows
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        encode = getattr(backend, "encode_batch_fast", None) or backend.encode_batch
        return [encoding.ids for encoding in encode(list(texts), add_special_tokens=False)]
    return [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts]


def verify_text_batch_encoding(tokenizer: PreTrainedTokenizer) -> None:
    """Raise if :func:`tokenize_text_batch` disagrees with the tokenizer's own per-text encoding on a probe: a fast
    subclass may override the call the raw backend skips."""
    if type(tokenizer) is GigatokenTokenizerProxy or getattr(tokenizer, "backend_tokenizer", None) is None:
        return
    for text in [*_PROBE_TEXTS, *_special_token_probes(tokenizer)]:
        expected = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        actual = tokenize_text_batch(tokenizer, [text])[0]
        if expected != actual:
            raise ValueError(
                f"The batched text encoder diverges from {tokenizer.name_or_path} on probe {text[:60]!r}: "
                f"{expected[:10]}... != {actual[:10]}.... Preprocess with a stock fast tokenizer."
            )
