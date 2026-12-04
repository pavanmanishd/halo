"""The raw-text bake's automatic gigatoken path: a fast tokenizer whose Rust bulk encoder reproduces the HF tokenizer
on the startup probes encodes a whole batch in one call, and every other tokenizer keeps the chunk-dictionary or HF
path. The HF tokenizer's ids stay the reference: each worker re-checks its first batch against them and falls back on
a divergence, so the accelerator can never change what a bake emits."""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any

from halo.model_loading import tokenizer_backend
from halo.model_loading.tokenizer_backend import (
    GIGATOKEN_FALLBACK_ERRORS,
    GigatokenTokenizerProxy,
    equivalence_probes,
    tokenize_text_batch,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)


class TextTokenizerBuilder:
    """The Rust encoder's load started on a thread so it overlaps the caller's own startup work. ``resolve`` joins it,
    probes the encoder against the HF batch encoder, and returns the proxy, or the stock tokenizer when the extra is
    absent, the load failed or the probes diverge."""

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        self._tokenizer = tokenizer
        self._bulk: Any = None
        self._error: BaseException | None = None
        self._thread: threading.Thread | None = None
        if (
            tokenizer_backend.gigatoken is None
            or type(tokenizer) is GigatokenTokenizerProxy
            or getattr(tokenizer, "backend_tokenizer", None) is None
        ):
            return
        self._thread = threading.Thread(target=self._load, daemon=True)
        self._thread.start()

    def _load(self) -> None:
        try:
            self._bulk = tokenizer_backend.gigatoken.Tokenizer(self._tokenizer)
        except Exception as exc:  # the loader raises a bare Exception for a custom Python component
            self._error = exc

    def resolve(self) -> PreTrainedTokenizer:
        if self._thread is not None:
            self._thread.join()
        if self._error is not None:
            self._warn_load(self._error)
            return self._tokenizer
        if self._bulk is None:
            return self._tokenizer
        try:
            mismatch = _bulk_probe_mismatch(self._tokenizer, self._bulk)
        except GIGATOKEN_FALLBACK_ERRORS as exc:
            self._warn_load(exc)
            return self._tokenizer
        if mismatch is not None:
            logger.warning(
                "Baking text rows with the HF tokenizer: the gigatoken bulk encoder diverges from %s on probe %r.",
                self._tokenizer.name_or_path,
                mismatch[:80],
            )
            return self._tokenizer
        return GigatokenTokenizerProxy(self._tokenizer, self._bulk)

    def _warn_load(self, exc: BaseException) -> None:
        logger.warning(
            "Baking text rows with the HF tokenizer: gigatoken does not reproduce %s (%s: %s)",
            getattr(self._tokenizer, "name_or_path", type(self._tokenizer).__name__),
            type(exc).__name__,
            exc,
        )


def _bulk_probe_mismatch(tokenizer: PreTrainedTokenizer, bulk) -> str | None:
    """The first startup probe whose Rust batch ids differ from the HF batch encoder's, or None."""
    probes = equivalence_probes(tokenizer)
    expected = tokenize_text_batch(tokenizer, probes)
    rows = bulk.encode_batch_list(probes, parallel=False)
    for text, want, got in zip(probes, expected, rows, strict=True):
        if want != got:
            return text
    return None
