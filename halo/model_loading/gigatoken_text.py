"""The raw-text bake's automatic gigatoken path: a fast tokenizer whose Rust bulk encoder reproduces the HF tokenizer
on the startup probes encodes a whole batch in one call, and every other tokenizer keeps the chunk-dictionary or HF
path. The HF tokenizer's ids stay the reference: each worker samples every batch against them and falls back on a
divergence, so the accelerator can never change what a bake emits."""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any

from halo.model_loading import tokenizer_backend
from halo.model_loading.tokenizer_backend import (
    GIGATOKEN_FALLBACK_ERRORS,
    GigatokenTokenizerProxy,
    find_bulk_probe_mismatch,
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
        if tokenizer_backend.gigatoken is None or getattr(tokenizer, "backend_tokenizer", None) is None:
            return
        if type(tokenizer) is GigatokenTokenizerProxy:
            # A user-selected proxy carries the handle its own verification built: probe it here, once per process,
            # rather than leaving each forked worker to build and probe one of its own.
            try:
                self._bulk = tokenizer.resolve_bulk_encoder()
            except GIGATOKEN_FALLBACK_ERRORS as exc:
                self._error = exc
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
            return self._reject_bulk()
        if self._bulk is None:
            return self._tokenizer
        try:
            mismatch = find_bulk_probe_mismatch(self._tokenizer, self._bulk)
        except GIGATOKEN_FALLBACK_ERRORS as exc:
            self._warn_load(exc)
            return self._reject_bulk()
        if mismatch is not None:
            logger.warning(
                "Baking text rows with the HF tokenizer: the gigatoken bulk encoder diverges from %s on probe %r.",
                self._tokenizer.name_or_path,
                mismatch[:80],
            )
            return self._reject_bulk()
        if type(self._tokenizer) is GigatokenTokenizerProxy:
            return self._tokenizer
        return GigatokenTokenizerProxy(self._tokenizer, self._bulk)

    def _reject_bulk(self) -> PreTrainedTokenizer:
        """The tokenizer to bake with instead of the Rust encoder: a user-selected proxy keeps its call path and drops
        the bulk one, anything else is the plain tokenizer."""
        if type(self._tokenizer) is GigatokenTokenizerProxy:
            self._tokenizer.disable_bulk_encoder()
        return self._tokenizer

    def _warn_load(self, exc: BaseException) -> None:
        logger.warning(
            "Baking text rows with the HF tokenizer: gigatoken does not reproduce %s (%s: %s)",
            getattr(self._tokenizer, "name_or_path", type(self._tokenizer).__name__),
            type(exc).__name__,
            exc,
        )
