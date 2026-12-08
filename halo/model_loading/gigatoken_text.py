"""The raw-text bake's automatic gigatoken path: a fast tokenizer whose Rust bulk encoder reproduces the HF tokenizer
on the startup probes encodes a whole batch in one call, and every other tokenizer keeps the chunk-dictionary or HF
path. The HF tokenizer's ids stay the reference: each worker samples every batch against them and falls back on a
divergence, so the accelerator can never change what a bake emits."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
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

# The last builder started before the encode that needs it, with the tokenizer it belongs to.
_started: tuple[PreTrainedTokenizer, TextTokenizerBuilder] | None = None


def tokenizer_file(model_name_or_path: str) -> str | None:
    """The ``tokenizer.json`` of a local tokenizer directory, else None for a Hub id or a directory without one."""
    path = Path(model_name_or_path) / "tokenizer.json"
    return str(path) if path.is_file() else None


class TextTokenizerBuilder:
    """The Rust encoder's load started on a thread so it overlaps the caller's own startup work. ``resolve`` joins it,
    probes the encoder against the HF batch encoder, and returns the proxy, or the stock tokenizer when the extra is
    absent, the load failed or the probes diverge."""

    def __init__(self, tokenizer: PreTrainedTokenizer, source: str | None = None) -> None:
        """``source`` names the ``tokenizer.json`` the encoder reads instead of ``tokenizer``'s own serialization: the
        same JSON, written straight to Rust with no Python string of it in between."""
        self._tokenizer = tokenizer
        self._source = source
        self._bulk: Any = None
        self._error: BaseException | None = None
        self._thread: threading.Thread | None = None
        if tokenizer_backend.find_gigatoken() is None or getattr(tokenizer, "backend_tokenizer", None) is None:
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
            self._bulk = tokenizer_backend.find_gigatoken().Tokenizer(self._source or self._tokenizer)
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


def text_tokenizer_builder(tokenizer: PreTrainedTokenizer) -> TextTokenizerBuilder:
    """``tokenizer``'s builder, started on the first call and kept for that tokenizer: a caller that has just loaded it
    starts the Rust encoder's build here, so the input load that follows overlaps it. One builder per tokenizer is
    enough, since ``resolve`` returns an encoder that emits the same ids every time."""
    global _started
    if _started is None or _started[0] is not tokenizer:
        source = tokenizer_file(getattr(tokenizer, "name_or_path", ""))
        _started = (tokenizer, TextTokenizerBuilder(tokenizer, source))
    return _started[1]
