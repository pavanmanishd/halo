"""The raw-text bake's automatic gigatoken path: a fast tokenizer whose Rust bulk encoder reproduces the HF tokenizer
on the startup probes encodes a whole batch in one call, and every other tokenizer keeps the chunk-dictionary or HF
path. The HF tokenizer's ids stay the reference: each worker re-checks its first batch against them and falls back on
a divergence, so the accelerator can never change what a bake emits."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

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


def resolve_text_tokenizer(tokenizer: PreTrainedTokenizer) -> PreTrainedTokenizer:
    """The gigatoken proxy for a raw-text bake when the extra is installed and its bulk encoder reproduces the
    tokenizer on the startup probes, else ``tokenizer`` itself."""
    if (
        tokenizer_backend.gigatoken is None
        or type(tokenizer) is GigatokenTokenizerProxy
        or getattr(tokenizer, "backend_tokenizer", None) is None
    ):
        return tokenizer
    try:
        bulk = tokenizer_backend.gigatoken.Tokenizer(tokenizer)
        mismatch = _bulk_probe_mismatch(tokenizer, bulk)
    except GIGATOKEN_FALLBACK_ERRORS as exc:
        logger.warning(
            "Baking text rows with the HF tokenizer: gigatoken does not reproduce %s (%s: %s)",
            getattr(tokenizer, "name_or_path", type(tokenizer).__name__),
            type(exc).__name__,
            exc,
        )
        return tokenizer
    if mismatch is not None:
        logger.warning(
            "Baking text rows with the HF tokenizer: the gigatoken bulk encoder diverges from %s on probe %r.",
            tokenizer.name_or_path,
            mismatch[:80],
        )
        return tokenizer
    return GigatokenTokenizerProxy(tokenizer, bulk)


def _bulk_probe_mismatch(tokenizer: PreTrainedTokenizer, bulk) -> str | None:
    """The first startup probe whose Rust batch ids differ from the HF batch encoder's, or None."""
    probes = equivalence_probes(tokenizer)
    expected = tokenize_text_batch(tokenizer, probes)
    rows = bulk.encode_batch_list(probes, parallel=False)
    for text, want, got in zip(probes, expected, rows, strict=True):
        if want != got:
            return text
    return None
