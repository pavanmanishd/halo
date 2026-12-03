"""The raw-text bake's automatic gigatoken path: a fast tokenizer that gigatoken reproduces on the startup probes
encodes a whole map batch through the Rust bulk encoder, and every other tokenizer keeps the HF path. The HF
tokenizer's ids stay the reference: each map worker re-checks its first batch against them and falls back on a
divergence, so the accelerator can never change what a bake emits."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from halo.model_loading import tokenizer_backend
from halo.model_loading.tokenizer_backend import (
    GIGATOKEN_FALLBACK_ERRORS,
    GigatokenTokenizerProxy,
    resolve_tokenizer_backend,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)


def resolve_text_tokenizer(tokenizer: PreTrainedTokenizer) -> PreTrainedTokenizer:
    """The gigatoken proxy for a raw-text bake when the extra is installed and the tokenizer's fast backend verifies
    on the startup probes, else ``tokenizer`` itself."""
    if (
        tokenizer_backend.gigatoken is None
        or type(tokenizer) is GigatokenTokenizerProxy
        or getattr(tokenizer, "backend_tokenizer", None) is None
    ):
        return tokenizer
    try:
        return resolve_tokenizer_backend(tokenizer, "gigatoken")
    except GIGATOKEN_FALLBACK_ERRORS as exc:
        logger.warning(
            "Baking text rows with the HF tokenizer: gigatoken does not reproduce %s (%s: %s)",
            getattr(tokenizer, "name_or_path", type(tokenizer).__name__),
            type(exc).__name__,
            exc,
        )
        return tokenizer
