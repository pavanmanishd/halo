"""A Hub repo's file listing, for the fetch patterns a repo's layout earns."""

from __future__ import annotations

import logging

from huggingface_hub import HfApi, is_offline_mode
from huggingface_hub.errors import HfHubHTTPError

from halo.checkpoint.format import DUPLICATE_COPY_IGNORE_PATTERNS, carries_duplicate_weight_copy

logger = logging.getLogger(__name__)


def duplicate_copy_ignore_patterns(model_id: str, revision: str | None) -> tuple[str, ...]:
    """The patterns that leave a repo's duplicate consolidated copy behind, read off one listing of it: 121 GB of a
    Mistral Small 4 fetch. Offline, or when the listing fails, ``()`` and the fetch downloads the whole repo, since a
    listing is not worth failing a load over."""
    if is_offline_mode():
        return ()
    try:
        files = HfApi().list_repo_files(model_id, revision=revision)
    except (HfHubHTTPError, OSError, ValueError) as e:
        logger.debug("Listing %s for a duplicate weight copy failed (%s: %s)", model_id, type(e).__name__, e)
        return ()
    return DUPLICATE_COPY_IGNORE_PATTERNS if carries_duplicate_weight_copy(files) else ()
