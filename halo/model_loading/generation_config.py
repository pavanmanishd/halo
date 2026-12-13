"""Standalone checkpoint ``generation_config.json`` lookup, free of GPU model-family and kernel imports."""

import os

from transformers import GenerationConfig


def find_generation_config(model_name_or_path: str, *, revision: str | None = None) -> GenerationConfig | None:
    """The checkpoint's ``generation_config.json``, ``None`` where it ships none. A local file that does not parse
    raises: the stops it lists would be lost in silence."""
    try:
        return GenerationConfig.from_pretrained(model_name_or_path, revision=revision)
    except OSError:
        if os.path.isfile(os.path.join(model_name_or_path, "generation_config.json")):
            raise
        return None
