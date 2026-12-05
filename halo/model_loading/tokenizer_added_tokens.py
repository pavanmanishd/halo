"""A local fast tokenizer's added-token table, handed to ``AutoTokenizer`` so transformers does not rebuild it by parsing
the whole ``tokenizer.json`` in Python.

``PreTrainedTokenizerBase._from_pretrained`` takes the table straight from ``tokenizer_config.json`` when it carries
``added_tokens_decoder``. Without it, its legacy branch reads and parses the entire ``tokenizer.json`` to place its
added tokens -- 17 MB for Mistral Small 4's 1,000 specials -- and the Rust backend then parses the same file again. The
entries this module hands over are that file's own, so the tokenizer keeps the ids, the specials and the serialized
backend it loads with today.
"""

import json
import logging
import os

import transformers
from transformers import AddedToken

logger = logging.getLogger(__name__)

# The release whose ``_from_pretrained`` legacy branch this reproduces; every other release takes today's call.
_MIRRORED_MAJOR = 5

_ADDED_TOKENS_KEY = '"added_tokens"'

# A prefix that holds the whole array, then a longer one, then the file: the key precedes the vocabulary.
_PREFIX_SIZES = (1 << 18, 1 << 22)

# Files whose entries the legacy branch merges into the table, which a supplied one would drop.
_MERGED_FILES = ("special_tokens_map.json", "added_tokens.json")


def added_tokens_kwargs(model_name_or_path: str) -> dict:
    """``{"added_tokens_decoder": table}`` for a local tokenizer directory whose config carries no table, else ``{}`` for
    today's call: a Hub id, any other release, a config that states the table itself, a directory shipping a file the
    legacy branch merges in, or a file this cannot read."""
    if _installed_major() != _MIRRORED_MAJOR or not os.path.isdir(model_name_or_path):
        return {}
    config_path = os.path.join(model_name_or_path, "tokenizer_config.json")
    tokenizer_path = os.path.join(model_name_or_path, "tokenizer.json")
    if not (os.path.isfile(config_path) and os.path.isfile(tokenizer_path)):
        return {}
    if any(os.path.isfile(os.path.join(model_name_or_path, name)) for name in _MERGED_FILES):
        return {}
    try:
        with open(config_path, encoding="utf-8") as handle:
            config = json.load(handle)
        if "added_tokens_decoder" in config:
            return {}
        table = _decoder_from(_added_token_entries(tokenizer_path))
    except (OSError, ValueError, TypeError, KeyError) as e:
        logger.debug(
            "Reading the added-token table of %s in Python instead (%s: %s)", model_name_or_path, type(e).__name__, e
        )
        return {}
    return {"added_tokens_decoder": table} if table else {}


def _installed_major() -> int:
    return int(transformers.__version__.split(".")[0])


def _decoder_from(entries: list[dict]) -> dict[int, AddedToken]:
    """The table the legacy branch builds: each entry's id, and the rest of it as the token."""
    return {
        int(entry["id"]): AddedToken(**{key: value for key, value in entry.items() if key != "id"})
        for entry in entries
    }


def _added_token_entries(path: str) -> list[dict]:
    """``tokenizer.json``'s ``added_tokens`` array, decoded from a prefix of the file rather than all of it."""
    decoder = json.JSONDecoder()
    with open(path, encoding="utf-8") as handle:
        for size in _PREFIX_SIZES:
            handle.seek(0)
            prefix = handle.read(size)
            entries = _decode_array_at(prefix, decoder)
            if entries is not None:
                return entries
    raise ValueError(f"{path} carries no added_tokens array within its first {_PREFIX_SIZES[-1]} bytes")


def _decode_array_at(prefix: str, decoder: json.JSONDecoder) -> list[dict] | None:
    at = prefix.find(_ADDED_TOKENS_KEY)
    while at >= 0:
        start = prefix.find("[", at + len(_ADDED_TOKENS_KEY))
        if start < 0:
            return None
        try:
            entries, _end = decoder.raw_decode(prefix, start)
        except json.JSONDecodeError:
            return None
        if isinstance(entries, list) and all(_is_added_token_entry(entry) for entry in entries):
            return entries
        at = prefix.find(_ADDED_TOKENS_KEY, at + 1)
    return None


def _is_added_token_entry(entry: object) -> bool:
    return isinstance(entry, dict) and "id" in entry and "content" in entry
