"""Text row processors: the per-row chat render and the batched raw-text tokenization a coordinated map runs over a
text corpus."""

import functools
from collections.abc import Callable, Sequence
from itertools import chain
from typing import Any

import numpy as np
import pyarrow as pa
from transformers import PreTrainedTokenizer

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.chunk_dictionary import resolve_chunk_dictionary_encoder
from halo.data.pipeline.rejected_rows import REJECTION_MARKER, build_rejection_row
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy, tokenize_text_batch
from halo.models.introspection.context_window import is_bounded_length

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)

# Documents an encode hands the per-text fallback at a time: it builds a Python id list per document, and a batch's
# worth at once is hundreds of megabytes at 4096 documents.
_FALLBACK_ROWS = 256

# Rows the cap and EOS pass holds at a time, bounding its index temporaries.
_CAP_ROWS = 256


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def _capped_ids(
    lengths: np.ndarray, values: np.ndarray, cap: int | None, eos_id: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """Concatenated rows of ``lengths`` ids cut to ``cap`` each, then closed by ``eos_id``, in sub-batches so the
    index temporaries stay small however many tokens the batch holds."""
    starts = np.cumsum(lengths) - lengths
    closed_lengths = np.minimum(lengths, cap) if cap is not None else lengths
    closed_lengths = closed_lengths + 1 if eos_id is not None else closed_lengths
    closed = np.empty(int(closed_lengths.sum()), dtype=np.int32)
    written = 0
    for row in range(0, len(lengths), _CAP_ROWS):
        first, last = row, min(row + _CAP_ROWS, len(lengths))
        row_lengths = lengths[first:last]
        kept = values[starts[first] : starts[last - 1] + row_lengths[-1]]
        if cap is not None and row_lengths.max() > cap:
            within = np.arange(len(kept), dtype=np.int32) - np.repeat(
                np.cumsum(row_lengths, dtype=np.int32) - row_lengths, row_lengths
            )
            kept = kept[within < cap]
        if eos_id is not None:
            row_closed_lengths = closed_lengths[first:last]
            terminators = np.full(int(row_closed_lengths.sum()), eos_id, dtype=np.int32)
            body = np.ones(len(terminators), dtype=bool)
            body[np.cumsum(row_closed_lengths) - 1] = False
            terminators[body] = kept
            kept = terminators
        closed[written : written + len(kept)] = kept
        written += len(kept)
    return closed_lengths, closed


def _fallback_ids(tokenizer: PreTrainedTokenizer, texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Each text's id count and the batch's ids, from the plain text encoder in document sub-batches: its id lists are
    Python ints, which a whole batch's worth at once would hold for the length of the encode."""
    lengths = np.zeros(len(texts), dtype=np.int64)
    parts = []
    for start in range(0, len(texts), _FALLBACK_ROWS):
        rows = tokenize_text_batch(tokenizer, texts[start : start + _FALLBACK_ROWS])
        sub_lengths = lengths[start : start + len(rows)]
        sub_lengths[:] = np.fromiter(map(len, rows), dtype=np.int64, count=len(rows))
        # One conversion per sub-batch: assigning row by row makes numpy build a temporary per row.
        parts.append(np.fromiter(chain.from_iterable(rows), dtype=np.int32, count=int(sub_lengths.sum())))
    return lengths, np.concatenate(parts) if parts else np.zeros(0, dtype=np.int32)


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    *,
    keep_attention_mask: bool,
) -> Callable[[dict[str, list[Any]]], pa.Table]:
    """Batched row map for raw-text (pretraining) documents: one encoder call per batch, through the gigatoken bulk
    encoder where the tokenizer resolved to it, else the chunk dictionary where the tokenizer admits one, a trailing
    EOS per document so packing keeps boundaries, the empty row marked in :data:`REJECTION_MARKER` for blank or
    non-string text.
    ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split`` keeps it, ``bfd`` drops it);
    ``keep_attention_mask`` is false where packing drops the column anyway."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    # Reserve the last slot for EOS before truncating, so an at/over-max_length doc keeps its EOS.
    cap = max_length - 1 if add_eos else max_length
    # type(), not isinstance(): the proxy spoofs __class__; a proxy whose bulk encoder has fallen back admits no chunks.
    encode_bulk = tokenizer.encode_texts_arrays if type(tokenizer) is GigatokenTokenizerProxy else None
    encode_by_chunks = None if encode_bulk is not None else resolve_chunk_dictionary_encoder(tokenizer)

    def process_batch(batch: dict[str, list[Any]]) -> pa.Table:
        texts = batch[text_field]
        positions, kept_texts = [], []
        for position, text in enumerate(texts):
            if isinstance(text, str) and text:
                positions.append(position)
                kept_texts.append(text)
        encoded = encode_bulk(kept_texts) if encode_bulk is not None else None
        if encoded is not None:
            kept_lengths, values = encoded
        elif encode_by_chunks is not None:
            kept_lengths, values = encode_by_chunks(tokenizer, kept_texts)
        else:
            kept_lengths, values = _fallback_ids(tokenizer, kept_texts)
        kept_lengths, values = _capped_ids(
            kept_lengths, values, cap if truncate else None, eos_id if add_eos else None
        )
        lengths = np.zeros(len(texts), dtype=np.int32)
        lengths[positions] = kept_lengths
        offsets = np.zeros(len(texts) + 1, dtype=np.int32)
        np.cumsum(lengths, out=offsets[1:])
        columns = {"input_ids": pa.ListArray.from_arrays(offsets, pa.array(values))}
        if keep_attention_mask:
            # The width ``datasets`` infers for an all-ones mask, so an unpacked bake stays the same size.
            mask = np.ones_like(values, dtype=np.int8)
            columns["attention_mask"] = pa.ListArray.from_arrays(offsets, pa.array(mask))
        columns[REJECTION_MARKER] = pa.array(lengths == 0)
        return pa.table(columns)

    return process_batch
