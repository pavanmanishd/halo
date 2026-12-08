"""One prompt and its completions, rendered and tokenized the same way wherever a trainer stores them as text."""

from collections.abc import Callable, Iterable, Sequence
from typing import Any

from transformers import PreTrainedTokenizerBase

from halo.data.chat_render import lacks_emitted_bos
from halo.data.turn_markers import lacks_terminator
from halo.env import env_pinned
from halo.models.introspection.context_window import is_bounded_length


def render_prompt_completions(
    render: Callable[[list[dict[str, Any]]], str],
    prompt_messages: list[dict[str, Any]],
    completions: Iterable[tuple[str, list[dict[str, Any]]]],
) -> tuple[str, list[str]]:
    """``render(prompt_messages)``, and each completion as ``render(prompt + completion)`` minus that prefix. A
    completion never renders alone: strict templates (Qwen3.5) refuse assistant-only lists, and a BOS-emitting template
    would put a BOS mid-sequence."""
    prompt_text = render(prompt_messages)
    completion_texts = []
    for field, messages in completions:
        full_text = render(prompt_messages + messages)
        if not full_text.startswith(prompt_text):
            raise ValueError(
                f"Chat template broke the prefix invariant: template(prompt + {field}) does not start "
                "with template(prompt), so the completion cannot be split off. "
                f"prompt head: {prompt_text[:120]!r} / full head: {full_text[:120]!r}"
            )
        completion_texts.append(full_text[len(prompt_text) :])
    return prompt_text, completion_texts


def _split_jointly(
    prompt: str, completions: Sequence[str], tokenizer: PreTrainedTokenizerBase
) -> tuple[list[int], int, list[list[int]]]:
    """Each ``prompt + completion`` tokenized whole and split at one prompt length, one token earlier when a token
    merged across the boundary, so a pair conditions on one prompt. Returns prompt ids, moved count, completion ids."""
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = [tokenizer(prompt + text, add_special_tokens=False)["input_ids"] for text in completions]
    split = len(prompt_ids)
    if any(ids[:split] != prompt_ids for ids in full_ids):
        split -= 1  # a non-merging side still matches the prompt up to here
    return prompt_ids[:split], len(prompt_ids) - split, [ids[split:] for ids in full_ids]


def _close_completions(
    completion_ids: list[list[int]],
    tokenizer: PreTrainedTokenizerBase,
    eos_token_ids: frozenset[int],
    max_completion_length: int | None,
) -> list[list[int]]:
    """EOS closes a terminator-less completion before the cut: an EOS where the text went on would teach a stop."""
    eos = [tokenizer.eos_token_id]
    closed = [ids + eos if lacks_terminator(ids, tokenizer, eos_token_ids) else ids for ids in completion_ids]
    if not is_bounded_length(max_completion_length):
        return closed
    return [ids[:max_completion_length] for ids in closed]


def _encode_texts(
    texts: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    truncation: bool = False,
    max_length: int | None = None,
) -> list[list[int]]:
    """Every text's ids from one tokenizer call on a batch: a fast tokenizer tokenizes the whole batch in its own
    threads, where a call per text pays the binding's setup per text."""
    if not texts:
        return []
    if len(texts) == 1:
        encoded = tokenizer(texts[0], truncation=truncation, max_length=max_length, add_special_tokens=False)
        return [list(encoded["input_ids"])]
    # In-process threads, which is why these batches never hold a fork: `datasets` hands a map its workers before the
    # map runs, and a worker left with these threads would wait on siblings it did not inherit.
    with env_pinned("TOKENIZERS_PARALLELISM", "true"):
        encoded = tokenizer(texts, truncation=truncation, max_length=max_length, add_special_tokens=False)
    return [list(ids) for ids in encoded["input_ids"]]


def _bound_prompt(
    prompt_ids: list[int],
    tokenizer: PreTrainedTokenizerBase,
    max_prompt_length: int | None,
    truncation_mode: str,
) -> list[int]:
    """The prompt with BOS where the post-processor would emit one, cut to ``max_prompt_length`` by ``truncation_mode``."""
    if lacks_emitted_bos(prompt_ids, tokenizer):
        prompt_ids = [tokenizer.bos_token_id, *prompt_ids]
    if is_bounded_length(max_prompt_length):
        keep_start = truncation_mode == "keep_start"
        prompt_ids = prompt_ids[:max_prompt_length] if keep_start else prompt_ids[-max_prompt_length:]
    return prompt_ids


def tokenize_prompt_completions(
    prompt: str,
    completions: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_prompt_length: int | None,
    max_completion_length: int | None,
    truncation_mode: str,
    joint_boundary: bool,
    eos_token_ids: frozenset[int],
) -> tuple[list[int], list[list[int]]]:
    """Token ids under the two budgets (unset or non-positive = no cap). ``joint_boundary`` splits at one prompt
    length; otherwise each completion tokenizes alone, as a stored rollout was sampled. BOS goes where the
    post-processor would emit one, before the prompt is cut by ``truncation_mode``."""
    if joint_boundary:
        prompt_ids, _, completion_ids = _split_jointly(prompt, completions, tokenizer)
    else:
        prompt_ids, completion_ids = _tokenize_prompts_and_completions(
            [prompt], [completions], tokenizer, max_completion_length=max_completion_length
        )[0]
    prompt_ids = _bound_prompt(prompt_ids, tokenizer, max_prompt_length, truncation_mode)
    return prompt_ids, _close_completions(completion_ids, tokenizer, eos_token_ids, max_completion_length)


def _tokenize_prompts_and_completions(
    prompts: Sequence[str],
    completions_per_prompt: Sequence[Sequence[str]],
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_completion_length: int | None,
) -> list[tuple[list[int], list[list[int]]]]:
    """Each prompt and its completions tokenized in two calls for the whole batch, unbounded, the arrangements the
    single-row path makes per row."""
    prompt_ids_list = _encode_texts(prompts, tokenizer)
    # Tokenizer-side, so truncation_side holds, and only under a real cap: HF cuts `max_length=None` at its max.
    completion_cap = max_completion_length if is_bounded_length(max_completion_length) else None
    flat_ids = _encode_texts(
        [text for completions in completions_per_prompt for text in completions],
        tokenizer,
        truncation=completion_cap is not None,
        max_length=completion_cap,
    )
    rows, start = [], 0
    for prompt_ids, completions in zip(prompt_ids_list, completions_per_prompt, strict=True):
        rows.append((prompt_ids, flat_ids[start : start + len(completions)]))
        start += len(completions)
    return rows


def tokenize_prompt_completions_batch(
    prompts: Sequence[str],
    completions_per_prompt: Sequence[Sequence[str]],
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_prompt_length: int | None,
    max_completion_length: int | None,
    truncation_mode: str,
    eos_token_ids: frozenset[int],
) -> list[tuple[list[int], list[list[int]]]]:
    """A batch of :func:`tokenize_prompt_completions` with ``joint_boundary`` off, its rows in order and identical to
    the per-row ids."""
    return [
        (
            _bound_prompt(prompt_ids, tokenizer, max_prompt_length, truncation_mode),
            _close_completions(completion_ids, tokenizer, eos_token_ids, max_completion_length),
        )
        for prompt_ids, completion_ids in _tokenize_prompts_and_completions(
            prompts, completions_per_prompt, tokenizer, max_completion_length=max_completion_length
        )
    ]


def tokenize_completions_jointly(
    prompt: str,
    completions: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_completion_length: int | None,
    eos_token_ids: frozenset[int],
) -> tuple[list[list[int]], int]:
    """For a prompt tokenized elsewhere (a VLM processor expands images at collation): the completion ids and how many
    of the prompt's last tokens moved into them, which that prompt must end without or the sequence repeats them."""
    _, overlap, completion_ids = _split_jointly(prompt, completions, tokenizer)
    return _close_completions(completion_ids, tokenizer, eos_token_ids, max_completion_length), overlap
