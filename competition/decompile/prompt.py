"""The prompt contract: one listing in, one function definition out, one repair line per failed turn."""

from __future__ import annotations

import re

SYSTEM_PROMPT = (
    "You are a Python 3.12 bytecode decompiler. Each task gives the normalised disassembly of one function; you "
    "reply with source that compiles back to exactly that bytecode. Read the header first: `qualname` says whether "
    "the function is a method, `args` and `vars` list the parameters and locals in order, `cellvars` and `freevars` "
    "are the variables it closes over, `names` are the globals and attributes it uses, `consts` is its constant "
    "pool and every `code:` block is a nested code object (a comprehension or a nested function). Instructions are "
    "numbered from 0; a jump says `to N`, meaning instruction N. Reply with one Python code block holding exactly "
    "one top-level function definition and nothing else, no prose."
)

_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n?(.*?)```", re.DOTALL)
_DEFINITION = re.compile(r"^[ \t]*(?:async[ \t]+)?def[ \t]|^@", re.MULTILINE)
_ANY_DEFINITION = re.compile(r"\b(?:async[ \t]+)?def[ \t]+\w+[ \t]*\(")
NUDGE = "Reply with the function definition only, in one Python code block."


def render_prompt(listing: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"```text\n{listing}\n```\n\n{NUDGE}"},
    ]


def feedback_message(feedback: str) -> str:
    return (
        f"Your function does not compile to the same bytecode: {feedback}. "
        "Fix that one difference and reply with the corrected function only."
    )


def extract_code(text: str) -> str:
    """The first fenced block, else the text from its first definition, else the text stripped."""
    match = _FENCE.search(text)
    if match:
        return match.group(1).strip()
    start = _DEFINITION.search(text) or _ANY_DEFINITION.search(text)
    return text[start.start() :].strip() if start else text.strip()
