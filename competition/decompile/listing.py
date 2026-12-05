"""Deterministic normalization of a Python 3.12 code object into the listing the model reads.

Everything that varies between two runs of the same interpreter is dropped: byte offsets become instruction
indices, source lines and column positions never appear, and set constants are sorted by their rendered form
because a frozenset built from string constants iterates in hash order.
"""

from __future__ import annotations

import dis
from types import CodeType

_NB_OPS = {index: symbol for index, (_name, symbol) in enumerate(getattr(dis, "_nb_ops", ()))}
_SEMANTIC_FLAGS = (
    ("generator", 0x0020),
    ("coroutine", 0x0080),
    ("async_generator", 0x0200),
    ("varargs", 0x0004),
    ("varkw", 0x0008),
)


def flag_names(code: CodeType) -> list[str]:
    return [name for name, bit in _SEMANTIC_FLAGS if code.co_flags & bit]


def render_constant(value: object) -> str:
    if isinstance(value, CodeType):
        return f"code:{value.co_name}"
    if isinstance(value, frozenset):
        return "frozenset({" + ", ".join(sorted(render_constant(item) for item in value)) + "})"
    if isinstance(value, tuple):
        inner = [render_constant(item) for item in value]
        return "(" + inner[0] + ",)" if len(inner) == 1 else "(" + ", ".join(inner) + ")"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{render_constant(key)}: {render_constant(item)}" for key, item in value.items()) + "}"
    return repr(value)


def _argument(instruction: dis.Instruction, index_of_offset: dict[int, int]) -> str:
    opcode = instruction.opcode
    if instruction.arg is None:
        return ""
    if opcode in dis.hasconst:
        return render_constant(instruction.argval)
    if opcode in dis.hasjrel or opcode in dis.hasjabs:
        return f"to {index_of_offset[instruction.argval]}"
    if opcode in dis.hascompare:
        return str(instruction.argval)
    if opcode == dis.opmap["BINARY_OP"]:
        return _NB_OPS.get(instruction.arg, str(instruction.arg))
    return str(instruction.argval)


def instructions(code: CodeType) -> tuple[tuple[str, str], ...]:
    """(opname, resolved argument) per instruction; jumps resolve to an instruction index in this code object."""
    decoded = list(dis.get_instructions(code))
    index_of_offset = {instruction.offset: index for index, instruction in enumerate(decoded)}
    return tuple((instruction.opname, _argument(instruction, index_of_offset)) for instruction in decoded)


def nested(code: CodeType) -> list[CodeType]:
    return [constant for constant in code.co_consts if isinstance(constant, CodeType)]


def instruction_count(code: CodeType) -> int:
    return len(instructions(code)) + sum(instruction_count(child) for child in nested(code))


def _fields(code: CodeType, pad: str) -> list[str]:
    names = ", ".join(code.co_names) or "(none)"
    consts = ", ".join(f"{index}: {render_constant(value)}" for index, value in enumerate(code.co_consts)) or "(none)"
    return [
        f"{pad}qualname: {code.co_qualname}",
        f"{pad}args: {code.co_argcount} positional, {code.co_posonlyargcount} posonly, {code.co_kwonlyargcount} kwonly",
        f"{pad}flags: {', '.join(flag_names(code)) or '(none)'}",
        f"{pad}vars: {', '.join(code.co_varnames) or '(none)'}",
        f"{pad}cellvars: {', '.join(code.co_cellvars) or '(none)'}",
        f"{pad}freevars: {', '.join(code.co_freevars) or '(none)'}",
        f"{pad}names: {names}",
        f"{pad}consts: {consts}",
    ]


def _render(code: CodeType, depth: int, lines: list[str]) -> None:
    pad = "  " * depth
    lines.append(f"{pad}code: {code.co_qualname}")
    lines.extend(_fields(code, pad))
    for index, (opname, argument) in enumerate(instructions(code)):
        lines.append(f"{pad}{index:>4} {opname} {argument}".rstrip())
    for child in nested(code):
        _render(child, depth + 1, lines)


def render(code: CodeType) -> str:
    """The listing: a header block per code object, then its instructions, then its nested code objects indented."""
    lines: list[str] = []
    _render(code, 0, lines)
    return "\n".join(lines)
