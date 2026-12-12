"""Compile-only equivalence check: does candidate source rebuild the original function's bytecode?

The candidate is never executed. ``compile()`` builds a code object, the target function is located among the
module's code objects, and every field that survives compilation is compared recursively against the original:
the (opcode, resolved argument) stream, the constant pool, names, locals, cell and free variables, the exception
table, the argument counts (positional, posonly, kwonly) and the semantic flags. Line numbers and position tables
are ignored, since a decompiler cannot recover them and CPython rewrites them on every compile.
"""

from __future__ import annotations

import contextlib
import difflib
import dis
import hashlib
import signal
import threading
from dataclasses import dataclass
from types import CodeType

import listing

DEFAULT_MAX_SECONDS = 10.0
DEFAULT_MAX_BYTES = 256 * 1024
_FILENAME = "<candidate>"


class CompileError(Exception):
    """The candidate could not be turned into a code object at all."""

    def __init__(self, kind: str, feedback: str) -> None:
        super().__init__(feedback)
        self.kind = kind
        self.feedback = feedback


class _Expired(Exception):
    pass


@dataclass(frozen=True)
class Result:
    ok: bool
    kind: str
    feedback: str

    def __bool__(self) -> bool:
        return self.ok

    def to_dict(self) -> dict:
        return {"ok": self.ok, "kind": self.kind, "feedback": self.feedback}


EXACT = Result(True, "exact", "")


def _alarm_available() -> bool:
    return hasattr(signal, "SIGALRM") and threading.current_thread() is threading.main_thread()


@contextlib.contextmanager
def _deadline(seconds: float):
    """A wall clock around ``compile``: the only way to stop a pathological parse short of a subprocess."""
    if seconds <= 0 or not _alarm_available():
        yield
        return

    def expire(_signum, _frame):
        raise _Expired

    previous = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def compile_source(
    source: str,
    *,
    filename: str = _FILENAME,
    max_seconds: float = DEFAULT_MAX_SECONDS,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> CodeType:
    size = len(source.encode("utf-8", "replace"))
    if size > max_bytes:
        raise CompileError("too_large", f"source is {size} bytes, over the {max_bytes}-byte limit")
    try:
        with _deadline(max_seconds):
            return compile(source, filename, "exec", dont_inherit=True)
    except _Expired:
        raise CompileError("timeout", f"compiling took over {max_seconds:g}s") from None
    except SyntaxError as error:
        line = f"line {error.lineno}: " if error.lineno else ""
        raise CompileError("syntax", f"SyntaxError {line}{error.msg}".rstrip()) from None
    except (MemoryError, RecursionError, ValueError) as error:
        raise CompileError("invalid", f"{type(error).__name__}: {error}") from None


def find_function(module: CodeType, name: str) -> CodeType:
    matches = [child for child in listing.nested(module) if child.co_name == name]
    if not matches:
        raise CompileError("missing_function", f"no function named {name!r} in the module")
    if len(matches) > 1:
        raise CompileError("ambiguous_function", f"{len(matches)} code objects named {name!r} at module level")
    return matches[0]


def _render(instruction: tuple[str, str]) -> str:
    opname, argument = instruction
    return f"{opname} {argument}" if argument else opname


def _first_difference(kind: str, label: str, expected: tuple, actual: tuple, render=_render) -> Result | None:
    for index, expected_item in enumerate(expected):
        if index >= len(actual):
            return Result(False, kind, f"{label} {index}: expected {render(expected_item)}, got none")
        if actual[index] != expected_item:
            return Result(
                False, kind, f"{label} {index}: expected {render(expected_item)}, got {render(actual[index])}"
            )
    if len(actual) > len(expected):
        return Result(False, kind, f"{label} {len(expected)}: expected none, got {render(actual[len(expected)])}")
    return None


def _exception_table(code: CodeType) -> tuple[str, ...]:
    return tuple(
        f"[instr {entry.start}-{entry.end} -> {entry.target} depth {entry.depth}{' lasti' if entry.lasti else ''}]"
        for entry in dis.Bytecode(code).exception_entries
    )


def _args(code: CodeType) -> str:
    return f"{code.co_argcount} positional, {code.co_posonlyargcount} posonly, {code.co_kwonlyargcount} kwonly"


def _body_difference(original: CodeType, candidate: CodeType) -> Result | None:
    for kind, label, expected, actual in (
        ("freevars", "freevar", original.co_freevars, candidate.co_freevars),
        ("cellvars", "cellvar", original.co_cellvars, candidate.co_cellvars),
    ):
        difference = _first_difference(kind, label, expected, actual, str)
        if difference is not None:
            return difference
    expected, actual = listing.instructions(original), listing.instructions(candidate)
    limit = max(len(expected), len(actual))
    for index in range(limit):
        if index >= len(actual):
            return Result(
                False, "instructions", f"instr {index}: expected {_render(expected[index])}, got end of code"
            )
        if index >= len(expected):
            return Result(False, "instructions", f"instr {index}: expected end of code, got {_render(actual[index])}")
        if expected[index] != actual[index]:
            return Result(
                False,
                "instructions",
                f"instr {index}: expected {_render(expected[index])}, got {_render(actual[index])}",
            )
    checks = (
        (
            "consts",
            "const",
            tuple(listing.render_constant(value) for value in original.co_consts),
            tuple(listing.render_constant(value) for value in candidate.co_consts),
        ),
        ("exception_table", "exception table entry", _exception_table(original), _exception_table(candidate)),
        ("names", "name", original.co_names, candidate.co_names),
        ("varnames", "varname", original.co_varnames, candidate.co_varnames),
        ("flags", "flag", tuple(listing.flag_names(original)), tuple(listing.flag_names(candidate))),
    )
    for kind, label, expected_items, actual_items in checks:
        difference = _first_difference(kind, label, expected_items, actual_items, str)
        if difference is not None:
            return difference
    expected_args, actual_args = _args(original), _args(candidate)
    if expected_args != actual_args:
        return Result(False, "args", f"args: expected {expected_args}, got {actual_args}")
    return None


def compare(original: CodeType, candidate: CodeType, *, prefix: str = "") -> Result:
    result = _body_difference(original, candidate)
    if result is not None:
        return Result(False, result.kind, f"{prefix}{result.feedback}")
    expected, actual = listing.nested(original), listing.nested(candidate)
    for index, child in enumerate(expected):
        if index >= len(actual):
            return Result(False, "nested", f"{prefix}code object {index}: expected {child.co_name}, got none")
        result = compare(child, actual[index], prefix=f"{prefix}in {child.co_name}: ")
        if not result.ok:
            return result
    if len(actual) > len(expected):
        return Result(
            False, "nested", f"{prefix}code object {len(expected)}: expected none, got {actual[len(expected)].co_name}"
        )
    return EXACT


def verify(
    source: str,
    original: CodeType,
    name: str | None = None,
    *,
    max_seconds: float = DEFAULT_MAX_SECONDS,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> Result:
    """The whole check: compile, locate the function, compare. Never raises on bad candidate source."""
    try:
        module = compile_source(source, max_seconds=max_seconds, max_bytes=max_bytes)
        candidate = find_function(module, name or original.co_name)
    except CompileError as error:
        return Result(False, error.kind, error.feedback)
    return compare(original, candidate)


def opcode_sequence(code: CodeType) -> tuple[str, ...]:
    """Every opcode name in this code object and its nested ones, in order: the shape of the program."""
    sequence = [opname for opname, _argument in listing.instructions(code)]
    for child in listing.nested(code):
        sequence.extend(opcode_sequence(child))
    return tuple(sequence)


def similarity(original: CodeType, candidate: CodeType) -> float:
    """Share of the opcode sequence the candidate got right: the partial credit offline GRPO scores."""
    expected, actual = opcode_sequence(original), opcode_sequence(candidate)
    if not expected and not actual:
        return 1.0
    return difflib.SequenceMatcher(None, expected, actual, autojunk=False).ratio()


def bytecode_hash(code: CodeType) -> str:
    """A stable digest of everything that must match, for deduplicating the corpus."""
    digest = hashlib.sha256()

    def feed(current: CodeType) -> None:
        digest.update(repr(listing.instructions(current)).encode())
        digest.update(repr([listing.render_constant(value) for value in current.co_consts]).encode())
        digest.update(repr([current.co_names, current.co_varnames, current.co_freevars, current.co_cellvars]).encode())
        digest.update(repr((current.co_argcount, current.co_posonlyargcount, current.co_kwonlyargcount)).encode())
        digest.update(current.co_exceptiontable)
        digest.update(repr(listing.flag_names(current)).encode())
        for child in listing.nested(current):
            feed(child)

    feed(code)
    return digest.hexdigest()
