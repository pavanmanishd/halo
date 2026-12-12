"""Verifier regressions: a real function round-trips, and every field the checker owns is compared."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

DECOMPILE_DIR = Path(__file__).resolve().parents[1]
if str(DECOMPILE_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMPILE_DIR))

import items  # noqa: E402
import listing  # noqa: E402
import verifier  # noqa: E402

STDLIB = Path(os.__file__).parent


def function_of(source: str, name: str = "f") -> object:
    module = verifier.compile_source(textwrap.dedent(source), filename=name)
    return verifier.find_function(module, name)


def test_a_real_stdlib_function_round_trips_exactly():
    source = "def dedent_lines(text, width=4):\n    return [line[:width] for line in text.splitlines() if line]\n"
    assert verifier.verify(source, function_of(source, "dedent_lines")).ok


def test_extracted_stdlib_items_verify_against_their_own_bytecode():
    kept = 0
    for path in sorted(STDLIB.glob("*.py"))[:40]:
        try:
            source = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        found, _dropped = items.extract_module(
            source, package="stdlib", licence="PSF-2.0", module_path=path.name, split="train"
        )
        for item in found:
            original = items.code_objects(verifier.compile_source(source))[item.qualname].pop(0)
            result = verifier.verify(item.target, original, item.name)
            assert result.ok, (path.name, item.qualname, result.feedback)
            kept += 1
    assert kept > 50


def test_one_changed_opcode_is_reported_with_both_sides():
    original = function_of("def f(x):\n    return x + 1\n")
    result = verifier.verify("def f(x):\n    return x - 1\n", original)
    assert not result.ok
    assert result.kind == "instructions"
    assert result.feedback == "instr 3: expected BINARY_OP +, got BINARY_OP -"


def test_a_reordered_constant_pool_is_reported():
    original = function_of("def f(flag):\n    return 1 if flag else 2\n")
    result = verifier.verify("def f(flag):\n    return 2 if flag else 1\n", original)
    assert not result.ok
    assert result.feedback == "instr 3: expected LOAD_CONST 1, got LOAD_CONST 2"


def test_an_unreferenced_constant_is_still_compared():
    original = function_of('def f(x):\n    """Doc."""\n    return x\n')
    result = verifier.verify("def f(x):\n    return x\n", original)
    assert not result.ok
    assert result.kind == "consts"
    assert result.feedback == "const 0: expected 'Doc.', got None"


def test_a_changed_exception_table_is_reported():
    original = function_of(
        "def f(x):\n    try:\n        return 1 / x\n    except ZeroDivisionError:\n        return 0\n"
    )
    assert verifier.compare(original, original).ok
    dropped = original.replace(co_exceptiontable=b"")
    result = verifier.compare(original, dropped)
    assert result.kind == "exception_table"
    assert result.feedback.startswith("exception table entry 0: expected [instr ")
    assert result.feedback.endswith(", got none")
    added = verifier.compare(dropped, original)
    assert added.kind == "exception_table"
    assert added.feedback == f"exception table entry 0: expected none, got {verifier._exception_table(original)[0]}"


def test_a_nested_code_object_mismatch_names_the_nested_function():
    original = function_of("def f(xs):\n    return sum(y * 2 for y in xs)\n")
    result = verifier.verify("def f(xs):\n    return sum(y * 3 for y in xs)\n", original)
    assert not result.ok
    assert result.feedback.startswith("in <genexpr>: instr ")
    assert result.feedback.endswith("expected LOAD_CONST 2, got LOAD_CONST 3")


def test_argument_count_mismatches_are_reported_including_nested():
    pos = function_of("def f(a, b):\n    return a + b\n")
    posonly_res = verifier.verify("def f(a, /, b):\n    return a + b\n", pos)
    assert not posonly_res.ok
    assert posonly_res.kind == "args"
    assert (
        posonly_res.feedback
        == "args: expected 2 positional, 0 posonly, 0 kwonly, got 2 positional, 1 posonly, 0 kwonly"
    )

    kwonly = function_of("def f(a, *, b):\n    return a + b\n")
    kwonly_res = verifier.verify("def f(a, b):\n    return a + b\n", kwonly)
    assert not kwonly_res.ok
    assert kwonly_res.kind == "args"
    assert (
        kwonly_res.feedback
        == "args: expected 1 positional, 0 posonly, 1 kwonly, got 2 positional, 0 posonly, 0 kwonly"
    )

    local_vs_arg = function_of("def f(a):\n    b = 1\n    return a + b\n")
    local_res = verifier.verify("def f(a, b):\n    b = 1\n    return a + b\n", local_vs_arg)
    assert not local_res.ok
    assert local_res.kind == "args"
    assert (
        local_res.feedback
        == "args: expected 1 positional, 0 posonly, 0 kwonly, got 2 positional, 0 posonly, 0 kwonly"
    )

    nested = function_of("def f(x):\n    def g(a, /, b):\n        return a + b\n    return g(x, 1)\n")
    nested_res = verifier.verify("def f(x):\n    def g(a, b):\n        return a + b\n    return g(x, 1)\n", nested)
    assert not nested_res.ok
    assert nested_res.kind == "args"
    assert nested_res.feedback.startswith("in g: args: expected ")

    assert verifier.bytecode_hash(pos) != verifier.bytecode_hash(function_of("def f(a, /, b):\n    return a + b\n"))
    assert verifier.bytecode_hash(pos) != verifier.bytecode_hash(kwonly)


def test_the_candidate_is_compiled_and_never_executed(tmp_path):
    marker = tmp_path / "ran"
    original = function_of("def f(x):\n    return x + 1\n")
    side_effect = f"import pathlib\npathlib.Path({str(marker)!r}).write_text('x')\ndef f(x):\n    return x + 1\n"
    assert verifier.verify(side_effect, original).ok
    assert not marker.exists()
    slow = "import time\ntime.sleep(30)\ndef f(x):\n    return x + 1\n"
    started = time.monotonic()
    assert verifier.verify(slow, original).ok
    assert time.monotonic() - started < 5


def test_missing_function_and_syntax_errors_are_typed_not_raised():
    original = function_of("def f(x):\n    return x\n")
    missing = verifier.verify("def g(x):\n    return x\n", original)
    assert (missing.kind, missing.feedback) == ("missing_function", "no function named 'f' in the module")
    broken = verifier.verify("def f(x)\n    return x\n", original)
    assert broken.kind == "syntax"
    assert broken.feedback == "SyntaxError line 1: expected ':'"


def test_oversized_sources_are_refused_without_compiling():
    original = function_of("def f(x):\n    return x\n")
    result = verifier.verify("def f(x):\n    return x" + " + x" * 500 + "\n", original, max_bytes=1024)
    assert result.kind == "too_large"
    assert "over the" in result.feedback


def test_similarity_gives_partial_credit_and_the_hash_ignores_position_tables():
    original = function_of("def f(x):\n    return x + 1\n")
    same_shape = function_of("def f(x):\n    return x - 1\n")
    other = function_of("def f(x):\n    for y in range(x):\n        x -= y\n    return x\n")
    assert verifier.similarity(original, original) == 1.0
    assert verifier.similarity(original, same_shape) == 1.0
    assert verifier.similarity(original, other) < 0.8
    module = verifier.compile_source("def f(x):\n    return x + 1\n", filename="elsewhere.py")
    relocated = next(child for child in module.co_consts if hasattr(child, "co_code"))
    assert verifier.bytecode_hash(original) == verifier.bytecode_hash(relocated)


def test_listing_and_feedback_are_byte_identical_across_hash_seeds():
    script = textwrap.dedent(
        """
        import json, sys
        sys.path.insert(0, sys.argv[1])
        import listing, verifier
        source = "def h(x):\\n    if x in {'alpha', 'beta'}:\\n        return [y for y in x]\\n    return None\\n"
        module = verifier.compile_source(source, filename="h.py")
        code = verifier.find_function(module, "h")
        broken = "def h(x):\\n    if x in {'alpha', 'beta'}:\\n        return 1\\n    return None\\n"
        print(json.dumps({"listing": listing.render(code), "feedback": verifier.verify(broken, code).feedback}))
        """
    )
    outputs = []
    for seed in ("0", "1"):
        environment = {**os.environ, "PYTHONHASHSEED": seed}
        completed = subprocess.run(
            [sys.executable, "-c", script, str(DECOMPILE_DIR)],
            capture_output=True,
            text=True,
            check=True,
            env=environment,
        )
        outputs.append(completed.stdout)
    assert outputs[0] == outputs[1]
    assert "frozenset({'alpha', 'beta'})" in outputs[0]
    assert listing.render(verifier.find_function(verifier.compile_source("def h():\n    return 1\n"), "h"))
