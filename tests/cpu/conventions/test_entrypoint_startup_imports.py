#!/usr/bin/env python
"""A training entry point's start-up import pulls only what a launch needs before it parses its args. The reference kit
times every launch from process start, so a reporting backend, a linear-attention kernel library, a quantized reread's
converter or an optional tokenizer extra imported here is paid on runs that never reach them."""

import json
import os
import subprocess
import sys

import pytest

from tests.common.repo import REPO_ROOT

_SCRIPTS = ("scripts/training/sft.py", "scripts/training/grpo/offline.py")
# Read only on the path that needs each: an example-generation table (clearml), a gigatoken method's awkward batch, an
# S3-backed tree, a bitsandbytes reread, and a Liger application (Liger's registry imports a forward for every family it
# supports). fla stays out of the list, and Qwen3.5's modeling file with it, because the context-parallel family map
# imports that file, which binds fla; offline GRPO binds bitsandbytes through TRL's vLLM generation module.
_LATE = ("clearml", "awkward", "gigatoken", "s3fs", "liger_kernel.transformers.monkey_patch")
_LATE_BY_SCRIPT = {"scripts/training/sft.py": ("bitsandbytes",), "scripts/training/grpo/offline.py": ()}
_PROBE = """
import contextlib, io, json, os, runpy, sys
script, names = os.environ["HALO_PROBE_SCRIPT"], json.loads(os.environ["HALO_PROBE_NAMES"])
sys.argv = ["probe", "--help"]
sink = io.StringIO()
try:
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        runpy.run_path(script, run_name="__main__")
except SystemExit:
    pass
sys.stdout.write("RESULT " + json.dumps([name for name in names if name in sys.modules]))
"""


def _startup_modules(script: str) -> list[str]:
    """The ``_LATE`` and per-script packages bound in ``sys.modules`` once ``script`` has imported, from a fresh interpreter."""
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "HALO_PROBE_SCRIPT": str(REPO_ROOT / script),
            "HALO_PROBE_NAMES": json.dumps(_LATE + _LATE_BY_SCRIPT[script]),
        },
        check=False,
    )
    # The host venv may lack a dependency the image ships; a missing halo module is a broken import, not a gap.
    missing = next(
        (line.split("No module named ")[-1] for line in proc.stderr.splitlines() if "No module named " in line), None
    )
    if proc.returncode != 0:
        if missing is None or missing.strip("'").startswith("halo"):
            pytest.fail(f"{script} does not import: {proc.stderr.strip()[-2000:]}")
        pytest.skip(f"this environment lacks {missing}, which the image ships")
    result = next((line for line in proc.stdout.splitlines() if line.startswith("RESULT ")), None)
    assert result is not None, f"{script} printed no probe result: {proc.stdout[-2000:]}"
    return json.loads(result.removeprefix("RESULT "))


@pytest.mark.parametrize("script", _SCRIPTS)
def test_a_training_script_binds_no_late_dependency_at_start_up(script):
    assert _startup_modules(script) == []
