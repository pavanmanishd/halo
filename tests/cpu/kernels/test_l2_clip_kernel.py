#!/usr/bin/env python
"""Inkling 2's L2-clip kernel, forward and backward, against an fp64 oracle written out from the upstream formula: the
three variants, clipped and unclipped heads, several token and head shapes, under Triton's interpreter in a fresh
process. The launch-key leg proves a step's token and head counts select the binary the warm-up compiled."""

from __future__ import annotations

import pytest
import torch

from halo.kernels import l2_clip as l2_clip_kernel
from halo.kernels.l2_clip import _FusedL2Clip
from tests.common.repo import probe_findings
from tests.common.triton_launch_keys import moved_arguments, recorded_launch_keys

_MARKER = "L2_CLIP_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.kernels.test_l2_clip_kernel import {check}
print({marker!r} + "|".join({check}()))
"""

_PLAIN, _SCALED, _LOG_SCALED = 0, 1, 2
_KINDS = {_PLAIN: "plain", _SCALED: "scaled", _LOG_SCALED: "log-scaled"}
# Two head counts of the release's geometry, a width that is not a power of two, and a row count past one launch block.
_CASES = ((2, 5, 4, 32), (2, 3, 2, 32), (4, 9, 4, 24))
_THRESHOLDS = (1.5, 30.0, 1_000.0)
_LOG_ALPHA, _LOG_FLOOR = 0.4, 8.0
# Upstream's floor under the norm, written out rather than read off the kernel so a wrong constant cannot agree with
# its own oracle.
_NORM_FLOOR = 1e-6


def _reference(states, scale, positions, threshold, kind):
    states = states.double()
    if scale is not None:
        states = states * scale.double()
    norm = states.square().sum(-1, keepdim=True).sqrt()
    out = states * (threshold / (norm + _NORM_FLOOR)).clamp(max=1.0)
    if kind == _LOG_SCALED:
        position_scale = 1.0 + _LOG_ALPHA * torch.log(((positions + 1.0) / _LOG_FLOOR).clamp(min=1.0))
        out = out * position_scale[..., None, None]
    return out


def _inputs(kind, shape):
    torch.manual_seed(0)
    heads, width = shape[-2:]
    hidden = torch.randn(shape) * 4
    scale = None if kind == _PLAIN else torch.randn(heads, width) * 0.3 + 1.0
    positions = (
        None if kind != _LOG_SCALED else torch.arange(shape[0] * shape[1], dtype=torch.long).view(shape[0], shape[1])
    )
    weights = torch.linspace(-1.0, 1.0, width)
    return hidden, scale, positions, weights


def _scored(hidden, scale, positions, weights, threshold, kind):
    out = _FusedL2Clip.apply(hidden, scale, positions, threshold, _LOG_ALPHA, _LOG_FLOOR, kind)
    (out * weights).sum().backward()
    return out.detach(), hidden.grad, None if scale is None else scale.grad


def _case(kind, shape, threshold):
    hidden, scale, positions, weights = _inputs(kind, shape)
    got = _scored(
        hidden.clone().requires_grad_(True),
        None if scale is None else scale.clone().requires_grad_(True),
        positions,
        weights,
        threshold,
        kind,
    )
    oracle_hidden = hidden.double().requires_grad_(True)
    oracle_scale = None if scale is None else scale.double().requires_grad_(True)
    reference = _reference(oracle_hidden, oracle_scale, positions, threshold, kind)
    (reference * weights.double()).sum().backward()
    want = (reference.detach(), oracle_hidden.grad, None if oracle_scale is None else oracle_scale.grad)
    return got, want


def kernel_mismatches() -> list[str]:
    findings = []
    for kind, name in _KINDS.items():
        for shape in _CASES:
            for threshold in _THRESHOLDS:
                got, want = _case(kind, shape, threshold)
                for label, actual, expected in zip(("out", "grad_x", "grad_scale"), got, want, strict=True):
                    if expected is None:
                        continue
                    if not torch.allclose(actual.float(), expected.float(), rtol=2e-5, atol=2e-6):
                        findings.append(f"{name} {shape} threshold {threshold}: {label} differs from the oracle")
    return findings


def launch_key_mismatches() -> list[str]:
    kernels = [l2_clip_kernel._l2_clip_fwd_kernel, l2_clip_kernel._l2_clip_bwd_kernel]
    findings = []
    with recorded_launch_keys(kernels) as launches:
        launches.clear()
        _case(_LOG_SCALED, (1, 8, 4, 32), 30.0)
        warm = {name: key for name, _, key in launches}
        for tokens, heads in ((1, 4), (7, 4), (17, 4), (64, 3)):
            launches.clear()
            _case(_LOG_SCALED, (1, tokens, heads, 32), 30.0)
            for name, names, key in launches:
                moved = moved_arguments(names, key, warm[name])
                if moved:
                    findings.append(
                        f"{name} at {tokens} tokens, {heads} heads: specialized apart on {', '.join(moved)}"
                    )
    return findings


def oracle_control_findings() -> list[str]:
    """The comparison must reject a head clipped at another threshold, or a passing sweep proves nothing."""
    hidden, scale, positions, _ = _inputs(_SCALED, _CASES[0])
    got, _ = _case(_SCALED, _CASES[0], 30.0)
    wrong = _reference(hidden, scale, positions, 60.0, _SCALED)
    if torch.allclose(got[0].float(), wrong.detach().float(), rtol=2e-5, atol=2e-6):
        return ["the oracle passes a head clipped at another threshold"]
    return []


def _bf16_log_chain(hidden, scale, positions, weights, threshold, round_intermediate):
    """Upstream's bf16 chain, which rounds the clip's output to the run dtype before the position scale; without
    ``round_intermediate`` it multiplies the fp32 clip output instead."""
    dtype = hidden.dtype
    hidden_states = hidden.float().requires_grad_(True)
    states = hidden_states * scale.float().requires_grad_(True)
    norm = states.square().sum(-1, keepdim=True).sqrt()
    clipped = states * (threshold / (norm + _NORM_FLOOR)).clamp(max=1.0)
    if round_intermediate:
        clipped = clipped.to(dtype)
    position_scale = 1.0 + _LOG_ALPHA * torch.log(((positions + 1.0).float() / _LOG_FLOOR).clamp(min=1.0))
    out = (clipped.float() * position_scale[..., None, None]).to(dtype)
    (out * weights).sum().backward()
    return out.detach(), hidden_states.grad


def bf16_log_rounding_findings() -> list[str]:
    """The log path's intermediate bf16 round must match upstream's, not merely its tolerance: a run that dropped it
    would still pass the fp32 sweep and the loose bf16 device comparison."""
    shape = (2, 6, 4, 32)
    hidden, scale, positions, weights = _inputs(_LOG_SCALED, shape)
    hidden, scale, weights = hidden.to(torch.bfloat16), scale.to(torch.bfloat16), weights.to(torch.bfloat16)
    got = _scored(
        hidden.clone().requires_grad_(True),
        scale.clone().requires_grad_(True),
        positions,
        weights,
        30.0,
        _LOG_SCALED,
    )
    rounded = _bf16_log_chain(hidden, scale, positions, weights, 30.0, round_intermediate=True)
    unrounded = _bf16_log_chain(hidden, scale, positions, weights, 30.0, round_intermediate=False)
    findings = []
    for label, actual, want, dropped in zip(("out", "grad_x"), got[:2], rounded, unrounded, strict=True):
        if torch.equal(want, dropped):
            findings.append(f"bf16 {label}: the case does not separate the rounded chain from the unrounded one")
        elif (actual.float() - want.float()).abs().sum() >= (actual.float() - dropped.float()).abs().sum():
            findings.append(f"bf16 {label}: rounds elsewhere than the upstream chain")
    return findings


def test_the_kernel_is_the_upstream_formula():
    probe = _PROBE.format(check="kernel_mismatches", marker=_MARKER)
    assert probe_findings(probe, _MARKER) == []


def test_the_launch_key_check_holds():
    probe = _PROBE.format(check="launch_key_mismatches", marker=_MARKER)
    assert probe_findings(probe, _MARKER) == []


def test_the_oracle_rejects_a_wrong_threshold():
    probe = _PROBE.format(check="oracle_control_findings", marker=_MARKER)
    assert probe_findings(probe, _MARKER) == []


def test_the_log_path_rounds_where_upstream_does():
    probe = _PROBE.format(check="bf16_log_rounding_findings", marker=_MARKER)
    assert probe_findings(probe, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
