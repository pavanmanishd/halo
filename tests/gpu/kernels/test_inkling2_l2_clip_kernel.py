#!/usr/bin/env python
"""Inkling 2's L2-clip kernel on device: forward and both gradients against the upstream modules for the plain,
learned-scale and log-scaled variants, in fp32 and bf16, the log path's rounding point, and the binary count its
warm-up key holds across shapes."""

import torch
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import (
    Inkling2L2Clip,
    Inkling2LogScaledL2Clip,
    Inkling2ScaledL2Clip,
)
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopL2Clip,
    Inkling2LoopLogScaledL2Clip,
    Inkling2LoopScaledL2Clip,
)

from halo.kernels import l2_clip as l2_clip_kernel
from halo.models.families.inkling2 import (
    UPSTREAM_L2_CLIP_FORWARD,
    UPSTREAM_LOG_SCALED_L2_CLIP_FORWARD,
    UPSTREAM_LOOP_L2_CLIP_FORWARD,
    UPSTREAM_LOOP_LOG_SCALED_L2_CLIP_FORWARD,
    UPSTREAM_LOOP_SCALED_L2_CLIP_FORWARD,
    UPSTREAM_SCALED_L2_CLIP_FORWARD,
    apply_inkling2_patches,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_TEXT
from tests.common.numerics import max_abs_rel_err
from tests.common.rank_log import log

HEADS, HEAD_DIM, TOKENS = 8, 128, 2056
THRESHOLD, CLIPPED_THRESHOLD = 30.0, 2.0
LOG_ALPHA, LOG_FLOOR = 0.4, 8
DTYPE_TOLS = ((torch.float32, 1e-4), (torch.bfloat16, 5e-2))
_PLAIN, _SCALED, _LOG_SCALED = "plain", "scaled", "log-scaled"

_CLASSES = (
    (Inkling2L2Clip, UPSTREAM_L2_CLIP_FORWARD, _PLAIN),
    (Inkling2ScaledL2Clip, UPSTREAM_SCALED_L2_CLIP_FORWARD, _SCALED),
    (Inkling2LogScaledL2Clip, UPSTREAM_LOG_SCALED_L2_CLIP_FORWARD, _LOG_SCALED),
    (Inkling2LoopL2Clip, UPSTREAM_LOOP_L2_CLIP_FORWARD, _PLAIN),
    (Inkling2LoopScaledL2Clip, UPSTREAM_LOOP_SCALED_L2_CLIP_FORWARD, _SCALED),
    (Inkling2LoopLogScaledL2Clip, UPSTREAM_LOOP_LOG_SCALED_L2_CLIP_FORWARD, _LOG_SCALED),
)


def _module(module_cls, kind, dtype, threshold):
    if kind == _PLAIN:
        module = module_cls(threshold)
    elif kind == _SCALED:
        module = module_cls(HEADS, HEAD_DIM, threshold)
    else:
        config = Inkling2TextConfig(**TINY_INKLING2_TEXT, log_scaling_alpha=LOG_ALPHA, log_scaling_n_floor=LOG_FLOOR)
        module = module_cls(config, HEADS, HEAD_DIM, threshold)
    module = module.to("cuda", dtype)
    if hasattr(module, "scale"):
        with torch.no_grad():
            module.scale.normal_()
    return module


def _scored(forward, module, hidden, positions, weights):
    hidden = hidden.detach().clone().requires_grad_(True)
    if hasattr(module, "scale"):
        module.scale.grad = None
        module.scale.requires_grad_(True)
    out = forward(module, hidden) if positions is None else forward(module, hidden, positions)
    (out * weights).sum().backward()
    return out.detach(), hidden.grad, None if not hasattr(module, "scale") else module.scale.grad.clone()


def _check(module_cls, upstream, kind, dtype, tol, threshold):
    generator = torch.Generator(device="cuda").manual_seed(0)
    module = _module(module_cls, kind, dtype, threshold)
    hidden = torch.randn(2, TOKENS // 2, HEADS, HEAD_DIM, generator=generator, device="cuda", dtype=dtype) * 4
    hidden[0, 0] = 0
    positions = None if kind != _LOG_SCALED else torch.arange(2 * (TOKENS // 2), device="cuda").view(2, TOKENS // 2)
    weights = torch.linspace(-1.0, 1.0, HEAD_DIM, device="cuda", dtype=dtype)
    expected = _scored(upstream, module, hidden, positions, weights)
    actual = _scored(type(module).forward, module, hidden, positions, weights)
    rels = []
    for got, want in zip(actual, expected, strict=True):
        assert (got is None) == (want is None), f"{kind} [{dtype}]: one side has a scale gradient"
        if got is not None:
            rels.append(max_abs_rel_err(got, want))
    assert all(rel < tol for rel in rels), f"{kind} [{dtype}] threshold {threshold}: rel fwd/grad/scale={rels}"


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


LOG_ROUNDING_REL = 1e-3
LOG_ROUNDING_MAX_OFFENDERS = 0.02
LOG_ROUNDING_MIN_SEPARATION = 0.05


def _log_chain(module, hidden, positions, *, round_clip):
    """Upstream's log-scaled chain in the module's fields; ``round_clip`` drops its cast back to the run dtype, the
    control that makes the check below able to fail."""
    states = hidden.float() * module.scale.float()
    norm = torch.linalg.vector_norm(states, dim=-1, keepdim=True)
    clipped = states * (module.l2_clip.threshold / (norm + l2_clip_kernel.CLIP_NORM_FLOOR)).clamp(max=1.0)
    if round_clip:
        clipped = clipped.to(hidden.dtype)
    log_scale = 1.0 + module.log_scale.log_scaling_alpha * torch.log(
        ((positions + 1.0).float() / module.log_scale.log_scaling_n_floor).clamp(min=1.0)
    )
    return (clipped.float() * log_scale[..., None, None]).to(hidden.dtype)


def _offending_share(got, want):
    relative = (got.float() - want.float()).abs() / (want.float().abs() + 1e-30)
    return (relative > LOG_ROUNDING_REL).float().mean().item()


def test_the_log_path_rounds_before_the_position_scale():
    """The clip's cast to the run dtype sits inside the fused log path; a kernel that rounded only after the position
    scale would move about a quarter of the elements a bf16 ulp off the upstream chain."""
    module = _module(Inkling2LogScaledL2Clip, _LOG_SCALED, torch.bfloat16, CLIPPED_THRESHOLD)
    generator = torch.Generator(device="cuda").manual_seed(3)
    hidden = torch.randn(2, 513, HEADS, HEAD_DIM, generator=generator, device="cuda", dtype=torch.bfloat16) * 4
    positions = torch.arange(2 * 513, device="cuda").view(2, 513)
    expected = _log_chain(module, hidden, positions, round_clip=True)
    control = _log_chain(module, hidden, positions, round_clip=False)
    actual = type(module).forward(module, hidden, positions)
    assert _offending_share(control, expected) > LOG_ROUNDING_MIN_SEPARATION, (
        "the case does not separate a dropped round"
    )
    assert _offending_share(actual, expected) < LOG_ROUNDING_MAX_OFFENDERS


def _warmup_shapes_select_one_binary():
    kernels = (l2_clip_kernel._l2_clip_fwd_kernel, l2_clip_kernel._l2_clip_bwd_kernel)
    module = _module(Inkling2LogScaledL2Clip, _LOG_SCALED, torch.bfloat16, THRESHOLD)
    for kernel in kernels:
        kernel.device_caches.clear()

    def run(tokens, heads):
        hidden = torch.randn(1, tokens, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        positions = torch.arange(tokens, device="cuda").view(1, tokens)
        module.scale.grad = None
        module.scale.requires_grad_(True)
        (module(hidden, positions) * 1.0).sum().backward()

    run(8, HEADS)
    warm = [_compiled_binaries(kernel) for kernel in kernels]
    for tokens, heads in ((1, HEADS), (257, HEADS), (4096, HEADS)):
        run(tokens, heads)
    assert [_compiled_binaries(kernel) for kernel in kernels] == warm, "a token or head count compiled a new binary"


@gpu_test_main(exact_world_size=1, prefix="inkling2_l2_clip", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    for dtype, tol in DTYPE_TOLS:
        for module_cls, upstream, kind in _CLASSES:
            for threshold in (THRESHOLD, CLIPPED_THRESHOLD):
                record_check(
                    checks,
                    f"matches_upstream[{module_cls.__name__}-{kind}-{dtype}-{threshold}]",
                    lambda module_cls=module_cls,
                    upstream=upstream,
                    kind=kind,
                    dtype=dtype,
                    tol=tol,
                    threshold=threshold: _check(module_cls, upstream, kind, dtype, tol, threshold),
                )
    record_check(checks, "warmup_shapes_select_one_binary", _warmup_shapes_select_one_binary)
    record_check(
        checks, "log_path_rounds_before_the_position_scale", test_the_log_path_rounds_before_the_position_scale
    )
    log(f"inkling2 L2-clip checks: {checks}")
    return {"checks": checks}


if __name__ == "__main__":
    run()
