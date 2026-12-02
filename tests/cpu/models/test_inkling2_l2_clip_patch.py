"""Inkling 2's L2-clipped head norms, installed by ``apply_inkling2_patches``: values and gradients on both families'
classes against the upstream forwards captured before the patch, in fp32 and bf16."""

import pytest
import torch
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import (
    Inkling2L2Clip,
    Inkling2LogScaledL2Clip,
    Inkling2ScaledL2Clip,
)
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopL2Clip,
    Inkling2LoopLogScaledL2Clip,
    Inkling2LoopScaledL2Clip,
)

from halo.models.families.inkling2 import (
    UPSTREAM_L2_CLIP_FORWARD,
    UPSTREAM_LOG_SCALED_L2_CLIP_FORWARD,
    UPSTREAM_LOOP_L2_CLIP_FORWARD,
    UPSTREAM_LOOP_LOG_SCALED_L2_CLIP_FORWARD,
    UPSTREAM_LOOP_SCALED_L2_CLIP_FORWARD,
    UPSTREAM_SCALED_L2_CLIP_FORWARD,
    _l2_clip_forward,
    _log_scaled_l2_clip_forward,
    _scaled_l2_clip_forward,
    apply_inkling2_patches,
)
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT

HEADS, HEAD_DIM = 4, 32
# Inkling-2-Mini's value layer runs two KV heads; the residual's relative logits run every head.
SHAPES = ((2, 5, HEADS, HEAD_DIM), (2, 3, 2, HEAD_DIM))
THRESHOLDS = (2.0, 1_000.0)
LOG_ALPHA, LOG_FLOOR = 0.4, 8
_PLAIN, _SCALED, _LOG_SCALED = "plain", "scaled", "log-scaled"

_CLASSES = (
    (Inkling2L2Clip, UPSTREAM_L2_CLIP_FORWARD, _PLAIN, Inkling2TextConfig, TINY_INKLING2_TEXT),
    (Inkling2ScaledL2Clip, UPSTREAM_SCALED_L2_CLIP_FORWARD, _SCALED, Inkling2TextConfig, TINY_INKLING2_TEXT),
    (
        Inkling2LogScaledL2Clip,
        UPSTREAM_LOG_SCALED_L2_CLIP_FORWARD,
        _LOG_SCALED,
        Inkling2TextConfig,
        TINY_INKLING2_TEXT,
    ),
    (Inkling2LoopL2Clip, UPSTREAM_LOOP_L2_CLIP_FORWARD, _PLAIN, Inkling2LoopTextConfig, TINY_INKLING2_LOOP_TEXT),
    (
        Inkling2LoopScaledL2Clip,
        UPSTREAM_LOOP_SCALED_L2_CLIP_FORWARD,
        _SCALED,
        Inkling2LoopTextConfig,
        TINY_INKLING2_LOOP_TEXT,
    ),
    (
        Inkling2LoopLogScaledL2Clip,
        UPSTREAM_LOOP_LOG_SCALED_L2_CLIP_FORWARD,
        _LOG_SCALED,
        Inkling2LoopTextConfig,
        TINY_INKLING2_LOOP_TEXT,
    ),
)


def _module(module_cls, kind, config_cls, config_kwargs, threshold, dtype, heads, dim):
    if kind == _PLAIN:
        module = module_cls(threshold)
    elif kind == _SCALED:
        module = module_cls(heads, dim, threshold)
    else:
        config = config_cls(**config_kwargs, log_scaling_alpha=LOG_ALPHA, log_scaling_n_floor=LOG_FLOOR)
        module = module_cls(config, heads, dim, threshold)
    module = module.to(dtype)
    if hasattr(module, "scale"):
        with torch.no_grad():
            module.scale.normal_()
    return module


def _positions(shape):
    return torch.arange(shape[0] * shape[1], dtype=torch.long).view(shape[0], shape[1])


def _scored(forward, module, hidden, positions):
    hidden = hidden.detach().clone().requires_grad_(True)
    if hasattr(module, "scale"):
        module.scale.grad = None
        module.scale.requires_grad_(True)
    out = forward(module, hidden) if positions is None else forward(module, hidden, positions)
    weights = torch.linspace(-1.0, 1.0, out.shape[-1], dtype=out.dtype)
    (out * weights).sum().backward()
    scale_grad = module.scale.grad.clone() if hasattr(module, "scale") else None
    return out.detach(), hidden.grad.clone(), scale_grad


@pytest.mark.parametrize("threshold", THRESHOLDS)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("module_cls,upstream,kind,config_cls,config_kwargs", _CLASSES)
def test_the_patch_is_the_upstream_clip(
    module_cls, upstream, kind, config_cls, config_kwargs, dtype, shape, threshold
):
    apply_inkling2_patches()
    torch.manual_seed(0)
    module = _module(module_cls, kind, config_cls, config_kwargs, threshold, dtype, shape[-2], shape[-1])
    hidden = torch.randn(shape, dtype=dtype) * 4
    positions = _positions(shape) if kind == _LOG_SCALED else None
    expected = _scored(upstream, module, hidden, positions)
    actual = _scored(type(module).forward, module, hidden, positions)
    tolerance = {"rtol": 1e-6, "atol": 1e-6} if dtype is torch.float32 else {"rtol": 1e-2, "atol": 1e-2}
    for got, want in zip(actual, expected, strict=True):
        if want is None:
            assert got is None
        else:
            torch.testing.assert_close(got, want, **tolerance)


@pytest.mark.parametrize("module_cls,upstream,kind,config_cls,config_kwargs", _CLASSES)
def test_apply_installs_the_clip_patches(module_cls, upstream, kind, config_cls, config_kwargs):
    apply_inkling2_patches()
    installed = {
        _PLAIN: _l2_clip_forward,
        _SCALED: _scaled_l2_clip_forward,
        _LOG_SCALED: _log_scaled_l2_clip_forward,
    }[kind]
    assert module_cls.forward is installed


@pytest.mark.parametrize("module_cls,upstream,kind,config_cls,config_kwargs", _CLASSES)
def test_the_clip_keeps_its_dtype(module_cls, upstream, kind, config_cls, config_kwargs):
    apply_inkling2_patches()
    module = _module(module_cls, kind, config_cls, config_kwargs, THRESHOLDS[0], torch.bfloat16, HEADS, HEAD_DIM)
    hidden = torch.randn(*SHAPES[0], dtype=torch.bfloat16)
    positions = _positions(SHAPES[0]) if kind == _LOG_SCALED else None
    out = module(hidden) if positions is None else module(hidden, positions)
    assert out.dtype is torch.bfloat16


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
