"""Inkling 2's unweighted RMSNorm patch: values and input gradients against the upstream eager forward, on both
families' classes; ``apply_inkling2_patches`` installs it."""

import pytest
import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2UnweightedRMSNorm
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopUnweightedRMSNorm

from halo.models.families.inkling2 import (
    UPSTREAM_LOOP_UNWEIGHTED_RMS_NORM_FORWARD,
    UPSTREAM_UNWEIGHTED_RMS_NORM_FORWARD,
    _unweighted_rms_norm_forward,
    apply_inkling2_patches,
)

HIDDEN = 128
# Inkling-2-Mini's value norm runs on [batch, seq, kv heads, head_dim]; the residuals' and message gates' on [.., hidden].
SHAPES = ((2, 5, HIDDEN), (2, 3, 8, HIDDEN))

FAMILIES = (
    (Inkling2UnweightedRMSNorm, UPSTREAM_UNWEIGHTED_RMS_NORM_FORWARD),
    (Inkling2LoopUnweightedRMSNorm, UPSTREAM_LOOP_UNWEIGHTED_RMS_NORM_FORWARD),
)


def _scored(forward, module, hidden):
    hidden = hidden.detach().clone().requires_grad_(True)
    out = forward(module, hidden)
    (out * torch.linspace(-1.0, 1.0, out.shape[-1])).sum().backward()
    return out.detach(), hidden.grad.clone()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("module_cls,upstream", FAMILIES)
def test_the_patch_is_the_upstream_norm(module_cls, upstream, shape, dtype):
    torch.manual_seed(0)
    module = module_cls(eps=1e-6)
    hidden = torch.randn(shape, dtype=dtype)
    expected = _scored(upstream, module, hidden)
    actual = _scored(_unweighted_rms_norm_forward, module, hidden)
    tolerance = {"rtol": 1e-6, "atol": 1e-6} if dtype is torch.float32 else {"rtol": 1e-2, "atol": 1e-2}
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, **tolerance)


@pytest.mark.parametrize("module_cls,upstream", FAMILIES)
def test_apply_installs_the_norm_patch(module_cls, upstream):
    apply_inkling2_patches()
    assert module_cls.forward is _unweighted_rms_norm_forward


def test_the_norm_keeps_its_dtype():
    hidden = torch.randn(2, 5, HIDDEN, dtype=torch.bfloat16)
    assert _unweighted_rms_norm_forward(Inkling2LoopUnweightedRMSNorm(eps=1e-6), hidden).dtype is torch.bfloat16


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
