"""Muse Glimmer's norm patch: bitwise the eager forwards transformers ships, in one fused launch over fp32 tensors, so
torch dispatches its fused kernel instead of falling back to a copy per elementwise step."""

import copy
import importlib.util
import warnings
from unittest import mock

import pytest
import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm,
    MuseGlimmerTextCenteredRMSNorm,
    MuseGlimmerTextDecoderLayer,
)

from halo.models.families.muse_glimmer import (
    NORM_WEIGHT_RUN_DTYPE_ENV,
    _centered_norm_forward,
    _norm_forward,
    apply_muse_glimmer_patches,
)
from tests.common.tiny_models import TINY_MUSE_GLIMMER_FAMILY, tiny_family_model

# torch warns, and drops to a composite path, when a norm's weight dtype differs from its input's.
_MIXED_DTYPE = "Mismatch dtype between input and weight"


def _upstream_forwards() -> tuple:
    """The forwards transformers ships, off a second execution of its module: the patch replaces the imported classes'
    forwards process-wide, so an earlier test in the session may have installed it."""
    spec = importlib.util.find_spec(modeling_muse_glimmer.__name__)
    pristine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pristine)
    return (
        pristine.MuseGlimmerTextCenteredRMSNorm.forward,
        pristine.MuseGlimmerRMSNorm.forward,
    )


UPSTREAM_CENTERED_FORWARD, UPSTREAM_NORM_FORWARD = _upstream_forwards()


def _activations(rows: int = 8) -> torch.Tensor:
    return torch.randn((1, rows, 64), generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)


def _centered_norm() -> MuseGlimmerTextCenteredRMSNorm:
    norm = MuseGlimmerTextCenteredRMSNorm(64, eps=1e-6)
    with torch.no_grad():
        norm.weight.normal_(std=0.2, generator=torch.Generator().manual_seed(1))
    return norm.to(torch.bfloat16)


def _plain_norm(with_scale: bool) -> MuseGlimmerRMSNorm:
    norm = MuseGlimmerRMSNorm(64, eps=1e-5, with_scale=with_scale)
    if with_scale:
        with torch.no_grad():
            norm.weight.normal_(std=0.2, generator=torch.Generator().manual_seed(2))
    return norm.to(torch.bfloat16)


def _fused_call(fn, norm, x) -> list:
    """``[(input dtype, weight dtype)]`` of each fused call, with the fallback warning a mixed dtype would raise."""
    real = torch.nn.functional.rms_norm
    calls = []

    def spy(input, normalized_shape, weight=None, eps=None):
        calls.append((input.dtype, None if weight is None else weight.dtype))
        return real(input, normalized_shape, weight, eps)

    with mock.patch.object(torch.nn.functional, "rms_norm", spy), warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        out = fn(norm, x)
    assert not [w for w in recorded if _MIXED_DTYPE in str(w.message)]
    assert out.dtype == x.dtype
    return calls


def test_the_centered_norm_matches_upstream():
    norm, x = _centered_norm(), _activations()
    assert torch.equal(_centered_norm_forward(norm, x), UPSTREAM_CENTERED_FORWARD(norm, x))


def test_the_scaled_norm_matches_upstream():
    norm, x = _plain_norm(with_scale=True), _activations()
    assert torch.equal(_norm_forward(norm, x), UPSTREAM_NORM_FORWARD(norm, x))


def test_the_weightless_norm_matches_upstream():
    norm, x = _plain_norm(with_scale=False), _activations()
    assert torch.equal(_norm_forward(norm, x), UPSTREAM_NORM_FORWARD(norm, x))


def test_the_centered_norm_hands_the_kernel_fp32_tensors():
    assert _fused_call(_centered_norm_forward, _centered_norm(), _activations()) == [(torch.float32, torch.float32)]


def test_the_scaled_norm_hands_the_kernel_a_fp32_weight():
    calls = _fused_call(_norm_forward, _plain_norm(with_scale=True), _activations())
    assert calls == [(torch.float32, torch.float32)]


def test_a_weightless_norm_keeps_the_run_dtype():
    calls = _fused_call(_norm_forward, _plain_norm(with_scale=False), _activations())
    assert calls == [(torch.bfloat16, None)]


def test_the_run_dtype_flag_hands_the_kernel_the_activations_where_they_are(monkeypatch):
    """The weight in the run dtype is what lets the fused kernel read the activations without an fp32 copy."""
    monkeypatch.setenv(NORM_WEIGHT_RUN_DTYPE_ENV, "1")
    assert _fused_call(_centered_norm_forward, _centered_norm(), _activations()) == [(torch.bfloat16, torch.bfloat16)]


def test_the_run_dtype_flag_is_one_rounding_of_the_weight_off_upstream(monkeypatch):
    """Rounding ``1 + w`` to the run dtype moves an element by at most one ulp of the run dtype, and usually by none."""
    monkeypatch.setenv(NORM_WEIGHT_RUN_DTYPE_ENV, "1")
    norm, x = _centered_norm(), _activations()
    fused, upstream = _centered_norm_forward(norm, x), UPSTREAM_CENTERED_FORWARD(norm, x)
    assert fused.dtype is upstream.dtype
    torch.testing.assert_close(fused.float(), upstream.float(), rtol=torch.finfo(torch.bfloat16).eps, atol=0.0)
    assert (fused == upstream).float().mean() > 0.5


def test_the_run_dtype_weight_follows_an_in_place_update(monkeypatch):
    monkeypatch.setenv(NORM_WEIGHT_RUN_DTYPE_ENV, "1")
    norm, x = _centered_norm(), _activations()
    _centered_norm_forward(norm, x)
    with torch.no_grad():
        norm.weight.add_(0.5)
    stepped = _centered_norm_forward(norm, x)
    fresh = _centered_norm_forward(copy.deepcopy(norm), x)
    assert stepped.dtype is torch.bfloat16
    assert torch.equal(stepped, fresh)


def test_the_run_dtype_flag_leaves_fp32_activations_alone(monkeypatch):
    monkeypatch.setenv(NORM_WEIGHT_RUN_DTYPE_ENV, "1")
    norm = _centered_norm().to(torch.float32)
    x = _activations().to(torch.float32)
    assert _fused_call(_centered_norm_forward, norm, x) == [(torch.float32, torch.float32)]


def test_apply_installs_both_forwards_once(monkeypatch):
    monkeypatch.setattr(MuseGlimmerTextCenteredRMSNorm, "forward", UPSTREAM_CENTERED_FORWARD)
    monkeypatch.setattr(MuseGlimmerRMSNorm, "forward", UPSTREAM_NORM_FORWARD)
    apply_muse_glimmer_patches()
    assert MuseGlimmerTextCenteredRMSNorm.forward is _centered_norm_forward
    assert MuseGlimmerRMSNorm.forward is _norm_forward
    apply_muse_glimmer_patches()
    assert MuseGlimmerTextCenteredRMSNorm.forward is _centered_norm_forward


def test_a_decoder_layer_runs_every_norm_through_the_fused_kernel():
    config = MuseGlimmerTextConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types=["sliding_attention"],
    )
    layer = MuseGlimmerTextDecoderLayer(config, 0).to(torch.bfloat16)
    apply_muse_glimmer_patches()
    norms = [
        type(m).forward for m in layer.modules() if isinstance(m, (MuseGlimmerTextCenteredRMSNorm, MuseGlimmerRMSNorm))
    ]
    assert norms.count(_centered_norm_forward) == 4
    assert norms.count(_norm_forward) == 1
    with (
        mock.patch.object(torch.nn.functional, "rms_norm", wraps=torch.nn.functional.rms_norm) as fused,
        warnings.catch_warnings(record=True) as recorded,
    ):
        warnings.simplefilter("always")
        layer(_activations())
    # The layer's four centered norms, then the q/k norm on the query and on the key.
    assert fused.call_count == 6
    assert not [w for w in recorded if _MIXED_DTYPE in str(w.message)]


def test_a_tiny_model_trains_bit_identically_through_the_patch(monkeypatch):
    monkeypatch.setattr(MuseGlimmerTextCenteredRMSNorm, "forward", UPSTREAM_CENTERED_FORWARD)
    monkeypatch.setattr(MuseGlimmerRMSNorm, "forward", UPSTREAM_NORM_FORWARD)
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MUSE_GLIMMER_FAMILY).to(torch.bfloat16)
    ids = torch.randint(0, 100, (2, 24), generator=torch.Generator().manual_seed(3))

    def step():
        model.zero_grad(set_to_none=True)
        loss = model(ids, labels=ids).loss
        loss.backward()
        return loss.detach(), {
            name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None
        }

    upstream_loss, upstream_grads = step()
    apply_muse_glimmer_patches()
    patched_loss, patched_grads = step()
    assert torch.equal(patched_loss, upstream_loss)
    assert patched_grads.keys() == upstream_grads.keys()
    assert all(torch.equal(patched_grads[name], upstream_grads[name]) for name in upstream_grads)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
