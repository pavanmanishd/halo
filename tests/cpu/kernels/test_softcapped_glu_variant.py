#!/usr/bin/env python
"""Inkling 2's softcapped SwiGLU combine: its eager reference held to the release's activation module, the combine the
two entry points hand the kernel, and the kernel's formula written out in fp64 against that module's autograd. The
Triton body is `tests/gpu/kernels/test_fused_glu.py`'s."""

from __future__ import annotations

import pytest
import torch
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2SoftcappedSwiGLU
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcappedSwiGLU

from halo.kernels import fused_glu
from halo.kernels.fused_glu import GluCombine, softcapped_silu_mul_eager
from halo.models.families.inkling2 import resolve_inkling2_glu_combine
from tests.common.fake_cuda import CudaLike

GATE_SOFT_CAP, UP_SOFT_CAP = 4.0, 25.0
# The release's pair, and one that saturates inside the grid: a kernel reading its own defaults fails the second.
CAPS = ((GATE_SOFT_CAP, UP_SOFT_CAP), (0.5, 0.3))

_ACTIVATIONS = (
    pytest.param(Inkling2SoftcappedSwiGLU, Inkling2TextConfig, id="inkling2"),
    pytest.param(Inkling2LoopSoftcappedSwiGLU, Inkling2LoopTextConfig, id="inkling2-loop"),
)


def _activation(module_cls, config_cls, gate_softcap, up_softcap):
    return module_cls(config_cls(mlp_gate_softcap=gate_softcap, mlp_up_softcap=up_softcap))


def _grid(gate_softcap: float, up_softcap: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Through zero, both signs, and past both caps."""
    values = torch.tensor(
        [
            -64.0,
            -up_softcap,
            -gate_softcap,
            -1.0,
            -1e-3,
            0.0,
            1e-3,
            1.0,
            gate_softcap,
            up_softcap,
            64.0,
        ],
        dtype=torch.float32,
    )
    return values.repeat_interleave(values.numel()).view(-1, 1), values.repeat(values.numel()).view(-1, 1)


def _reference(gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float) -> torch.Tensor:
    """The release's expression at whatever dtype the caller holds, without the production reference's fp32 cast, so the
    fp64 oracle can check the formula itself."""
    return (
        (torch.tanh(gate / gate_softcap) * gate_softcap)
        * torch.sigmoid(gate)
        * (torch.tanh(up / up_softcap) * up_softcap)
    )


def _kernel_math(
    gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deliberately not written in terms of the eager reference, which is the contract it is checked against."""
    gate, up, dout = gate.double(), up.double(), dout.double()
    gate_tanh = torch.tanh(gate / gate_softcap)
    up_tanh = torch.tanh(up / up_softcap)
    gate_g, up_g, s = gate_tanh * gate_softcap, up_tanh * up_softcap, torch.sigmoid(gate)
    out = gate_g * s * up_g
    dgate = dout * up_g * ((1.0 - gate_tanh * gate_tanh) * s + gate_g * s * (1.0 - s))
    dup = dout * gate_g * s * (1.0 - up_tanh * up_tanh)
    return out, dgate, dup


class _RecordedKernel:
    """One call proves both the plumbing and which combine reached it."""

    def __init__(self):
        self.calls: list[GluCombine] = []

    def apply(self, gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        self.calls.append(combine)
        plain = (gate.as_subclass(torch.Tensor), up.as_subclass(torch.Tensor))
        return softcapped_silu_mul_eager(*plain, combine.gate_softcap, combine.up_softcap)


class _RecordedPackedKernel(_RecordedKernel):
    """The same record, over a ``[gate | up]`` input."""

    def apply(self, gate_up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        gate, up = gate_up.as_subclass(torch.Tensor).chunk(2, dim=-1)
        # The kernel reads the strided halves and computes the same values; CPU ``sigmoid`` reads a strided view through
        # a scalar loop one ULP off the vectorized one the separate tensors take.
        return super().apply(gate.contiguous(), up.contiguous(), combine)


@pytest.mark.parametrize("caps", CAPS)
@pytest.mark.parametrize("module_cls, config_cls", _ACTIVATIONS)
def test_the_eager_reference_is_the_release_activation(module_cls, config_cls, caps):
    """Bit for bit: the GPU test holds the kernel to this function, so a rounded or re-ordered copy here would move the
    contract instead of narrowing the error."""
    gate, up = _grid(*caps)
    module = _activation(module_cls, config_cls, *caps)
    torch.testing.assert_close(softcapped_silu_mul_eager(gate, up, *caps), module(gate, up), rtol=0, atol=0)


@pytest.mark.parametrize("caps", CAPS)
def test_the_combine_hands_the_kernel_its_activation_and_caps(caps, monkeypatch):
    """A combine that dropped a cap still returns a plausible tensor; only this tuple says what it launched."""
    recorder = _RecordedKernel()
    monkeypatch.setattr(fused_glu, "_FusedGLU", recorder)
    gate, up = _grid(*caps)
    combine = GluCombine.softcapped_silu(*caps)
    fused = combine(gate.as_subclass(CudaLike), up.as_subclass(CudaLike))
    assert recorder.calls == [combine]
    assert combine.activation == fused_glu._SOFTCAPPED_SILU
    torch.testing.assert_close(fused, softcapped_silu_mul_eager(gate, up, *caps), rtol=0, atol=0)


@pytest.mark.parametrize("caps", CAPS)
def test_the_packed_form_hands_the_kernel_the_same_combine(caps, monkeypatch):
    """The EP layer's fused-``gate_up`` path must run the softcapped combine, not the plain SiLU one behind it."""
    separate, packed = _RecordedKernel(), _RecordedPackedKernel()
    monkeypatch.setattr(fused_glu, "_FusedGLU", separate)
    monkeypatch.setattr(fused_glu, "_FusedPackedGLU", packed)
    gate, up = _grid(*caps)
    combine = GluCombine.softcapped_silu(*caps)
    expected = combine(gate.as_subclass(CudaLike), up.as_subclass(CudaLike))
    got = combine.packed(torch.cat([gate, up], dim=-1).as_subclass(CudaLike))
    assert packed.calls == separate.calls and len(separate.calls) == 1
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


@pytest.mark.parametrize("caps", CAPS)
def test_the_kernel_formula_reproduces_the_reference_and_its_gradients(caps):
    gate, up = _grid(*caps)
    dout = torch.linspace(-1.0, 1.0, gate.numel(), dtype=torch.float64).view_as(gate)
    out, dgate, dup = _kernel_math(gate, up, *caps, dout)
    eager_gate, eager_up = gate.clone().double().requires_grad_(True), up.clone().double().requires_grad_(True)
    eager_out = _reference(eager_gate, eager_up, *caps)
    (eager_out * dout).sum().backward()
    torch.testing.assert_close(out, eager_out.detach(), rtol=0, atol=1e-12)
    torch.testing.assert_close(dgate, eager_gate.grad, rtol=0, atol=1e-12)
    torch.testing.assert_close(dup, eager_up.grad, rtol=0, atol=1e-12)


@pytest.mark.parametrize("caps", CAPS)
def test_the_output_stays_inside_both_caps_and_its_gradients_finite(caps):
    """``1 - tanh²`` is the whole derivative: past a cap it must reach zero rather than cancel into a NaN."""
    gate_softcap, up_softcap = caps
    gate = torch.tensor([-1e4, -1.0, 0.0, 1.0, 1e4], dtype=torch.float64).repeat_interleave(5).view(-1, 1)
    up = gate.flip(0)
    out, dgate, dup = _kernel_math(gate, up, gate_softcap, up_softcap, torch.ones_like(gate))
    assert torch.isfinite(torch.cat([out, dgate, dup])).all()
    assert out.abs().max() <= gate_softcap * up_softcap
    saturated = gate.abs() > 1000
    assert (dgate[saturated] == 0).all()


@pytest.mark.parametrize("caps", CAPS)
@pytest.mark.parametrize("module_cls, config_cls", _ACTIVATIONS)
def test_the_resolver_reads_the_caps_off_the_activation(module_cls, config_cls, caps):
    activation = _activation(module_cls, config_cls, *caps)
    assert resolve_inkling2_glu_combine(activation) == GluCombine.softcapped_silu(*caps)


def test_the_resolver_refuses_an_activation_without_bounds():
    with pytest.raises(TypeError, match="gate_softcap"):
        resolve_inkling2_glu_combine(torch.nn.SiLU())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
