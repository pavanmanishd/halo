#!/usr/bin/env python
"""Fused in-step gradient zeroing for ``AdamWBF16``: ``defer_zero_grad``, ``zero_grad_in_step``,
``consume_zeroed_grads``, skipped non-finite steps, ``zero_grad(set_to_none=False)`` elision and the
``HALO_ADAMW_FUSED_ZERO_GRAD`` kill switch."""

import pytest
import torch
import torch.nn as nn

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import AdamWBF16


class _CudaParameter(nn.Parameter):
    @property
    def is_cuda(self) -> bool:
        return True


def _pair() -> tuple[list[nn.Parameter], AdamWBF16]:
    torch.manual_seed(0)
    params = [
        nn.Parameter(torch.randn(64, dtype=torch.bfloat16)),
        nn.Parameter(torch.randn(32, dtype=torch.float32)),
    ]
    opt = AdamWBF16([(f"p{i}", p) for i, p in enumerate(params)], lr=1e-2)
    return params, opt


def test_defer_zero_grad_zeros_grads_in_step_and_matches_standard_step():
    params_plain, opt_plain = _pair()
    params_fused, opt_fused = _pair()
    grads = [torch.randn_like(p) for p in params_plain]
    for p, g in zip(params_plain, grads, strict=True):
        p.grad = g.clone()
    for p, g in zip(params_fused, grads, strict=True):
        p.grad = g.clone()

    opt_plain.step()
    opt_fused.defer_zero_grad()
    opt_fused.step()

    for a, b in zip(params_plain, params_fused, strict=True):
        assert torch.equal(a.detach(), b.detach())
    assert all(p.grad.abs().sum().item() == 0.0 for p in params_fused)
    # One-shot: a second step without defer_zero_grad leaves grads intact.
    for p, g in zip(params_fused, grads, strict=True):
        p.grad = g.clone()
    opt_fused.step()
    assert all(p.grad.abs().sum().item() > 0.0 for p in params_fused)


def test_consume_zeroed_grads_tracks_identity_version_and_single_use():
    params, opt = _pair()
    grads = [torch.randn_like(p) for p in params]
    for p, g in zip(params, grads, strict=True):
        p.grad = g

    opt.defer_zero_grad()
    opt.step()
    # set_to_none=True drops param.grad pointers but keeps the underlying zeroed buffers consumable.
    opt.zero_grad(set_to_none=True)
    assert all(p.grad is None for p in params)
    assert opt.consume_zeroed_grads(grads) is True
    assert opt.consume_zeroed_grads(grads) is False

    # Mutating a grad after step bumps its _version and invalidates the zeroed mark.
    for p, g in zip(params, grads, strict=True):
        g.fill_(1.0)
        p.grad = g
    opt.defer_zero_grad()
    opt.step()
    grads[0].add_(2.0)
    assert opt.consume_zeroed_grads(grads) is False


def test_zero_grad_set_to_none_false_skips_already_zeroed_grads(monkeypatch):
    params, opt = _pair()
    for p in params:
        p.grad = torch.randn_like(p)
    opt.defer_zero_grad()
    opt.step()

    zero_calls = []
    orig_zero = torch.Tensor.zero_

    def spy_zero(self):
        zero_calls.append(id(self))
        return orig_zero(self)

    monkeypatch.setattr(torch.Tensor, "zero_", spy_zero)
    opt.zero_grad(set_to_none=False)
    assert zero_calls == []

    # If a grad was mutated after step, zero_grad(set_to_none=False) zeroes it.
    params[0].grad.fill_(3.0)
    opt.zero_grad(set_to_none=False)
    assert id(params[0].grad) in zero_calls
    assert params[0].grad.abs().sum().item() == 0.0


def test_skipped_step_still_zeros_nonfinite_grads_without_moving_weights():
    params, opt = _pair()
    before = [p.detach().clone() for p in params]
    grads = [torch.full_like(p, float("nan")) for p in params]
    for p, g in zip(params, grads, strict=True):
        p.grad = g

    opt.skip_next_step_if(torch.tensor(True))
    opt.defer_zero_grad()
    opt.step()
    opt.settle_step(skipped=True)

    for w0, p in zip(before, params, strict=True):
        assert torch.equal(w0, p.detach())
    assert all(torch.isfinite(g).all() and g.abs().sum().item() == 0.0 for g in grads)
    assert opt.consume_zeroed_grads(grads) is True


def test_fused_cuda_launch_receives_zero_grad_flag_and_respects_kill_switch(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    adamw_bf16._tensors_per_launch.cache_clear()
    seen: list[bool] = []
    monkeypatch.setattr(
        adamw_bf16,
        "_launch_fused",
        lambda updates, index, hparams, nprog, scale, skip, table_size, *, zero_grad=False: seen.append(zero_grad),
    )
    try:
        p = _CudaParameter(torch.zeros(32, dtype=torch.bfloat16))
        opt = AdamWBF16([("w", p)], lr=1e-2)
        p.grad = torch.ones_like(p)
        opt.defer_zero_grad()
        opt.step()
        assert seen == [True]

        monkeypatch.setenv("HALO_ADAMW_FUSED_ZERO_GRAD", "0")
        opt.defer_zero_grad()
        opt.step()
        assert seen == [True, False]
        assert opt.consume_zeroed_grads([p.grad]) is False
    finally:
        adamw_bf16._tensors_per_launch.cache_clear()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
