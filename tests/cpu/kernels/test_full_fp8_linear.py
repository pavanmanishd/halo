#!/usr/bin/env python
"""Full-parameter row-wise FP8 linear training (``halo/kernels/lowp/full_fp8_linear.py``): forward, ``dx``, ``dW``
and ``dbias`` parity against bf16 ``F.linear``, non-16-aligned ``M`` zero-padding, per-step weight-version cache
invalidation and CUDA-graph bypass, and projection filtering in ``apply_full_fp8_linear``."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.direct_grad_linear import direct_grad_linear_writes
from halo.kernels.lowp import full_fp8_linear as fp8_mod
from halo.kernels.lowp.full_fp8_linear import (
    FULL_FP8_PROJECTIONS,
    FullFP8Linear,
    FusedFP8MultiLinear,
    apply_full_fp8_linear,
    clear_fp8_weight_caches,
    fp8_weight_cache_disabled,
    full_fp8_fast_accum_flags,
    full_fp8_linear,
    rowwise_quant_e4m3,
    transpose_rowwise_quant_e4m3,
)
from halo.optimizers.adamw_bf16 import AdamWBF16


@pytest.fixture(autouse=True)
def _reset_caches():
    clear_fp8_weight_caches()
    yield
    clear_fp8_weight_caches()


def _rel_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    return (got.float() - ref.float()).norm().item() / ref.float().norm().clamp(min=1e-12).item()


@pytest.mark.parametrize("m", [32, 37, 19], ids=["aligned", "unaligned_37", "unaligned_19"])
@pytest.mark.parametrize("with_bias", [False, True], ids=["no_bias", "bias"])
def test_full_fp8_linear_matches_bf16_forward_dx_dw_and_bias(m, with_bias):
    """Forward, dx, dW and dbias match bf16 F.linear within e4m3 quantization error, including non-16-aligned M."""
    gen = torch.Generator().manual_seed(7)
    k, n = 64, 48
    x_ref = (torch.randn(2, m, k, generator=gen) * 0.5).bfloat16().requires_grad_(True)
    w_ref = (torch.randn(n, k, generator=gen) * 0.2).bfloat16().requires_grad_(True)
    b_ref = (torch.randn(n, generator=gen) * 0.1).bfloat16().requires_grad_(True) if with_bias else None

    x_fp8 = x_ref.detach().clone().requires_grad_(True)
    w_fp8 = w_ref.detach().clone().requires_grad_(True)
    b_fp8 = b_ref.detach().clone().requires_grad_(True) if with_bias else None
    upstream = torch.randn(2, m, n, generator=gen).bfloat16()

    y_ref = F.linear(x_ref, w_ref, b_ref)
    y_ref.backward(upstream)

    y_fp8 = full_fp8_linear(x_fp8, w_fp8, b_fp8, min_tokens=1)
    y_fp8.backward(upstream)

    assert y_fp8.shape == y_ref.shape and y_fp8.dtype == torch.bfloat16
    assert _rel_error(y_fp8, y_ref) < 0.05
    assert _rel_error(x_fp8.grad, x_ref.grad) < 0.05
    assert _rel_error(w_fp8.grad, w_ref.grad) < 0.05
    if with_bias:
        torch.testing.assert_close(b_fp8.grad, b_ref.grad, rtol=1e-2, atol=1e-3)


def test_padding_non16_m_zero_rows_and_cols_contribute_nothing():
    """Zero-padded rows/cols in rowwise and transpose-rowwise quantization leave matmul sums exact."""
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(19, 32, generator=gen).bfloat16()
    xq, sx = rowwise_quant_e4m3(x, pad_rows=True)
    assert xq.shape == (32, 32) and sx.shape == (32, 1)
    assert (xq[19:].float() == 0).all()
    assert (sx[19:] == 1.0).all()

    xtq, sxt = transpose_rowwise_quant_e4m3(x, pad_cols=True)
    assert xtq.shape == (32, 32) and sxt.shape == (32, 1)
    assert (xtq[:, 19:].float() == 0).all()


def test_zero_rows_and_nan_propagate_cleanly():
    x = torch.zeros(16, 32, dtype=torch.bfloat16)
    xq, sx = rowwise_quant_e4m3(x)
    assert torch.isfinite(sx).all() and (xq.float() == 0).all()

    x_nan = torch.ones(16, 32, dtype=torch.bfloat16)
    x_nan[3, 5] = float("nan")
    xq_nan, _ = rowwise_quant_e4m3(x_nan)
    assert torch.isnan(xq_nan.float()[3, 5])


def test_weight_cache_hits_within_step_invalidates_after_optimizer_step_and_bypasses_capture(monkeypatch):
    calls = {"row": 0, "col": 0}
    orig_row = fp8_mod.rowwise_quant_e4m3
    orig_col = fp8_mod.transpose_rowwise_quant_e4m3

    def spy_row(t, *, pad_rows=False):
        if t is w:
            calls["row"] += 1
        return orig_row(t, pad_rows=pad_rows)

    def spy_col(t, *, pad_cols=False):
        if t is w:
            calls["col"] += 1
        return orig_col(t, pad_cols=pad_cols)

    monkeypatch.setattr(fp8_mod, "rowwise_quant_e4m3", spy_row)
    monkeypatch.setattr(fp8_mod, "transpose_rowwise_quant_e4m3", spy_col)

    w = nn.Parameter(torch.randn(32, 32, dtype=torch.bfloat16))
    opt = AdamWBF16([("w", w)], lr=1e-2)
    x = torch.randn(32, 32, dtype=torch.bfloat16, requires_grad=True)

    # First fwd + bwd populates both caches; second fwd + bwd at the same _version hits both.
    full_fp8_linear(x, w, min_tokens=1).sum().backward()
    full_fp8_linear(x, w, min_tokens=1).sum().backward()
    assert calls == {"row": 1, "col": 1}

    # Optimizer step moves weight and bumps _version -> both caches invalidate.
    opt.step()
    opt.zero_grad()
    full_fp8_linear(x, w, min_tokens=1).sum().backward()
    assert calls == {"row": 2, "col": 2}

    # Inside CUDA graph capture, weight quantization must NEVER read the Python version cache.
    monkeypatch.setattr(fp8_mod, "_is_stream_capturing", lambda: True)
    full_fp8_linear(x, w, min_tokens=1).sum().backward()
    assert calls == {"row": 3, "col": 3}


def test_min_tokens_threshold_falls_back_to_bf16_linear(monkeypatch):
    monkeypatch.setattr(
        fp8_mod._FullFP8LinearFunction,
        "apply",
        staticmethod(lambda *args: (_ for _ in ()).throw(AssertionError("should not run FP8 below threshold"))),
    )
    x = torch.randn(8, 32, dtype=torch.bfloat16)
    w = torch.randn(32, 32, dtype=torch.bfloat16)
    out = full_fp8_linear(x, w, min_tokens=16)
    torch.testing.assert_close(out, F.linear(x, w))


def test_apply_full_fp8_linear_converts_only_eligible_decoder_projections():
    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            for name in FULL_FP8_PROJECTIONS:
                setattr(self, name, nn.Linear(512, 512, bias=False, dtype=torch.bfloat16))
            self.small_proj = nn.Linear(256, 512, bias=False, dtype=torch.bfloat16)
            self.q_proj_small = nn.Linear(256, 512, bias=False, dtype=torch.bfloat16)
            self.router = nn.Linear(512, 512, bias=False, dtype=torch.bfloat16)

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = nn.Module()
            self.decoder.embed_tokens = nn.Embedding(1024, 512, dtype=torch.bfloat16)
            self.decoder.layer = _Block()
            # Frozen projection and unaligned projection must be skipped.
            self.decoder.frozen = nn.Module()
            self.decoder.frozen.q_proj = nn.Linear(512, 512, bias=False, dtype=torch.bfloat16)
            self.decoder.frozen.q_proj.weight.requires_grad_(False)
            self.decoder.unaligned = nn.Module()
            self.decoder.unaligned.up_proj = nn.Linear(520, 512, bias=False, dtype=torch.bfloat16)
            self.lm_head = nn.Linear(512, 1024, bias=False, dtype=torch.bfloat16)
            self.vision = nn.Module()
            self.vision.q_proj = nn.Linear(512, 512, bias=False, dtype=torch.bfloat16)

        def get_decoder(self):
            return self.decoder

    model = _Model()
    converted = apply_full_fp8_linear(model, min_tokens=16)
    assert converted == len(FULL_FP8_PROJECTIONS)
    for name in FULL_FP8_PROJECTIONS:
        assert isinstance(getattr(model.decoder.layer, name), FullFP8Linear)
    assert type(model.decoder.layer.router) is nn.Linear
    assert type(model.decoder.frozen.q_proj) is nn.Linear
    assert type(model.decoder.unaligned.up_proj) is nn.Linear
    assert type(model.lm_head) is nn.Linear
    assert type(model.vision.q_proj) is nn.Linear
    # State dict stays identical to plain nn.Linear.
    assert "decoder.layer.q_proj.weight" in model.state_dict()


@pytest.mark.parametrize("m", [32, 37], ids=["aligned", "unaligned"])
def test_fused_fp8_multi_linear_matches_bf16_and_supports_direct_grad_overwrite(m):
    gen = torch.Generator().manual_seed(29)
    k = 64
    sizes = (64, 32, 32)
    ref_linears = [nn.Linear(k, n, bias=False, dtype=torch.bfloat16) for n in sizes]
    for lin in ref_linears:
        with torch.no_grad():
            lin.weight.copy_((torch.randn(lin.weight.shape, generator=gen) * 0.2).bfloat16())

    fp8_projs = [
        FullFP8Linear.from_linear(
            nn.Linear(k, n, bias=False, dtype=torch.bfloat16),
            min_tokens=16,
        )
        for n in sizes
    ]
    for fp8_p, ref_p in zip(fp8_projs, ref_linears, strict=True):
        with torch.no_grad():
            fp8_p.weight.copy_(ref_p.weight)
    fused = FusedFP8MultiLinear(fp8_projs)

    x_ref = (torch.randn(1, m, k, generator=gen) * 0.5).bfloat16().requires_grad_(True)
    x_fp8 = x_ref.detach().clone().requires_grad_(True)
    ys_ref = [lin(x_ref) for lin in ref_linears]
    dys = [torch.randn_like(y) for y in ys_ref]
    sum((y * dy).sum() for y, dy in zip(ys_ref, dys, strict=True)).backward()

    # Bind stale direct grad buffers and verify overwrite + call counts.
    grad_bufs = {p: torch.full_like(p.weight, 42.0) for p in fp8_projs}
    counts: dict[nn.Module, int] = {}
    with direct_grad_linear_writes(grad_bufs, call_counts=counts):
        ys_fp8 = fused(x_fp8)
        sum((y * dy).sum() for y, dy in zip(ys_fp8, dys, strict=True)).backward()

    assert counts == dict.fromkeys(fp8_projs, 1)
    for y_got, y_want in zip(ys_fp8, ys_ref, strict=True):
        assert _rel_error(y_got, y_want) < 0.05
    assert _rel_error(x_fp8.grad, x_ref.grad) < 0.06
    for fp8_p, ref_p in zip(fp8_projs, ref_linears, strict=True):
        assert _rel_error(grad_bufs[fp8_p], ref_p.weight.grad) < 0.06


def test_fp8_weight_cache_disabled_and_fast_accum_env(monkeypatch):
    lin = FullFP8Linear.from_linear(nn.Linear(64, 48, bias=False, dtype=torch.bfloat16), min_tokens=16)
    x = torch.randn(1, 32, 64, dtype=torch.bfloat16)
    with fp8_weight_cache_disabled(lin):
        _ = lin(x)
        assert lin.cache._fwd is None

    assert full_fp8_fast_accum_flags() == (True, True, False)
    monkeypatch.setenv("HALO_FULL_FP8_FAST_ACCUM", "all")
    assert full_fp8_fast_accum_flags() == (True, True, True)
    monkeypatch.setenv("HALO_FULL_FP8_FAST_ACCUM", "none")
    assert full_fp8_fast_accum_flags() == (False, False, False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
