#!/usr/bin/env python
"""CPU parity tests for fused QK-Norm+RoPE, fused residual+RMSNorm, and Qwen3 decoder patching."""

import copy

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, apply_rotary_pos_emb

from halo.kernels.fused_decoder import (
    apply_fused_decoder,
    fast_rms_norm,
    fused_add_rms_norm,
    fused_decoder_enabled,
    fused_qk_norm_rope,
)
from tests.common.length_deal import tiny_llama


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("shape", [(1, 19, 4, 2, 32), (2, 11, 8, 2, 64)], ids=["packed-19", "dense-2x11"])
def test_fused_qk_norm_rope_matches_qwen3_reference(dtype, shape):
    b, t, h_q, h_kv, d = shape
    torch.manual_seed(7)
    eps = 1e-6
    q = torch.randn(b, t, h_q, d, dtype=dtype, requires_grad=True)
    k = torch.randn(b, t, h_kv, d, dtype=dtype, requires_grad=True)
    q_norm = Qwen3RMSNorm(d, eps=eps).to(dtype)
    k_norm = Qwen3RMSNorm(d, eps=eps).to(dtype)
    with torch.no_grad():
        q_norm.weight.copy_(torch.randn(d, dtype=dtype))
        k_norm.weight.copy_(torch.randn(d, dtype=dtype))
    angles = torch.randn(b, t, d // 2)
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1).to(dtype)
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1).to(dtype)

    # Reference Qwen3 path
    q_ref_in = q.detach().clone().requires_grad_(True)
    k_ref_in = k.detach().clone().requires_grad_(True)
    q_ref_n = copy.deepcopy(q_norm)
    k_ref_n = copy.deepcopy(k_norm)
    q_ref, k_ref = apply_rotary_pos_emb(
        q_ref_n(q_ref_in).transpose(1, 2),
        k_ref_n(k_ref_in).transpose(1, 2),
        cos,
        sin,
    )
    q_ref = q_ref.transpose(1, 2)
    k_ref = k_ref.transpose(1, 2)

    q_got, k_got = fused_qk_norm_rope(q, k, q_norm.weight, k_norm.weight, cos, sin, eps)

    tol = {"rtol": 1e-5, "atol": 1e-6} if dtype is torch.float32 else {"rtol": 2e-2, "atol": 2e-2}
    torch.testing.assert_close(q_got, q_ref, **tol)
    torch.testing.assert_close(k_got, k_ref, **tol)

    gq = torch.randn_like(q_got)
    gk = torch.randn_like(k_got)
    (q_ref * gq).sum().add((k_ref * gk).sum()).backward()
    (q_got * gq).sum().add((k_got * gk).sum()).backward()

    torch.testing.assert_close(q.grad, q_ref_in.grad, **tol)
    torch.testing.assert_close(k.grad, k_ref_in.grad, **tol)
    # Weight grads sum over B*T*H terms (magnitude ~10-20, where 1 bf16 ULP is 0.125), so check scale-free L2 in bf16.
    if dtype is torch.float32:
        torch.testing.assert_close(q_norm.weight.grad, q_ref_n.weight.grad, **tol)
        torch.testing.assert_close(k_norm.weight.grad, k_ref_n.weight.grad, **tol)
    else:
        for got_w, ref_w in ((q_norm.weight.grad, q_ref_n.weight.grad), (k_norm.weight.grad, k_ref_n.weight.grad)):
            rel = (got_w.float() - ref_w.float()).norm() / ref_w.float().norm().clamp(min=1e-6)
            assert rel < 0.02, f"bf16 weight grad rel err {rel:.4f}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_fused_add_rms_norm_and_fast_rms_norm_match_reference(dtype):
    torch.manual_seed(13)
    eps = 1e-6
    res = torch.randn(2, 13, 64, dtype=dtype, requires_grad=True)
    delta = torch.randn(2, 13, 64, dtype=dtype, requires_grad=True)
    norm = Qwen3RMSNorm(64, eps=eps).to(dtype)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(64, dtype=dtype))

    res_ref = res.detach().clone().requires_grad_(True)
    delta_ref = delta.detach().clone().requires_grad_(True)
    norm_ref = copy.deepcopy(norm)
    added_ref = res_ref + delta_ref
    out_ref = norm_ref(added_ref)

    out_got, added_got = fused_add_rms_norm(res, delta, norm.weight, eps)
    tol = {"rtol": 1e-5, "atol": 1e-6} if dtype is torch.float32 else {"rtol": 2e-2, "atol": 2e-2}
    torch.testing.assert_close(out_got, out_ref, **tol)
    torch.testing.assert_close(added_got, added_ref, **tol)

    dy = torch.randn_like(out_got)
    da = torch.randn_like(added_got)
    ((out_ref * dy).sum() + (added_ref * da).sum()).backward()
    ((out_got * dy).sum() + (added_got * da).sum()).backward()

    torch.testing.assert_close(res.grad, res_ref.grad, **tol)
    torch.testing.assert_close(delta.grad, delta_ref.grad, **tol)
    torch.testing.assert_close(norm.weight.grad, norm_ref.weight.grad, **tol)

    # Also check fast_rms_norm directly.
    x_in = torch.randn(2, 13, 64, dtype=dtype, requires_grad=True)
    x_ref = x_in.detach().clone().requires_grad_(True)
    n2_ref = copy.deepcopy(norm)
    n2_ref.zero_grad()
    norm.zero_grad()
    y_ref = n2_ref(x_ref)
    y_got = fast_rms_norm(x_in, norm.weight, eps)
    torch.testing.assert_close(y_got, y_ref, **tol)
    (y_ref * dy).sum().backward()
    (y_got * dy).sum().backward()
    torch.testing.assert_close(x_in.grad, x_ref.grad, **tol)
    torch.testing.assert_close(norm.weight.grad, n2_ref.weight.grad, **tol)


def test_apply_fused_decoder_matches_full_qwen3_forward_and_backward():
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    ref_model = Qwen3ForCausalLM(cfg)
    fused_model = copy.deepcopy(ref_model)

    assert apply_fused_decoder(fused_model) == 2
    assert apply_fused_decoder(fused_model) == 0  # idempotent
    assert apply_fused_decoder(tiny_llama(64, seed=0)) == 0  # non-Qwen3 skipped

    ids = torch.randint(0, 64, (2, 15))
    ref_logits = ref_model(input_ids=ids, use_cache=False).logits
    fused_logits = fused_model(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(fused_logits, ref_logits, rtol=1e-5, atol=1e-5)

    grad_out = torch.randn_like(ref_logits)
    (ref_logits * grad_out).sum().backward()
    (fused_logits * grad_out).sum().backward()
    for (name, p_ref), (_, p_fused) in zip(ref_model.named_parameters(), fused_model.named_parameters(), strict=True):
        torch.testing.assert_close(p_fused.grad, p_ref.grad, rtol=1e-4, atol=1e-5, msg=name)


def test_fused_decoder_env_switch(monkeypatch):
    assert fused_decoder_enabled() is True
    monkeypatch.setenv("HALO_FUSED_DECODER", "0")
    assert fused_decoder_enabled() is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
