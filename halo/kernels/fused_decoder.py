"""Fused Triton decoder kernels for Qwen3-style transformers (Hopper SM90 + Blackwell SM100/SM120): 2-D fused
QK-Norm + RoPE, fused residual add + RMSNorm, and fast 2-D-tiled RMSNorm with deterministic atomic-free backward."""

from __future__ import annotations

import sys
import types

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor, nn

from halo.env import env_flag
from halo.kernels.lowp.full_fp8_linear import FullFP8Linear, FusedFP8MultiLinear

_QK_BLOCK_T = 16
_QK_BWD_MAX_PARTS = 16
_RMS_BWD_MAX_PROGS = 128
_MAX_HEAD_DIM = 256
_MAX_HIDDEN_DIM = 8192


def fused_decoder_enabled() -> bool:
    return env_flag("HALO_FUSED_DECODER", True)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@triton.jit
def _qk_norm_rope_fwd_kernel(
    q_ptr,
    k_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    rq_ptr,
    rk_ptr,
    N,
    H_q,
    H_kv,
    eps,
    BLOCK_T: tl.constexpr,
    HALF_D: tl.constexpr,
):
    """Fused RMSNorm + RoPE forward for both Q (``pid_h < H_q``) and K (``pid_h >= H_q``) in one 2-D grid."""
    D: tl.constexpr = HALF_D * 2
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    is_q = pid_h < H_q
    h = tl.where(is_q, pid_h, pid_h - H_q)

    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    t_mask = t < N
    d0 = tl.arange(0, HALF_D).to(tl.int64)
    d1 = d0 + HALF_D

    if is_q:
        in_base = q_ptr + (t[:, None] * H_q + h) * D
        out_base = q_out_ptr + (t[:, None] * H_q + h) * D
        rstd_base = rq_ptr + t * H_q + h
        w0 = tl.load(qw_ptr + d0).to(tl.float32)
        w1 = tl.load(qw_ptr + d1).to(tl.float32)
    else:
        in_base = k_ptr + (t[:, None] * H_kv + h) * D
        out_base = k_out_ptr + (t[:, None] * H_kv + h) * D
        rstd_base = rk_ptr + t * H_kv + h
        w0 = tl.load(kw_ptr + d0).to(tl.float32)
        w1 = tl.load(kw_ptr + d1).to(tl.float32)

    x0 = tl.load(in_base + d0[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
    x1 = tl.load(in_base + d1[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
    var = (tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)) * (1.0 / D)
    rstd = tl.math.rsqrt(var + eps)
    tl.store(rstd_base, rstd, mask=t_mask)

    n0 = x0 * rstd[:, None] * w0[None, :]
    n1 = x1 * rstd[:, None] * w1[None, :]

    cos_base = cos_ptr + t[:, None] * D
    sin_base = sin_ptr + t[:, None] * D
    c0 = tl.load(cos_base + d0[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
    c1 = tl.load(cos_base + d1[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
    s0 = tl.load(sin_base + d0[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
    s1 = tl.load(sin_base + d1[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)

    y0 = n0 * c0 - n1 * s0
    y1 = n1 * c1 + n0 * s1
    tl.store(out_base + d0[None, :], y0.to(q_out_ptr.dtype.element_ty), mask=t_mask[:, None])
    tl.store(out_base + d1[None, :], y1.to(q_out_ptr.dtype.element_ty), mask=t_mask[:, None])


@triton.jit
def _qk_norm_rope_bwd_kernel(
    dq_out_ptr,
    dk_out_ptr,
    q_ptr,
    k_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    rq_ptr,
    rk_ptr,
    dq_ptr,
    dk_ptr,
    partial_dqw_ptr,
    partial_dkw_ptr,
    N,
    H_q,
    H_kv,
    num_t_parts,
    BLOCK_T: tl.constexpr,
    HALF_D: tl.constexpr,
):
    """Fused inverse-RoPE + RMSNorm backward for Q and K with atomic-free partial weight gradients."""
    D: tl.constexpr = HALF_D * 2
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    is_q = pid_h < H_q
    h = tl.where(is_q, pid_h, pid_h - H_q)

    d0 = tl.arange(0, HALF_D).to(tl.int64)
    d1 = d0 + HALF_D
    if is_q:
        w0 = tl.load(qw_ptr + d0).to(tl.float32)
        w1 = tl.load(qw_ptr + d1).to(tl.float32)
    else:
        w0 = tl.load(kw_ptr + d0).to(tl.float32)
        w1 = tl.load(kw_ptr + d1).to(tl.float32)

    dw0 = tl.zeros((HALF_D,), dtype=tl.float32)
    dw1 = tl.zeros((HALF_D,), dtype=tl.float32)
    t_step = num_t_parts * BLOCK_T
    t_offsets = tl.arange(0, BLOCK_T).to(tl.int64)

    for t0 in range(pid_t * BLOCK_T, N, t_step):
        t = t0 + t_offsets
        t_mask = t < N
        if is_q:
            row_off = (t[:, None] * H_q + h) * D
            x_base = q_ptr + row_off
            dy_base = dq_out_ptr + row_off
            dx_base = dq_ptr + row_off
            rstd = tl.load(rq_ptr + t * H_q + h, mask=t_mask, other=0.0)
        else:
            row_off = (t[:, None] * H_kv + h) * D
            x_base = k_ptr + row_off
            dy_base = dk_out_ptr + row_off
            dx_base = dk_ptr + row_off
            rstd = tl.load(rk_ptr + t * H_kv + h, mask=t_mask, other=0.0)

        x0 = tl.load(x_base + d0[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
        x1 = tl.load(x_base + d1[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
        dy0 = tl.load(dy_base + d0[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
        dy1 = tl.load(dy_base + d1[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)

        cos_base = cos_ptr + t[:, None] * D
        sin_base = sin_ptr + t[:, None] * D
        c0 = tl.load(cos_base + d0[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
        c1 = tl.load(cos_base + d1[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
        s0 = tl.load(sin_base + d0[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
        s1 = tl.load(sin_base + d1[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)

        dn0 = dy0 * c0 + dy1 * s1
        dn1 = dy1 * c1 - dy0 * s0

        rstd_col = rstd[:, None]
        dw0 += tl.sum(dn0 * x0 * rstd_col, axis=0)
        dw1 += tl.sum(dn1 * x1 * rstd_col, axis=0)

        m0 = dn0 * w0[None, :]
        m1 = dn1 * w1[None, :]
        dot = (tl.sum(m0 * x0, axis=1) + tl.sum(m1 * x1, axis=1)) * (1.0 / D)
        scale = (rstd * rstd * dot)[:, None]
        dx0 = rstd_col * (m0 - x0 * scale)
        dx1 = rstd_col * (m1 - x1 * scale)

        tl.store(dx_base + d0[None, :], dx0.to(dq_ptr.dtype.element_ty), mask=t_mask[:, None])
        tl.store(dx_base + d1[None, :], dx1.to(dq_ptr.dtype.element_ty), mask=t_mask[:, None])

    if is_q:
        p_base = partial_dqw_ptr + (pid_t * H_q + h) * D
        tl.store(p_base + d0, dw0)
        tl.store(p_base + d1, dw1)
    else:
        p_base = partial_dkw_ptr + (pid_t * H_kv + h) * D
        tl.store(p_base + d0, dw0)
        tl.store(p_base + d1, dw1)


@triton.jit
def _rms_norm_fwd_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    added_ptr,
    rstd_ptr,
    D,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Single-pass RMSNorm (optionally fused with ``added = res + x``) forward."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = cols < D
    off = row * D + cols

    if HAS_RESIDUAL:
        res = tl.load(res_ptr + off, mask=mask, other=0.0).to(tl.float32)
        delta = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        added = (res + delta).to(out_ptr.dtype.element_ty)
        tl.store(added_ptr + off, added, mask=mask)
        x = added.to(tl.float32)
    else:
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)

    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) * (1.0 / D)
    rstd = tl.math.rsqrt(var + eps)
    tl.store(rstd_ptr + row, rstd)
    y = (x * rstd * w).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + off, y, mask=mask)


@triton.jit
def _rms_norm_bwd_kernel(
    x_ptr,
    dy_ptr,
    dres_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dw_ptr,
    M,
    D,
    num_progs,
    HAS_RES_GRAD: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Tiled RMSNorm backward with optional fused residual-branch gradient add and atomic-free ``dW`` partials."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = cols < D
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for row in range(pid, M, num_progs):
        off = row * D + cols
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + off, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        dw_acc += dy * (x * rstd)
        m = dy * w
        dot = tl.sum(m * x, axis=0) * (1.0 / D)
        dx = rstd * (m - x * (rstd * rstd * dot))
        if HAS_RES_GRAD:
            dx = dx + tl.load(dres_ptr + off, mask=mask, other=0.0).to(tl.float32)
        tl.store(dx_ptr + off, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    tl.store(partial_dw_ptr + pid * D + cols, dw_acc, mask=mask)


def _qk_norm_rope_eager(
    q: Tensor, k: Tensor, q_weight: Tensor, k_weight: Tensor, cos: Tensor, sin: Tensor, eps: float
) -> tuple[Tensor, Tensor]:
    """Reference eager QK-Norm + RoPE matching ``_FusedQKNormRoPEFn`` on CPU."""
    half = q.size(-1) // 2
    qf = q.float()
    kf = k.float()
    qn = qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + eps) * q_weight.float()
    kn = kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + eps) * k_weight.float()
    c = cos.unsqueeze(2).float()
    s = sin.unsqueeze(2).float()
    q0, q1 = qn[..., :half], qn[..., half:]
    k0, k1 = kn[..., :half], kn[..., half:]
    c0, c1 = c[..., :half], c[..., half:]
    s0, s1 = s[..., :half], s[..., half:]
    q_out = torch.cat([q0 * c0 - q1 * s0, q1 * c1 + q0 * s1], dim=-1).to(q.dtype)
    k_out = torch.cat([k0 * c0 - k1 * s0, k1 * c1 + k0 * s1], dim=-1).to(k.dtype)
    return q_out, k_out


class _FusedQKNormRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, q: Tensor, k: Tensor, q_weight: Tensor, k_weight: Tensor, cos: Tensor, sin: Tensor, eps: float
    ) -> tuple[Tensor, Tensor]:
        b, t, h_q, d = q.shape
        h_kv = k.size(2)
        n = b * t
        q_c = q.contiguous().view(n, h_q, d)
        k_c = k.contiguous().view(n, h_kv, d)
        cos_c = cos.expand(b, t, d).contiguous().view(n, d)
        sin_c = sin.expand(b, t, d).contiguous().view(n, d)

        q_out = torch.empty_like(q_c)
        k_out = torch.empty_like(k_c)
        rq = torch.empty((n, h_q), device=q.device, dtype=torch.float32)
        rk = torch.empty((n, h_kv), device=k.device, dtype=torch.float32)

        _qk_norm_rope_fwd_kernel[(triton.cdiv(n, _QK_BLOCK_T), h_q + h_kv)](
            q_c,
            k_c,
            q_weight,
            k_weight,
            cos_c,
            sin_c,
            q_out,
            k_out,
            rq,
            rk,
            n,
            h_q,
            h_kv,
            eps,
            BLOCK_T=_QK_BLOCK_T,
            HALF_D=d // 2,
            num_warps=4,
        )
        ctx.save_for_backward(q_c, k_c, q_weight, k_weight, cos_c, sin_c, rq, rk)
        ctx.shapes = (b, t, h_q, h_kv, d)
        return q_out.view(b, t, h_q, d), k_out.view(b, t, h_kv, d)

    @staticmethod
    def backward(ctx, dq_out: Tensor, dk_out: Tensor):
        q_c, k_c, q_weight, k_weight, cos_c, sin_c, rq, rk = ctx.saved_tensors
        b, t, h_q, h_kv, d = ctx.shapes
        n = b * t
        dq_out_c = dq_out.contiguous().view(n, h_q, d)
        dk_out_c = dk_out.contiguous().view(n, h_kv, d)
        dq = torch.empty_like(q_c)
        dk = torch.empty_like(k_c)
        num_t_parts = min(triton.cdiv(n, _QK_BLOCK_T), _QK_BWD_MAX_PARTS)
        partial_dqw = torch.empty((num_t_parts * h_q, d), device=q_c.device, dtype=torch.float32)
        partial_dkw = torch.empty((num_t_parts * h_kv, d), device=k_c.device, dtype=torch.float32)

        _qk_norm_rope_bwd_kernel[(num_t_parts, h_q + h_kv)](
            dq_out_c,
            dk_out_c,
            q_c,
            k_c,
            q_weight,
            k_weight,
            cos_c,
            sin_c,
            rq,
            rk,
            dq,
            dk,
            partial_dqw,
            partial_dkw,
            n,
            h_q,
            h_kv,
            num_t_parts,
            BLOCK_T=_QK_BLOCK_T,
            HALF_D=d // 2,
            num_warps=4,
        )
        dq_w = partial_dqw.sum(dim=0).to(q_weight.dtype) if ctx.needs_input_grad[2] else None
        dk_w = partial_dkw.sum(dim=0).to(k_weight.dtype) if ctx.needs_input_grad[3] else None
        return dq.view(b, t, h_q, d), dk.view(b, t, h_kv, d), dq_w, dk_w, None, None, None


def fused_qk_norm_rope(
    q: Tensor, k: Tensor, q_weight: Tensor, k_weight: Tensor, cos: Tensor, sin: Tensor, eps: float
) -> tuple[Tensor, Tensor]:
    """Fused QK-Norm + RoPE on ``[B, T, H, D]`` Q/K tensors; dispatches to Triton on CUDA for power-of-two
    ``D <= 256`` and exact fp32 reference on CPU."""
    d = q.size(-1)
    if q.is_cuda and q.dtype == k.dtype and _is_power_of_two(d) and 2 <= d <= _MAX_HEAD_DIM:
        return _FusedQKNormRoPEFn.apply(q, k, q_weight, k_weight, cos, sin, eps)
    return _qk_norm_rope_eager(q, k, q_weight, k_weight, cos, sin, eps)


class _FastRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, eps: float) -> Tensor:
        orig_shape = x.shape
        d = orig_shape[-1]
        x_2d = x.contiguous().view(-1, d)
        m = x_2d.size(0)
        out = torch.empty_like(x_2d)
        rstd = torch.empty((m,), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(d)
        num_warps = 8 if block_d >= 2048 else 4
        _rms_norm_fwd_kernel[(m,)](
            x_2d,
            x_2d,
            weight,
            out,
            out,
            rstd,
            d,
            eps,
            HAS_RESIDUAL=False,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        ctx.save_for_backward(x_2d, weight, rstd)
        ctx.orig_shape = orig_shape
        ctx.block_d = block_d
        ctx.num_warps = num_warps
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: Tensor):
        x_2d, weight, rstd = ctx.saved_tensors
        m, d = x_2d.shape
        dy_2d = dy.contiguous().view(m, d)
        dx = torch.empty_like(x_2d)
        num_progs = min(triton.cdiv(m, 16), _RMS_BWD_MAX_PROGS)
        partial_dw = torch.empty((num_progs, d), device=x_2d.device, dtype=torch.float32)
        _rms_norm_bwd_kernel[(num_progs,)](
            x_2d,
            dy_2d,
            dx,
            weight,
            rstd,
            dx,
            partial_dw,
            m,
            d,
            num_progs,
            HAS_RES_GRAD=False,
            BLOCK_D=ctx.block_d,
            num_warps=ctx.num_warps,
        )
        dw = partial_dw.sum(dim=0).to(weight.dtype) if ctx.needs_input_grad[1] else None
        return dx.view(ctx.orig_shape), dw, None


class _FusedAddRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual: Tensor, delta: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
        orig_shape = residual.shape
        d = orig_shape[-1]
        res_2d = residual.contiguous().view(-1, d)
        delta_2d = delta.contiguous().view(-1, d)
        m = res_2d.size(0)
        out = torch.empty_like(res_2d)
        added = torch.empty_like(res_2d)
        rstd = torch.empty((m,), device=residual.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(d)
        num_warps = 8 if block_d >= 2048 else 4
        _rms_norm_fwd_kernel[(m,)](
            delta_2d,
            res_2d,
            weight,
            out,
            added,
            rstd,
            d,
            eps,
            HAS_RESIDUAL=True,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        ctx.save_for_backward(added, weight, rstd)
        ctx.orig_shape = orig_shape
        ctx.block_d = block_d
        ctx.num_warps = num_warps
        return out.view(orig_shape), added.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: Tensor, d_added: Tensor | None):
        added, weight, rstd = ctx.saved_tensors
        m, d = added.shape
        dy_2d = dy.contiguous().view(m, d)
        has_res_grad = d_added is not None
        dres_2d = d_added.contiguous().view(m, d) if has_res_grad else dy_2d
        dx = torch.empty_like(added)
        num_progs = min(triton.cdiv(m, 16), _RMS_BWD_MAX_PROGS)
        partial_dw = torch.empty((num_progs, d), device=added.device, dtype=torch.float32)
        _rms_norm_bwd_kernel[(num_progs,)](
            added,
            dy_2d,
            dres_2d,
            weight,
            rstd,
            dx,
            partial_dw,
            m,
            d,
            num_progs,
            HAS_RES_GRAD=has_res_grad,
            BLOCK_D=ctx.block_d,
            num_warps=ctx.num_warps,
        )
        dw = partial_dw.sum(dim=0).to(weight.dtype) if ctx.needs_input_grad[2] else None
        dx_view = dx.view(ctx.orig_shape)
        return dx_view, dx_view, dw, None


def fast_rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Fast 2-D-tiled RMSNorm on CUDA (``D <= 8192``), falling back to exact fp32 math on CPU."""
    if x.is_cuda and x.size(-1) <= _MAX_HIDDEN_DIM:
        return _FastRMSNormFn.apply(x, weight, eps)
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


def fused_add_rms_norm(residual: Tensor, delta: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    """Fused ``added = residual + delta; normed = rms_norm(added)`` returning ``(normed, added)``."""
    if residual.is_cuda and residual.dtype == delta.dtype and residual.size(-1) <= _MAX_HIDDEN_DIM:
        return _FusedAddRMSNormFn.apply(residual, delta, weight, eps)
    added = (residual.float() + delta.float()).to(residual.dtype)
    af = added.float()
    normed = (af * torch.rsqrt(af.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(residual.dtype)
    return normed, added


def _norm_eps(norm: nn.Module) -> float:
    return float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))


def _make_fused_qwen3_attn_forward(all_attention_functions, eager_attn_fn):
    def _fused_qwen3_attn_forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        attention_mask: Tensor | None,
        past_key_values=None,
        cache_position=None,
        cache=None,
        **kwargs,
    ):
        active_cache = cache if cache is not None else past_key_values
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        fused_qkv = getattr(self, "_halo_fused_qkv", None)
        if fused_qkv is not None:
            q_raw, k_raw, v_raw = fused_qkv(hidden_states)
            q_raw = q_raw.view(hidden_shape)
            k_raw = k_raw.view(hidden_shape)
            value_states = v_raw.view(hidden_shape).transpose(1, 2)
        else:
            q_raw = self.q_proj(hidden_states).view(hidden_shape)
            k_raw = self.k_proj(hidden_states).view(hidden_shape)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = fused_qk_norm_rope(
            q_raw, k_raw, self.q_norm.weight, self.k_norm.weight, cos, sin, _norm_eps(self.q_norm)
        )
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)

        if active_cache is not None:
            key_states, value_states = active_cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        attention_interface = all_attention_functions.get_interface(self.config._attn_implementation, eager_attn_fn)
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    return _fused_qwen3_attn_forward


def _fused_qwen3_layer_forward(
    self,
    hidden_states: Tensor,
    attention_mask: Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    past_key_values=None,
    cache=None,
    use_cache: bool | None = False,
    position_embeddings: tuple[Tensor, Tensor] | None = None,
    **kwargs,
) -> Tensor:
    active_cache = cache if cache is not None else past_key_values
    residual = hidden_states
    hidden_states = fast_rms_norm(hidden_states, self.input_layernorm.weight, _norm_eps(self.input_layernorm))
    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=active_cache,
        use_cache=use_cache,
        position_embeddings=position_embeddings,
        **kwargs,
    )
    hidden_states, residual = fused_add_rms_norm(
        residual, hidden_states, self.post_attention_layernorm.weight, _norm_eps(self.post_attention_layernorm)
    )
    hidden_states = self.mlp(hidden_states)
    return residual + hidden_states


def _fused_final_norm_forward(self, hidden_states: Tensor) -> Tensor:
    return fast_rms_norm(hidden_states, self.weight, _norm_eps(self))


def _make_fused_fp8_mlp_forward(silu_mul_fn):
    def _fused_fp8_mlp_forward(self, x: Tensor) -> Tensor:
        gate, up = self._halo_fused_gate_up(x)
        return self.down_proj(silu_mul_fn(gate, up))

    return _fused_fp8_mlp_forward


def _wire_fused_fp8_projections(layer: nn.Module) -> None:
    """Attach horizontal FP8 QKV and Gate+Up callers when sibling projections are bias-free ``FullFP8Linear``s."""
    attn = getattr(layer, "self_attn", None)
    if attn is not None and getattr(attn, "_halo_fused_qkv", None) is None:
        qkv = (getattr(attn, "q_proj", None), getattr(attn, "k_proj", None), getattr(attn, "v_proj", None))
        if all(isinstance(p, FullFP8Linear) and p.bias is None for p in qkv):
            attn._halo_fused_qkv = FusedFP8MultiLinear(qkv)
    mlp = getattr(layer, "mlp", None)
    if mlp is not None and getattr(mlp, "_halo_fused_gate_up", None) is None:
        gate_up = (getattr(mlp, "gate_proj", None), getattr(mlp, "up_proj", None))
        down = getattr(mlp, "down_proj", None)
        if down is not None and all(isinstance(p, FullFP8Linear) and p.bias is None for p in gate_up):
            mlp._halo_fused_gate_up = FusedFP8MultiLinear(gate_up)
            mlp_mod = sys.modules.get(type(mlp).__module__)
            liger_fn = getattr(mlp_mod, "LigerSiLUMulFunction", None)
            silu_mul = liger_fn.apply if liger_fn is not None else (lambda g, u: F.silu(g) * u)
            mlp.forward = types.MethodType(_make_fused_fp8_mlp_forward(silu_mul), mlp)


def _is_eligible_qwen3_layer(layer: nn.Module) -> bool:
    attn = getattr(layer, "self_attn", None)
    in_norm = getattr(layer, "input_layernorm", None)
    post_norm = getattr(layer, "post_attention_layernorm", None)
    mlp = getattr(layer, "mlp", None)
    if attn is None or in_norm is None or post_norm is None or mlp is None:
        return False
    q_norm = getattr(attn, "q_norm", None)
    k_norm = getattr(attn, "k_norm", None)
    head_dim = getattr(attn, "head_dim", None)
    if q_norm is None or k_norm is None or not isinstance(head_dim, int):
        return False
    if not (_is_power_of_two(head_dim) and 2 <= head_dim <= _MAX_HEAD_DIM):
        return False
    if _norm_eps(q_norm) != _norm_eps(k_norm):
        return False
    for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
        if getattr(attn, attr, None) is None:
            return False
    for norm in (in_norm, post_norm, q_norm, k_norm):
        w = getattr(norm, "weight", None)
        if not isinstance(w, Tensor) or w.dim() != 1:
            return False
    if in_norm.weight.numel() > _MAX_HIDDEN_DIM or post_norm.weight.numel() > _MAX_HIDDEN_DIM:
        return False
    return q_norm.weight.numel() == head_dim and k_norm.weight.numel() == head_dim


def apply_fused_decoder(model: nn.Module) -> int:
    """Bind fused QK-Norm+RoPE and residual+RMSNorm forwards onto eligible Qwen3-style decoder layers and the final
    norm. Idempotent; returns the number of decoder layers patched on this call."""
    config = getattr(model, "config", None)
    if getattr(config, "model_type", None) != "qwen3":
        return 0
    backbone = getattr(model, "model", model)
    layers = getattr(backbone, "layers", None)
    if not layers:
        return 0
    attn_mod = sys.modules.get(type(layers[0].self_attn).__module__)
    all_attn_fns = getattr(attn_mod, "ALL_ATTENTION_FUNCTIONS", None)
    eager_attn_fn = getattr(attn_mod, "eager_attention_forward", None)
    if all_attn_fns is None or eager_attn_fn is None:
        return 0
    attn_fwd = _make_fused_qwen3_attn_forward(all_attn_fns, eager_attn_fn)
    patched = 0
    for layer in layers:
        if not _is_eligible_qwen3_layer(layer):
            continue
        _wire_fused_fp8_projections(layer)
        if getattr(layer, "_halo_fused_decoder", False):
            continue
        layer.self_attn.forward = types.MethodType(attn_fwd, layer.self_attn)
        layer.forward = types.MethodType(_fused_qwen3_layer_forward, layer)
        layer._halo_fused_decoder = True
        patched += 1
    final_norm = getattr(backbone, "norm", None)
    if (
        final_norm is not None
        and not getattr(final_norm, "_halo_fused_norm", False)
        and isinstance(getattr(final_norm, "weight", None), Tensor)
        and final_norm.weight.dim() == 1
        and final_norm.weight.numel() <= _MAX_HIDDEN_DIM
    ):
        final_norm.forward = types.MethodType(_fused_final_norm_forward, final_norm)
        final_norm._halo_fused_norm = True
    return patched
