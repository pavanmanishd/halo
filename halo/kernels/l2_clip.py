"""Inkling 2's L2-clip head norms on one Triton kernel pair, forward and backward: the plain, learned-scale and
log-scaled variants normalize each head vector, cap its norm at the threshold and apply the log position scale in one
launch, in place of the eager chain of casts, norms, clamps and multiplies."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Upstream's floor under the norm, which keeps the threshold ratio finite for a zero vector.
CLIP_NORM_FLOOR = 1e-6

_PLAIN = 0
_SCALED = 1
_LOG_SCALED = 2

_ROWS = 16


@triton.jit
def _log_position_scale(position, alpha, floor):
    return 1.0 + alpha * tl.log(tl.maximum((position + 1.0) / floor, 1.0))


@triton.jit(do_not_specialize=["n_tokens", "heads", "width"])
def _l2_clip_fwd_kernel(
    x_ptr,
    scale_ptr,
    position_ptr,
    out_ptr,
    n_tokens,
    heads,
    width,
    threshold,
    floor,
    log_alpha,
    log_floor,
    HEAD_SCALE: tl.constexpr,
    LOG_SCALED: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS: tl.constexpr,
):
    head = tl.program_id(1)
    tokens = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK_D)
    token_mask = tokens < n_tokens
    mask = token_mask[:, None] & (cols[None, :] < width)
    offsets = tokens.to(tl.int64)[:, None] * (heads * width) + head * width + cols[None, :]
    states = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if HEAD_SCALE:
        head_scale = tl.load(scale_ptr + head * width + cols, mask=cols < width, other=0.0).to(tl.float32)
        states = states * head_scale[None, :]
    clip = tl.minimum(threshold / (tl.sqrt(tl.sum(states * states, axis=1)) + floor), 1.0)
    out = states * clip[:, None]
    if LOG_SCALED:
        positions = tl.load(position_ptr + tokens, mask=token_mask, other=0).to(tl.float32)
        position_scale = _log_position_scale(positions, log_alpha, log_floor)
        out = out.to(out_ptr.dtype.element_ty).to(tl.float32) * position_scale[:, None]
    tl.store(out_ptr + offsets, out, mask=mask)


@triton.jit(do_not_specialize=["n_tokens", "heads", "width", "write_scale"])
def _l2_clip_bwd_kernel(
    x_ptr,
    scale_ptr,
    position_ptr,
    grad_out_ptr,
    grad_x_ptr,
    grad_scale_ptr,
    n_tokens,
    heads,
    width,
    threshold,
    floor,
    log_alpha,
    log_floor,
    write_scale,
    HEAD_SCALE: tl.constexpr,
    LOG_SCALED: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS: tl.constexpr,
):
    head = tl.program_id(1)
    tokens = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK_D)
    token_mask = tokens < n_tokens
    mask = token_mask[:, None] & (cols[None, :] < width)
    offsets = tokens.to(tl.int64)[:, None] * (heads * width) + head * width + cols[None, :]
    raw = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    states = raw
    if HEAD_SCALE:
        head_scale = tl.load(scale_ptr + head * width + cols, mask=cols < width, other=0.0).to(tl.float32)
        states = raw * head_scale[None, :]
    grad = tl.load(grad_out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if LOG_SCALED:
        positions = tl.load(position_ptr + tokens, mask=token_mask, other=0).to(tl.float32)
        position_scale = _log_position_scale(positions, log_alpha, log_floor)
        grad = (grad * position_scale[:, None]).to(grad_out_ptr.dtype.element_ty).to(tl.float32)
    norm = tl.sqrt(tl.sum(states * states, axis=1))
    ratio = threshold / (norm + floor)
    clip = tl.minimum(ratio, 1.0)
    # torch's clamp(max=1) still passes the gradient at the cap itself, so only a ratio past 1 drops the radial term.
    radial = clip * tl.sum(grad * states, axis=1) / (tl.where(norm > 0.0, norm, 1.0) * (norm + floor))
    grad_states = clip[:, None] * grad - tl.where((ratio <= 1.0)[:, None], radial[:, None] * states, 0.0)
    grad_in = grad_states
    if HEAD_SCALE:
        grad_in = grad_states * head_scale[None, :]
    tl.store(grad_x_ptr + offsets, grad_in, mask=mask)
    tl.atomic_add(
        grad_scale_ptr + head * width + cols,
        tl.sum(grad_states * raw, axis=0),
        mask=(cols < width) & (write_scale != 0),
    )


def l2_clip_eager(hidden_states: torch.Tensor, threshold: float) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.float()
    norm = torch.linalg.vector_norm(hidden_states, dim=-1, keepdim=True)
    return (hidden_states * (threshold / (norm + CLIP_NORM_FLOOR)).clamp(max=1.0)).to(input_dtype)


def scaled_l2_clip_eager(hidden_states: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.float() * scale.float()
    norm = torch.linalg.vector_norm(hidden_states, dim=-1, keepdim=True)
    return (hidden_states * (threshold / (norm + CLIP_NORM_FLOOR)).clamp(max=1.0)).to(input_dtype)


def log_scaled_l2_clip_eager(
    hidden_states: torch.Tensor,
    scale: torch.Tensor,
    position_ids: torch.Tensor,
    threshold: float,
    log_alpha: float,
    log_floor: float,
) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    clipped = scaled_l2_clip_eager(hidden_states, scale, threshold).to(input_dtype)
    position_scale = 1.0 + log_alpha * torch.log(((position_ids + 1).float() / log_floor).clamp(min=1.0))
    return (clipped.float() * position_scale[..., None, None]).to(input_dtype)


def _launch_args(hidden_states: torch.Tensor) -> tuple[int, int, int]:
    heads, width = hidden_states.shape[-2:]
    return hidden_states.numel() // (heads * width), heads, width


def _forward(
    hidden_states: torch.Tensor,
    scale: torch.Tensor | None,
    positions: torch.Tensor | None,
    threshold: float,
    log_alpha: float,
    log_floor: float,
) -> torch.Tensor:
    n_tokens, heads, width = _launch_args(hidden_states)
    out = torch.empty(hidden_states.shape, dtype=hidden_states.dtype, device=hidden_states.device)
    grid = (triton.cdiv(n_tokens, _ROWS), heads)
    _l2_clip_fwd_kernel[grid](
        hidden_states,
        scale,
        positions,
        out,
        n_tokens,
        heads,
        width,
        threshold,
        CLIP_NORM_FLOOR,
        log_alpha,
        log_floor,
        HEAD_SCALE=scale is not None,
        LOG_SCALED=positions is not None,
        BLOCK_D=triton.next_power_of_2(width),
        ROWS=_ROWS,
    )
    return out


def _backward(
    hidden_states: torch.Tensor,
    scale: torch.Tensor | None,
    positions: torch.Tensor | None,
    grad_out: torch.Tensor,
    threshold: float,
    log_alpha: float,
    log_floor: float,
    grad_scale: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    n_tokens, heads, width = _launch_args(hidden_states)
    grad_in = torch.empty(hidden_states.shape, dtype=hidden_states.dtype, device=hidden_states.device)
    scratch = grad_scale if grad_scale is not None else grad_in.new_empty((1,), dtype=torch.float32)
    grid = (triton.cdiv(n_tokens, _ROWS), heads)
    _l2_clip_bwd_kernel[grid](
        hidden_states,
        scale,
        positions,
        grad_out,
        grad_in,
        scratch,
        n_tokens,
        heads,
        width,
        threshold,
        CLIP_NORM_FLOOR,
        log_alpha,
        log_floor,
        int(grad_scale is not None),
        HEAD_SCALE=scale is not None,
        LOG_SCALED=positions is not None,
        BLOCK_D=triton.next_power_of_2(width),
        ROWS=_ROWS,
    )
    return grad_in, grad_scale


class _FusedL2Clip(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        scale: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        threshold: float,
        log_alpha: float,
        log_floor: float,
        kind: int,
    ) -> torch.Tensor:
        hidden_states = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        scale = scale if scale is None else scale.contiguous()
        positions = None
        if kind == _LOG_SCALED:
            position_ids = position_ids.expand(hidden_states.shape[:-2])
            positions = position_ids if position_ids.is_contiguous() else position_ids.contiguous()
        ctx.save_for_backward(hidden_states)
        ctx.scale, ctx.positions = scale, positions
        ctx.params = (threshold, log_alpha, log_floor)
        ctx.kind = kind
        return _forward(hidden_states, scale, positions, threshold, log_alpha, log_floor)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (hidden_states,) = ctx.saved_tensors
        threshold, log_alpha, log_floor = ctx.params
        scale = ctx.scale
        grad_scale = None
        if scale is not None and ctx.needs_input_grad[1]:
            grad_scale = torch.zeros(scale.shape, dtype=torch.float32, device=scale.device)
        grad_in, grad_scale = _backward(
            hidden_states,
            scale,
            ctx.positions,
            grad_out.contiguous(),
            threshold,
            log_alpha,
            log_floor,
            grad_scale,
        )
        if grad_scale is not None and grad_scale.dtype is not scale.dtype:
            grad_scale = grad_scale.to(scale.dtype)
        return grad_in, grad_scale, None, None, None, None, None


def l2_clip(hidden_states: torch.Tensor, threshold: float) -> torch.Tensor:
    """Inkling 2's ``Inkling2L2Clip``: CUDA runs the fused kernel, elsewhere the upstream formula."""
    if hidden_states.is_cuda:
        return _FusedL2Clip.apply(hidden_states, None, None, threshold, 0.0, 0.0, _PLAIN)
    return l2_clip_eager(hidden_states, threshold)


def scaled_l2_clip(hidden_states: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    """``Inkling2ScaledL2Clip``: the learned per-head scale before the clip."""
    if hidden_states.is_cuda:
        return _FusedL2Clip.apply(hidden_states, scale, None, threshold, 0.0, 0.0, _SCALED)
    return scaled_l2_clip_eager(hidden_states, scale, threshold)


def log_scaled_l2_clip(
    hidden_states: torch.Tensor,
    scale: torch.Tensor,
    position_ids: torch.Tensor,
    threshold: float,
    log_alpha: float,
    log_floor: float,
) -> torch.Tensor:
    """``Inkling2LogScaledL2Clip``: the clip's own dtype round trip stays between it and the position scale."""
    if hidden_states.is_cuda:
        return _FusedL2Clip.apply(hidden_states, scale, position_ids, threshold, log_alpha, log_floor, _LOG_SCALED)
    return log_scaled_l2_clip_eager(hidden_states, scale, position_ids, threshold, log_alpha, log_floor)
