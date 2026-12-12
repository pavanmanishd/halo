"""Direct weight-gradient overwrite for single-step CUDA-graph capture: writes ``dW`` straight into a parameter's
persistent gradient buffer via ``torch.mm(..., out=grad_buf)``, eliminating temporary ``dW`` allocations,
``AccumulateGrad`` elementwise adds, and gradient zeroing on untied single-use linear layers."""

from __future__ import annotations

import contextlib
import types
from collections import Counter
from collections.abc import Iterator, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from halo.env import env_flag


def graph_direct_grad_write_enabled() -> bool:
    return env_flag("HALO_GRAPH_DIRECT_GRAD_WRITE", True)


class _DirectGradLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, bias: Tensor | None, grad_buf: Tensor) -> Tensor:
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        ctx.x_dtype = x.dtype
        ctx.grad_buf = grad_buf
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        x, weight = ctx.saved_tensors
        grad_buf = ctx.grad_buf
        orig_shape = x.shape
        k = orig_shape[-1]
        n = weight.size(0)
        x_2d = x.reshape(-1, k)
        dy_2d = grad_output.reshape(-1, n)
        if x_2d.dtype != weight.dtype:
            x_2d = x_2d.to(weight.dtype)
        if dy_2d.dtype != weight.dtype:
            dy_2d = dy_2d.to(weight.dtype)
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.matmul(dy_2d, weight)
            if dx.dtype != ctx.x_dtype:
                dx = dx.to(ctx.x_dtype)
            dx = dx.reshape(orig_shape)
        if ctx.needs_input_grad[1]:
            torch.mm(dy_2d.t(), x_2d, out=grad_buf)
        dbias = dy_2d.sum(dim=0).to(weight.dtype) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
        return dx, None, dbias, None


def collect_direct_grad_linears(model: nn.Module, grad_by_param_id: Mapping[int, Tensor]) -> dict[nn.Module, Tensor]:
    """Return ``{module: persistent_grad}`` for untied trainable linear modules whose weight gradient can be
    overwritten in place during a single-microbatch captured graph."""
    param_owners: Counter[int] = Counter()
    for module in model.modules():
        for param in module.parameters(recurse=False):
            param_owners[id(param)] += 1

    eligible: dict[nn.Module, Tensor] = {}
    for module in model.modules():
        is_plain_linear = type(module) is nn.Linear
        supports_direct = callable(getattr(module, "_set_direct_grad_buf", None))
        if not (is_plain_linear or supports_direct):
            continue
        weight = getattr(module, "weight", None)
        if weight is None or not weight.requires_grad or weight.dim() != 2:
            continue
        if param_owners[id(weight)] != 1:
            continue
        grad_buf = grad_by_param_id.get(id(weight))
        if grad_buf is None or not grad_buf.is_contiguous():
            continue
        if grad_buf.shape != weight.shape or grad_buf.dtype != weight.dtype:
            continue
        eligible[module] = grad_buf
    return eligible


@contextlib.contextmanager
def direct_grad_linear_writes(
    targets: Mapping[nn.Module, Tensor],
    *,
    call_counts: dict[nn.Module, int] | None = None,
) -> Iterator[None]:
    """Temporarily bind ``targets`` to overwrite their persistent weight-gradient buffers directly in backward,
    restoring every module cleanly on exit. When ``call_counts`` is given, increments each invoked module's count so a
    warmup pass can exclude dead or multi-call layers before graph capture."""
    saved: list[tuple[nn.Module, str, object]] = []
    try:
        for module, grad_buf in targets.items():
            setter = getattr(module, "_set_direct_grad_buf", None)
            if callable(setter):
                setter(grad_buf, call_counts)
                saved.append((module, "setter", None))
            else:
                had_instance_fwd = "forward" in module.__dict__
                prev_fwd = module.__dict__.get("forward")
                saved.append((module, "forward", (had_instance_fwd, prev_fwd)))

                def _bound_forward(self, x: Tensor, _buf=grad_buf, _counts=call_counts, _mod=module) -> Tensor:
                    if not torch.is_grad_enabled():
                        return F.linear(x, self.weight, self.bias)
                    if _counts is not None:
                        _counts[_mod] = _counts.get(_mod, 0) + 1
                    return _DirectGradLinearFn.apply(x, self.weight, self.bias, _buf)

                module.forward = types.MethodType(_bound_forward, module)
        yield
    finally:
        for module, kind, prev in reversed(saved):
            if kind == "setter":
                module._set_direct_grad_buf(None, None)
            else:
                had_instance_fwd, prev_fwd = prev  # type: ignore[misc]
                if had_instance_fwd:
                    module.forward = prev_fwd  # type: ignore[assignment]
                else:
                    module.__dict__.pop("forward", None)
