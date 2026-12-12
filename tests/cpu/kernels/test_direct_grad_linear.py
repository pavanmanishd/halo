#!/usr/bin/env python
"""CPU tests for direct weight-gradient overwrite during CUDA-graph capture."""

import pytest
import torch
from torch import nn

from halo.kernels.direct_grad_linear import (
    collect_direct_grad_linears,
    direct_grad_linear_writes,
    graph_direct_grad_write_enabled,
)


class _TinyBlock(nn.Module):
    def __init__(self, d: int = 16):
        super().__init__()
        self.embed = nn.Embedding(32, d)
        self.proj1 = nn.Linear(d, d * 2, bias=False)
        self.proj2 = nn.Linear(d * 2, d, bias=True)
        self.tied_head = nn.Linear(d, 32, bias=False)
        self.tied_head.weight = self.embed.weight

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids)
        h = torch.relu(self.proj1(x))
        return self.tied_head(self.proj2(h))


def test_direct_grad_linear_overwrites_stale_buffer_with_exact_grads():
    torch.manual_seed(0)
    model = _TinyBlock()
    ids = torch.randint(0, 32, (2, 5))

    # Reference eager pass
    ref_out = model(ids)
    ref_out.pow(2).mean().backward()
    ref_grads = {name: p.grad.clone() for name, p in model.named_parameters()}

    # Pre-allocate persistent buffers filled with garbage to verify true overwrite (not accumulate).
    grad_bufs = {id(p): torch.full_like(p, 99.0) for p in model.parameters()}
    eligible = collect_direct_grad_linears(model, grad_bufs)
    assert set(eligible) == {model.proj1, model.proj2}
    assert model.tied_head not in eligible

    # Attach persistent buffers; zero only the non-direct grads (embed, proj2.bias).
    direct_ids = {id(b) for b in eligible.values()}
    for p in model.parameters():
        buf = grad_bufs[id(p)]
        if id(buf) not in direct_ids:
            buf.zero_()
        p.grad = buf

    counts: dict[nn.Module, int] = {}
    with direct_grad_linear_writes(eligible, call_counts=counts):
        out = model(ids)
        out.pow(2).mean().backward()

    assert counts == {model.proj1: 1, model.proj2: 1}
    torch.testing.assert_close(out, ref_out)
    for name, p in model.named_parameters():
        torch.testing.assert_close(p.grad, ref_grads[name], rtol=1e-5, atol=1e-6)

    # Context exit must cleanly restore nn.Linear instances (no lingering instance forward).
    assert "forward" not in model.proj1.__dict__
    assert "forward" not in model.proj2.__dict__


def test_no_grad_forward_does_not_double_count_checkpointed_linear():
    linear = nn.Linear(8, 8, bias=False)
    buf = torch.zeros_like(linear.weight)
    counts: dict[nn.Module, int] = {}
    x = torch.randn(3, 8, requires_grad=True)

    with direct_grad_linear_writes({linear: buf}, call_counts=counts):
        with torch.no_grad():
            _ = linear(x)
        y = linear(x)
        y.sum().backward()

    assert counts == {linear: 1}
    assert buf.abs().sum() > 0


def test_env_flag_switch(monkeypatch):
    assert graph_direct_grad_write_enabled() is True
    monkeypatch.setenv("HALO_GRAPH_DIRECT_GRAD_WRITE", "0")
    assert graph_direct_grad_write_enabled() is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
