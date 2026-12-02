#!/usr/bin/env python
"""Plain data parallelism's clip: the norm and coefficient torch's clip reaches, handed to AdamWBF16 once instead of a
scale pass over every gradient, summed over the DP group when FSDP2 holds a shard of each parameter."""

import datetime
import json
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor, Shard, init_device_mesh

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin, clip_coefficient
from halo.trainers.parallelism.mode_setup import ModeSetupMixin
from tests.common.gloo import run_gloo_ranks

WORLD = 2
MAX_NORM = 0.5
PG_TIMEOUT = datetime.timedelta(seconds=60)


class _Host(GradientClippingMixin):
    """One process, no EP layers, no device mesh: FSDP2 sharded the parameters or nothing wrapped them."""

    def __init__(self, model, optimizer, *, fp16=False, fsdp_wrapped=False):
        self.model = model
        self.optimizer = optimizer
        self.args = SimpleNamespace(fp16=fp16)
        self.accelerator = SimpleNamespace(clip_grad_norm_=torch.nn.utils.clip_grad_norm_)
        self._device_mesh = None
        self._fsdp_wrapped = fsdp_wrapped
        self._ep_config = None
        self._pp_chain_group = None
        self._ep_layers = list
        self._install_dp_clip()

    def _top_level_model(self):
        return self.model

    def _get_sharded_expert_param_ids(self):
        return set()

    def _tp_sharded_plain_param_ids(self):
        return set()


class _Deferring:
    """The optimizer seam the clip needs: groups of parameters, and one pending scale."""

    def __init__(self, params):
        self.param_groups = [{"params": params}]
        self.scale = None

    def defer_grad_scale(self, scale):
        self.scale = scale


def _params(dtype: torch.dtype = torch.float32, seed: int = 0) -> list[nn.Parameter]:
    generator = torch.Generator().manual_seed(seed)
    params = [nn.Parameter(torch.randn(8, 4, generator=generator).to(dtype)) for _ in range(3)]
    for p in params:
        p.grad = (torch.randn(p.shape, generator=generator) * 4).to(dtype)  # Well past MAX_NORM.
    return params


def _named(params: list[nn.Parameter]) -> list[tuple[str, nn.Parameter]]:
    return [(f"p{i}", p) for i, p in enumerate(params)]


def _torch_norm(params: list[nn.Parameter]) -> torch.Tensor:
    return torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(p.grad, dtype=torch.float32) for p in params])
    )


def _clip_then_step(coefficient: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.optim.Optimizer:
    params = _params(dtype)
    for p in params:
        p.grad.mul_(coefficient)
    optimizer = AdamWBF16(_named(params), lr=1e-2)
    optimizer.step()
    return optimizer


def _assert_steps_match(optimizer: torch.optim.Optimizer, reference: torch.optim.Optimizer) -> None:
    got, want = optimizer.param_groups[0]["params"], reference.param_groups[0]["params"]
    for p, ref in zip(got, want, strict=True):
        assert torch.equal(p.detach(), ref.detach()), "the step did not apply the clip coefficient as the clip would"


def test_the_clip_reaches_torchs_norm_and_coefficient():
    """The fp32 shard norms and their sqrt are torch's own sum over the grads, within reduction order."""
    params = _params()
    before = [p.grad.clone() for p in params]
    unclipped = _torch_norm(params)
    reference = torch.nn.utils.clip_grad_norm_(_params(), MAX_NORM)
    host = _Host(nn.Module(), torch.optim.SGD(params, lr=1e-2))

    norm = host.accelerator.clip_grad_norm_(params, MAX_NORM)

    torch.testing.assert_close(norm, reference, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(norm, unclipped, rtol=1e-6, atol=1e-7)
    coefficient = clip_coefficient(MAX_NORM, norm)
    for p, old in zip(params, before, strict=True):
        torch.testing.assert_close(p.grad, old * coefficient, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16), ids=("fp32", "bf16"))
def test_adamw_bf16_takes_the_coefficient_and_its_step_matches_the_clip(dtype):
    params = _params(dtype)
    before = [p.grad.clone() for p in params]
    optimizer = AdamWBF16(_named(params), lr=1e-2)
    host = _Host(nn.Module(), optimizer)

    norm = host.accelerator.clip_grad_norm_(params, MAX_NORM)

    coefficient = clip_coefficient(MAX_NORM, norm).reshape(())
    assert torch.equal(optimizer._grad_scale, coefficient)
    for p, old in zip(params, before, strict=True):
        assert torch.equal(p.grad, old), "the deferred path must leave the gradients unscaled"
    optimizer.step()
    assert optimizer._grad_scale is None, "the coefficient has to be consumed by the one step that took it"
    _assert_steps_match(optimizer, _clip_then_step(coefficient, dtype))


def test_a_pending_coefficient_never_reaches_the_step_after_zero_grad():
    params = _params(torch.bfloat16)
    optimizer = AdamWBF16(_named(params), lr=1e-2)
    host = _Host(nn.Module(), optimizer)
    host.accelerator.clip_grad_norm_(params, MAX_NORM)

    optimizer.zero_grad(set_to_none=True)

    assert optimizer._grad_scale is None


@pytest.mark.parametrize(
    ("bad", "coefficient"), [(float("nan"), 1.0), (float("inf"), 0.0)], ids=("nan-leaves", "inf-zeroes")
)
def test_a_non_finite_norm_deferrs_torchs_coefficient_as_is(bad, coefficient):
    """The guard's device flag, not the clip, is what keeps a non-finite step off the weights."""
    params = _params(torch.bfloat16)
    for p in params:
        p.grad[0, 0] = bad
    optimizer = AdamWBF16(_named(params), lr=1e-2)
    host = _Host(nn.Module(), optimizer)
    before = [p.grad.clone() for p in params]

    host.accelerator.clip_grad_norm_(params, MAX_NORM)

    assert float(optimizer._grad_scale) == coefficient
    for p, old in zip(params, before, strict=True):
        assert torch.equal(p.grad, old), "a deferred coefficient must not touch the gradients of a bad step"


def _worker(rank: int, out: str) -> None:
    mesh = init_device_mesh("cpu", (WORLD,), mesh_dim_names=("dp",))
    local = torch.full((4,), float(rank + 1))
    param = nn.Parameter(DTensor.from_local(torch.zeros_like(local), mesh, [Shard(0)]))
    param.grad = DTensor.from_local(local.clone(), mesh, [Shard(0)])
    model = nn.Module()
    model.register_parameter("shard", param)
    optimizer = _Deferring([param])
    host = _Host(model, optimizer, fsdp_wrapped=True)

    norm = host.accelerator.clip_grad_norm_(model.parameters(), MAX_NORM)

    with open(f"{out}.{rank}", "w") as fh:
        json.dump({"norm": float(norm), "scale": float(optimizer.scale), "grad": local.tolist()}, fh)


@pytest.fixture(scope="module")
def per_rank(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("dp_norm") / "norm")
    run_gloo_ranks(_worker, WORLD, out, pg_timeout=PG_TIMEOUT)
    records = []
    for rank in range(WORLD):
        with open(f"{out}.{rank}") as fh:
            records.append(json.load(fh))
    return records


def test_the_norm_sums_every_dp_shard_once(per_rank):
    full = [value for rank in range(WORLD) for value in [float(rank + 1)] * 4]
    reference = math.sqrt(sum(value * value for value in full))
    for rank, record in enumerate(per_rank):
        assert record["norm"] == pytest.approx(reference, rel=1e-6), f"rank {rank}"
        assert record["scale"] == pytest.approx(min(1.0, MAX_NORM / (reference + 1e-6)), rel=1e-6), f"rank {rank}"
        assert record["grad"] == [float(rank + 1)] * 4, "the deferred shard must stay unscaled"


class _ModeHost(ModeSetupMixin):
    def __init__(self, config, *, accelerate_manages=False):
        self.parallelism_config = config
        self._accelerate_manages_wrap = accelerate_manages
        self._ep_layers = list
        self.model = nn.Module()
        self.installed = []
        self.wrapped = []

    def _install_dp_clip(self) -> None:
        self.installed.append("dp")

    def _apply_dp_fsdp2(self, model, dp_size, **kwargs) -> None:
        self.wrapped.append(dp_size)

    def _fsdp_excluded_params(self):
        return []

    def _log_accelerate_managed_wrap(self) -> None:
        self.installed.append("accelerate")


def _config(stage_world_size: int) -> SimpleNamespace:
    return SimpleNamespace(
        dp_replicate_size=1,
        is_pp_mode=False,
        is_tp_mode=False,
        is_cp_mode=False,
        has_ep_group=False,
        needs_ep_layers=False,
        stage_world_size=stage_world_size,
    )


@pytest.mark.parametrize("world_size", (1, 2), ids=("single-process", "plain-dp"))
def test_the_mode_ladder_installs_the_clip_after_the_wrap(world_size):
    host = _ModeHost(_config(world_size))

    host._wrap_for_parallel_mode()

    assert host.installed == ["dp"]
    assert host.wrapped == ([] if world_size == 1 else [world_size])


def test_an_accelerate_managed_wrap_keeps_its_own_clip():
    """Accelerate unscales and clips through its own plugin there; the ladder must not shadow it."""
    host = _ModeHost(_config(8), accelerate_manages=True)

    host._wrap_for_parallel_mode()

    assert host.installed == ["accelerate"]


def test_fp16_keeps_accelerates_clip():
    params = _params()
    host = _Host(nn.Module(), torch.optim.SGD(params, lr=1e-2), fp16=True)

    assert host.accelerator.clip_grad_norm_ is torch.nn.utils.clip_grad_norm_


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
