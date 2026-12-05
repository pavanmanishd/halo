#!/usr/bin/env python
"""AdamWBF16's step keeps following the per-parameter step bit for bit after it launches a group's bf16 parameters
many per launch: several steps of mixed shapes, an unaligned shard and an fp32 grad, then the same tables across two
steps."""

import torch
import torch.nn as nn

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import (
    _MAX_TENSORS_PER_LAUNCH,
    _MULTI_TENSOR_LAUNCH_CAPABILITIES,
    _ROW_SEED,
    AdamWBF16,
    _tensors_per_launch,
)
from halo.runtime.dtensor import to_local
from tests.common.adamw_bf16_reference import PerParameterAdamWBF16
from tests.common.harness import gpu_test_main, record_check

# Multiples of the 16-element boundary, so one launch takes all 300; odd lengths then form a launch of their own.
_ALIGNED_SIZES = (4096, 8192, 2048)
_ALIGNED = 300
_ODD_SIZES = (4099, 1025, 33, 1)
_ODD = 12
# Views one element into a shared buffer: the parameter starts off the 16-byte boundary its neighbours hold.
_SHIFTED = 12
_SCALED_STEP = 3
_STEPS = 5


def _named_params() -> tuple[list[tuple[str, nn.Parameter]], list[tuple[str, nn.Parameter]]]:
    """The decay group, about two launches wide, and the no-decay group's shapes, which no decay launch shares."""
    generator = torch.Generator(device="cuda").manual_seed(0)

    def randn(*shape: int) -> torch.Tensor:
        return (torch.randn(*shape, generator=generator, device="cuda") * 0.02).bfloat16()

    aligned = [nn.Parameter(randn(_ALIGNED_SIZES[i % len(_ALIGNED_SIZES)])) for i in range(_ALIGNED)]
    odd = [nn.Parameter(randn(_ODD_SIZES[i % len(_ODD_SIZES)])) for i in range(_ODD)]
    buffer = randn(sum(_ODD_SIZES[i % len(_ODD_SIZES)] for i in range(_SHIFTED)) + 2)
    shifted, cursor = [], 1
    for i in range(_SHIFTED):
        n = _ODD_SIZES[i % len(_ODD_SIZES)]
        shifted.append(nn.Parameter(buffer[cursor : cursor + n]))
        cursor += n
    decay = [*aligned, *odd, *shifted]
    other = [nn.Parameter(randn(shape)) for shape in (2048, 3, 1031, 17)]
    return [(f"d{i}", p) for i, p in enumerate(decay)], [(f"n{i}", p) for i, p in enumerate(other)]


def _groups(decay, other) -> list[dict]:
    return [
        {"params": [p for _, p in decay], "param_names": [n for n, _ in decay], "weight_decay": 0.1},
        {"params": [p for _, p in other], "param_names": [n for n, _ in other], "weight_decay": 0.0, "lr": 3e-3},
    ]


def _grads(named, step: int) -> list[torch.Tensor]:
    """Fresh gradients every step, as a backward leaves them; the last is fp32 under a bf16 weight."""
    generator = torch.Generator(device="cuda").manual_seed(100 + step)
    grads = [torch.randn(p.shape, generator=generator, device="cuda") for _, p in named]
    return [grad.to(torch.float32) if i == len(grads) - 1 else grad.bfloat16() for i, grad in enumerate(grads)]


def _set_grads(named, step: int) -> None:
    """Step's gradients onto their parameters, each declaring its gradient's dtype first: torch refuses a gradient
    whose dtype is not the one the parameter declares, and that declaration defaults to the parameter's own."""
    for (_, p), grad in zip(named, _grads(named, step), strict=True):
        p.grad_dtype = grad.dtype
        p.grad = grad


def _state_mismatches(fused, oracle, params_f, params_o, label: str) -> list[str]:
    found = []
    for i, (a, b) in enumerate(zip(params_f, params_o, strict=True)):
        sa, sb = fused.state[a], oracle.state[b]
        if not torch.equal(to_local(a.detach()), to_local(b.detach())):
            found.append(f"{label} param[{i}]")
        if sa["step"] != sb["step"]:
            found.append(f"{label} step[{i}] {sa['step']} != {sb['step']}")
        for key in ("exp_avg", "exp_avg_sq"):
            if not torch.equal(to_local(sa[key]), to_local(sb[key])):
                found.append(f"{label} {key}[{i}]")
    return found


def _launch_width() -> int:
    capability = torch.cuda.get_device_capability()
    if capability not in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
        raise AssertionError(
            f"sm{''.join(map(str, capability))} steps one tensor per launch, so this test would compare it with itself"
        )
    width = _tensors_per_launch(torch.device("cuda", torch.cuda.current_device()))
    if width != _MAX_TENSORS_PER_LAUNCH:
        raise AssertionError(
            f"the device reports {width} tensors per launch, not the table's {_MAX_TENSORS_PER_LAUNCH}"
        )
    return width


@torch.no_grad()
def test_step_matches_per_parameter_over_several_steps():
    decay_f, other_f = _named_params()
    decay_o, other_o = _named_params()
    named_f, named_o = [*decay_f, *other_f], [*decay_o, *other_o]
    params_f, params_o = [p for _, p in named_f], [p for _, p in named_o]
    initial = [p.detach().clone() for p in params_f]
    fused = AdamWBF16(_groups(decay_f, other_f), lr=1e-2)
    oracle = PerParameterAdamWBF16(_groups(decay_o, other_o), lr=1e-2)

    for step in range(1, _STEPS + 1):
        _set_grads(named_f, step)
        _set_grads(named_o, step)
        if step == _SCALED_STEP:
            fused.defer_grad_scale(torch.tensor(0.3, device="cuda"))
            oracle.defer_grad_scale(torch.tensor(0.3, device="cuda"))
        fused.step()
        oracle.step()
        found = _state_mismatches(fused, oracle, params_f, params_o, f"step {step}")
        assert not found, found

    moved = [not torch.equal(p.detach(), p0) for p, p0 in zip(params_f, initial, strict=True) if p.numel()]
    assert all(moved), f"a param never moved, so its equality proves nothing: {moved}"


@torch.no_grad()
def test_step_launches_at_the_device_width_and_keeps_its_tables():
    """One table build per launch layout, and a second step of the same layout rebuilds none of them."""
    decay, other = _named_params()
    named = [*decay, *other]
    optimizer = AdamWBF16(_groups(decay, other), lr=1e-2)
    _set_grads(named, 1)
    width = _launch_width()
    launches, builds = [], []
    table_build, launch = adamw_bf16._launch_tables, adamw_bf16._launch_fused

    def recording_launch(updates, index, *rest):
        launches.append((len(updates), rest[-1], index, index[_ROW_SEED.value].clone()))
        return launch(updates, index, *rest)

    adamw_bf16._launch_tables = lambda updates: builds.append(1) or table_build(updates)
    adamw_bf16._launch_fused = recording_launch
    try:
        optimizer.step()
        first = len(launches)
        optimizer.step()
    finally:
        adamw_bf16._launch_tables, adamw_bf16._launch_fused = table_build, launch

    assert {table_size for _, table_size, _, _ in launches} == {width}, "a launch searched another table"
    assert max(count for count, _, _, _ in launches) == _MAX_TENSORS_PER_LAUNCH, "no full launch went out"
    assert len(builds) == first, f"{len(builds)} builds for {first} first-step launches: a second step rebuilt"
    assert len(launches) == 2 * first, f"{first} launches in the first step and {len(launches) - first} in the second"
    assert all(one[2] is two[2] for one, two in zip(launches[:first], launches[first:], strict=True)), "rebuilt table"
    assert all(not torch.equal(one[3], two[3]) for one, two in zip(launches[:first], launches[first:], strict=True)), (
        "the seed row did not take the second step"
    )


@gpu_test_main(exact_world_size=1, prefix="adamw_bf16_multi_tensor", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks, "step_matches_per_parameter_over_several_steps", test_step_matches_per_parameter_over_several_steps
    )
    record_check(
        checks, "step_launches_at_the_device_width", test_step_launches_at_the_device_width_and_keeps_its_tables
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
