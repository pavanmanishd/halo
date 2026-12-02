"""Inkling 2's L2-clip warm-up walks the loaded model's head norms: every launch a forward makes is compiled once at
load, with the plain clip's width read off the projection it normalizes and the clip nested in a log-scaled module left
out, whose geometry that parent's launch covers."""

from __future__ import annotations

import pytest
import torch

from halo.models.families import inkling2 as inkling2_family
from halo.models.families.inkling2 import apply_inkling2_patches, warm_inkling2_l2_clip_kernels
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_LAUNCHES = {"plain": "l2_clip", "scaled": "scaled_l2_clip", "log": "log_scaled_l2_clip"}


@pytest.fixture
def launches(monkeypatch) -> list[tuple]:
    calls: list[tuple] = []

    def record(kind: str):
        def launch(hidden_states: torch.Tensor, *args):
            scale = args[0] if kind != "plain" else None
            calls.append((kind, hidden_states.shape[-1], hidden_states.dtype, None if scale is None else scale.dtype))
            return hidden_states * 0.5

        return launch

    for kind, name in _LAUNCHES.items():
        monkeypatch.setattr(inkling2_family, name, record(kind))
    return calls


@pytest.mark.parametrize("family_name", ["inkling2_text", "inkling2_loop_text"])
def test_the_warmup_covers_every_forward_launch(family_name, launches):
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family_name]).eval()
    with torch.no_grad():
        model(input_ids=torch.randint(3, 500, (1, 6)), use_cache=False)
    forward = set(launches)
    launches.clear()
    warm_inkling2_l2_clip_kernels(model)
    warmed = list(launches)
    assert forward <= set(warmed), f"the warm-up leaves {sorted(forward - set(warmed), key=str)} to compile"
    assert len(warmed) == len(set(warmed)), f"a launch geometry warmed twice: {warmed}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
