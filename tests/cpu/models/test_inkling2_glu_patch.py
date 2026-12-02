"""Inkling 2's fused expert activation on the per-expert loop transformers keeps outside an EP layer: the patch reaches
both families' experts classes, and the combine it latches carries the bounds off that class's own activation."""

import pytest
import torch
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2Experts
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts

from halo.kernels.fused_glu import GluCombine
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT

# Not the release's pair: a combine latched with the defaults instead of read off the activation fails this.
GATE_SOFT_CAP, UP_SOFT_CAP = 0.75, 3.5

_EXPERTS = (
    pytest.param(
        Inkling2Experts,
        Inkling2TextConfig(**TINY_INKLING2_TEXT, mlp_gate_softcap=GATE_SOFT_CAP, mlp_up_softcap=UP_SOFT_CAP),
        id="inkling2",
    ),
    pytest.param(
        Inkling2LoopExperts,
        Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT, mlp_gate_softcap=GATE_SOFT_CAP, mlp_up_softcap=UP_SOFT_CAP),
        id="inkling2-loop",
    ),
)


@pytest.mark.parametrize("experts_cls, config", _EXPERTS)
def test_the_patch_fuses_the_expert_loop(experts_cls, config):
    apply_inkling2_patches()
    torch.manual_seed(0)
    module = experts_cls(config)
    gate_up = torch.randn(8, 2 * module.intermediate_dim)
    with torch.no_grad():
        actual = module._apply_gate(gate_up)
    gate, up = gate_up.chunk(2, dim=-1)
    torch.testing.assert_close(actual, module.act_fn(gate, up), rtol=0, atol=0)
    assert module.__dict__.get("_inkling2_glu_combine") == GluCombine.softcapped_silu(GATE_SOFT_CAP, UP_SOFT_CAP)


@pytest.mark.parametrize("experts_cls, config", _EXPERTS)
def test_the_latched_combine_is_reused_across_calls(experts_cls, config):
    """The bounds are constructor state; re-deriving them per expert call would run once per expert per layer per
    step."""
    apply_inkling2_patches()
    torch.manual_seed(0)
    module = experts_cls(config)
    gate_up = torch.randn(8, 2 * module.intermediate_dim)
    with torch.no_grad():
        module._apply_gate(gate_up)
        latched = module.__dict__["_inkling2_glu_combine"]
        second = module._apply_gate(gate_up)
    assert module.__dict__["_inkling2_glu_combine"] is latched
    torch.testing.assert_close(second, module.act_fn(*gate_up.chunk(2, dim=-1)), rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
