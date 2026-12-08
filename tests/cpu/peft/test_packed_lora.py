#!/usr/bin/env python
"""Packed LoRA against PEFT's own forward: an attention block's three adapters and an MLP's two come through one
``lora_A`` GEMM each, with the same output, the same gradients and the same per-module tensors to save and step."""

import copy

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora.layer import Linear as PeftLinear
from peft.utils import get_peft_model_state_dict
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.kernels.lowp.frozen_linear import FrozenBaseFP8Linear, swap_frozen_base_linears
from halo.models.peft_packed import PACKED_LORA_ENV, _PackedGroup, install_packed_lora

BATCH = 2
SEQ = 12
VOCAB = 96
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
_GROUP_ATTR = "_halo_packed_group"


def _peft_model(
    *,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    attention_heads: int = 4,
    kv_heads: int = 2,
    dropout: float = 0.0,
) -> PeftModel:
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=2,
            num_attention_heads=attention_heads,
            num_key_value_heads=kv_heads,
            head_dim=hidden_size // attention_heads,
            vocab_size=VOCAB,
            pad_token_id=0,
            eos_token_id=1,
        )
    )
    return get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=dropout, target_modules=TARGETS))


def _draw_adapters(model) -> None:
    """PEFT initializes ``lora_B`` to zeros, so a fresh adapter's ``lora_A`` takes no gradient and a check on it would
    pass either way."""
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.02)


def _batch() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(3, VOCAB, (BATCH, SEQ), generator=generator)
    return {"input_ids": ids, "labels": ids.clone()}


def _adapters(model) -> list[PeftLinear]:
    return [module for module in model.modules() if isinstance(module, PeftLinear)]


def _groups(model) -> dict[str, list[PeftLinear]]:
    """Each packed group's owner path mapped to its member layers."""
    groups: dict[str, list[PeftLinear]] = {}
    for name, layer in model.named_modules():
        plan = getattr(layer, _GROUP_ATTR, None)
        if plan is not None:
            groups.setdefault(plan.owner, []).append(layer)
    return groups


@pytest.fixture
def pair(monkeypatch):
    """The same adapter twice: one on PEFT's forward, one packed."""
    monkeypatch.setenv(PACKED_LORA_ENV, "1")
    packed = _peft_model()
    _draw_adapters(packed)
    reference = _peft_model()
    reference.load_state_dict(packed.state_dict())
    install_packed_lora(packed)
    return packed, reference


def _compare(packed, reference, inputs) -> None:
    outputs = packed(**inputs)
    expected = reference(**inputs)
    torch.testing.assert_close(outputs.logits, expected.logits)
    torch.testing.assert_close(outputs.loss, expected.loss)
    outputs.loss.backward()
    expected.loss.backward()
    for (name, parameter), (_, reference_parameter) in zip(
        packed.named_parameters(), reference.named_parameters(), strict=True
    ):
        if parameter.grad is None:
            assert reference_parameter.grad is None, name
            continue
        torch.testing.assert_close(parameter.grad, reference_parameter.grad, msg=name)


def test_a_packed_group_matches_pefts_forward_and_gradients(pair):
    packed, reference = pair
    assert sorted(_groups(packed)) == [
        "base_model.model.model.layers.0.mlp",
        "base_model.model.model.layers.0.self_attn",
        "base_model.model.model.layers.1.mlp",
        "base_model.model.model.layers.1.self_attn",
    ]
    assert {owner.rpartition(".")[2]: len(members) for owner, members in _groups(packed).items()} == {
        "self_attn": 3,
        "mlp": 2,
    }
    _compare(packed, reference, _batch())


def test_the_group_hands_its_members_one_lora_a_gemm_and_one_dropout(pair, monkeypatch):
    """One GEMM per group per forward instead of one per adapter, and one dropout over the input they share."""
    packed, _ = pair
    computed = []
    compute = _PackedGroup._compute

    def counting_compute(self, x):
        computed.append(self.owner)
        return compute(self, x)

    monkeypatch.setattr(_PackedGroup, "_compute", counting_compute)
    packed.eval()(**_batch())
    assert sorted(computed) == sorted(_groups(packed)), "one lora_A GEMM per group"


def test_the_packed_groups_share_one_dropout_over_their_input(monkeypatch):
    """PEFT draws a mask per adapter; a packed group draws one for the input its adapters share."""
    monkeypatch.setenv(PACKED_LORA_ENV, "1")
    packed, reference = _peft_model(dropout=0.05), _peft_model(dropout=0.05)
    reference.load_state_dict(packed.state_dict())
    dropped = []
    forward = torch.nn.Dropout.forward

    def counting_dropout(self, x):
        if self.training:
            dropped.append(self)
        return forward(self, x)

    monkeypatch.setattr(torch.nn.Dropout, "forward", counting_dropout)
    install_packed_lora(packed)
    packed.eval()(**_batch())
    assert not dropped
    packed.train()(**_batch())
    assert len(dropped) == 8, "four packed groups and the four projections left on PEFT's forward"
    dropped.clear()
    reference.train()(**_batch())
    assert len(dropped) == 14, "PEFT's own forward drops each of the fourteen adapted projections apart"


def test_a_member_adds_its_delta_into_the_base_layers_output(pair, monkeypatch):
    """``torch.addmm`` copies its ``input`` into a fresh result; the group writes the delta into the base's output."""
    packed, _ = pair
    layer = next(module for module in _adapters(packed) if getattr(module, _GROUP_ATTR, None) is not None)
    group = getattr(layer, _GROUP_ATTR)
    member = next(candidate for candidate in group.members if candidate.layer is layer)
    x = torch.randn((BATCH, SEQ, layer.in_features), generator=torch.Generator().manual_seed(4))
    expected = layer(x)
    base = layer.base_layer(x)
    monkeypatch.setattr(layer.base_layer, "forward", lambda *args, **kwargs: base)
    out = group.forward(layer, member, x)
    assert out.data_ptr() == base.data_ptr(), "the delta went into a fresh tensor, not the base's output"
    torch.testing.assert_close(out, expected)


def test_the_adapter_state_stays_the_per_module_tensors(pair):
    packed, reference = pair
    assert set(get_peft_model_state_dict(packed)) == set(get_peft_model_state_dict(reference))
    assert {name for name, _ in packed.named_parameters()} == {name for name, _ in reference.named_parameters()}
    assert {name for name, _ in packed.named_buffers()} == {name for name, _ in reference.named_buffers()}


def test_a_plain_optimizer_step_moves_both_sides_alike(pair):
    packed, reference = pair
    inputs = _batch()
    for model in (packed, reference):
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        optimizer.zero_grad()
        model(**inputs).loss.backward()
        optimizer.step()
    for (name, parameter), (_, reference_parameter) in zip(
        packed.named_parameters(), reference.named_parameters(), strict=True
    ):
        torch.testing.assert_close(parameter, reference_parameter, msg=name)


def test_the_pack_composes_with_the_e4m3_frozen_base(monkeypatch):
    """A swapped base is what the packed path calls, and the two agree where the layer is compared: the e4m3 GEMM
    quantizes its activation per row, so a 1-ulp difference in one layer's output moves a later row's scale, and the
    whole-model loss is compared instead of its logits."""
    monkeypatch.setenv(PACKED_LORA_ENV, "1")
    monkeypatch.setenv("HALO_FP8_FROZEN_BASE", "1")
    packed = _peft_model(hidden_size=512, intermediate_size=1024, attention_heads=8, kv_heads=8).to(torch.bfloat16)
    _draw_adapters(packed)
    reference = copy.deepcopy(packed)
    swapped = swap_frozen_base_linears(packed)
    assert swapped and swap_frozen_base_linears(reference) == swapped
    assert all(isinstance(adapter.base_layer, FrozenBaseFP8Linear) for adapter in _adapters(packed)), (
        "premise: every adapted projection is wide enough for the swap"
    )
    install_packed_lora(packed)
    assert len(_groups(packed)) == 4

    generator = torch.Generator().manual_seed(11)
    hidden = torch.randn(BATCH, SEQ, 512, generator=generator).to(torch.bfloat16)
    for name in ("q_proj", "k_proj", "v_proj"):
        path = f"base_model.model.model.layers.0.self_attn.{name}"
        torch.testing.assert_close(
            packed.get_submodule(path)(hidden).float(),
            reference.get_submodule(path)(hidden).float(),
            rtol=1e-2,
            atol=1e-3,
        )
    inputs = _batch()
    torch.testing.assert_close(packed(**inputs).loss, reference(**inputs).loss, rtol=5e-3, atol=0)


def test_a_merged_adapter_keeps_its_group_on_pefts_forward(monkeypatch):
    monkeypatch.setenv(PACKED_LORA_ENV, "1")
    model = _peft_model()
    merged = next(module for module in model.modules() if isinstance(module, PeftLinear))
    merged.merge()
    install_packed_lora(model)
    owners = sorted(_groups(model))
    assert owners == [
        "base_model.model.model.layers.0.mlp",
        "base_model.model.model.layers.1.mlp",
        "base_model.model.model.layers.1.self_attn",
    ], "layer 0's attention group holds the merged adapter and stays on PEFT's forward"
    assert all(merged is not member for members in _groups(model).values() for member in members)


def test_an_unset_flag_installs_nothing(monkeypatch):
    monkeypatch.delenv(PACKED_LORA_ENV, raising=False)
    model = _peft_model()
    assert install_packed_lora(model) == 0
    assert not _groups(model)


def test_the_install_is_idempotent(pair):
    packed, _ = pair
    assert install_packed_lora(packed) == 0
    assert len(_groups(packed)) == 4


def test_a_member_called_alone_still_matches(pair):
    """The group's GEMM is keyed on the input tensor it packed: any other input is recomputed."""
    packed, reference = pair
    generator = torch.Generator().manual_seed(7)
    hidden = torch.randn(BATCH, SEQ, 32, generator=generator)
    for leaf in ("q_proj", "k_proj", "v_proj"):
        name = f"base_model.model.model.layers.0.self_attn.{leaf}"
        torch.testing.assert_close(packed.get_submodule(name)(hidden), reference.get_submodule(name)(hidden))
    for chunk in hidden.split(1):
        name = "base_model.model.model.layers.0.mlp.gate_proj"
        torch.testing.assert_close(packed.get_submodule(name)(chunk), reference.get_submodule(name)(chunk))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
