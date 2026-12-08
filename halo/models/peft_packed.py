"""Packed LoRA: the adapter halves of the projections one module feeds the same rows take one ``lora_A`` GEMM, and the
dropout they share runs once over that input. Parameters, the saved state and the optimizer's view stay PEFT's
per-module ``lora_A``/``lora_B`` tensors."""

from __future__ import annotations

import logging
from types import MethodType
from typing import NamedTuple

import torch
import torch.nn.functional as F
from peft.tuners.lora.layer import VARIANT_KWARG_KEYS
from peft.tuners.lora.layer import Linear as PeftLinear
from torch import nn

from halo.env import env_flag
from halo.kernels.lowp.frozen_linear import FrozenBaseFP8Linear
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

PACKED_LORA_ENV = "HALO_PACKED_LORA"

# The projections one module hands the same rows, keyed by the module that owns them: an attention block projects one
# normed hidden state into q, k and v, and an MLP's gate and up halves both read the normed state they combine.
PACKED_GROUPS: dict[str, tuple[str, ...]] = {
    "self_attn": ("q_proj", "k_proj", "v_proj"),
    "mlp": ("gate_proj", "up_proj"),
}

_GROUP_ATTR = "_halo_packed_group"


def enabled() -> bool:
    return env_flag(PACKED_LORA_ENV)


class _Member(NamedTuple):
    layer: PeftLinear
    adapter: str
    offset: int
    width: int


def _refusal(
    layer: PeftLinear, adapter_names: object, variant_kwargs: tuple[str, ...], dtype: torch.dtype
) -> str | None:
    """Why ``layer`` cannot run in a packed group, or ``None`` where it can: PEFT's plain single adapter of a plain
    ``nn.Linear`` base or the e4m3 copy of one, with a bias-free ``lora_B`` and weights that are plain tensors in the
    input's dtype."""
    if layer.disable_adapters:
        return "the adapters are disabled, as a reference pass does"
    if layer.merged:
        return "an adapter is merged into the base weight"
    if adapter_names is not None:
        return "a mixed batch of adapter names"
    if variant_kwargs:
        return f"the LoRA variant argument {variant_kwargs[0]}"
    if len(layer.active_adapters) != 1:
        return f"{len(layer.active_adapters)} active adapters"
    adapter = layer.active_adapters[0]
    if adapter not in layer.lora_A or adapter in layer.lora_variant:
        return f"the active adapter {adapter}, which holds no plain lora_A"
    lora_A, lora_B = layer.lora_A[adapter], layer.lora_B[adapter]
    if lora_B.bias is not None:
        return "a bias on lora_B"
    base = layer.get_base_layer()
    if type(base) is not nn.Linear and type(base) is not FrozenBaseFP8Linear:
        return f"a base layer that is a {type(base).__name__}"
    # A DTensor parameter is a tensor subclass, which this module cannot import to test for.
    if any(type(holder.weight) is not nn.Parameter for holder in (lora_A, lora_B)):
        return "adapter weights that are not plain parameters, as a TP-sharded DTensor is"
    base_dtype = base.weight.dtype if type(base) is nn.Linear else dtype
    if len({dtype, lora_A.weight.dtype, lora_B.weight.dtype, base_dtype}) > 1:
        return f"dtypes that differ (input {dtype}, lora_A {lora_A.weight.dtype}, lora_B {lora_B.weight.dtype})"
    return None


def _shared_dropout(layers: tuple[PeftLinear, ...]) -> nn.Module | str:
    """The dropout module the group's members draw, which is the first member's own so that ``eval()`` and the model's
    mode reach it, or why they cannot share one."""
    dropouts = [layer.lora_dropout[layer.active_adapters[0]] for layer in layers]
    if all(isinstance(dropout, nn.Identity) for dropout in dropouts):
        return dropouts[0]
    if not all(isinstance(dropout, nn.Dropout) for dropout in dropouts):
        return f"a dropout that is a {type(dropouts[0]).__name__}, not one nn.Dropout"
    rates = {dropout.p for dropout in dropouts}
    if len(rates) > 1:
        return f"dropout rates that differ ({sorted(rates)})"
    return dropouts[0]


class _PackedGroup:
    """One group's ``lora_A`` GEMM, taken one member at a time.

    A group's members are called back to back with the same input tensor, so the first call computes every member's
    inner activation in one GEMM and each later one takes its own columns out of it. A member called with another input
    recomputes the group's GEMM for that input: packing is an optimization of the shared case, never a precondition for
    a correct one.
    """

    def __init__(self, owner: str, members: tuple[_Member, ...], dropout: nn.Module):
        self.owner = owner
        self.members = members
        self.dropout = dropout
        self.in_features = members[0].layer.in_features
        self.width = members[-1].offset + members[-1].width
        self._input: torch.Tensor | None = None
        self._inner: torch.Tensor | None = None
        self._waiting = 0

    def _compute(self, x: torch.Tensor) -> torch.Tensor:
        dropped = x if isinstance(self.dropout, nn.Identity) else self.dropout(x)
        weights = torch.cat([member.layer.lora_A[member.adapter].weight for member in self.members], dim=0)
        return F.linear(dropped.reshape(-1, self.in_features), weights)

    def _inner_for(self, member: _Member, x: torch.Tensor) -> torch.Tensor:
        if self._inner is None or self._input is not x or not self._waiting:
            self._input, self._inner, self._waiting = x, self._compute(x), len(self.members)
        inner = self._inner.narrow(-1, member.offset, member.width)
        self._waiting -= 1
        if not self._waiting:
            self._input = self._inner = None
        return inner

    def forward(
        self, layer: PeftLinear, member: _Member, x: torch.Tensor, *args: object, **kwargs: object
    ) -> torch.Tensor:
        """``layer``'s base output plus its adapter delta, whose ``lora_A`` half came out of the group's GEMM.

        The delta lands in the base's output in place: ``torch.addmm`` copies its ``input`` into a fresh result, a second
        pass over every byte the base's GEMM just wrote, and the same GEMM with ``beta=1`` reads that output where it
        stands."""
        fused = layer.base_layer(x, *args, **kwargs)
        fused.reshape(-1, layer.out_features).addmm_(
            self._inner_for(member, x),
            layer.lora_B[member.adapter].weight.t(),
            beta=1.0,
            alpha=layer.scaling[member.adapter],
        )
        return fused


def _members(layers: tuple[PeftLinear, ...]) -> tuple[_Member, ...]:
    members, offset = [], 0
    for layer in layers:
        rank = layer.lora_A[layer.active_adapters[0]].weight.shape[0]
        members.append(_Member(layer, layer.active_adapters[0], offset, rank))
        offset += rank
    return tuple(members)


def _patched_forward(group: _PackedGroup, member: _Member, original):
    def forward(self, x, *args, **kwargs):
        adapter_names = kwargs.pop("adapter_names", None)
        variant_kwargs = tuple(key for key in VARIANT_KWARG_KEYS if key in kwargs)
        if _refusal(self, adapter_names, variant_kwargs, x.dtype) is None:
            return group.forward(self, member, x, *args, **kwargs)
        if adapter_names is not None:
            kwargs["adapter_names"] = adapter_names
        return original(self, x, *args, **kwargs)

    return forward


def _group_refusal(layers: tuple[PeftLinear, ...]) -> str | None:
    """Why the members of one owner's group cannot be packed together, or ``None`` where they can."""
    for layer in layers:
        reason = _refusal(layer, None, (), layer.lora_A[layer.active_adapters[0]].weight.dtype)
        if reason is not None:
            return reason
    if len({layer.in_features for layer in layers}) > 1:
        return f"inputs of different widths ({sorted({layer.in_features for layer in layers})})"
    if len({layer.lora_A[layer.active_adapters[0]].weight.dtype for layer in layers}) > 1:
        return "adapter weights of different dtypes"
    dropout = _shared_dropout(layers)
    if isinstance(dropout, str):
        return dropout
    return None


def _group_of(owner: str) -> tuple[str, str] | None:
    """``(owner, group)`` for the nearest owner component ``PACKED_GROUPS`` names, or ``None``: a checkpoint may put
    the attention under an inner module of its own, as Muse Glimmer's ``self_attn.original_attention`` does."""
    prefix = owner
    while True:
        prefix, _, leaf = prefix.rpartition(".")
        if leaf in PACKED_GROUPS:
            return owner, leaf
        if not prefix:
            return None


def _candidate_groups(model: nn.Module) -> dict[tuple[str, str], tuple[PeftLinear, ...]]:
    """Each owner's group of adapter layers, in the order ``PACKED_GROUPS`` declares its leaves."""
    found: dict[tuple[str, str], dict[str, PeftLinear]] = {}
    for name, module in model.named_modules():
        if not isinstance(module, PeftLinear):
            continue
        owner, _, leaf = name.rpartition(".")
        located = _group_of(owner)
        if located is not None and leaf in PACKED_GROUPS[located[1]]:
            found.setdefault(located, {})[leaf] = module
    return {
        key: tuple(layers[leaf] for leaf in PACKED_GROUPS[key[1]] if leaf in layers)
        for key, layers in found.items()
        if len(layers) > 1
    }


def install_packed_lora(model: nn.Module) -> int:
    """Run every eligible group of adapters through one packed ``lora_A`` GEMM; returns how many groups it packed.
    Idempotent, and inert unless :data:`PACKED_LORA_ENV` is set. A group that cannot pack keeps PEFT's own forward and
    is counted by the reason it gave."""
    if not enabled():
        return 0
    set_aside: dict[str, int] = {}
    packed = 0
    for (owner, _), layers in _candidate_groups(model).items():
        if any(getattr(layer, _GROUP_ATTR, None) is not None for layer in layers):
            continue
        reason = _group_refusal(layers)
        if reason is not None:
            set_aside[reason] = set_aside.get(reason, 0) + 1
            continue
        members, dropout = _members(layers), _shared_dropout(layers)
        plan = _PackedGroup(owner, members, dropout)
        for member in members:
            member.layer.forward = MethodType(_patched_forward(plan, member, member.layer.forward), member.layer)
            setattr(member.layer, _GROUP_ATTR, plan)
        packed += 1
    if is_global_main_process():
        logger.info(
            "Packed %d LoRA groups into one lora_A GEMM each, since %s; left on PEFT's forward: %s.",
            packed,
            PACKED_LORA_ENV,
            ", ".join(f"{count} {reason}" for reason, count in sorted(set_aside.items())) or "none",
        )
    return packed
