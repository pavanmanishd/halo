"""Mistral4 attention under Ulysses CP: MLA with the position-dependent llama-4 Q scale."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn
from transformers.models.mistral4.modeling_mistral4 import get_llama_4_attn_scale

from halo.distributed.context_parallel.ulysses_attention import MLAUlyssesAttention


class Mistral4UlyssesAttention(MLAUlyssesAttention):
    """Mistral4 (the text backbone of mistral3 VLMs): MLA with Q scaled by the position-dependent llama-4
    factor after RoPE, which ``Mistral4Attention.forward`` applies unconditionally."""

    HF_MODULE_NAMES = ("Mistral4Attention",)

    # ``Mistral4Config`` injects these only when ``rope_parameters`` is None, so a checkpoint shipping its own
    # dict can lack them.
    _SCALE_ROPE_KEYS = ("llama_4_scaling_beta", "original_max_position_embeddings")

    def __init__(self, original_attention: nn.Module, cp_group: dist.ProcessGroup, cp_size: int):
        super().__init__(original_attention, cp_group, cp_size)
        rope_params = getattr(self.config, "rope_parameters", None) or {}
        missing = [key for key in self._SCALE_ROPE_KEYS if rope_params.get(key) is None]
        if missing:
            raise ValueError(
                f"Mistral4 under Context Parallelism cannot resolve the llama-4 attention scale: "
                f"config.rope_parameters is missing {missing}. Add them to rope_parameters "
                f"(model_init_kwargs), or train this checkpoint without CP."
            )
        self._llama_4_scaling_beta = rope_params["llama_4_scaling_beta"]
        self._llama_4_original_max_pe = rope_params["original_max_position_embeddings"]

    def _apply_rotary(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """MLA's RoPE, then Q scaled by the llama-4 factor of each position (upstream's ``[B, 1, S, 1]``, moved
        to ``[B, S, 1, 1]``)."""
        q, k = super()._apply_rotary(q, k, cos, sin, position_ids)
        scale = get_llama_4_attn_scale(position_ids, self._llama_4_scaling_beta, self._llama_4_original_max_pe)
        return q * scale.transpose(1, 2).to(q.dtype), k
