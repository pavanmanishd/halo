"""Bailing MoE / Ling 2.0 (v4-era remote code) attention under Ulysses CP."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn

from halo.distributed.context_parallel.ulysses_attention import UlyssesAttention


class BailingMoeV2UlyssesAttention(UlyssesAttention):
    """Bailing MoE / Ling 2.0 (v4-era remote code): fused ``query_key_value``, optional Q/K RMSNorm, partial rotary,
    ``dense`` output, three-value return. ``reject_unsupported_ulysses_model`` refuses the same-named LA-2 sibling."""

    HF_MODULE_NAMES = ("BailingMoeV2Attention", "BailingMoeV2FlashAttention2", "BailingMoeV2SdpaAttention")

    # The remote code declares only the v4 ``_supports_flash_attn_2``, so every Bailing run is labelled sdpa;
    # the geometry (uniform head_dim GQA, no sinks, no additive bias) is what CP's flash kernel needs.
    REQUIRES_FLASH_ATTN_LABEL = False

    OUTPUT_PROJECTION = "dense"

    def __init__(self, original_attention: nn.Module, cp_group: dist.ProcessGroup, cp_size: int):
        super().__init__(original_attention, cp_group, cp_size)
        self.use_qk_norm = bool(getattr(self.config, "use_qk_norm", False))

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, use_qk_norm={self.use_qk_norm}"

    def _resolve_scaling(self) -> float:
        return self.head_dim**-0.5

    def _project_qkv(
        self, hidden_states: torch.Tensor, batch_size: int, local_seq_len: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn = self.original_attention

        qkv = attn.query_key_value(hidden_states).view(
            batch_size, local_seq_len, self.num_q_heads + 2 * self.num_kv_heads, self.head_dim
        )
        query, key, value = qkv.split([self.num_q_heads, self.num_kv_heads, self.num_kv_heads], dim=-2)

        if self.use_qk_norm:
            query, key = attn.query_layernorm(query), attn.key_layernorm(key)
        return query, key, value

    def forward(
        self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor], **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor | None, object]:
        """The base forward in the v4 return contract: Bailing's decoder and MTP layers unpack
        ``(hidden_states, attn_weights, present_key_value)``. CP never writes the cache handed back."""
        attn_output, attn_weights = super().forward(hidden_states, position_embeddings, **kwargs)
        return attn_output, attn_weights, kwargs.get("past_key_value")
