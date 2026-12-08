"""Qwen3 / Qwen3-MoE / Qwen3-VL text attention under Ulysses CP."""

from __future__ import annotations

import torch

from halo.distributed.context_parallel.ulysses_attention import UlyssesAttention


class Qwen3MoeUlyssesAttention(UlyssesAttention):
    """Qwen3 / Qwen3-MoE / Qwen3-VL text: Q/K RMSNorm after the projection, rotate-half RoPE."""

    HF_MODULE_NAMES = ("Qwen3MoeAttention", "Qwen3Attention", "Qwen3VLTextAttention")

    def _project_qkv(
        self, hidden_states: torch.Tensor, batch_size: int, local_seq_len: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn = self.original_attention
        query_states = attn.q_norm(attn.q_proj(hidden_states).view(batch_size, local_seq_len, -1, self.head_dim))
        return query_states, *self._project_kv(hidden_states, batch_size, local_seq_len)

    def _project_kv(
        self, hidden_states: torch.Tensor, batch_size: int, local_seq_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn = self.original_attention
        shape = (batch_size, local_seq_len, -1, self.head_dim)
        return attn.k_norm(attn.k_proj(hidden_states).view(shape)), attn.v_proj(hidden_states).view(shape)
