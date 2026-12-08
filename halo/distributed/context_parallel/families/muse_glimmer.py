"""Muse Glimmer attention under Ulysses CP: per-head QK RMS norm, a Q scale and an output gate."""

from __future__ import annotations

import torch

from halo.distributed.context_parallel.ulysses_attention import UlyssesAttention


class MuseGlimmerUlyssesAttention(UlyssesAttention):
    """Muse Glimmer: one weightless RMS norm over each Q and K head, Q then scaled by ``qk_scale_factor``, and the
    output gated by ``sigmoid(gate_proj(hidden))`` before ``o_proj``. Its decoder hands a NoPE layer no position
    embeddings, so the base rotates only the RoPE layers."""

    HF_MODULE_NAMES = ("MuseGlimmerTextAttention",)
    ROTATES_ONLY_GIVEN_POSITIONS = True

    def _project_qkv(
        self, hidden_states: torch.Tensor, batch_size: int, local_seq_len: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        attn = self.original_attention
        query, key, value = super()._project_qkv(hidden_states, batch_size, local_seq_len)
        return attn.qk_norm(query) * attn.qk_scale_factor, attn.qk_norm(key), value, attn.gate_proj(hidden_states)

    def _post_attention(self, attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return attn_output * torch.sigmoid(gate)
