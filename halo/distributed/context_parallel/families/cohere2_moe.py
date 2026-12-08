"""Cohere2 MoE (Command A+) attention under Ulysses CP: interleaved fp32 RoPE on the layers that rotate."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn
from transformers.models.cohere2_moe.modeling_cohere2_moe import rotate_half as rotate_interleaved_pairs

from halo.distributed.context_parallel.ulysses_attention import UlyssesAttention


def _apply_interleaved_rope_fp32(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Cohere2 MoE's ``apply_rotary_pos_emb`` on one tensor: interleaved rotary computed in fp32."""
    dtype = x.dtype
    x = x.float()
    rotated = rotate_interleaved_pairs(x)
    return (x * cos + rotated * sin).to(dtype)


class Cohere2MoeUlyssesAttention(UlyssesAttention):
    """Cohere2 MoE (Command A+): interleaved fp32 RoPE on sliding-window layers (and dense-prefix
    ``force_rope`` ones) only; full-attention layers are NoPE."""

    HF_MODULE_NAMES = ("Cohere2MoeAttention",)

    def __init__(self, original_attention: nn.Module, cp_group: dist.ProcessGroup, cp_size: int):
        super().__init__(original_attention, cp_group, cp_size)
        self._use_rope = self.sliding_window is not None or getattr(original_attention, "force_rope", False)

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, rope={self._use_rope}"

    def _apply_rotary(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._use_rope:
            return q, k
        return _apply_interleaved_rope_fp32(q, cos, sin), _apply_interleaved_rope_fp32(k, cos, sin)
