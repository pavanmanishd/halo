"""GPT-OSS attention under Ulysses CP: split-halves RoPE and attention sinks the CP kernels drop."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn

from halo.distributed.context_parallel.ulysses_attention import UlyssesAttention
from halo.models.attention.gpt_oss_sinks import neutralized_sink_floor


class GptOssUlyssesAttention(UlyssesAttention):
    """GPT-OSS: split-halves RoPE, and attention sinks the CP kernels drop, so they must be neutralized."""

    HF_MODULE_NAMES = ("GptOssAttention",)

    def __init__(self, original_attention: nn.Module, cp_group: dist.ProcessGroup, cp_size: int):
        super().__init__(original_attention, cp_group, cp_size)
        self._sinks_checked = False

    @property
    def sinks(self):
        """The wrapped module's sinks, read live: an alias registered here would take the sinks policy's rebind
        while ``original_attention`` kept, and the saves exported, the pretrained tensor."""
        return self.original_attention.sinks

    def _project_qkv(
        self, hidden_states: torch.Tensor, batch_size: int, local_seq_len: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._check_sinks_neutralized()
        return super()._project_qkv(hidden_states, batch_size, local_seq_len)

    def _check_sinks_neutralized(self) -> None:
        """Raise at the first forward unless the sinks are reset (None, or dtype-min): the CP kernels drop them, so
        live sinks would mis-normalize every softmax. Not at construction: the reset runs after the CP wrap."""
        if self._sinks_checked:
            return
        self._sinks_checked = True
        sinks = self.sinks
        if sinks is not None and not torch.all(sinks <= neutralized_sink_floor(sinks)):
            raise ValueError(
                "GPT-OSS under Context Parallelism requires reset sinks (reset_sinks: true): the CP "
                "attention kernels drop the sink column, so non-reset sinks give a wrong softmax "
                "normalization in every layer."
            )

    def _apply_rotary(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``cos``/``sin`` cover half the head dim."""
        return self._rotate_split_halves(q, cos, sin), self._rotate_split_halves(k, cos, sin)

    @staticmethod
    def _rotate_split_halves(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        first_half, second_half = x.chunk(2, dim=-1)
        first_ = first_half * cos - second_half * sin
        second_ = second_half * cos + first_half * sin
        return torch.cat((first_, second_), dim=-1)
