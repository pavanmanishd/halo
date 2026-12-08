"""GLM4 MoE Lite attention under Ulysses CP."""

from __future__ import annotations

from halo.distributed.context_parallel.ulysses_attention import MLAUlyssesAttention


class Glm4MoeLiteUlyssesAttention(MLAUlyssesAttention):
    """GLM4 MoE Lite: plain MLA."""

    HF_MODULE_NAMES = ("Glm4MoeLiteAttention",)
