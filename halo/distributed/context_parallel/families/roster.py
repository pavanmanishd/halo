"""The CP family roster: the HF class each wrapper claims and the family module that holds it.

A claim resolves to its module on first lookup, so no family module imports an HF model file a run does not patch."""

from halo.subclass_registry import DottedClaimMap

# HF attention class name -> (family module, the Ulysses wrapper class in it).
_ATTENTION_CLAIMS: dict[str, tuple[str, str]] = {
    "Qwen3MoeAttention": ("qwen3", "Qwen3MoeUlyssesAttention"),
    "Qwen3Attention": ("qwen3", "Qwen3MoeUlyssesAttention"),
    "Qwen3VLTextAttention": ("qwen3", "Qwen3MoeUlyssesAttention"),
    "Qwen3_5MoeAttention": ("qwen3_5", "Qwen3_5MoeUlyssesAttention"),
    "Qwen3_5Attention": ("qwen3_5", "Qwen3_5MoeUlyssesAttention"),
    "MuseGlimmerTextAttention": ("muse_glimmer", "MuseGlimmerUlyssesAttention"),
    "GptOssAttention": ("gpt_oss", "GptOssUlyssesAttention"),
    "Cohere2MoeAttention": ("cohere2_moe", "Cohere2MoeUlyssesAttention"),
    "BailingMoeV2Attention": ("bailing", "BailingMoeV2UlyssesAttention"),
    "BailingMoeV2FlashAttention2": ("bailing", "BailingMoeV2UlyssesAttention"),
    "BailingMoeV2SdpaAttention": ("bailing", "BailingMoeV2UlyssesAttention"),
    "Mistral4Attention": ("mistral4", "Mistral4UlyssesAttention"),
    "Glm4MoeLiteAttention": ("glm4_moe_lite", "Glm4MoeLiteUlyssesAttention"),
}

# The dense Qwen3.5/3.6 GatedDeltaNet layer the hybrid route exchanges full rows for.
_GATED_DELTA_CLAIMS: dict[str, tuple[str, str]] = {
    "Qwen3_5GatedDeltaNet": ("qwen3_5", "Qwen3_5UlyssesGatedDelta"),
}

ULYSSES_ATTENTION_MAP = DottedClaimMap(_ATTENTION_CLAIMS, package=__package__)
ULYSSES_GATED_DELTA_MAP = DottedClaimMap(_GATED_DELTA_CLAIMS, package=__package__)
