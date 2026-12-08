"""Muse Glimmer's norms through torch's fused kernel: transformers runs each one as eight eager launches over a full fp32
copy of the activations, four to a decoder layer and again in every checkpoint recompute.

The fused kernel reads one dtype on both operands, so the ``1 + w`` sandwich's fp32 weight is what put an fp32 copy of
the activations in front of it and a cast back behind it. ``HALO_NORM_WEIGHT_RUN_DTYPE`` keeps that weight in the run
dtype instead, which lets the kernel read the activations where they are.
"""

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

NORM_WEIGHT_RUN_DTYPE_ENV = "HALO_NORM_WEIGHT_RUN_DTYPE"

# The forwards transformers ships, before apply_muse_glimmer_patches replaces them.
UPSTREAM_CENTERED_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward

_CACHED_WEIGHT = "_halo_norm_weight_run_dtype"


def run_dtype_weight_enabled() -> bool:
    return env_flag(NORM_WEIGHT_RUN_DTYPE_ENV)


def _weight_in(norm: nn.Module, offset: float, dtype: torch.dtype) -> torch.Tensor:
    """``offset + weight`` rounded to ``dtype``, rebuilt when the weight is replaced or stepped in place.

    Rounding the weight costs the one ulp bf16 has and buys back two passes over the whole activation: the fp32 copy the
    kernel would otherwise need and the cast back to the run dtype. The cache follows the weight's identity, storage and
    version counter, so a trainer that steps the norm's weight in place sees the update on the next forward.
    """
    if type(norm.weight.data) is not torch.Tensor:
        # A TP shard's weight is a DTensor, with no one storage to key a cache on: it derives per call.
        return (offset + norm.weight.detach().float()).to(dtype)
    key = (id(norm.weight), norm.weight.data_ptr(), norm.weight._version, offset, dtype)
    cached = norm.__dict__.get(_CACHED_WEIGHT)
    if cached is not None and cached[0] == key:
        return cached[1]
    weight = (offset + norm.weight.detach().float()).to(dtype)
    norm.__dict__[_CACHED_WEIGHT] = (key, weight)
    return weight


def _centered_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    """``1 + w`` folded on the fp32 weight, which is where the eager forward multiplies the centering in."""
    shape = (x.shape[-1],)
    if x.dtype is not torch.float32 and run_dtype_weight_enabled():
        return F.rms_norm(x, shape, _weight_in(self, 1.0, x.dtype), self.eps)
    return F.rms_norm(x.float(), shape, 1.0 + self.weight.float(), self.eps).type_as(x)


def _norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """A weightless norm stays at the run dtype: the kernel reduces in fp32 on a bf16 input anyway."""
    shape = (hidden_states.shape[-1],)
    if not self.with_scale:
        return F.rms_norm(hidden_states, shape, None, self.eps)
    if hidden_states.dtype is not torch.float32 and run_dtype_weight_enabled():
        return F.rms_norm(hidden_states, shape, _weight_in(self, 0.0, hidden_states.dtype), self.eps)
    return F.rms_norm(hidden_states.float(), shape, self.weight.float(), self.eps).type_as(hidden_states)


def apply_muse_glimmer_patches() -> None:
    """Idempotent."""
    centered = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    plain = modeling_muse_glimmer.MuseGlimmerRMSNorm
    if centered.forward is _centered_norm_forward:
        return
    verify_upstream_parameters(centered.forward, ("self", "x"), "_centered_norm_forward")
    verify_upstream_parameters(plain.forward, ("self", "hidden_states"), "_norm_forward")
    patch_layer_forward(centered, _centered_norm_forward)
    patch_layer_forward(plain, _norm_forward)
