"""Muse Glimmer's norms through torch's fused kernel: transformers runs each one as eight eager launches over a full fp32
copy of the activations, four to a decoder layer and again in every checkpoint recompute."""

import torch
import torch.nn.functional as F
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

# The forwards transformers ships, before apply_muse_glimmer_patches replaces them.
UPSTREAM_CENTERED_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward


def _centered_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    """``1 + w`` folded on the fp32 weight, which is where the eager forward multiplies the centering in."""
    return F.rms_norm(x.float(), (x.shape[-1],), 1.0 + self.weight.float(), self.eps).type_as(x)


def _norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """A weightless norm stays at the run dtype: the kernel reduces in fp32 on a bf16 input anyway."""
    shape = (hidden_states.shape[-1],)
    if not self.with_scale:
        return F.rms_norm(hidden_states, shape, None, self.eps)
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
