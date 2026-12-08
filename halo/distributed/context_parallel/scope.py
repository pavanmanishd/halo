"""Whether a model runs under Ulysses CP, asked of the tree without importing the wrapper that decides it."""

from __future__ import annotations

import torch.nn as nn


class ContextParallelOwnedMixin:
    """Declared by the wrapper a Ulysses run puts above the base model."""


def is_context_parallel_model(model: nn.Module) -> bool:
    """True when a Ulysses wrapper sits anywhere in ``model``'s tree: it patches attention in place, so it need not be
    the root."""
    return any(isinstance(module, ContextParallelOwnedMixin) for module in model.modules())
