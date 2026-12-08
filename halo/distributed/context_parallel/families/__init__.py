"""Per-family Ulysses attention and hybrid sequence-layer wrappers: one module per HF family, claimed by HF class name in
``roster``."""

from halo.distributed.context_parallel.families.roster import (  # noqa: F401
    ULYSSES_ATTENTION_MAP,
    ULYSSES_GATED_DELTA_MAP,
)
