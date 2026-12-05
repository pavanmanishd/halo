"""``run_trainer`` hands the heap the setup built to the permanent generation before the first step, so the collector's
window walks only what the steps create."""

import gc
from types import SimpleNamespace

import pytest
import torch
from transformers import TrainerState

from halo.entrypoints.script import run_trainer


def _context():
    return SimpleNamespace(
        parallelism_config=SimpleNamespace(
            has_ep_group=False,
            is_cp_mode=False,
            is_tp_mode=False,
            is_expert_tp_mode=False,
            is_pp_mode=False,
            data_parallel_size=1,
        ),
        mode_suffix="ddp",
        resume_checkpoint=None,
    )


def test_the_setup_heap_leaves_the_collector_before_the_first_step(monkeypatch):
    """Setup objects live for the whole run, so a window's collection should not scan them: the freeze follows a
    collection of the setup's own garbage, reaches the trainer before its first step, and takes the live heap."""
    order = []
    frozen = {}

    def train(resume_from_checkpoint=None):
        order.append("train")
        frozen["count"] = gc.get_freeze_count()

    trainer = SimpleNamespace(
        callback_handler=SimpleNamespace(callbacks=[]),
        state=TrainerState(max_steps=1),
        model=torch.nn.Module(),
        train=train,
        cleanup_ep=lambda: None,
    )
    before = gc.get_freeze_count()
    collect, freeze = gc.collect, gc.freeze
    monkeypatch.setattr(gc, "collect", lambda: order.append("collect"))
    monkeypatch.setattr(gc, "freeze", lambda: (order.append("freeze"), freeze()))
    try:
        run_trainer(trainer, _context(), method_name="SFT")
    finally:
        monkeypatch.undo()
        assert collect is gc.collect
        gc.unfreeze()
    assert order == ["collect", "freeze", "train"]
    assert frozen["count"] > before


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
