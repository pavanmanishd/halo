#!/usr/bin/env python
"""Offline GRPO's packed training micro-batch on real ranks: a two-row batch at ``use_chunked_grpo_logprobs`` unset
reaches the backbone as one flattened varlen call and scores each row as its own trimmed forward does, through the
trainer's own scorer, then trains.

    torchrun --nproc_per_node=2 tests/gpu/trainers/grpo/test_offline_grpo_packed_microbatches.py
"""

import math

import torch

from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.runtime.collectives import barrier
from tests.common.distributed import shared_scratch_dir
from tests.common.harness import gpu_test_main
from tests.common.offline_grpo import (
    build_offline_grpo_trainer,
    make_offline_tokenizer,
    mixed_length_groups,
    offline_grpo_config,
    token_logps,
)
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, build_tiny_family_checkpoint
from tests.common.training_checks import step_losses

STEPS = 4
BATCH = 2
SEQUENCE_LENGTH = 64
# Over a bf16 varlen forward's kernel noise, whose log-probs sit several nats deep; a row scored at another row's
# positions, or reading another row's context, moves by whole nats.
ALONE_TOL = 5e-2


@gpu_test_main(exact_world_size=2, prefix="offline_grpo_packed_microbatches")
def run(ctx) -> dict:
    torch.cuda.set_device(ctx.device)
    path = shared_scratch_dir("offline_packed_microbatches")
    tokenizer = make_offline_tokenizer()
    if ctx.rank == 0:
        build_tiny_family_checkpoint(TINY_MOE_FAMILIES["qwen3_moe"], path, tokenizer)
    barrier()

    args = offline_grpo_config(
        ctx.output_dir,
        steps=STEPS,
        save_steps=STEPS,
        seed=0,
        kl_beta=0.0,
        sequence_length=SEQUENCE_LENGTH,
        evaluate=False,
        save=False,
        per_device_train_batch_size=BATCH,
        use_chunked_grpo_logprobs=False,
    )
    train = mixed_length_groups(BATCH * STEPS * ctx.world_size * 2)
    trainer = build_offline_grpo_trainer(ctx, path, ParallelismConfig(), args, train)
    checks = {"packs_multi_row_micro_batches": trainer._packs_microbatches}

    batch = trainer._prepare_inputs(next(iter(trainer.get_train_dataloader())))
    ids, mask, keep = trainer._joined_rows(batch)
    calls = []
    backbone = hidden_state_backbone(trainer.accelerator.unwrap_model(trainer.model))
    forward = backbone.forward
    backbone.forward = lambda *args, **kwargs: calls.append(tuple(kwargs["input_ids"].shape)) or forward(
        *args, **kwargs
    )
    trainer.model.train()
    try:
        with torch.no_grad():
            packed = trainer._get_per_token_logps(trainer.model, ids, mask, keep)
    finally:
        backbone.forward = forward
    log(f"  packed forward calls: {calls}")
    checks["one_flattened_call"] = len(calls) == 1 and calls[0][0] == 1

    worst = 0.0
    with torch.no_grad():
        for row in range(ids.size(0)):
            completion = int(batch["completion_attention_mask"][row].sum())
            alone = token_logps(trainer.model, ids[row][mask[row].bool()].unsqueeze(0))[0, -completion:]
            worst = max(worst, float((packed[row, :completion] - alone).abs().max()))
    log(f"  a packed row against itself alone: {worst:.2e} (tol {ALONE_TOL})")
    checks["a_row_scores_as_it_does_alone"] = worst < ALONE_TOL

    result = trainer.train()
    losses = step_losses(trainer)
    checks["steps_completed"] = result.global_step == STEPS
    checks["losses_finite"] = bool(losses) and all(math.isfinite(loss) for loss in losses)
    return {"checks": checks, "metrics": {"alone_gap": worst, "final_loss": result.training_loss}}


if __name__ == "__main__":
    run()
