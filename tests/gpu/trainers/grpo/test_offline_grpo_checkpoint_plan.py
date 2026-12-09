#!/usr/bin/env python
"""Offline GRPO's checkpointing plan on one GPU: a tiny Qwen3's worst micro-batch fits the device's budget, so the plan
leaves every decoder layer plain, and the three steps that follow hold the same losses and gradient norms as the fully
checkpointed run of the same seed. Each batch size runs both sides in one process, the opt-out switch being what keeps
the configured policy."""

import math
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.distributed import cleanup_dirs, shared_scratch_dir
from tests.common.harness import gpu_test_main
from tests.common.memory import cleanup_memory
from tests.common.offline_grpo import make_offline_tokenizer, offline_grpo_config, offline_grpo_dataset
from tests.common.rank_log import log

STEPS = 3
SEED = 42
GROUPS = 8
SEQUENCE_LENGTH = 32
BATCH_SIZES = (1, 2)
LOSS_RTOL = 1e-3
GRAD_NORM_RTOL = 5e-3
ABS_TOL = 1e-4


def _save_base(path: str) -> None:
    fast = make_offline_tokenizer()
    torch.manual_seed(SEED)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=len(fast),
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            max_position_embeddings=128,
            tie_word_embeddings=False,
            pad_token_id=fast.pad_token_id,
            eos_token_id=fast.eos_token_id,
        )
    )
    model.to(torch.bfloat16).save_pretrained(path)
    fast.save_pretrained(path)


def _config(output_dir: str, batch_size: int) -> OfflineGRPOConfig:
    return offline_grpo_config(
        output_dir,
        steps=STEPS,
        save_steps=STEPS,
        seed=SEED,
        kl_beta=0.0,
        learning_rate=1e-6,
        sequence_length=SEQUENCE_LENGTH,
        evaluate=False,
        save=False,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        loss_type="dapo",
        initial_min_log_prob=-0.5,
        use_chunked_grpo_logprobs=False,
        max_grad_norm=1.0,
        logging_nan_inf_filter=False,
    )


def _train(planned: bool, batch_size: int, checkpoint: str, train_dataset, output_dir: str) -> dict:
    if planned:
        os.environ.pop("HALO_OFFLINE_GC_PLAN", None)
    else:
        os.environ["HALO_OFFLINE_GC_PLAN"] = "0"
    torch.manual_seed(SEED)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa")
    args = _config(os.path.join(output_dir, f"{'planned' if planned else 'checkpointed'}-bs{batch_size}"), batch_size)
    trainer = OfflineGRPOTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        processing_class=AutoTokenizer.from_pretrained(checkpoint),
        parallelism_config=ParallelismConfig(),
    )
    graphs = trainer._row_step_graphs
    trainer.train()
    layers = plan_layers(trainer.model)
    checkpointed = sum(layer.gradient_checkpointing for layer in layers)
    reading = {
        "logs": [entry for entry in trainer.state.log_history if "loss" in entry],
        "checkpointed": checkpointed,
        "layers": len(layers),
        "captured": graphs is not None and graphs.captured,
    }
    del trainer, model
    cleanup_memory()
    return reading


def _close(checks: dict[str, bool], name: str, planned: float, kept: float, rtol: float) -> None:
    checks[name] = math.isclose(planned, kept, rel_tol=rtol, abs_tol=ABS_TOL)
    if not checks[name]:
        log(f"  FAIL {name}: planned {planned:.6g} checkpointed {kept:.6g}, |diff| {abs(planned - kept):.3g}")


def run(ctx) -> dict:
    torch.set_float32_matmul_precision("highest")
    output_dir = shared_scratch_dir("offline_grpo_checkpoint_plan")
    ctx.on_teardown(lambda: cleanup_dirs(output_dir))
    checkpoint = os.path.join(output_dir, "base")
    _save_base(checkpoint)
    train_dataset = offline_grpo_dataset(GROUPS)

    checks: dict[str, bool] = {}
    for batch_size in BATCH_SIZES:
        planned = _train(True, batch_size, checkpoint, train_dataset, output_dir)
        kept = _train(False, batch_size, checkpoint, train_dataset, output_dir)
        prefix = f"bs{batch_size}"
        batch_checks = {
            f"{prefix}_plan_leaves_every_layer_plain": planned["checkpointed"] == 0,
            f"{prefix}_optout_checkpoints_every_layer": kept["checkpointed"] == kept["layers"] and kept["layers"] > 0,
            f"{prefix}_same_step_count": len(planned["logs"]) == len(kept["logs"]) == STEPS,
        }
        if batch_size == 1:
            batch_checks["one_row_graphs_capture_under_the_plan"] = planned["captured"]
        for name, ok in batch_checks.items():
            if not ok:
                log(
                    f"  FAIL {name}: plan checkpointed {planned['checkpointed']} of {planned['layers']} layers, "
                    f"opt-out {kept['checkpointed']} of {kept['layers']}, {len(planned['logs'])} planned / "
                    f"{len(kept['logs'])} opt-out steps of {STEPS}, captured {planned['captured']}"
                )
        checks |= batch_checks
        for step, (plan_step, kept_step) in enumerate(zip(planned["logs"], kept["logs"], strict=False), start=1):
            log(
                f"  {prefix} step {step}: loss planned {plan_step['loss']:.6f} checkpointed {kept_step['loss']:.6f}, "
                f"grad_norm planned {plan_step['grad_norm']:.5f} checkpointed {kept_step['grad_norm']:.5f}"
            )
            _close(checks, f"{prefix}_step{step}_loss", plan_step["loss"], kept_step["loss"], LOSS_RTOL)
            _close(
                checks,
                f"{prefix}_step{step}_grad_norm",
                plan_step["grad_norm"],
                kept_step["grad_norm"],
                GRAD_NORM_RTOL,
            )
    return {"checks": checks, "metrics": {}}


main = gpu_test_main(exact_world_size=1, prefix="offline_grpo_checkpoint_plan")(run)

if __name__ == "__main__":
    main()
