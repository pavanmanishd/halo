#!/usr/bin/env python
"""Offline GRPO at one row per micro-batch on one GPU, with the captured row-step graphs and with the eager step from
the same seed: the graphed run captures, and its per-step losses and gradient norms follow the eager run's. The model
trains in fp32 at full matmul precision: in bf16 the head's logits round differently at the padded row's GEMM shape, and
that rounding alone moves a short row's gradient norm by several percent. A third pair replays the same rows from a
captured flash step against the eager SDPA step, both in bf16 as flash requires: the first step under a bf16
tolerance, and the loss mean over every step."""

import math
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.datasets import create_offline_grpo_dataset
from tests.common.distributed import cleanup_dirs, shared_scratch_dir
from tests.common.harness import gpu_test_main
from tests.common.memory import cleanup_memory
from tests.common.models import QWEN3_0_6B
from tests.common.packed_flash_varlen import use_flash
from tests.common.rank_log import log

MAX_STEPS = 12
FLASH_STEPS = 6
SEED = 42
LOSS_RTOL = 1e-3
GRAD_NORM_RTOL = 5e-3
ABS_TOL = 1e-4
# A flash kernel sums the same products in another order than SDPA's mem-efficient one, in bf16.
BF16_LOSS_RTOL = 5e-3
BF16_GRAD_NORM_RTOL = 5e-2
BF16_LOSS_MEAN_ATOL = 5e-3
FLASH = "flash_attention_2"


class _StepClock(TrainerCallback):
    def __init__(self):
        self.ends: list[float] = []

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        self.ends.append(time.perf_counter())


def _train(
    graphs: bool,
    tokenizer,
    train_dataset,
    output_dir: str,
    *,
    attn_implementation: str = "sdpa",
    dtype: torch.dtype = torch.float32,
    max_steps: int = MAX_STEPS,
) -> tuple[list[dict], float, bool, bool]:
    """One run's step entries, its steady step time, whether the graphs captured, and whether a captured row took a
    varlen set."""
    os.environ["HALO_ROW_STEP_GRAPHS"] = "1" if graphs else "0"
    torch.manual_seed(SEED)
    model = AutoModelForCausalLM.from_pretrained(QWEN3_0_6B, dtype=dtype, attn_implementation=attn_implementation)
    if attn_implementation != "sdpa":
        # What the load applies: transformers' packing probe skipped in mask construction, which a capture cannot make.
        use_flash(model.config, attn_implementation)
    precision = "bf16" if dtype is torch.bfloat16 else "fp32"
    config = OfflineGRPOConfig(
        output_dir=os.path.join(output_dir, f"{precision}-{attn_implementation}-{'graphs' if graphs else 'eager'}"),
        max_steps=max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=1e-6,
        lr_scheduler_type="constant",
        max_grad_norm=1.0,
        seed=SEED,
        data_seed=SEED,
        bf16=dtype is torch.bfloat16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch_fused",
        use_liger_kernel=True,
        loss_type="dapo",
        initial_min_log_prob=-0.5,
        max_prompt_length=256,
        max_completion_length=256,
        train_sampling_strategy="sequential",
        logging_steps=1,
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
        logging_nan_inf_filter=False,
    )
    clock = _StepClock()
    trainer = OfflineGRPOTrainer(
        model=model,
        args=config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        parallelism_config=ParallelismConfig(),
        callbacks=[clock],
    )
    trainer.train()
    logs = [entry for entry in trainer.state.log_history if "loss" in entry]
    steady = (clock.ends[-1] - clock.ends[2]) / (len(clock.ends) - 3)
    graphs_captured = trainer._row_step_graphs is not None and trainer._row_step_graphs.captured
    varlen_handed = bool(
        graphs_captured and any(row.inputs.varlen_kwargs for row in trainer._row_step_graphs._rows.values())
    )
    del trainer, model
    cleanup_memory()
    return logs, steady, graphs_captured, varlen_handed


def _close(checks: dict[str, bool], name: str, value: float, reference: float, rtol: float) -> None:
    checks[name] = math.isclose(value, reference, rel_tol=rtol, abs_tol=ABS_TOL)
    if not checks[name]:
        log(
            f"  FAIL {name}: {value:.6g} against {reference:.6g}, |diff| {abs(value - reference):.3g} over rtol {rtol}"
        )


def run(ctx) -> dict:
    torch.set_float32_matmul_precision("highest")
    output_dir = shared_scratch_dir("offline_grpo_row_graphs")
    ctx.on_teardown(lambda: cleanup_dirs(output_dir))
    tokenizer = AutoTokenizer.from_pretrained(QWEN3_0_6B)
    train_dataset = create_offline_grpo_dataset(tokenizer, 64, seed=SEED)

    eager_logs, eager_step_s, eager_captured, _ = _train(False, tokenizer, train_dataset, output_dir)
    graph_logs, graph_step_s, graph_captured, _ = _train(True, tokenizer, train_dataset, output_dir)

    checks = {
        "graphs_captured": graph_captured,
        "eager_kept_eager": not eager_captured,
        "same_step_count": len(graph_logs) == len(eager_logs) == MAX_STEPS,
        "losses_finite": all(math.isfinite(entry["loss"]) for entry in graph_logs),
    }
    for name, ok in checks.items():
        if not ok:
            log(
                f"  FAIL {name}: graphs captured {graph_captured}, eager captured {eager_captured}, "
                f"steps {len(graph_logs)} graphed / {len(eager_logs)} eager of {MAX_STEPS}"
            )
    for step, (graph, eager) in enumerate(zip(graph_logs, eager_logs, strict=False), start=1):
        log(
            f"  step {step}: loss graphs {graph['loss']:.6f} eager {eager['loss']:.6f}, "
            f"grad_norm graphs {graph['grad_norm']:.5f} eager {eager['grad_norm']:.5f}"
        )
        _close(checks, f"step{step}_loss", graph["loss"], eager["loss"], LOSS_RTOL)
        _close(checks, f"step{step}_grad_norm", graph["grad_norm"], eager["grad_norm"], GRAD_NORM_RTOL)
    log(f"  steady step: graphs {graph_step_s * 1e3:.1f} ms, eager {eager_step_s * 1e3:.1f} ms")

    sdpa_logs, _, _, _ = _train(
        False, tokenizer, train_dataset, output_dir, dtype=torch.bfloat16, max_steps=FLASH_STEPS
    )
    flash_logs, _, flash_captured, flash_varlen = _train(
        True,
        tokenizer,
        train_dataset,
        output_dir,
        attn_implementation=FLASH,
        dtype=torch.bfloat16,
        max_steps=FLASH_STEPS,
    )
    checks["flash_captured"] = flash_captured
    checks["flash_hands_a_varlen_set"] = flash_varlen
    checks["flash_same_step_count"] = len(flash_logs) == len(sdpa_logs) == FLASH_STEPS
    for name in ("flash_captured", "flash_hands_a_varlen_set", "flash_same_step_count"):
        if not checks[name]:
            log(f"  FAIL {name}: captured {flash_captured}, varlen set {flash_varlen}, {len(flash_logs)} steps")
    for step, (flash, sdpa) in enumerate(zip(flash_logs, sdpa_logs, strict=False), start=1):
        log(
            f"  step {step}: loss flash {flash['loss']:.6f} sdpa {sdpa['loss']:.6f}, "
            f"grad_norm flash {flash['grad_norm']:.5f} sdpa {sdpa['grad_norm']:.5f}"
        )
    # Past the first update the two kernels' bf16 rounding compounds through the weights, so later steps are held to
    # the mean, as the reference benchmarks hold a run's loss series.
    if flash_logs and sdpa_logs:
        _close(checks, "flash_step1_loss", flash_logs[0]["loss"], sdpa_logs[0]["loss"], BF16_LOSS_RTOL)
        _close(
            checks, "flash_step1_grad_norm", flash_logs[0]["grad_norm"], sdpa_logs[0]["grad_norm"], BF16_GRAD_NORM_RTOL
        )
        flash_mean = sum(entry["loss"] for entry in flash_logs) / len(flash_logs)
        sdpa_mean = sum(entry["loss"] for entry in sdpa_logs) / len(sdpa_logs)
        checks["flash_loss_mean"] = abs(flash_mean - sdpa_mean) <= BF16_LOSS_MEAN_ATOL
        if not checks["flash_loss_mean"]:
            log(f"  FAIL flash_loss_mean: {flash_mean:.6g} against {sdpa_mean:.6g}, over {BF16_LOSS_MEAN_ATOL}")
    return {"checks": checks, "metrics": {"graph_step_ms": graph_step_s * 1e3, "eager_step_ms": eager_step_s * 1e3}}


main = gpu_test_main(exact_world_size=1, prefix="offline_grpo_row_graphs")(run)

if __name__ == "__main__":
    main()
