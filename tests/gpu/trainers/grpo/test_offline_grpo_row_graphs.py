#!/usr/bin/env python
"""Offline GRPO at one row per micro-batch on one GPU, with the captured row-step graphs and with the eager step from
the same seed: the graphed run captures, and its per-step losses and gradient norms follow the eager run's."""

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
from tests.common.rank_log import log

MAX_STEPS = 12
SEED = 42
# bf16 GEMMs pick kernels by row count, and a padded row has more rows than the eager one.
LOSS_RTOL = 2e-2
GRAD_NORM_RTOL = 5e-2


class _StepClock(TrainerCallback):
    def __init__(self):
        self.ends: list[float] = []

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        self.ends.append(time.perf_counter())


def _train(graphs: bool, tokenizer, train_dataset, output_dir: str) -> tuple[list[dict], float, bool]:
    os.environ["HALO_ROW_STEP_GRAPHS"] = "1" if graphs else "0"
    torch.manual_seed(SEED)
    model = AutoModelForCausalLM.from_pretrained(QWEN3_0_6B, dtype=torch.bfloat16, attn_implementation="sdpa")
    config = OfflineGRPOConfig(
        output_dir=os.path.join(output_dir, "graphs" if graphs else "eager"),
        max_steps=MAX_STEPS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=1e-6,
        lr_scheduler_type="constant",
        max_grad_norm=1.0,
        seed=SEED,
        data_seed=SEED,
        bf16=True,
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
    captured = trainer._row_step_graphs is not None and trainer._row_step_graphs.captured
    del trainer, model
    cleanup_memory()
    return logs, steady, captured


def run(ctx) -> dict:
    output_dir = shared_scratch_dir("offline_grpo_row_graphs")
    ctx.on_teardown(lambda: cleanup_dirs(output_dir))
    tokenizer = AutoTokenizer.from_pretrained(QWEN3_0_6B)
    train_dataset = create_offline_grpo_dataset(tokenizer, 64, seed=SEED)

    eager_logs, eager_step_s, eager_captured = _train(False, tokenizer, train_dataset, output_dir)
    graph_logs, graph_step_s, graph_captured = _train(True, tokenizer, train_dataset, output_dir)

    checks = {
        "graphs_captured": graph_captured,
        "eager_kept_eager": not eager_captured,
        "same_step_count": len(graph_logs) == len(eager_logs) == MAX_STEPS,
        "losses_finite": all(math.isfinite(entry["loss"]) for entry in graph_logs),
    }
    for step, (graph, eager) in enumerate(zip(graph_logs, eager_logs, strict=False), start=1):
        log(
            f"  step {step}: loss graphs {graph['loss']:.6f} eager {eager['loss']:.6f}, "
            f"grad_norm graphs {graph['grad_norm']:.5f} eager {eager['grad_norm']:.5f}"
        )
        checks[f"step{step}_loss"] = math.isclose(graph["loss"], eager["loss"], rel_tol=LOSS_RTOL, abs_tol=1e-3)
        checks[f"step{step}_grad_norm"] = math.isclose(
            graph["grad_norm"], eager["grad_norm"], rel_tol=GRAD_NORM_RTOL, abs_tol=1e-3
        )
    log(f"  steady step: graphs {graph_step_s * 1e3:.1f} ms, eager {eager_step_s * 1e3:.1f} ms")
    return {"checks": checks, "metrics": {"graph_step_ms": graph_step_s * 1e3, "eager_step_ms": eager_step_s * 1e3}}


main = gpu_test_main(exact_world_size=1, prefix="offline_grpo_row_graphs")(run)

if __name__ == "__main__":
    main()
