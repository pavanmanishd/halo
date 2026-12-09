# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): other
- Reference row (optimization tracks): qwen3-4b-offline-grpo-1gpu
- Best-use tracks: modal
- Team lead: @pavanmanishd
- Branch of the public fork that holds the final code: opt-hf-final

## What changed and why

Offline GRPO's step on one GPU is dominated by per-row attention and by the optimizer's launch.
`halo/trainers/grpo/offline/packed_rows.py` sends each multi-row training micro-batch to the backbone as one varlen
FlashAttention 3 call, and `halo/trainers/grpo/offline/row_graphs.py` replays the batch-1 step from CUDA graphs
captured at the first step. `halo/optimizers/adamw_bf16.py` runs its multi-tensor launch on Hopper and keeps its
launch tables. `halo/trainers/parallelism/grad_clipping.py` defers the fp32 clip to the optimizer's scale, and
`halo/models/gradient_checkpointing.py` skips the checkpoint RNG-state save where no forward draws a random number.
Each fast path refuses the layouts it cannot keep bit-identical and logs why, and `HALO_ROW_STEP_GRAPHS=0` keeps the
eager step. The packed backward takes its determinism from the run's switch instead of forcing it, and a row whose
length no captured graph covers falls back to the eager step.

Start-up was 54 s per launch on the base, as long as the 100 measured steps at batch 1. Three changes take 12-15 s
off it, none of which changes a number the run trains on:

- A dataset map no longer forks a worker pool once the process holds a CUDA context: such a fork copies the context's
  page tables into every worker, which cost 1-4 s per map whatever its size (`halo/data/pipeline/coordinated_map.py`).
- Offline GRPO tokenizes all prompts and all completions of a split in one batched tokenizer call, on the tokenizer's
  own threads (`halo/data/pipeline/prompt_completion.py`, `halo/trainers/grpo/offline/group_rows.py`).
- The training scripts import reporting backends, Liger's model registry, the context-parallel family modules,
  bitsandbytes' converter and the S3 client only on the path that uses them, about 2 s per launch
  (`tests/cpu/conventions/test_entrypoint_startup_imports.py` holds them out).

## Result

`qwen3-4b-offline-grpo-1gpu` on one H200, base f08583f6 and this branch's code in the same job, 3 interleaved
repeats a side: samples per second per GPU go from 7.05 to 16.7 over the row's two points, a gain of 2.3625. At
6,144 tokens and batch 1 the step goes from 4.37 to 11.8 samples/s/GPU (2.70x), at batch 8 from 11.4 to 23.5
(2.07x). Every check passed on every repeat: finite_loss, batch_digests, step1_loss, loss_mean. The manifest holds
the full block as `compare.py report` printed it.

| Phase of one launch | Base | This branch | Speedup |
|---|---:|---:|---:|
| Start-up, batch 1 (launch to end of step 1) | 54.6 s | 42.7 s | 1.28x |
| Start-up, batch 8 | 54.7 s | 40.0 s | 1.37x |
| Steps 2-100, batch 1 | 22.7 s | 8.4 s | 2.70x (measured rate, steps 6-100) |
| Steps 2-100, batch 8 | 69.6 s | 34.0 s | 2.07x (measured rate, steps 6-100) |
| Whole launch, batch 1 | 77.7 s | 51.1 s | 1.52x |
| Whole launch, batch 8 | 124.3 s | 73.7 s | 1.69x |

Tokenization and data processing are not changed on this branch.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x1
```

One H200, one GPU. Run the command in a checkout of `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` and in this branch,
each with its own `--root`: the last line of both holds the same `batch_digests_sha256`.

## Platforms used

| Platform | What we used it for |
|---|---|
| Modal | Kit rows on H200 nodes, one GPU, and the 16-CPU rows' A/B launches |
| Hugging Face Jobs | Two-point A/B runs of the start-up changes on one H200, the in-image import-time profiles and CPU tests |

## What it builds on

- FlashAttention 3 through the flash backend Halo already loads: one varlen call per packed micro-batch.

## Limits

The row has two points, 6,144 tokens at batch 1 and at batch 8, and both are measured. The replayed step needs
`per_device_train_batch_size: 1` and a family whose forward captures; elsewhere the eager step runs.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @pavanmanishd, 2026-12-02
