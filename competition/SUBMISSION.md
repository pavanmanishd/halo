# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @pavanmanishd
- Branch of the public fork that holds the final code: opt-meta-stack

## What changed and why

On one H200, the Muse Glimmer 30B LoRA row multiplies every frozen base weight in bf16 and checkpoints every layer at
every point, including the short ones where the GPU has room for the activations. Five changes take that time back:

- **e4m3 frozen base for LoRA linears** (`HALO_FP8_FROZEN_BASE=1`). Only the LoRA adapters train, so the base
  weights never change: each one is stored once in e4m3 with row-wise scales, and the forward and the input-gradient
  matmuls run through torch's scaled matmul, the input quantized per row by one Triton kernel. The adapters, their
  gradients and the optimizer stay in bf16. Linears too narrow to pay (6656x256) stay in bf16, and so does a
  micro-batch under 2,048 tokens, where the per-row quantization costs more than the GEMM saves.
- **Checkpointing plan for unpacked rows** (`HALO_GC_PLAN=1`). Halo's checkpointing-plan callback measures the first
  steps and picks the lightest checkpointing that fits a predicted memory budget, but it refused an unpacked corpus.
  It now admits one whose rows all hold the same token count, which the reference rows do. On this row it turns
  checkpointing off at 1k and 2k tokens and keeps it where nothing else fits. A run that cannot take a plan logs why
  and trains fully checkpointed.
- **Fused norms.** Muse Glimmer's RMS norms run through torch's fused kernel instead of the eager chain.
- **Multi-tensor AdamW on Hopper.** AdamWBF16 takes its grouped launch on sm_90 too and keeps its launch tables
  between steps; a GPU test checks it against the per-parameter step bit for bit over several steps.
- **Less host work per step.** The setup heap is frozen before the first step, so the garbage collector stops
  walking it, and the checkpoint's RNG-state save is skipped when no forward draws a random number.

The branch also carries the CPU preparation work shared with our other entries (span-worker tokenization with a
chunk dictionary and gigatoken's bulk encoder: 10.05x on `muse-spark-open-tokenization-cpu16`, ids unchanged).

## Result

`muse-glimmer-30b-sft-lora-1gpu` on one H200, base f08583f6 and this branch in the same job, 25 steps a launch, 3
interleaved repeats a side, `HALO_GC_PLAN=1 HALO_FP8_FROZEN_BASE=1`: tokens/s/GPU go from 2,312.8 to 3,682.3 over the
row, a gain of **1.592** over the 9 points both sides fit. Every point is outside noise and every check passed on
every repeat: finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean. 32k fits on neither side.

| Point | Base tok/s | Head tok/s | Speedup | Peak GiB base/head |
|---|---:|---:|---:|---|
| 1k, batch 1 | 1,645.7 | 3,459.9 | 2.102 | 61.1 / 81.9 |
| 1k, batch 16 | 2,538.3 | 3,738.9 | 1.473 | 111.8 / 111.8 |
| 2k, batch 1 | 2,130.8 | 4,700.6 | 2.206 | 64.4 / 106.2 |
| 2k, batch 8 | 2,514.7 | 3,691.7 | 1.468 | 111.8 / 111.8 |
| 4k, batch 1 | 2,355.2 | 3,487.5 | 1.481 | 71.2 / 71.2 |
| 4k, batch 5 | 2,495.0 | 3,642.9 | 1.460 | 125.3 / 125.4 |
| 8k, batch 1 | 2,417.8 | 3,522.6 | 1.457 | 84.7 / 84.8 |
| 8k, batch 2 | 2,458.5 | 3,568.5 | 1.451 | 111.8 / 111.8 |
| 16k, batch 1 | 2,421.2 | 3,472.4 | 1.434 | 111.8 / 111.8 |

The manifest holds the full block as `compare.py report` printed it. Without the e4m3 base (`HALO_GC_PLAN=1`
alone) the same row measured 1.299 in the same kind of job, every check passing: 2.12x and 1.76x at 1k and 2k batch
1, and 1.12 to 1.36x elsewhere.

## Differences from the base

Not bit-identical. From 2,048 tokens per micro-batch the frozen base matmuls run in e4m3, so the losses move a
little: the step-1 loss is within 0.2% of the base at every point, and every kit loss check (step1_loss, loss_band,
loss_mean) passes. Step-1 gradient norms differ more; the kit prints them and does not judge them. The plan changes
which activations are recomputed, not what is computed.

## How to reproduce

```bash
HALO_GC_PLAN=1 HALO_FP8_FROZEN_BASE=1 python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

One H200, about 2 minutes a launch. Run it in a checkout of `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` and in this
branch. The whole row:

```bash
HALO_GC_PLAN=1 HALO_FP8_FROZEN_BASE=1 python scripts/benchmarks/reference/compare.py run \
  muse-glimmer-30b-sft-lora-1gpu --base f08583f65e4bb927f0f3d61d6d16daaa01ef7824 --repeats 3
```

Both variables have to reach every launch: without them the head trains fully checkpointed and in bf16, like the
base.

## Platforms used

| Platform | What we used it for |
|---|---|
| Modal | Two-point kit A/B runs and GPU unit tests on one H200 while the plan, the AdamW launch and the e4m3 base were built (about $25), and the 16-CPU preparation runs |
| Hugging Face Jobs | The two full rows above, each on one h200 node (about 3 hours each) |

## What it builds on

- gigatoken 0.9.0, the Rust batch tokenizer Halo takes as an optional extra, for the CPU preparation work.

## Limits

The e4m3 path was tested on Hopper (H200) only and runs only on frozen LoRA bases; a full fine-tune does not use it.
Under 2,048 tokens per micro-batch it stays off. The checkpointing plan relaxes only where memory allows, here at 1k
and 2k tokens; from 4k up the gain comes from the e4m3 base, the norms, the optimizer and the host changes (1.43 to
1.48x). The plan predicts its peak from the first steps.

## Acknowledgment

- Rules read and accepted by: @pavanmanishd, 2026-12-02
