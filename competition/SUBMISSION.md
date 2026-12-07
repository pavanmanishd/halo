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

On one H200, the Muse Glimmer 30B LoRA row checkpoints every layer at every point, including the short ones where
the GPU has room for the activations. Four changes take that time back:

- **Checkpointing plan for unpacked rows.** Halo's checkpointing-plan callback measures the first steps and picks
  the lightest checkpointing that fits a predicted memory budget, but it refused an unpacked corpus. It now admits
  one whose rows all hold the same token count, which the reference rows do, and `HALO_GC_PLAN=1` asks for the plan
  on a config that leaves it off. On this row it turns checkpointing off at 1k and 2k tokens, checkpoints every
  second layer at 4k, and keeps full checkpointing from 8k up and at every largest-batch point, where nothing else
  fits. A run that cannot take a plan logs why and trains fully checkpointed.
- **Fused norms.** Muse Glimmer's RMS norms run through torch's fused kernel instead of the eager chain.
- **Multi-tensor AdamW on Hopper.** AdamWBF16 takes its grouped launch on sm_90 too and keeps its launch tables
  between steps; a GPU test checks it against the per-parameter step bit for bit over several steps.
- **Less host work per step.** The setup heap is frozen before the first step, so the garbage collector stops
  walking it, and the checkpoint's RNG-state save is skipped when no forward draws a random number.

The branch also carries the CPU preparation work shared with our other entries (span-worker tokenization with a
chunk dictionary and gigatoken's bulk encoder: 10.05x on `muse-spark-open-tokenization-cpu16`, ids unchanged), and
an e4m3 frozen base for LoRA linears behind `HALO_FP8_FROZEN_BASE`, which the block below does not use.

## Result

`muse-glimmer-30b-sft-lora-1gpu` on one H200, base f08583f6 and this branch in the same job, 25 steps a launch, 3
interleaved repeats a side, `HALO_GC_PLAN=1`: tokens/s/GPU go from 2,312.6 to 3,004.5 over the row, a gain of
**1.299** over the 9 points both sides fit. Every point is outside noise and every check passed on every repeat:
finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean. 32k fits on neither side.

| Point | Base tok/s | Head tok/s | Speedup | Peak GiB base/head |
|---|---:|---:|---:|---|
| 1k, batch 1 | 1,610.7 | 3,420.3 | 2.123 | 61.1 / 81.9 |
| 1k, batch 16 | 2,539.9 | 2,873.7 | 1.131 | 111.8 / 111.8 |
| 2k, batch 1 | 2,168.0 | 3,822.5 | 1.763 | 64.4 / 106.2 |
| 2k, batch 8 | 2,502.7 | 2,823.5 | 1.128 | 111.8 / 111.8 |
| 4k, batch 1 | 2,373.9 | 3,232.9 | 1.362 | 71.2 / 112.9 |
| 4k, batch 5 | 2,500.3 | 2,819.9 | 1.128 | 125.3 / 125.3 |
| 8k, batch 1 | 2,409.3 | 2,739.1 | 1.137 | 84.7 / 84.7 |
| 8k, batch 2 | 2,460.0 | 2,768.4 | 1.125 | 111.8 / 111.8 |
| 16k, batch 1 | 2,422.6 | 2,720.7 | 1.123 | 111.8 / 111.8 |

The manifest holds the full block as `compare.py report` printed it.

## How to reproduce

```bash
HALO_GC_PLAN=1 python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 1024x1
```

One H200, about 2 minutes a launch. Run it in a checkout of `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` and in this
branch. The whole row:

```bash
HALO_GC_PLAN=1 python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu \
  --base f08583f65e4bb927f0f3d61d6d16daaa01ef7824 --repeats 3
```

`HALO_GC_PLAN=1` has to reach every launch: without it the head trains fully checkpointed like the base.

## Platforms used

| Platform | What we used it for |
|---|---|
| Modal | Two-point kit A/B runs on one H200 while the plan, the AdamW launch and the e4m3 base were built (about $25), and the 16-CPU preparation runs |
| Hugging Face Jobs | The official row above, on one h200 node (about 3 hours) |

## What it builds on

- gigatoken 0.9.0, the Rust batch tokenizer Halo takes as an optional extra, for the CPU preparation work.

## Limits

The plan only relaxes checkpointing where memory allows. From 8k tokens up and at every largest-batch point it keeps
full checkpointing, and the gain there is the norm, optimizer and host changes alone (1.12 to 1.14x). The plan
predicts its peak from the first steps; at 4k batch 1 it ran at 112.9 GiB of the H200's 141. Step-1 gradient norms
differ from the base at some points; the kit prints them and does not judge them, and the losses pass every check.
Measured on H200 only.

## Acknowledgment

- Rules read and accepted by: @pavanmanishd, 2026-12-02
