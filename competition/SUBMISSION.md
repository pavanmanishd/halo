# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: modal, lovable
- Team lead: @pavanmanishd
- Branch of the public fork that holds the final code: opt-meta-stack

## What changed and why

On one H200, the Muse Glimmer 30B LoRA row multiplied every frozen base weight in bf16, built the full
202k-vocabulary logits, ran each LoRA adapter as its own small GEMMs and checkpointed every layer at every point. Six
switches take that time back, and every kit check still passes at every point:

- **e4m3 frozen base** (`HALO_FP8_FROZEN_BASE=1`). Only the adapters train, so each frozen base weight is stored once
  in e4m3 with a power-of-two scale per row. The forward and the input gradient run through torch's scaled matmul; the
  input gradient's transposed operand is rebuilt per backward pass by one Triton kernel, which is exact because the
  scales are powers of two. One copy takes half the bytes of bf16, about 28 GB less on this model. Linears too narrow
  to pay (6656x256) and micro-batches under 2,048 tokens stay in bf16.
- **Loss on the supervised positions only** (`HALO_SUPERVISED_HEAD_LOSS=1`). The row trains on completions only, so
  the head and the softcapped cross-entropy run through Liger's fused linear cross-entropy on the rows whose label is
  not -100, in chunks. The 202k-wide logits never exist in full: 36 GB less at 16k tokens.
- **Packed LoRA** (`HALO_PACKED_LORA=1`). The q/k/v adapters, and the gate/up adapters, read the same input, so their
  `lora_A` projections run as one GEMM per group, and every LoRA delta is added into the base output in place instead
  of into a 780 MB copy. Parameters, optimizer state and the saved adapter keep PEFT's per-module layout.
- **An exact checkpointing plan** (`HALO_GC_PLAN=1`). The plan measures the first step fully checkpointed and leaves
  exactly as many of the top layers out of a checkpoint as its memory budget holds, with the margins it always had. On
  this row it left all 52 layers out at 1k and 2k batch 1, 9 at 4k batch 5 and 13 at 16k batch 1.
- **Norm weight in the run's dtype** (`HALO_NORM_WEIGHT_RUN_DTYPE=1`). Glimmer's centred RMSNorm weight `1 + w` is held
  in bf16, so the fused norm reads the activation directly instead of through an fp32 copy and a cast back.
- **Shorter start-up** (`HALO_FAST_START=1`, plus import changes that are always on). The weights stream from the
  safetensors shards through pinned, threaded reads, and the training scripts import reporting backends, Liger's model
  registry and the context-parallel family modules only on the path that uses them.

Fused Glimmer norms, AdamWBF16's multi-tensor launch on Hopper and the skipped checkpoint RNG-state save carry over from
this branch's earlier stack.

## Result

`muse-glimmer-30b-sft-lora-1gpu` on one H200, base f08583f6 and this branch in the same Modal job, 25 steps a launch,
3 interleaved repeats a side, all six switches set: tokens/s/GPU go from 2,288.7 to 4,417.8 over the row, a gain of
**1.930** over the 9 points both sides fit. Every point is outside noise and every check passed on every repeat:
finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean. 32k fits on this branch (3,832 tokens/s,
96.9 GiB) and not on the base.

| Point | Base tok/s | This branch | Speedup | Peak GiB base/head |
|---|---:|---:|---:|---|
| 1k, batch 1 | 1,533.3 | 3,259.6 | 2.126 | 61.1 / 73.9 |
| 1k, batch 16 | 2,527.8 | 4,603.3 | 1.821 | 111.8 / 108.5 |
| 2k, batch 1 | 2,144.0 | 4,686.1 | 2.186 | 64.4 / 68.0 |
| 2k, batch 8 | 2,507.3 | 4,543.6 | 1.812 | 111.8 / 108.5 |
| 4k, batch 1 | 2,337.7 | 5,323.4 | 2.277 | 71.2 / 99.9 |
| 4k, batch 5 | 2,486.3 | 4,363.9 | 1.755 | 125.3 / 103.3 |
| 8k, batch 1 | 2,413.8 | 4,709.1 | 1.951 | 84.7 / 109.8 |
| 8k, batch 2 | 2,446.9 | 4,339.7 | 1.774 | 111.8 / 108.5 |
| 16k, batch 1 | 2,409.0 | 4,226.5 | 1.754 | 111.8 / 108.6 |

Phases of one launch, base/head medians in the same job:

| Phase | Base | This branch | Speedup |
|---|---:|---:|---:|
| Start-up, launch to the end of step 1 | 48-57 s | 46-53 s | 1.08x (geometric mean) |
| Training steps | | | 1.930x (row gain) |
| Whole launch, start-up plus steps | 66-253 s | 57-163 s | 1.43x (geometric mean; 1.17x at 1k batch 1, 1.56x at 2k batch 8) |
| Tokenization, data processing | | | not changed on this row |

Imports fell from 26.8 s to 20.0 s in that job. Modal reads the weights from a network volume, where the streamed load
took 13-15 s against `from_pretrained`'s 10 s; on a Hugging Face H200 with a local disk it took 3-6 s against 9.6 s, and
start-up went from 35.3 s to 31.5 s at 4k batch 1.

## Differences from the base

Not bit-identical. The frozen base GEMMs run in e4m3 from 2,048 tokens per micro-batch; the head loss is a fused,
chunked cross-entropy; the packed q/k/v and gate/up adapters share one dropout mask per group (each element still drops
with p = 0.05) and run one concatenated `lora_A` GEMM with the delta added in place, so their sums round differently from
PEFT's per-adapter path; the norm weight `1 + w` rounds to bf16, at most one bf16 ulp per element; and the fused
RMSNorm's fp32 reduction rounds differently from the eager norm's. Every kit loss check
(step1_loss, loss_band, loss_mean) passes on every repeat. The checkpointing plan changes only what is recomputed.

## How to reproduce

```bash
HALO_GC_PLAN=1 HALO_FP8_FROZEN_BASE=1 HALO_FAST_START=1 HALO_SUPERVISED_HEAD_LOSS=1 HALO_PACKED_LORA=1 \
  HALO_NORM_WEIGHT_RUN_DTYPE=1 \
  python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

One H200, about 2 minutes a launch. Run it in a checkout of `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` and in this
branch. The whole row, with the same variables set:

```bash
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu \
  --base f08583f65e4bb927f0f3d61d6d16daaa01ef7824 --repeats 3
```

All six variables have to reach every launch: without them the head trains in bf16, fully checkpointed, like the base.

## Platforms used

| Platform | What we used it for |
|---|---|
| Modal | The profiler run that ranked the step's kernels, the three-point check of the full stack, and the official full row above, each on one H200; earlier two-point A/B runs and the 16-CPU preparation rows |
| Hugging Face Jobs | Two-point A/B runs of each change on one H200, the in-image import-time profiles and CPU tests, and the earlier full rows |
| Lovable | Interactive writeup and benchmark showcase (synced GitHub repo: https://github.com/pavanmanishd/halo-writeups) |

## What it builds on

- Liger Kernel's fused linear cross-entropy, which Halo already ships, for the supervised-position loss.
- gigatoken 0.9.0, the Rust batch tokenizer Halo takes as an optional extra, for the CPU preparation work this branch
  also carries.

## Limits

Tested on Hopper (H200) only. The e4m3 path runs only on frozen LoRA bases and stays off under 2,048 tokens per
micro-batch. The checkpointing plan predicts its peak from the first steps. `HALO_FAST_START`'s streamed load runs on
one rank per node and is slower than `from_pretrained` on a network volume.

## Acknowledgment

- Rules read and accepted by: @pavanmanishd, 2026-12-02
