# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): other
- Reference row (optimization tracks): qwen3-4b-offline-grpo-1gpu
- Best-use tracks: modal, lovable
- Team lead: @pavanmanishd
- Branch of the public fork that holds the final code: opt-hf-final

## What changed and why

Offline GRPO on one H200 spends most of its wall time on padded per-row attention, Python kernel-launch overhead at
both batch 1 and batch 8, prompt-token LM-head projections, unfused decoder norms/RoPE, gradient-accumulation passes,
unnecessary activation checkpointing, and cold start-up:

- **Packed varlen attention + batch-8 CUDA step graphs (`packed_rows.py`, `packed_graphs.py`, `step_graphs.py`):**
  Multi-row micro-batches run through one FlashAttention 3 varlen call and replay from length-bucketed CUDA step graphs
  instead of eager Python dispatch.
- **Flash one-row CUDA graphs + completion-only LM head (`row_graphs.py`, `segment_markers.py`):** Batch-1 steps replay
  FlashAttention 3 with static varlen metadata (`cu_seq_lens = [0, L]`) and score only completion tokens through the LM
  head instead of projecting every padded prompt token.
- **Fused Triton Qwen3 decoder kernels (`halo/kernels/fused_decoder.py`):** Cross-GPU SM90/SM100/SM120 kernels fuse 2-D
  QK-Norm+RoPE and residual-add+RMSNorm (with a tiled RMSNorm backward pass).
- **Direct `dW` writes, single-launch L2 norm, and Hopper `AdamWBF16` (`direct_grad_linear.py`, `multi_tensor_norm.py`,
  `adamw_bf16.py`, `grad_clipping.py`):** Inside captured step graphs, single-use linear weight gradients write straight
  into pre-allocated buffers (`out=grad_buf`), removing `AccumulateGrad` and most `grad.zero_()` launches. A 128-bit
  vectorized Triton kernel computes the global L2 norm in one launch, and Hopper multi-tensor `AdamWBF16` applies the
  deferred fp32 clip scale using zero-spill register bounds and a 2-slot pre-allocated pinned staging ring.
- **Data-driven checkpointing plan & RNG skip (`checkpoint_plan.py`, `gradient_checkpointing.py`):** One probe forward
  prices the worst micro-batch before step 1 and leaves all 36 decoder layers uncheckpointed on H200 (40.3 GiB peak at
  batch 8, 30.1 GiB at batch 1); RNG-state saves are skipped whenever no forward draws randomness.
- **Cold start-up (`coordinated_map.py`, `prompt_completion.py`, `offline.py`):** Maps stay in-process after CUDA init,
  splits tokenize in one batched call, optional libraries load lazily, and unused eval splits are skipped — cutting
  start-up to ~33 s.

Every optimization runs in pure BF16 by default with zero environment variables and has an independent `=0` kill switch
(an opt-in row-wise FP8 linear path in `halo/kernels/lowp/full_fp8_linear.py` is off by default).

## Result

`qwen3-4b-offline-grpo-1gpu` on one NVIDIA H200 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`, HF Job
`6b1d354acc12545d65654dca`, verbatim `compare.py run` log in `competition/artifacts/opt_hf_compare_3rep.txt`), base
`f08583f65e4b` and measured head `6c99fc821e50` interleaved in the same job, 3 repeats per side:

| Point | Base (samples/s/GPU) | Head (samples/s/GPU) | Speedup | Peak GiB (base / head) | Checks |
|---|---:|---:|---:|---:|---|
| `seq 6k, batch 1` | 4.62 | 17.1 | **3.694×** | 31.5 / 30.1 | finite_loss, batch_digests, step1_loss, loss_mean |
| `seq 6k, batch 8` | 11.4 | 38.7 | **3.390×** | 31.6 / 40.3 | finite_loss, batch_digests, step1_loss, loss_mean |
| **Row geomean** | **7.26** | **25.7** | **3.539× (+253.9%)** | — | **All passed on every repeat** |

Warm single-launch H200 `compare.py measure` timings on `6c99fc821e50` cut start-up (launch to end of step 1) to 32.6 s
at batch 1 (40.4 s whole launch) and 32.9 s at batch 8 (55.5 s whole launch), with peak batch-8 memory dropping from
45.9 GiB (previous 3.10× stage) down to 40.3 GiB while batch-1 stays below base (30.1 vs 31.5 GiB).

Not bit-identical to the stock SDPA base: FlashAttention 3 varlen backward and fused Triton decoder norms introduce
minor bf16 rounding differences while keeping `step1_loss` closely aligned (`0.8716` vs `0.8722` at batch 1; `0.1150` vs
`0.1147` at batch 8) and passing every kit check on every repeat.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x1
```

One H200, one GPU, zero custom environment variables. Run the command in a checkout of
`f08583f65e4bb927f0f3d61d6d16daaa01ef7824` and in this branch, each with its own `--root`: both emit the same
`batch_digests_sha256`.

## Platforms used

| Platform | What we used it for |
|---|---|
| Modal | H200 ablation sweeps, torch profiling, earlier 3-repeat H200 row runs (2.36× and 3.10× stages), and CUDA-graph equivalence tests |
| Hugging Face Jobs | Final 3-repeat interleaved H200 `compare.py run` on `6c99fc821e50` (3.539×), GPU kernel parity checks, and import-time profiles |
| Lovable | Interactive writeup and benchmark showcase (synced GitHub repo: https://github.com/pavanmanishd/halo-writeups) |

## What it builds on

- FlashAttention 3 through the flash backend Halo already loads: one varlen call per packed micro-batch.

## Limits

The row has two points (`6144x1` and `6144x8`), and both are measured. Captured row and packed step graphs fall back to
the eager step on uncapturable layouts or unseen lengths; fused Triton decoder kernels target SM90/SM100/SM120 GPUs and
can be toggled off with `HALO_FUSED_DECODER=0`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @pavanmanishd, 2026-12-02
