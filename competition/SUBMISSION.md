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

Offline GRPO's step on one GPU is dominated by per-row attention and by the optimizer's launch.
`halo/trainers/grpo/offline/packed_rows.py` sends each multi-row training micro-batch to the backbone as one varlen
FlashAttention 3 call, and `halo/trainers/grpo/offline/row_graphs.py` replays the batch-1 step from CUDA graphs
captured at the first step. `halo/optimizers/adamw_bf16.py` runs its multi-tensor launch on Hopper and keeps its
launch tables. `halo/trainers/parallelism/grad_clipping.py` defers the fp32 clip to the optimizer's scale, and
`halo/models/gradient_checkpointing.py` skips the checkpoint RNG-state save where no forward draws a random number.
Each fast path refuses the layouts it cannot keep bit-identical and logs why, and `HALO_ROW_STEP_GRAPHS=0` keeps the
eager step. The packed backward takes its determinism from the run's switch instead of forcing it, and a row whose
length no captured graph covers falls back to the eager step.

The batch-1 graph now runs FlashAttention 3 instead of SDPA. FlashAttention reads the sequence layout from the host,
which a capture cannot do, so each captured length gets a static varlen set (`cu_seq_lens` = [0, L], `max_length` = L)
built before the capture (`halo/models/segment_markers.py`); `HALO_ROW_STEP_FLASH=0` keeps the SDPA graph.

The row config checkpoints every layer. `halo/trainers/grpo/offline/checkpoint_plan.py` plans the policy from the data
instead: it takes the longest micro-batch the dataset can form, measures activation bytes per token with one probe
forward, and picks the sparsest checkpointing whose predicted peak fits 85% of the card past what the run already holds, with a 25% margin on the predicted activations. The 4B row fits with
no checkpointing at batch 1 and batch 8. The plan lands at the first training step, after `Trainer.train` has switched
checkpointing on for every layer, and `HALO_OFFLINE_GC_PLAN=0` keeps the config's policy.

Start-up was 58-59 s per launch on the base, longer than the 100 measured steps at batch 1. Four changes take 16-21 s
off it, none of which changes a number the run trains on:

- A dataset map no longer forks a worker pool once the process holds a CUDA context: such a fork copies the context's
  page tables into every worker, which cost 1-4 s per map whatever its size (`halo/data/pipeline/coordinated_map.py`).
- Offline GRPO tokenizes all prompts and all completions of a split in one batched tokenizer call, on the tokenizer's
  own threads (`halo/data/pipeline/prompt_completion.py`, `halo/trainers/grpo/offline/group_rows.py`).
- The training scripts import reporting backends, Liger's model registry, the context-parallel family modules,
  bitsandbytes' converter and the S3 client only on the path that uses them, about 2 s per launch
  (`tests/cpu/conventions/test_entrypoint_startup_imports.py` holds them out).
- A run that evaluates nothing no longer renders the eval split or its generation dataset
  (`scripts/training/grpo/offline.py`).

## Result

`qwen3-4b-offline-grpo-1gpu` on one H200, base f08583f6 and this branch's code in the same job, 3 interleaved
repeats a side: samples per second per GPU go from 6.96 to 21.6 over the row's two points, a gain of 3.0984. At
6,144 tokens and batch 1 the step goes from 4.28 to 14.6 samples/s/GPU (3.40x), at batch 8 from 11.3 to 32.0
(2.82x). Every check passed on every repeat: finite_loss, batch_digests, step1_loss, loss_mean. The manifest holds
the full block as `compare.py report` printed it.

| Phase of one launch | Base | This branch | Speedup |
|---|---:|---:|---:|
| Start-up, batch 1 (launch to end of step 1) | 59.1 s | 42.8 s | 1.38x |
| Start-up, batch 8 | 57.9 s | 36.4 s | 1.59x |
| Measured steps 6-100, batch 1 | 4.28 samples/s | 14.6 samples/s | 3.40x |
| Measured steps 6-100, batch 8 | 11.3 samples/s | 32.0 samples/s | 2.82x |
| Whole launch, batch 1 | 82.1 s | 49.7 s | 1.65x |
| Whole launch, batch 8 | 127.7 s | 62.6 s | 2.04x |

Peak allocated memory goes from 31.5 to 30.1 GiB at batch 1 and from 31.6 to 45.9 GiB at batch 8, where dropping
checkpointing keeps every layer's activations. The FlashAttention graph and the planned checkpointing are not
bit-identical to the base: step-1 loss and gradient norm match it (3.3/3.3 at batch 1, 1.4/1.4 at batch 8), and the
kit's step1_loss and loss_mean checks pass on every repeat.

Token ids and dataset rows are unchanged: each split is tokenized in one batched call and an unused eval split is no longer rendered.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x1
```

One H200, one GPU. Run the command in a checkout of `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` and in this branch,
each with its own `--root`: the last line of both holds the same `batch_digests_sha256`.

## Platforms used

| Platform | What we used it for |
|---|---|
| Modal | Kit rows on H200 nodes (one GPU, base and head in the same job) and the CUDA-graph equivalence test |
| Hugging Face Jobs | Two-point A/B runs of the start-up changes on one H200, the in-image import-time profiles and CPU tests |
| Lovable | Interactive writeup and benchmark showcase (synced GitHub repo: https://github.com/pavanmanishd/halo-writeups) |

## What it builds on

- FlashAttention 3 through the flash backend Halo already loads: one varlen call per packed micro-batch.

## Limits

The row has two points, 6,144 tokens at batch 1 and at batch 8, and both are measured. The replayed step needs
`per_device_train_batch_size: 1` and a family whose forward captures; elsewhere the eager step runs.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @pavanmanishd, 2026-12-02
