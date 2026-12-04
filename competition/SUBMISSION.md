# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @pavanmanishd
- Branch of the public fork that holds the final code: swarm/n5/stack-inkling

## What changed and why

Inkling 2's decoder runs a softcapped SwiGLU over its experts, an unweighted RMSNorm and three L2-clipped head norms
per layer. `halo/kernels/fused_glu.py` gains the softcapped combine, so one Triton kernel reads the `[gate | up]`
projection in place where the eager module held four fp32 tiles; `halo/models/families/inkling2.py` runs the
unweighted norm through `torch.nn.functional.rms_norm`, and `halo/kernels/l2_clip.py` computes each head norm's norm,
ratio, cap and multiply in one Triton kernel per direction. The patch warms every new kernel at load, raises where a
module's softcaps cannot be read instead of guessing them, and leaves upstream's forward reachable.

The commit also carries the shared CPU preparation work: map-free span tokenization with a chunk dictionary and gigatoken's bulk
encoder behind the `hf` backend, and the bake's tokenizer and input loads overlapped.

## Result

Not measured on this commit yet, so the manifest's block stays empty. Numbers go in only from `compare.py report` of
the run on this commit, and the first two points are queued: `inkling2-mini-sft-lora-1gpu` on one H200 at 1,024 and
4,096 tokens, base f08583f6 and this branch in the same job, 3 interleaved repeats a side. The tokenization row
`inkling2-small-tokenization-cpu16` is queued beside it on 16 pinned CPUs.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x1
```

One H200, one GPU. Run the command in a checkout of `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` and in this branch,
each with its own `--root`: the last line of both holds the same `batch_digests_sha256`.

## Platforms used

| Platform | What we used it for |
|---|---|
| Modal | Kit rows on H200 nodes, one GPU, and the 16-CPU rows' A/B launches |
| Hugging Face Jobs | Kit rows on the `cpu-xl` flavor, 16 vCPU, for the tokenization and data-processing work |

## What it builds on

- gigatoken 0.9.0, the Rust batch tokenizer Halo takes as an optional extra: the raw-text bake encodes each span batch through its bulk encoder.
- PyTorch's fused RMSNorm, `torch.nn.functional.rms_norm`, replaces Inkling 2's eager unweighted norm.

## Limits

The row's first two points, 1,024 and 4,096 tokens on Inkling-2-Mini LoRA on one H200, are what the queued run
covers; the rest of the sweep is not measured yet. The L2-clip kernels serve the
release's three head-norm classes; the softcapped combine reads its two bounds off the release's activation modules
and refuses a module that does not carry them.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @pavanmanishd, 2026-12-02
