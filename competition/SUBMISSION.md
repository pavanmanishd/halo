# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal, lovable
- Team lead: @pavanmanishd
- Branch of the public fork that holds the final code: opt-inkling-stack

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

`inkling2-mini-sft-lora-1gpu` on one H200, base f08583f6 and this branch's code in the same job, 3 interleaved
repeats a side: tokens per second per GPU go from 2397.6 to 2938.5 over the 9 points both sides fit, a gain of
1.2256. Every point is outside noise and every check passed on every repeat: finite_loss, batch_digests, order,
data, step1_loss, loss_band, loss_mean. Peak memory is the same on both sides at every point. At 32,768 tokens
neither side fits one row on the card. The manifest holds the full block as `compare.py report` printed it, with
each point.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

One H200, one GPU. Run the command in a checkout of `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` and in this branch,
each with its own `--root`: the last line of both holds the same `batch_digests_sha256`.

## Platforms used

| Platform | What we used it for |
|---|---|
| Modal | Kit rows on H200 nodes, one GPU, and the 16-CPU rows' A/B launches |
| Hugging Face Jobs | Kit rows on the `cpu-xl` flavor, 16 vCPU, for the tokenization and data-processing work |
| Lovable | Interactive writeup and benchmark showcase (synced GitHub repo: https://github.com/pavanmanishd/halo-writeups) |

## What it builds on

- gigatoken 0.9.0, the Rust batch tokenizer Halo takes as an optional extra: the raw-text bake encodes each span batch through its bulk encoder.
- PyTorch's fused RMSNorm, `torch.nn.functional.rms_norm`, replaces Inkling 2's eager unweighted norm.

## Limits

The gain is smallest at batch 1 on short rows: 1,024 and 2,048 tokens at batch 1 gain about 10%, where the larger
points gain 24 to 27%. At 32,768 tokens neither the base nor this branch fits a row on one H200, so that length is
not measured. The L2-clip kernels serve the release's three head-norm classes; the softcapped combine reads its two
bounds off the release's activation modules and refuses a module that does not carry them.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @pavanmanishd, 2026-12-02
