# Submission

## Track

- Track: opt-meta
- Model: unsloth/Muse-Spark-Open-816B-A42B
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): muse-spark-open-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @pavanmanishd
- Branch of the public fork that holds the final code: opt-meta-stack

## What changed and why

The raw-text bake tokenized documents one dataset-map row at a time. halo/data now splits the pinned text into spans encoded by forked workers, each batch through a chunk dictionary that reuses repeated pieces and through gigatoken's numpy bulk encoder behind the existing `hf` tokenizer backend, with a fail-closed probe that checks the bulk ids against the tokenizer on every batch. The bake loads its tokenizer once per process and together with its input, reads a local parquet straight into Arrow, and packs text units inside the span workers. Ids, batch digests and the packed output are unchanged. The branch also carries two training-step changes that do not touch this row: Muse Glimmer's norms run through torch's fused kernel, and the checkpoint's RNG-state save is skipped where no forward draws a random number.

## Result

`muse-spark-open-tokenization-cpu16` on 16 pinned CPUs, base f08583f6 and this branch in the same job, a cold launch per repeat, 3 interleaved
repeats a side: text-tokens/s go from 2,050,302.6 to 20,594,660.6, a gain of 10.045. Every check passed on every repeat:
inputs, batch_digests, cold_launches, whole_launch. The manifest holds the full block as `compare.py report` printed it.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-spark-open-tokenization-cpu16
```

CPU only, 16 CPUs, about 3 minutes for the pair of launches. Run it in a checkout of
`f08583f65e4bb927f0f3d61d6d16daaa01ef7824` and in this branch.

## Platforms used

| Platform | What we used it for |
|---|---|
| Modal | The intermediate 16-CPU A/B launches while the change was built |
| Hugging Face Jobs | The official measurement, on a cpu-xl node with 16 CPUs |

## What it builds on

- gigatoken 0.9.0, the Rust batch tokenizer Halo takes as an optional extra: span batches are encoded through its
  bulk encoder.

## Limits

Measured on 16 pinned CPUs with a cold launch per repeat; the speedup is the bake's, so a GPU step does not change.
gigatoken is an optional extra: without it the chunk-dictionary path still runs, slower. Absolute rates depend on the
CPU. The same preparation code is submitted for the CPU rows of several tracks; each is measured on its own row.

## Acknowledgment

- Rules read and accepted by: @pavanmanishd, 2026-12-02
