# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): gemma4-26b-a4b-data-processing-cpu16
- Best-use tracks: modal, lovable
- Team lead: @pavanmanishd
- Branch of the public fork that holds the final code: opt-gemma-final

## What changed and why

The raw-text bake tokenized documents one dataset-map row at a time. halo/data now splits the pinned text into spans encoded by forked workers, each batch through a chunk dictionary that reuses repeated pieces and through gigatoken's numpy bulk encoder behind the existing `hf` tokenizer backend, with a fail-closed probe that checks the bulk ids against the tokenizer on every batch. The bake loads its tokenizer once per process and together with its input, reads a local parquet straight into Arrow, and packs text units inside the span workers. Ids, batch digests and the packed output are unchanged. The packing stage reads the same spans, so the whole bake, tokenize and pack, gets faster.

## Result

`gemma4-26b-a4b-data-processing-cpu16` on 16 pinned CPUs, base f08583f6 and this branch in the same job, a cold launch per repeat, 3 interleaved
repeats a side: rows/s go from 2,011.7 to 12,453.3, a gain of 6.190. Every check passed on every repeat:
inputs, batch_digests, cold_launches, whole_launch. The manifest holds the full block as `compare.py report` printed it.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

CPU only, 16 CPUs, about 3 minutes for the pair of launches. Run it in a checkout of
`f08583f65e4bb927f0f3d61d6d16daaa01ef7824` and in this branch.

## Platforms used

| Platform | What we used it for |
|---|---|
| Modal | The intermediate 16-CPU A/B launches while the change was built |
| Hugging Face Jobs | The official measurement, on a cpu-xl node with 16 CPUs |
| Lovable | Interactive writeup and benchmark showcase (synced GitHub repo: https://github.com/pavanmanishd/halo-writeups) |

## What it builds on

- gigatoken 0.9.0, the Rust batch tokenizer Halo takes as an optional extra: span batches are encoded through its
  bulk encoder.

## Limits

Measured on 16 pinned CPUs with a cold launch per repeat; the speedup is the bake's, so a GPU step does not change.
gigatoken is an optional extra: without it the chunk-dictionary path still runs, slower. Absolute rates depend on the
CPU. The same preparation code is submitted for the CPU rows of several tracks; each is measured on its own row.

## Acknowledgment

- Rules read and accepted by: @pavanmanishd, 2026-12-02
