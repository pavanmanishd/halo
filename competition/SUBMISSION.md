# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): mistral-small-4-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @pavanmanishd
- Branch of the public fork that holds the final code: opt-mistral-stack

## What changed and why

The raw-text bake tokenized documents one dataset-map row at a time. `halo/data` now splits the pinned text into
spans encoded by forked workers, each batch through a chunk dictionary that reuses repeated pieces and through
gigatoken's numpy bulk encoder behind the existing `hf` tokenizer backend, with a fail-closed probe that checks the
bulk ids against the tokenizer on every batch. The bake loads its tokenizer and reads its input on two threads, reads
a local parquet straight into Arrow, and hands transformers the added-token table the tokenizer already carries,
which removes most of Mistral Small 4's tokenizer load. Ids, batch digests and the packed output are unchanged.

## Result

`mistral-small-4-tokenization-cpu16` on 16 pinned CPUs, base f08583f6 and this branch in the same job, a cold launch
per repeat, 3 interleaved repeats a side: text-tokens per second over the whole pinned sample go from 4,419,151.9 to
42,699,120.3, a gain of 9.6623. Every check passed on every repeat: inputs, batch_digests, cold_launches,
whole_launch. The manifest holds the full block as `compare.py report` printed it.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

CPU only, 16 CPUs, about 3 minutes for the pair of launches. Run it in a checkout of
`f08583f65e4bb927f0f3d61d6d16daaa01ef7824` and in this branch.

## Platforms used

| Platform | What we used it for |
|---|---|
| Modal | The 16-CPU A/B launches of this row and every intermediate CPU measurement |

## What it builds on

- gigatoken 0.9.0, the Rust batch tokenizer Halo takes as an optional extra: span batches are encoded through its
  bulk encoder.

## Limits

Measured on 16 pinned CPUs with a cold launch per repeat; the speedup is the bake's, so a GPU step does not change.
The duplicate-consolidated-weights skip saves download and disk on a Mistral fetch and does not move this row.
gigatoken is an optional extra: without it the chunk-dictionary path still runs, slower.

## Acknowledgment

- Rules read and accepted by: @pavanmanishd, 2026-12-02
