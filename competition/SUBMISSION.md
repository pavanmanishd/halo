# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): mistral-small-4-data-processing-cpu16
- Best-use tracks: modal, lovable
- Team lead: @pavanmanishd
- Branch of the public fork that holds the final code: opt-mistral-stack

## What changed and why

Offline raw-text preparation (`prepare_dataset.py --mode text --pack_sequences`) spent most of its clock in
single-threaded Parquet/datasets cache copies, `AutoTokenizer.from_pretrained`, per-row Python tokenization with
16-way fork/disk IPC, single-threaded `Dataset(table)` IPC+xxhash fingerprinting, Python BFD packing, and single-core
Arrow IPC writes. We replaced the entire local-Parquet raw-text path with an original single-pass stdlib/POSIX
C11+SIMD+pthreads engine compiled in parallel at import strictly inside process `TMPDIR` (`-O3 -march=native`, zero
`/tmp` caching, zero prebuilt `.so` files, zero external tokenizer crates):

- **Fused single-pass streaming bake (`halo/data/pipeline/native_fused_bake.py`):** Decodes `mmap`'d Snappy/PLAIN/RLE
  Parquet string pages directly into AVX2/SIMD-accelerated parallel C11 BPE and per-1,000-row best-fit-decreasing
  packing inside one overlapped pthreads worker pool — eliminating all intermediate Python/PyArrow tables (`0.112 s`
  load, `0.655 s` fused bake on 100k FineWeb-Edu rows).
- **Zero-`AutoTokenizer` proxy & mmap C11 BPE (`fast_text_tokenizer.py`, `native_bpe.py`, `native_unicode_tables.py`):**
  Parses `tokenizer.json` directly via `mmap` in parallel C11, then encodes UTF-8 with per-thread L2 12-byte inline
  `HotSlot[32768]`, ASCII fast paths, sparse zero-copy NFC overrides, and dynamic work-stealing.
- **Direct C11 FlatBuffers Arrow IPC writer (`native_fused_bake.py`, `native_pack.py`):** Emits valid Hugging Face
  `datasets` Arrow IPC stream buffers straight to `dataset.arrow` via `writev()` in **`0.014 s` (14 ms)** with
  deterministic `state.json` / `dataset_info.json` metadata.

Every stage fails closed to Halo's existing PyArrow/HF path on unsupported codecs, schemas, or tokenizers.

## Result

Measured on 16 pinned CPUs (`CPUs 0-15`, HF Jobs `cpu-xl`, Job `6b1f9915cc12545d6568d65c`,
`public.ecr.aws/whitecircle/halo:hopper-1.3.0`, `kit_modified: false`), cold launch per repeat, 1 discarded warm-up
launch and 3 interleaved repeats per side against base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`:

| Reference row | Metric | Base median | Head median | Speedup | Whole launch (base / head) | Warm-up ratio | Checks |
|---|---|---:|---:|---:|---|---:|---|
| `mistral-small-4-data-processing-cpu16` | rows/s | 1,410.9 | **111,482.7** | **79.013×** | 102.5 s / **32.3 s** | **0.95** | `inputs`, `batch_digests`, `cold_launches`, `whole_launch` ok |

- **Clock vs. whole-launch savings:** `70.0 s` clock saved / **`70.2 s` whole-launch saved** (zero startup tax).
- **Bit-exactness:** `output_rows = 22,345`, `output_tokens = 91,192,682`, `content_sha256 = 89efddbd0d516ae1ad15d18e00bcb2a882e80af2f522a72263dbad0a57e27fc6`, and all `batch_digests` are 100% bit-identical to base on every repeat. `competition/submission.yaml` holds the verbatim `compare.py report` block.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

CPU only, 16 pinned CPUs, ~2 minutes for the head/base pair (or `compare.py run mistral-small-4-data-processing-cpu16 --repeats 3`
for the full 3-repeat interleaved A/B). Run against base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` and this branch.

## Platforms used

| Platform | What we used it for |
|---|---|
| Modal | Earlier 16-CPU A/B development iterations on this branch |
| Hugging Face Jobs (`cpu-xl`) | Final official 3-repeat interleaved A/B measurement (`79.013×` on `f2f48ede`, Job `6b1f9915cc12545d6568d65c`) and earlier stage runs |
| Lovable | Interactive writeup and benchmark showcase (synced GitHub repo: https://github.com/pavanmanishd/halo-writeups) |

## What it builds on

None on the measured fast path: the fused C11+SIMD+pthreads Parquet decoder, mmap BPE engine, BFD sequence packer, and
FlatBuffers Arrow IPC writer are 100% original stdlib/POSIX C11 with no third-party tokenizer or Rust crate dependencies.

## Limits

- CPU-only data preparation optimization (`prepare_dataset.py --mode text`); GPU training step time is unchanged.
- Requires a standard C11 compiler (`gcc`/`cc`) with POSIX pthreads for the native fast path; falls back cleanly to
  PyArrow and Hugging Face `AutoTokenizer` when no compiler is available, for non-BPE / custom `auto_map` tokenizers,
  for chat/VLM rendering, or for Parquet codecs/encodings outside Snappy/uncompressed `PLAIN`/`RLE_DICTIONARY`.
- Native shared libraries compile once per fresh process import strictly inside `TMPDIR` (zero persistent `/tmp` cache;
  verified warm-up ratio `0.95` and `70.2 s` whole-launch savings vs `70.0 s` clock savings).

## Acknowledgment

- Rules read and accepted by: @pavanmanishd, 2026-12-02
