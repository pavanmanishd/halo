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
16-way fork/disk IPC, single-threaded `Dataset(table)` IPC+xxhash fingerprinting, and Python BFD packing. We replaced
the raw-text path with an original stdlib/POSIX C11+pthreads pipeline compiled once at import
(`halo/data/pipeline/native_compile.py`) with zero external tokenizer dependencies:

- **Parallel Snappy/PLAIN/RLE Parquet reader** (`halo/data/pipeline/native_parquet.py`,
  `halo/data/sources/sample_prefetch.py`): scans Thrift page headers once over an `mmap`'d file and decodes string
  pages across POSIX threads with 64-block dynamic work-stealing straight into zero-copy Arrow `StringArray` /
  `LargeStringArray` buffers, overlapped with tokenizer loading.
- **Zero-`AutoTokenizer` proxy & mmap C11 BPE** (`halo/data/preprocessed/fast_text_tokenizer.py`,
  `halo/data/pipeline/native_bpe.py`): parses `tokenizer.json` directly via `mmap` in parallel C11 (lazily
  materializing `AutoTokenizer` only on HF-only attributes like `backend_tokenizer`), then encodes multi-chunk Arrow
  UTF-8 buffers across threads with 64-block dynamic work-stealing, per-thread L2 12-byte inline `HotSlot[32768]`,
  expanded ASCII pre-tokenizer fast paths, sparse zero-copy NFC overrides, and direct zero-copy `list<int32>` Arrow
  outputs.
- **Parallel C11 BFD packer & zero-stall Arrow wrapping** (`halo/data/pipeline/native_pack.py`,
  `halo/data/pipeline/coordinated_map.py`, `halo/data/preprocessed/tokenization.py`,
  `halo/data/preprocessed/preparation.py`): packs per-1000-row units bit-identically to TRL `_pack_bfd` in parallel
  C11, passes deterministic `fingerprint=` to `Dataset(...)` to eliminate single-core IPC+xxhash serialization of
  365-418 MB Arrow tables, and writes unsharded plain Arrow splits directly via `pyarrow.ipc.new_stream`.

Every stage fails closed to Halo's existing PyArrow/HF path on unsupported codecs, schemas, or tokenizers.

## Result

Measured on 16 pinned CPUs (`CPUs 0-15`), cold launch per repeat, 1 discarded warm-up launch and 3 interleaved
repeats per side against base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`:

| Reference row | Metric | Base median | Head median | Speedup | Whole launch (base / head) | Checks |
|---|---|---:|---:|---:|---|---|
| `mistral-small-4-data-processing-cpu16` (primary) | rows/s | 1,436.9 | 50,916.5 | **35.434x** | 100.5s / 37.3s | `inputs`, `batch_digests`, `cold_launches`, `whole_launch` ok |
| `inkling2-small-data-processing-cpu16` (cross-model) | rows/s | 1,393.4 | 51,387.5 | **36.879x** | 103.5s / 37.7s | `inputs`, `batch_digests`, `cold_launches`, `whole_launch` ok |
| `mistral-small-4-tokenization-cpu16` (cross-category) | text-tokens/s | 1,680,992.5 | 74,750,622.7 | **44.468x** | 94.8s / 37.2s | `inputs`, `batch_digests`, `cold_launches`, `whole_launch` ok |

All output token IDs, packed `seq_lengths`, `tokenizer_sha256`, and `batch_digests` are 100% bit-identical to base on
every repeat. `competition/submission.yaml` holds the verbatim `compare.py report` block for the primary row.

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
| Hugging Face Jobs (`cpu-xl`) | Final official 3-repeat interleaved A/B measurements (`35.434x`, `36.879x`, `44.468x`) |
| Lovable | Interactive writeup and benchmark showcase (synced GitHub repo: https://github.com/pavanmanishd/halo-writeups) |

## What it builds on

None on the measured fast path: the C11+pthreads Parquet decoder, mmap BPE engine, and BFD sequence packer are 100%
original stdlib/POSIX C11 with no third-party tokenizer or Rust crate dependencies.

## Limits

- CPU-only data preparation optimization (`prepare_dataset.py --mode text`); GPU training step time is unchanged.
- Requires a standard C11 compiler (`gcc`/`cc`) with POSIX pthreads for the native fast path; falls back cleanly to
  PyArrow and Hugging Face `AutoTokenizer` when no compiler is available, for non-BPE / custom `auto_map` tokenizers,
  for chat/VLM rendering, or for Parquet codecs/encodings outside Snappy/uncompressed `PLAIN`/`RLE_DICTIONARY`.
- The native shared library compiles once per fresh process import when `TMPDIR` is clean (kept well inside the
  `cold_launches` and `whole_launch` budgets: warm-up ratio `1.05x`, launch savings `63.2s` vs `67.6s` clock savings).

## Acknowledgment

- Rules read and accepted by: @pavanmanishd, 2026-12-02
