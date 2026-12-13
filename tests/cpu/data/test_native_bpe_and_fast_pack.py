#!/usr/bin/env python3
"""Bit-identity and fail-closed tests for the C11 Parquet string-page decoder, C11 BPE encoder, C11 BFD packer,
``FastTextTokenizerProxy``, and direct Arrow IPC unsharded artifact writes."""

from __future__ import annotations

import glob
import json
import os
import random

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_from_disk
from tokenizers import AddedToken, Regex, Tokenizer, normalizers, pre_tokenizers
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE, WordLevel
from tokenizers.pre_tokenizers import ByteLevel, Split
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from trl.data_utils import _pack_bfd

from halo.data.pipeline.coordinated_map import coordinated_pack, scratch_dataset_maps
from halo.data.pipeline.native_bpe import (
    _CL100K_QWEN_REGEX,
    _O200K_REGEX,
    _TEKKEN_REGEX,
    load_native_bpe_model,
)
from halo.data.pipeline.native_fused_bake import try_fused_parquet_bake
from halo.data.pipeline.native_pack import pack_arrow_bfd
from halo.data.pipeline.native_parquet import read_parquet_string_column
from halo.data.pipeline.rejected_rows import REJECTION_MARKER
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.fast_text_tokenizer import FastTextTokenizerProxy, try_load_fast_text_tokenizer
from halo.data.preprocessed.metadata import PreprocessingConfig, load_preprocessed_metadata
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.prepare_dataset_tool import (
    PrepareDatasetArguments,
    apply_tokenizer_overrides,
    load_input_dataset,
    load_tokenizer,
    run_dataset_preparation,
)
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources import sample_prefetch
from halo.model_loading.tokenizer_added_tokens import added_tokens_kwargs
from scripts.benchmarks.reference.preparation import digest_rows, read_artifact, tokenizer_sha256


def _byte_level_alphabet() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs, strict=True)}


def _write_synthetic_bytelevel_tokenizer(out_dir: str, *, regex: str, ignore_merges: bool, use_nfc: bool) -> None:
    os.makedirs(out_dir, exist_ok=True)
    b2u = _byte_level_alphabet()
    vocab: dict[str, int] = {b2u[b]: b for b in range(256)}

    def bl(s: str) -> str:
        return "".join(b2u[b] for b in s.encode("utf-8"))

    merges_raw = [
        ("t", "h"),
        ("th", "e"),
        (" ", "the"),
        ("i", "n"),
        ("in", "g"),
        ("h", "e"),
        ("he", "l"),
        ("hel", "l"),
        ("hell", "o"),
        (" ", "w"),
        (" w", "o"),
        (" wo", "r"),
        (" wor", "l"),
        (" worl", "d"),
        ("c", "a"),
        ("ca", "f"),
        ("caf", "é"),
    ]
    merges: list[tuple[str, str]] = []
    next_id = 256
    for left, right in merges_raw:
        bl_l, bl_r = bl(left), bl(right)
        merged = bl_l + bl_r
        if bl_l in vocab and bl_r in vocab and merged not in vocab:
            vocab[merged] = next_id
            next_id += 1
            merges.append((bl_l, bl_r))

    tok = Tokenizer(BPE(vocab=vocab, merges=merges, ignore_merges=ignore_merges))
    if use_nfc:
        tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            Split(Regex(regex), behavior="isolated", invert=False),
            ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )
    tok.decoder = ByteLevelDecoder()
    tok.add_special_tokens(
        [
            AddedToken("<s>", special=True, normalized=False),
            AddedToken("</s>", special=True, normalized=False),
            AddedToken("[INST]", special=True, normalized=False),
        ]
    )
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", eos_token="</s>", pad_token="</s>")
    fast.save_pretrained(out_dir)


def _write_synthetic_gemma_tokenizer(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    vocab: dict[str, int] = {"<unk>": 0, "<bos>": 1, "<eos>": 2, "<pad>": 3}
    next_id = 4
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = next_id
        next_id += 1
    for ch in "▁abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?\n":
        if ch not in vocab:
            vocab[ch] = next_id
            next_id += 1
    merges_raw = [("▁", "t"), ("▁t", "h"), ("▁th", "e"), ("h", "e"), ("he", "l"), ("hel", "l"), ("hell", "o")]
    merges: list[tuple[str, str]] = []
    for left, right in merges_raw:
        merged = left + right
        if left in vocab and right in vocab and merged not in vocab:
            vocab[merged] = next_id
            next_id += 1
            merges.append((left, right))
    tok = Tokenizer(BPE(vocab=vocab, merges=merges, unk_token="<unk>", byte_fallback=True))
    tok.normalizer = normalizers.Replace(" ", "▁")
    tok.add_special_tokens(
        [
            AddedToken("<bos>", special=True, normalized=False),
            AddedToken("<eos>", special=True, normalized=False),
            AddedToken("<pad>", special=True, normalized=False),
        ]
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>", unk_token="<unk>"
    )
    fast.save_pretrained(out_dir)


def test_native_parquet_string_decoder_parity_and_fail_closed(tmp_path):
    """Decodes Snappy/Uncompressed, V1/V2, PLAIN/RLE_DICTIONARY, nulls, large_string and multi-RG identically."""
    cases = [
        (
            "v1_snappy_dict_nulls",
            pa.table({"id": [str(i) for i in range(400)], "text": ["hello", "", None, "café 🚀", "hello"] * 80}),
            {"compression": "SNAPPY", "version": "1.0"},
        ),
        (
            "v2_snappy_dict_fallback",
            pa.table(
                {"text": [None if i % 97 == 0 else f"doc_{i}_" + ("word " * (15 + (i % 40))) for i in range(2500)]}
            ),
            {"compression": "SNAPPY", "version": "2.6", "data_page_size": 32768},
        ),
        (
            "v1_uncomp_plain_multi_rg",
            pa.table({"text": [f"row {i} " + ("abc" * (i % 25)) for i in range(1200)]}),
            {"compression": "NONE", "use_dictionary": False, "row_group_size": 400, "version": "1.0"},
        ),
        (
            "v2_nonnull_field",
            pa.table(
                {"text": pa.array([f"strict {i}" for i in range(600)], type=pa.string())},
                schema=pa.schema([pa.field("text", pa.string(), nullable=False)]),
            ),
            {"compression": "SNAPPY", "version": "2.6"},
        ),
        (
            "v1_large_string_and_all_null",
            pa.table({"text": pa.array([None if i < 50 else f"lg_{i}" for i in range(200)], type=pa.large_string())}),
            {"compression": "SNAPPY", "version": "1.0"},
        ),
    ]
    for name, table, kwargs in cases:
        path = str(tmp_path / f"{name}.parquet")
        pq.write_table(table, path, **kwargs)
        expected = pq.read_table(path, columns=["text"])
        for threads in (1, 4):
            actual = read_parquet_string_column(path, "text", num_proc=threads)
            assert actual is not None, f"{name} unexpectedly fell back"
            assert actual.equals(expected), f"{name} values mismatch (threads={threads})"
            assert actual.schema.equals(expected.schema), f"{name} schema mismatch"

    zstd_path = str(tmp_path / "zstd.parquet")
    pq.write_table(pa.table({"text": ["a", "b"]}), zstd_path, compression="ZSTD")
    assert read_parquet_string_column(zstd_path, "text") is None

    int_path = str(tmp_path / "int.parquet")
    pq.write_table(pa.table({"text": [1, 2, 3]}), int_path)
    assert read_parquet_string_column(int_path, "text") is None
    assert read_parquet_string_column(zstd_path, "missing") is None


@pytest.mark.parametrize(
    "family",
    ["tekken", "o200k", "qwen_nfc", "gemma_sp"],
)
def test_fast_tokenizer_proxy_and_native_bpe_synthetic_parity(tmp_path, family):
    """Synthetic tokenizers of every supported family match AutoTokenizer bit-for-bit with zero Hub dependency."""
    tok_dir = str(tmp_path / f"tok_{family}")
    if family == "tekken":
        _write_synthetic_bytelevel_tokenizer(tok_dir, regex=_TEKKEN_REGEX, ignore_merges=True, use_nfc=False)
    elif family == "o200k":
        _write_synthetic_bytelevel_tokenizer(tok_dir, regex=_O200K_REGEX, ignore_merges=True, use_nfc=False)
    elif family == "qwen_nfc":
        _write_synthetic_bytelevel_tokenizer(tok_dir, regex=_CL100K_QWEN_REGEX, ignore_merges=False, use_nfc=True)
    else:
        _write_synthetic_gemma_tokenizer(tok_dir)

    docs = [
        "the hello world in testing 1234567890!",
        "<s>[INST]hello world</s>",
        "caf\u0065\u0301 \u1100\u1161\u11a8 don't we're they'll",
        "   multiple   spaces\r\n\nand newlines   ",
        "",
        None,
        "日本語 🚀 naïve résumé " + ("the hello world " * 20),
    ] * 8

    pq_path = str(tmp_path / f"{family}.parquet")
    pq.write_table(pa.table({"text": docs}), pq_path, data_page_size=256)
    chunked_table = read_parquet_string_column(pq_path, "text", num_proc=4)
    assert chunked_table is not None

    ref_tok = AutoTokenizer.from_pretrained(tok_dir)
    fast_tok = try_load_fast_text_tokenizer(tok_dir, num_proc=4)
    assert isinstance(fast_tok, FastTextTokenizerProxy)
    assert len(fast_tok) == len(ref_tok)
    assert fast_tok.eos_token == ref_tok.eos_token
    assert fast_tok.eos_token_id == ref_tok.eos_token_id
    assert fast_tok.bos_token_id == ref_tok.bos_token_id
    assert fast_tok.pad_token_id == ref_tok.pad_token_id
    assert tokenizer_sha256(fast_tok) == tokenizer_sha256(ref_tok)

    for truncate, keep_mask, append_eos, max_len in [
        (False, False, True, 32),
        (True, True, True, 16),
        (True, True, False, 12),
    ]:
        cfg = PreprocessingConfig(
            model_name_or_path=tok_dir,
            mode="text",
            max_length=max_len,
            append_eos=append_eos,
            pack_sequences=not truncate,
            num_proc=4,
        )
        # Fresh proxy so lazy materialization isn't needed during tokenization.
        fresh_proxy = try_load_fast_text_tokenizer(tok_dir, num_proc=4)
        assert isinstance(fresh_proxy, FastTextTokenizerProxy)
        apply_tokenizer_overrides(fresh_proxy, cfg)
        with scratch_dataset_maps(str(tmp_path / f"sc_{family}_{truncate}_{append_eos}")):
            got_ds = tokenize_dataset(Dataset(chunked_table), fresh_proxy, cfg, "train")

        proc = build_text_batch_processor(
            tokenizer=ref_tok,
            max_length=max_len,
            text_field="text",
            append_eos=append_eos,
            truncate=truncate,
            keep_attention_mask=keep_mask,
        )
        ref_tbl = proc({"text": docs})
        ref_tbl = ref_tbl.filter(pc.invert(ref_tbl.column(REJECTION_MARKER))).drop([REJECTION_MARKER])
        ref_ds = Dataset(ref_tbl)

        assert got_ds.column_names == ref_ds.column_names
        assert digest_rows(got_ds, ("input_ids",)) == digest_rows(ref_ds, ("input_ids",))
        if keep_mask:
            assert digest_rows(got_ds, ("attention_mask",)) == digest_rows(ref_ds, ("attention_mask",))


def test_native_bpe_declines_unsupported_wordlevel(tmp_path):
    """Non-BPE tokenizers cleanly decline native loading and fall back to AutoTokenizer."""
    tok_dir = str(tmp_path / "wordlevel")
    os.makedirs(tok_dir)
    tok = Tokenizer(WordLevel(vocab={"<unk>": 0, "hello": 1, "world": 2}, unk_token="<unk>"))
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", eos_token="<unk>").save_pretrained(tok_dir)
    assert load_native_bpe_model(os.path.join(tok_dir, "tokenizer.json"), 2) is None
    assert try_load_fast_text_tokenizer(tok_dir, num_proc=2) is None


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split"])
@pytest.mark.parametrize("val_type", [pa.int32(), pa.int64()])
def test_native_pack_bfd_matches_trl_across_chunks_and_edge_cases(tmp_path, strategy, val_type):
    """Multi-chunk C11 BFD packing matches TRL's per-1000-row ``_pack_bfd`` bit-for-bit."""
    rng = random.Random(77)
    seq_len = 64
    rows: list[list[int]] = [
        [],
        [1],
        list(range(seq_len)),
        list(range(seq_len + 1)),
        list(range(seq_len * 2 + 7)),
    ]
    for i in range(2300):
        length = rng.choice([1, 2, 5, 13, 31, 32, 33, 63, 64, 95, 130])
        rows.append([(i * 17 + j) % 50000 for j in range(length)])

    # Split into 4 unevenly sized chunks to exercise multi-chunk boundary walking.
    cuts = [0, 317, 1000, 1753, len(rows)]
    chunks = [pa.array(rows[a:b], type=pa.list_(val_type)) for a, b in zip(cuts[:-1], cuts[1:], strict=True)]
    multi_table = pa.table({"input_ids": pa.chunked_array(chunks)})

    overflow = "split" if strategy == "bfd_split" else "truncate"
    combined = multi_table.combine_chunks()
    ref_units = [
        _pack_bfd(combined.slice(start, 1000), seq_len, on_seq_length_overflow=overflow)
        for start in range(0, len(combined), 1000)
    ]
    ref_table = pa.concat_tables(ref_units)
    ref_digest = digest_rows(Dataset(ref_table), ("input_ids", "seq_lengths"))

    for threads in (1, 4):
        got_table = pack_arrow_bfd(multi_table, seq_len, strategy=strategy, batch_rows=1000, num_proc=threads)
        assert got_table is not None
        assert digest_rows(Dataset(got_table), ("input_ids", "seq_lengths")) == ref_digest

    with scratch_dataset_maps(str(tmp_path / f"pack_{strategy}_{val_type}")):
        packed_ds = coordinated_pack(Dataset(multi_table), seq_length=seq_len, strategy=strategy, num_proc=4)
    assert digest_rows(packed_ds, ("input_ids", "seq_lengths")) == ref_digest


def test_unsharded_direct_arrow_ipc_artifact_roundtrip(tmp_path):
    """Unsharded text bake written via direct ``pa.ipc.new_stream`` loads back identically with ``load_from_disk``."""
    tok_dir = str(tmp_path / "tok")
    _write_synthetic_bytelevel_tokenizer(tok_dir, regex=_TEKKEN_REGEX, ignore_merges=True, use_nfc=False)
    docs = [f"the hello world in testing {i}!" for i in range(400)]
    ds = Dataset.from_dict({"text": docs})

    cfg = PreprocessingConfig(
        model_name_or_path=tok_dir,
        mode="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=2,
    )
    tok = try_load_fast_text_tokenizer(tok_dir, num_proc=2)
    assert tok is not None
    apply_tokenizer_overrides(tok, cfg)

    out_dir = str(tmp_path / "baked")
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        res = preprocess_dataset(ds, tok, cfg, output_dir=out_dir)

    reloaded = load_from_disk(out_dir)["train"]
    assert reloaded.column_names == ["input_ids", "seq_lengths"]
    assert reloaded.features == res["train"].features
    assert len(reloaded) == res["metadata"].total_train_examples
    assert digest_rows(reloaded, ("input_ids", "seq_lengths")) == digest_rows(
        res["train"], ("input_ids", "seq_lengths")
    )


def test_cached_competition_tokenizers_bit_identity(tmp_path, monkeypatch):
    """Any locally cached competition model matches AutoTokenizer + TRL bit-for-bit across load, encode, and pack."""
    hub_root = os.path.expanduser("~/.cache/huggingface/hub")
    targets = (
        "Mistral-Small-4",
        "NVIDIA-Nemotron-3.5",
        "gpt-oss-20b",
        "Inkling-Small",
        "Qwen3-4B-Instruct",
        "gemma-4-26B",
        "Muse-Spark-Open",
    )
    found = [
        snap
        for snap in sorted(glob.glob(os.path.join(hub_root, "models--*", "snapshots", "*")))
        if any(tag in snap for tag in targets) and os.path.isfile(os.path.join(snap, "tokenizer.json"))
    ]
    if not found:
        pytest.skip("no competition tokenizer snapshots cached locally")

    docs = [
        "The quick brown fox jumps over the lazy dog.\nNumbers: 1234567890!",
        "Contractions: don't, I'm, we're, they'll, it's.",
        "Unicode & NFC: café e\u0301 \u1100\u1161\u11a8 東京 🚀",
        "<s>[INST] <|endoftext|> <|im_start|> <eos> </s>",
        "",
    ] * 12
    pq_path = str(tmp_path / "comp.parquet")
    pq.write_table(pa.table({"id": [str(i) for i in range(len(docs))], "text": docs}), pq_path)

    for model_dir in found:
        monkeypatch.setattr(sample_prefetch, "_armed", None)
        monkeypatch.setattr(prepare_dataset_tool, "_loaded_tokenizer", None)
        args = PrepareDatasetArguments(input=pq_path, output=str(tmp_path / "out"))
        cfg = PreprocessingConfig(
            model_name_or_path=model_dir,
            mode="text",
            pack_sequences=True,
            packing_strategy="bfd",
            max_length=128,
            num_proc=4,
        )
        tok_new = load_tokenizer(cfg)
        assert isinstance(tok_new, FastTextTokenizerProxy), f"{model_dir} fell back unexpectedly"
        ds_new = load_input_dataset(args)
        with scratch_dataset_maps(str(tmp_path / "sc")):
            tok_ds = tokenize_dataset(ds_new["train"], tok_new, cfg, "train")
            packed_ds = coordinated_pack(tok_ds, seq_length=128, strategy="bfd", num_proc=4)

        ref_tok = AutoTokenizer.from_pretrained(model_dir, **added_tokens_kwargs(model_dir))
        if ref_tok.pad_token is None:
            ref_tok.pad_token = ref_tok.eos_token
        proc = build_text_batch_processor(
            tokenizer=ref_tok,
            max_length=128,
            text_field="text",
            append_eos=True,
            truncate=False,
            keep_attention_mask=False,
        )
        ref_tbl = proc({"text": docs})
        ref_tbl = ref_tbl.filter(pc.invert(ref_tbl.column(REJECTION_MARKER))).drop([REJECTION_MARKER])
        ref_packed = _pack_bfd(ref_tbl, 128, on_seq_length_overflow="truncate")

        assert tokenizer_sha256(tok_new) == tokenizer_sha256(ref_tok), f"{model_dir} tokenizer_sha256 mismatch"
        assert digest_rows(tok_ds, ("input_ids",)) == digest_rows(Dataset(ref_tbl), ("input_ids",)), (
            f"{model_dir} tokenized digest mismatch"
        )
        assert digest_rows(packed_ds, ("input_ids", "seq_lengths")) == digest_rows(
            Dataset(ref_packed), ("input_ids", "seq_lengths")
        ), f"{model_dir} packed digest mismatch"

        if not tok_new.native_bpe.has_nfc:
            fused_dir = str(tmp_path / f"fused_{os.path.basename(model_dir)}")
            fused_meta = try_fused_parquet_bake(
                parquet_path=pq_path, tokenizer=tok_new, config=cfg, output_dir=fused_dir, num_proc=4
            )
            assert fused_meta is not None, f"{model_dir} fused bake declined unexpectedly"
            fused_train = read_artifact(fused_dir, cfg)
            assert digest_rows(fused_train, ("input_ids", "seq_lengths")) == digest_rows(
                Dataset(ref_packed), ("input_ids", "seq_lengths")
            ), f"{model_dir} fused bake digest mismatch"


def test_sparse_nfc_overrides_and_distinct_in_memory_fingerprints(tmp_path):
    """Sparse NFC overrides match full normalization across chunks, and in-memory fingerprints distinguish inputs."""
    tok_dir = str(tmp_path / "qwen_nfc")
    _write_synthetic_bytelevel_tokenizer(tok_dir, regex=_CL100K_QWEN_REGEX, ignore_merges=False, use_nfc=True)
    ref_tok = AutoTokenizer.from_pretrained(tok_dir)
    if ref_tok.pad_token is None:
        ref_tok.pad_token = ref_tok.eos_token

    # Chunk 0: pure ASCII, Chunk 1: sparse NFD combining marks, Chunk 2: pure ASCII + nulls + long words.
    c0 = [f"the hello world information development {i}" for i in range(120)]
    c1 = [f"doc {i} e\u0301tude cafe\u0301" if i % 11 == 0 else f"plain ascii text {i}" for i in range(120)]
    c2 = [None if i % 29 == 0 else f"government university {i} 12345!\nnext" for i in range(120)]
    chunked = pa.table({"text": pa.chunked_array([pa.array(c0), pa.array(c1), pa.array(c2)])})
    alt_chunked = pa.table({"text": pa.chunked_array([pa.array(c0), pa.array(c1), pa.array(c0)])})

    cfg = PreprocessingConfig(
        model_name_or_path=tok_dir, mode="text", max_length=64, pack_sequences=True, packing_strategy="bfd", num_proc=4
    )
    proxy = try_load_fast_text_tokenizer(tok_dir, num_proc=4)
    assert isinstance(proxy, FastTextTokenizerProxy)
    apply_tokenizer_overrides(proxy, cfg)

    with scratch_dataset_maps(str(tmp_path / "sc_nfc")):
        ds_a = Dataset(chunked, fingerprint="src-a")
        ds_b = Dataset(alt_chunked, fingerprint="src-b")
        tok_a = tokenize_dataset(ds_a, proxy, cfg, "train")
        tok_b = tokenize_dataset(ds_b, proxy, cfg, "train")
        pack_a = coordinated_pack(tok_a, seq_length=64, strategy="bfd", num_proc=4)
        pack_b = coordinated_pack(tok_b, seq_length=64, strategy="bfd", num_proc=4)

    assert tok_a._fingerprint and tok_b._fingerprint and tok_a._fingerprint != tok_b._fingerprint
    assert pack_a._fingerprint and pack_b._fingerprint and pack_a._fingerprint != pack_b._fingerprint

    proc = build_text_batch_processor(
        tokenizer=ref_tok, max_length=64, text_field="text", append_eos=True, truncate=False, keep_attention_mask=False
    )
    ref_tbl = proc({"text": c0 + c1 + c2})
    ref_tbl = ref_tbl.filter(pc.invert(ref_tbl.column(REJECTION_MARKER))).drop([REJECTION_MARKER])
    assert digest_rows(tok_a, ("input_ids",)) == digest_rows(Dataset(ref_tbl), ("input_ids",))
    ref_packed = _pack_bfd(ref_tbl, 64, on_seq_length_overflow="truncate")
    assert digest_rows(pack_a, ("input_ids", "seq_lengths")) == digest_rows(
        Dataset(ref_packed), ("input_ids", "seq_lengths")
    )


def test_native_parquet_work_stealing_many_pages(tmp_path):
    """Multi-page Snappy/plain/dict/v2 Parquet decoding steals blocks across threads without losing order or nulls."""
    rows = [
        None if i % 43 == 0 else ("" if i % 37 == 0 else f"row-{i}: " + ("the quick brown fox " * (2 + (i % 12))))
        for i in range(4000)
    ]
    pq_path = str(tmp_path / "many_pages.parquet")
    for compression, use_dict, version in [("SNAPPY", False, "1.0"), ("SNAPPY", True, "2.0"), ("NONE", False, "2.0")]:
        pq.write_table(
            pa.table({"text": pa.array(rows, type=pa.string())}),
            pq_path,
            compression=compression,
            use_dictionary=use_dict,
            data_page_version=version,
            data_page_size=4096,
            row_group_size=1000,
        )
        got = read_parquet_string_column(pq_path, "text", num_proc=8)
        ref = pq.read_table(pq_path, columns=["text"])
        assert got is not None
        assert got.column("text").num_chunks > 1
        assert got.schema == ref.schema
        assert got.column("text").to_pylist() == ref.column("text").to_pylist()


def _ref_pack_bfd_batched(table: pa.Table, seq_length: int, *, overflow: str, batch_size: int = 1000) -> pa.Table:
    """Reference TRL BFD packing in 1,000-row batches, matching ``datasets.Dataset.map(batched=True)``."""
    parts = [
        _pack_bfd(table.slice(start, batch_size), seq_length, on_seq_length_overflow=overflow)
        for start in range(0, table.num_rows, batch_size)
    ]
    return pa.concat_tables(parts) if parts else _pack_bfd(table, seq_length, on_seq_length_overflow=overflow)


@pytest.mark.parametrize("family", ["tekken", "o200k", "qwen_nfc_ascii", "gemma_sp"])
@pytest.mark.parametrize("strategy", ["bfd", "bfd_split"])
def test_fused_parquet_bake_streaming_parity_across_families_and_strategies(tmp_path, family, strategy):
    """Single-pass streaming fused C11 bake matches AutoTokenizer + TRL BFD bit-for-bit across all 4 BPE families."""
    tok_dir = str(tmp_path / f"tok_{family}")
    if family == "tekken":
        _write_synthetic_bytelevel_tokenizer(tok_dir, regex=_TEKKEN_REGEX, ignore_merges=True, use_nfc=False)
    elif family == "o200k":
        _write_synthetic_bytelevel_tokenizer(tok_dir, regex=_O200K_REGEX, ignore_merges=False, use_nfc=False)
    elif family == "qwen_nfc_ascii":
        _write_synthetic_bytelevel_tokenizer(tok_dir, regex=_CL100K_QWEN_REGEX, ignore_merges=False, use_nfc=True)
    else:
        _write_synthetic_gemma_tokenizer(tok_dir)

    base_docs = [
        "the quick hello world in testing 12345!\n\nSecond paragraph (see -based, 's, \"The\" 2024).",
        "Contractions: don't, I'm, we're, they'll, it's; punctuation... :// end.\n",
        "<s>[INST] hello world [/INST]</s>",
        "the " * 31 + "x",
        "the " * 32 + "x",
        "the " * 33 + "x",
        "the hello world testing " * 25,
        "",
        None,
        "   ",
    ]
    docs = [
        None if i % 47 == 0 else ("" if i % 41 == 0 else f"{base_docs[i % len(base_docs)] or 'abc'} #{i}")
        for i in range(2300)
    ]
    pq_path = str(tmp_path / f"{family}_{strategy}.parquet")
    pq.write_table(
        pa.table({"id": [str(i) for i in range(len(docs))], "text": pa.array(docs, type=pa.string())}),
        pq_path,
        compression="SNAPPY",
        use_dictionary=(family == "o200k"),
        data_page_version="2.0" if strategy == "bfd_split" else "1.0",
        data_page_size=4096,
        row_group_size=750,
    )

    cfg = PreprocessingConfig(
        model_name_or_path=tok_dir,
        mode="text",
        text_field="text",
        max_length=32,
        pack_sequences=True,
        packing_strategy=strategy,
        num_shards=1,
        num_proc=4,
    )
    proxy = try_load_fast_text_tokenizer(tok_dir, num_proc=4, parse_threads=4)
    assert isinstance(proxy, FastTextTokenizerProxy)
    apply_tokenizer_overrides(proxy, cfg)

    out_dir = str(tmp_path / f"out_{family}_{strategy}")
    meta = try_fused_parquet_bake(parquet_path=pq_path, tokenizer=proxy, config=cfg, output_dir=out_dir, num_proc=4)
    assert meta is not None
    assert meta.packed is True
    assert meta.packing_strategy == strategy

    reloaded_meta = load_preprocessed_metadata(out_dir)
    reloaded = read_artifact(out_dir, cfg)
    assert reloaded_meta.total_train_examples == len(reloaded)
    assert reloaded.column_names == ["input_ids", "seq_lengths"]

    ref_tok = AutoTokenizer.from_pretrained(tok_dir)
    if ref_tok.pad_token is None:
        ref_tok.pad_token = ref_tok.eos_token
    proc = build_text_batch_processor(
        tokenizer=ref_tok, max_length=32, text_field="text", append_eos=True, truncate=False, keep_attention_mask=False
    )
    ref_tbl = proc({"text": docs})
    ref_tbl = ref_tbl.filter(pc.invert(ref_tbl.column(REJECTION_MARKER))).drop([REJECTION_MARKER])
    overflow = "split" if strategy == "bfd_split" else "truncate"
    ref_packed = _ref_pack_bfd_batched(ref_tbl, 32, overflow=overflow)

    assert digest_rows(reloaded, ("input_ids", "seq_lengths")) == digest_rows(
        Dataset(ref_packed), ("input_ids", "seq_lengths")
    )


def test_fused_parquet_bake_nfc_fallback_and_fail_closed(tmp_path, monkeypatch):
    """Fused bake declines NFC-active rows, image columns, missing fields, and empty corpora cleanly."""
    tok_dir = str(tmp_path / "qwen_nfc")
    _write_synthetic_bytelevel_tokenizer(tok_dir, regex=_CL100K_QWEN_REGEX, ignore_merges=False, use_nfc=True)
    with open(os.path.join(tok_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump({"model_type": "qwen3"}, handle)

    cfg = PreprocessingConfig(
        model_name_or_path=tok_dir,
        mode="text",
        text_field="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy="bfd",
        num_shards=1,
        num_proc=2,
    )
    proxy = try_load_fast_text_tokenizer(tok_dir, num_proc=2, parse_threads=2)
    assert isinstance(proxy, FastTextTokenizerProxy)
    apply_tokenizer_overrides(proxy, cfg)

    # 1. NFD combining mark triggers rc=-2 decline in try_fused_parquet_bake, and run_dataset_preparation falls back.
    nfc_docs = [f"plain ascii {i}" if i != 50 else "cafe\u0301 e\u0301tude" for i in range(120)]
    nfc_pq = str(tmp_path / "nfc.parquet")
    pq.write_table(pa.table({"text": nfc_docs}), nfc_pq, data_page_size=512)
    declined_dir = str(tmp_path / "declined_nfc")
    assert (
        try_fused_parquet_bake(parquet_path=nfc_pq, tokenizer=proxy, config=cfg, output_dir=declined_dir, num_proc=2)
        is None
    )
    assert not os.path.exists(os.path.join(declined_dir, "train", "data-00000-of-00001.arrow"))

    monkeypatch.setattr(prepare_dataset_tool, "_loaded_tokenizer", None)
    monkeypatch.setattr(sample_prefetch, "_armed", None)
    fallback_out = str(tmp_path / "fallback_nfc_out")
    run_dataset_preparation(PrepareDatasetArguments(input=nfc_pq, output=fallback_out), cfg)
    got_nfc = read_artifact(fallback_out, cfg)
    ref_tok = AutoTokenizer.from_pretrained(tok_dir)
    if ref_tok.pad_token is None:
        ref_tok.pad_token = ref_tok.eos_token
    proc = build_text_batch_processor(
        tokenizer=ref_tok, max_length=64, text_field="text", append_eos=True, truncate=False, keep_attention_mask=False
    )
    ref_tbl = proc({"text": nfc_docs})
    ref_tbl = ref_tbl.filter(pc.invert(ref_tbl.column(REJECTION_MARKER))).drop([REJECTION_MARKER])
    assert digest_rows(got_nfc, ("input_ids", "seq_lengths")) == digest_rows(
        Dataset(_ref_pack_bfd_batched(ref_tbl, 64, overflow="truncate")), ("input_ids", "seq_lengths")
    )

    # 2. Unconsumed VLM image column is declined so standard path checks apply.
    img_pq = str(tmp_path / "with_img.parquet")
    pq.write_table(pa.table({"text": ["hello world"], "images": ["img.png"]}), img_pq)
    assert (
        try_fused_parquet_bake(
            parquet_path=img_pq, tokenizer=proxy, config=cfg, output_dir=str(tmp_path / "img_d"), num_proc=2
        )
        is None
    )

    # 3. Missing text_field is declined and rejected.
    bad_col_pq = str(tmp_path / "bad_col.parquet")
    pq.write_table(pa.table({"body": ["hello world"]}), bad_col_pq)
    assert (
        try_fused_parquet_bake(
            parquet_path=bad_col_pq, tokenizer=proxy, config=cfg, output_dir=str(tmp_path / "bc_d"), num_proc=2
        )
        is None
    )
    with pytest.raises(ValueError, match="text_field"):
        run_dataset_preparation(PrepareDatasetArguments(input=bad_col_pq, output=str(tmp_path / "bc_out")), cfg)

    # 4. All-empty/null corpus is declined and rejected.
    empty_pq = str(tmp_path / "all_empty.parquet")
    pq.write_table(pa.table({"text": pa.array(["", None, ""], type=pa.string())}), empty_pq)
    assert (
        try_fused_parquet_bake(
            parquet_path=empty_pq, tokenizer=proxy, config=cfg, output_dir=str(tmp_path / "em_d"), num_proc=2
        )
        is None
    )
    with pytest.raises(ValueError, match="dropped"):
        run_dataset_preparation(PrepareDatasetArguments(input=empty_pq, output=str(tmp_path / "em_out")), cfg)


def test_run_dataset_preparation_end_to_end_fused_and_monkeypatch_bypass(tmp_path, monkeypatch):
    """End-to-end ``run_dataset_preparation`` publishes via fused bake and bypasses cleanly when hooks are patched."""
    tok_dir = str(tmp_path / "tekken_e2e")
    _write_synthetic_bytelevel_tokenizer(tok_dir, regex=_TEKKEN_REGEX, ignore_merges=True, use_nfc=False)
    with open(os.path.join(tok_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump({"model_type": "mistral4"}, handle)

    docs = [f"the hello world in testing {i} (alpha-beta, 2024)!" for i in range(1350)]
    pq_path = str(tmp_path / "e2e.parquet")
    pq.write_table(pa.table({"text": docs}), pq_path, compression="SNAPPY", data_page_size=4096)

    cfg = PreprocessingConfig(
        model_name_or_path=tok_dir,
        mode="text",
        text_field="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy="bfd",
        num_shards=1,
        num_proc=4,
    )
    monkeypatch.setattr(prepare_dataset_tool, "_loaded_tokenizer", None)
    monkeypatch.setattr(sample_prefetch, "_armed", None)

    out_dir = str(tmp_path / "published")
    run_dataset_preparation(PrepareDatasetArguments(input=pq_path, output=out_dir), cfg)
    published = read_artifact(out_dir, cfg)

    ref_tok = AutoTokenizer.from_pretrained(tok_dir)
    if ref_tok.pad_token is None:
        ref_tok.pad_token = ref_tok.eos_token
    proc = build_text_batch_processor(
        tokenizer=ref_tok, max_length=64, text_field="text", append_eos=True, truncate=False, keep_attention_mask=False
    )
    ref_tbl = proc({"text": docs})
    ref_tbl = ref_tbl.filter(pc.invert(ref_tbl.column(REJECTION_MARKER))).drop([REJECTION_MARKER])
    assert digest_rows(published, ("input_ids", "seq_lengths")) == digest_rows(
        Dataset(_ref_pack_bfd_batched(ref_tbl, 64, overflow="truncate")), ("input_ids", "seq_lengths")
    )

    # Monkeypatching preprocess_dataset must bypass the fused fast path and invoke the patched function.
    called = []
    orig_preprocess = prepare_dataset_tool.preprocess_dataset

    def _spy_preprocess(*args, **kwargs):
        called.append(True)
        return orig_preprocess(*args, **kwargs)

    monkeypatch.setattr(prepare_dataset_tool, "preprocess_dataset", _spy_preprocess)
    out_dir2 = str(tmp_path / "published_patched")
    run_dataset_preparation(PrepareDatasetArguments(input=pq_path, output=out_dir2), cfg)
    assert called == [True]
    assert digest_rows(read_artifact(out_dir2, cfg), ("input_ids", "seq_lengths")) == digest_rows(
        published, ("input_ids", "seq_lengths")
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
