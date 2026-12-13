"""Single-pass fused C11 streaming pipeline for local Parquet raw-text packed bakes: mmap'd Parquet page decode
(Snappy/UNCOMPRESSED, PLAIN/RLE_DICTIONARY) -> SIMD C11 BPE with exact BFD early-stop -> 64-ary bitmask BFD packing
-> parallel native C11 FlatBuffers Arrow IPC stream writer straight to disk, with zero intermediate PyArrow tables."""

from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import os
import threading
from dataclasses import asdict
from typing import Any

import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq

from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata, PreprocessingConfig
from halo.data.preprocessed.shard_index import write_stamped_sidecar
from halo.data.sources.paths import METADATA_FILE
from halo.data.vlm_detection import VLM_IMAGE_COLUMNS
from halo.hardware import available_cpu_count

logger = logging.getLogger(__name__)

_COMPRESSION_CODES = {"UNCOMPRESSED": 0, "SNAPPY": 1}
_PACKED_FEATURES_DICT = {
    "input_ids": {"feature": {"dtype": "int32", "_type": "Value"}, "_type": "List"},
    "seq_lengths": {"feature": {"dtype": "int32", "_type": "Value"}, "_type": "List"},
}
_DATASET_INFO_JSON = json.dumps(
    {
        "description": "",
        "citation": "",
        "homepage": "",
        "license": "",
        "features": _PACKED_FEATURES_DICT,
    }
)

FUSED_BAKE_C_SOURCE = r"""
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "pq_decode.h"

extern void *bpe_cache_create(void);
extern void bpe_cache_destroy(void *cache_handle);
extern size_t bpe_max_doc_tokens(const void *model_handle, size_t doc_len, int32_t early_stop);
extern int32_t bpe_encode_doc_into(
    const void *model_handle, void *cache_handle, const uint8_t *doc, size_t doc_len,
    int32_t early_stop, int32_t *dst
);
extern int bpe_doc_has_bitmap(const uint8_t *doc, size_t doc_len, const uint8_t *active_bm);
extern const uint8_t *bpe_static_nfc_bitmap(void);

static inline int64_t fused_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000LL + (int64_t)(ts.tv_nsec / 1000L);
}

static inline int64_t align8_i64(int64_t x) {
    return (x + 7LL) & ~7LL;
}

static inline void put_u16_le(uint8_t *p, uint16_t v) { memcpy(p, &v, 2); }
static inline void put_u32_le(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static inline void put_i32_le(uint8_t *p, int32_t v) { memcpy(p, &v, 4); }
static inline void put_i64_le(uint8_t *p, int64_t v) { memcpy(p, &v, 8); }

/* Writes the exact 288-byte Arrow IPC V5 RecordBatch stream message header (8B continuation/len + 280B FlatBuffer)
   for two non-nullable list<int32> columns: input_ids (n_tokens) and seq_lengths (n_frags). */
static void write_arrow_rb_header(
    uint8_t out[288],
    int64_t n_bins,
    int64_t n_tokens,
    int64_t n_frags,
    int64_t *out_off_idv,
    int64_t *out_off_slo,
    int64_t *out_off_slv,
    int64_t *out_body_len
) {
    int64_t len_id_offs = (n_bins + 1LL) * 4LL;
    int64_t off_id_offs = 0LL;
    int64_t off_id_vals = align8_i64(off_id_offs + len_id_offs);
    int64_t len_id_vals = n_tokens * 4LL;
    int64_t off_sl_offs = align8_i64(off_id_vals + len_id_vals);
    int64_t len_sl_offs = (n_bins + 1LL) * 4LL;
    int64_t off_sl_vals = align8_i64(off_sl_offs + len_sl_offs);
    int64_t len_sl_vals = n_frags * 4LL;
    int64_t body_len = align8_i64(off_sl_vals + len_sl_vals);

    memset(out, 0, 288);
    put_u32_le(out + 0, 0xFFFFFFFFu);
    put_u32_le(out + 4, 280u);
    uint8_t *fb = out + 8;

    put_u32_le(fb + 0, 20u);
    put_u16_le(fb + 8, 12u);
    put_u16_le(fb + 10, 22u);
    put_u16_le(fb + 12, 6u);
    put_u16_le(fb + 14, 5u);
    put_u16_le(fb + 16, 8u);
    put_u16_le(fb + 18, 12u);

    put_i32_le(fb + 20, 12);
    fb[25] = 3u;
    put_u16_le(fb + 26, 4u);
    put_u32_le(fb + 28, 24u);
    put_i64_le(fb + 32, body_len);

    put_u16_le(fb + 42, 10u);
    put_u16_le(fb + 44, 24u);
    put_u16_le(fb + 46, 12u);
    put_u16_le(fb + 48, 4u);
    put_u16_le(fb + 50, 8u);

    put_i32_le(fb + 52, 10);
    put_u32_le(fb + 56, 212u - 56u);
    put_u32_le(fb + 60, 76u - 60u);
    put_i64_le(fb + 64, n_bins);

    put_u32_le(fb + 76, 8u);
    put_i64_le(fb + 80, off_id_offs); put_i64_le(fb + 88, 0LL);
    put_i64_le(fb + 96, off_id_offs); put_i64_le(fb + 104, len_id_offs);
    put_i64_le(fb + 112, off_id_vals); put_i64_le(fb + 120, 0LL);
    put_i64_le(fb + 128, off_id_vals); put_i64_le(fb + 136, len_id_vals);
    put_i64_le(fb + 144, off_sl_offs); put_i64_le(fb + 152, 0LL);
    put_i64_le(fb + 160, off_sl_offs); put_i64_le(fb + 168, len_sl_offs);
    put_i64_le(fb + 176, off_sl_vals); put_i64_le(fb + 184, 0LL);
    put_i64_le(fb + 192, off_sl_vals); put_i64_le(fb + 200, len_sl_vals);

    put_u32_le(fb + 212, 4u);
    put_i64_le(fb + 216, n_bins);   put_i64_le(fb + 224, 0LL);
    put_i64_le(fb + 232, n_tokens); put_i64_le(fb + 240, 0LL);
    put_i64_le(fb + 248, n_bins);   put_i64_le(fb + 256, 0LL);
    put_i64_le(fb + 264, n_frags);  put_i64_le(fb + 272, 0LL);

    *out_off_idv = off_id_vals;
    *out_off_slo = off_sl_offs;
    *out_off_slv = off_sl_vals;
    *out_body_len = body_len;
}

static int write_all(int fd, const uint8_t *buf, size_t len) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = write(fd, buf + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

static inline void fused_seg_set(int32_t *tree, int32_t tree_size, int32_t val, int32_t set_to) {
    int32_t i = tree_size + val - 1;
    tree[i] = set_to;
    while (i > 1) {
        i >>= 1;
        int32_t l = tree[i << 1], r = tree[(i << 1) + 1];
        tree[i] = l >= r ? l : r;
    }
}

static inline int32_t fused_seg_search(const int32_t *tree, int32_t tree_size, int32_t val) {
    int32_t i = 1;
    while (i < tree_size) {
        i = (tree[i << 1] >= val) ? (i << 1) : ((i << 1) + 1);
    }
    return tree[i];
}

typedef struct {
    int32_t *toks;
    int32_t *offs;
    int32_t n_kept;
    int32_t n_toks;
} PageTokSlab;

typedef struct {
    const int32_t *src_ptr;
    int32_t len;
} FusedFrag;

typedef struct {
    const void *bpe_model;
    const uint8_t *nfc_bm;
    int check_nfc;
    int32_t seq_length;
    int is_split;
    int32_t eos_id;
    int32_t batch_rows;

    const PqPageDesc *pages;
    int n_pages;
    size_t max_uncomp;
    int32_t max_pvals;
    const PqDict *dicts;
    const int32_t *rg_comp;
    int max_def_level;

    int n_threads;
    volatile int next_page;
    volatile int err;

    PageTokSlab *slabs;
    uint8_t *page_ready;

    /* Overlapped in-order streaming BFD + sequential Arrow IPC writer state (guarded by drain_mu). */
    pthread_mutex_t drain_mu;
    int out_fd;
    int drain_page;
    int32_t drain_doc;
    int scan_page;
    int64_t avail_kept;
    int64_t total_kept;
    int64_t total_output_rows;
    int64_t total_output_tokens;
    int64_t drain_us;

    int32_t bfd_tree_size;
    int32_t *bfd_tree;
    int32_t *bfd_counts;
    int32_t *bfd_qhead;
    int32_t *bfd_qtail;
    int32_t bfd_frag_cap;
    FusedFrag *bfd_frags;
    int32_t *bfd_order;
    int32_t *bfd_fnext;
    int32_t *bfd_bfirst;
    int32_t *bfd_blast;
    int32_t *bfd_blen;
    int32_t *bfd_bcount;
    int32_t *bfd_bqnext;
    uint8_t *wbuf;
    size_t wbuf_cap;
} FusedJob;

typedef struct {
    FusedJob *job;
    int tid;
} FusedWorkerArg;

static int ensure_tok_cap(int32_t **buf, size_t *cap, size_t need) {
    if (need <= *cap) return 0;
    size_t nc = *cap ? *cap * 2u : 4096u;
    while (nc < need) nc *= 2u;
    int32_t *nb = (int32_t *)realloc(*buf, nc * sizeof(int32_t));
    if (!nb) return -1;
    *buf = nb;
    *cap = nc;
    return 0;
}

static inline int encode_one_doc_into_slab(
    const FusedJob *j, void *bpe_cache, const uint8_t *sptr, uint32_t slen,
    int32_t **toks_p, size_t *toks_cap_p, size_t *tok_len_p, int32_t *offs, int32_t *kept_p
) {
    if (slen == 0u) return 0;
    if (__builtin_expect(j->check_nfc, 0)) {
        if (bpe_doc_has_bitmap(sptr, (size_t)slen, j->nfc_bm)) return -2;
    }
    int32_t L = j->seq_length;
    int32_t early_stop = j->is_split ? -1 : L;
    size_t need = bpe_max_doc_tokens(j->bpe_model, (size_t)slen, early_stop) + 2u;
    if (*tok_len_p + need > *toks_cap_p) {
        if (ensure_tok_cap(toks_p, toks_cap_p, *tok_len_p + need) != 0) return -1;
    }
    int32_t *dst = *toks_p + *tok_len_p;
    int32_t dlen = bpe_encode_doc_into(j->bpe_model, bpe_cache, sptr, (size_t)slen, early_stop, dst);
    if (dlen < 0) return -1;
    if (!j->is_split) {
        if (dlen >= L) {
            dlen = L;
        } else if (j->eos_id >= 0) {
            dst[dlen++] = j->eos_id;
        }
    } else if (j->eos_id >= 0) {
        dst[dlen++] = j->eos_id;
    }
    if (dlen > 0) {
        size_t nlen = *tok_len_p + (size_t)dlen;
        if (nlen > (size_t)INT32_MAX) return -1;
        *tok_len_p = nlen;
        int32_t k = ++(*kept_p);
        offs[k] = (int32_t)nlen;
    }
    return 0;
}

static int fused_decode_encode_page(
    const FusedJob *j, int p, void *bpe_cache, uint8_t *scratch, uint8_t *valid_buf,
    uint32_t **dict_idxs_ptr, size_t *dict_idxs_cap, PageTokSlab *slab_out
) {
    const PqPageDesc *pg = &j->pages[p];
    memset(slab_out, 0, sizeof(*slab_out));
    if (pg->num_values == 0) return 0;

    int32_t comp = j->rg_comp[pg->rg_idx];
    const uint8_t *def_ptr = NULL;
    size_t def_len = 0;
    const uint8_t *val_ptr = NULL;
    const uint8_t *val_end = NULL;

    if (pg->page_type == 0) {
        const uint8_t *buf = NULL;
        if (comp == 1) {
            if (snappy_decompress_fast(pg->payload, (size_t)pg->comp_size, scratch, (size_t)pg->uncomp_size) != 0) {
                return -1;
            }
            buf = scratch;
        } else if (comp == 0) {
            if (pg->comp_size != pg->uncomp_size) return -1;
            buf = pg->payload;
        } else {
            return -1;
        }
        const uint8_t *q = buf, *qend = buf + pg->uncomp_size;
        if (j->max_def_level == 1) {
            if (pg->def_encoding != 3 || (size_t)(qend - q) < 4u) return -1;
            def_len = (size_t)pq_read_le32(q);
            q += 4;
            if (def_len > (size_t)(qend - q)) return -1;
            def_ptr = q;
            q += def_len;
        }
        val_ptr = q;
        val_end = qend;
    } else if (pg->page_type == 3) {
        if (pg->rep_len_v2 != 0 || pg->def_len_v2 < 0 ||
            pg->def_len_v2 > pg->comp_size || pg->def_len_v2 > pg->uncomp_size) {
            return -1;
        }
        def_ptr = pg->payload;
        def_len = (size_t)pg->def_len_v2;
        const uint8_t *vsrc = pg->payload + def_len;
        size_t vc_len = (size_t)(pg->comp_size - pg->def_len_v2);
        size_t vu_len = (size_t)(pg->uncomp_size - pg->def_len_v2);
        if (comp == 1 && pg->is_compressed_v2) {
            if (vu_len == 0 && vc_len == 0) {
                val_ptr = vsrc;
                val_end = vsrc;
            } else {
                if (snappy_decompress_fast(vsrc, vc_len, scratch, vu_len) != 0) return -1;
                val_ptr = scratch;
                val_end = scratch + vu_len;
            }
        } else {
            if (vc_len != vu_len) return -1;
            val_ptr = vsrc;
            val_end = vsrc + vu_len;
        }
    } else {
        return -1;
    }

    int32_t non_null = pg->num_values;
    int all_valid = 1;
    if (j->max_def_level == 1) {
        if (decode_rle_def1_buf(def_ptr, def_len, pg->num_values, valid_buf, &non_null, &all_valid) != 0) return -1;
    }
    if (non_null == 0) return 0;

    size_t toks_cap = (size_t)pg->uncomp_size / 3u + (size_t)non_null * 2u + 256u;
    int32_t *toks = (int32_t *)malloc(toks_cap * sizeof(int32_t));
    int32_t *offs = (int32_t *)malloc((size_t)(non_null + 1) * sizeof(int32_t));
    if (!toks || !offs) { free(toks); free(offs); return -1; }
    offs[0] = 0;
    size_t tok_len = 0;
    int32_t kept = 0;
    int rc = 0;

    if (pg->encoding == 0) {
        const uint8_t *vp = val_ptr;
        if (all_valid) {
            for (int32_t i = 0; i < pg->num_values; i++) {
                if ((size_t)(val_end - vp) < 4u) { rc = -1; break; }
                uint32_t slen = pq_read_le32(vp);
                vp += 4;
                if ((size_t)slen > (size_t)(val_end - vp)) { rc = -1; break; }
                rc = encode_one_doc_into_slab(j, bpe_cache, vp, slen, &toks, &toks_cap, &tok_len, offs, &kept);
                vp += slen;
                if (rc != 0) break;
            }
        } else {
            for (int32_t i = 0; i < pg->num_values; i++) {
                if (!valid_buf[i]) continue;
                if ((size_t)(val_end - vp) < 4u) { rc = -1; break; }
                uint32_t slen = pq_read_le32(vp);
                vp += 4;
                if ((size_t)slen > (size_t)(val_end - vp)) { rc = -1; break; }
                rc = encode_one_doc_into_slab(j, bpe_cache, vp, slen, &toks, &toks_cap, &tok_len, offs, &kept);
                vp += slen;
                if (rc != 0) break;
            }
        }
    } else if (pg->encoding == 8 || pg->encoding == 2) {
        const PqDict *dict = &j->dicts[pg->rg_idx];
        if (!dict->entries || dict->count <= 0 || val_ptr >= val_end) {
            free(toks); free(offs); return -1;
        }
        int bw = (int)(*val_ptr++);
        if ((size_t)non_null > *dict_idxs_cap) {
            free(*dict_idxs_ptr);
            *dict_idxs_ptr = (uint32_t *)malloc((size_t)non_null * sizeof(uint32_t));
            if (!*dict_idxs_ptr) { *dict_idxs_cap = 0; free(toks); free(offs); return -1; }
            *dict_idxs_cap = (size_t)non_null;
        }
        uint32_t *dict_idxs = *dict_idxs_ptr;
        if (decode_rle_u32(val_ptr, (size_t)(val_end - val_ptr), non_null, bw, dict_idxs) != 0) {
            free(toks); free(offs); return -1;
        }
        uint32_t dcnt = (uint32_t)dict->count;
        const PqDictEntry *ents = dict->entries;
        for (int32_t i = 0; i < non_null; i++) {
            if (dict_idxs[i] >= dcnt) { rc = -1; break; }
            PqDictEntry de = ents[dict_idxs[i]];
            rc = encode_one_doc_into_slab(j, bpe_cache, de.ptr, de.len, &toks, &toks_cap, &tok_len, offs, &kept);
            if (rc != 0) break;
        }
    } else {
        rc = -1;
    }

    if (rc != 0 || kept == 0) {
        free(toks);
        free(offs);
        return rc;
    }
    slab_out->toks = toks;
    slab_out->offs = offs;
    slab_out->n_kept = kept;
    slab_out->n_toks = (int32_t)tok_len;
    return 0;
}

static int ensure_bfd_frag_cap(FusedJob *j, int32_t need) {
    if (need <= j->bfd_frag_cap) return 0;
    int32_t nc = j->bfd_frag_cap ? j->bfd_frag_cap * 2 : 2048;
    while (nc < need) nc *= 2;
    FusedFrag *n_frags = (FusedFrag *)realloc(j->bfd_frags, (size_t)nc * sizeof(FusedFrag));
    if (n_frags) j->bfd_frags = n_frags;
    int32_t *n_order = (int32_t *)realloc(j->bfd_order, (size_t)nc * sizeof(int32_t));
    if (n_order) j->bfd_order = n_order;
    int32_t *n_fnext = (int32_t *)realloc(j->bfd_fnext, (size_t)nc * sizeof(int32_t));
    if (n_fnext) j->bfd_fnext = n_fnext;
    int32_t *n_bfirst = (int32_t *)realloc(j->bfd_bfirst, (size_t)nc * sizeof(int32_t));
    if (n_bfirst) j->bfd_bfirst = n_bfirst;
    int32_t *n_blast = (int32_t *)realloc(j->bfd_blast, (size_t)nc * sizeof(int32_t));
    if (n_blast) j->bfd_blast = n_blast;
    int32_t *n_blen = (int32_t *)realloc(j->bfd_blen, (size_t)nc * sizeof(int32_t));
    if (n_blen) j->bfd_blen = n_blen;
    int32_t *n_bcount = (int32_t *)realloc(j->bfd_bcount, (size_t)nc * sizeof(int32_t));
    if (n_bcount) j->bfd_bcount = n_bcount;
    int32_t *n_bqnext = (int32_t *)realloc(j->bfd_bqnext, (size_t)nc * sizeof(int32_t));
    if (n_bqnext) j->bfd_bqnext = n_bqnext;
    if (!n_frags || !n_order || !n_fnext || !n_bfirst || !n_blast || !n_blen || !n_bcount || !n_bqnext) {
        return -1;
    }
    j->bfd_frag_cap = nc;
    return 0;
}

static int drain_pack_and_write_unit(FusedJob *j, int32_t take) {
    int64_t t0 = fused_now_us();
    int32_t L = j->seq_length;
    int start_page = j->drain_page;
    int p = start_page;
    int32_t d = j->drain_doc;
    int32_t rem = take;
    int32_t nf = 0;

    while (rem > 0) {
        while (d >= j->slabs[p].n_kept) { p++; d = 0; }
        const PageTokSlab *sl = &j->slabs[p];
        int32_t avail_p = sl->n_kept - d;
        int32_t use = avail_p < rem ? avail_p : rem;
        if (!j->is_split) {
            nf += use;
        } else {
            for (int32_t i = 0; i < use; i++) {
                int32_t dlen = sl->offs[d + i + 1] - sl->offs[d + i];
                if (dlen > 0) nf += (dlen + L - 1) / L;
            }
        }
        d += use;
        rem -= use;
    }
    if (nf == 0) {
        while (p < j->scan_page && d >= j->slabs[p].n_kept) { p++; d = 0; }
        for (int fp = start_page; fp < p; fp++) {
            free(j->slabs[fp].toks);
            free(j->slabs[fp].offs);
            j->slabs[fp].toks = NULL;
            j->slabs[fp].offs = NULL;
        }
        j->drain_page = p;
        j->drain_doc = d;
        return 0;
    }
    if (ensure_bfd_frag_cap(j, nf) != 0) return -1;

    FusedFrag *frags = j->bfd_frags;
    int32_t *order = j->bfd_order;
    int32_t *frag_next = j->bfd_fnext;
    int32_t *bin_first = j->bfd_bfirst;
    int32_t *bin_last = j->bfd_blast;
    int32_t *bin_len = j->bfd_blen;
    int32_t *bin_count = j->bfd_bcount;
    int32_t *bin_qnext = j->bfd_bqnext;
    int32_t *counts = j->bfd_counts;
    int32_t *q_head = j->bfd_qhead;
    int32_t *q_tail = j->bfd_qtail;

    memset(counts, 0, (size_t)(L + 1) * sizeof(int32_t));
    int32_t fi = 0;
    int64_t unit_toks = 0;
    p = start_page;
    d = j->drain_doc;
    rem = take;
    while (rem > 0) {
        while (d >= j->slabs[p].n_kept) { p++; d = 0; }
        const PageTokSlab *sl = &j->slabs[p];
        int32_t avail_p = sl->n_kept - d;
        int32_t use = avail_p < rem ? avail_p : rem;
        for (int32_t i = 0; i < use; i++) {
            int32_t s = sl->offs[d + i];
            int32_t dlen = sl->offs[d + i + 1] - s;
            if (dlen <= 0) continue;
            const int32_t *rptr = sl->toks + s;
            if (j->is_split) {
                const int32_t *cur = rptr;
                while (dlen > 0) {
                    int32_t fl = dlen > L ? L : dlen;
                    frags[fi].src_ptr = cur;
                    frags[fi].len = fl;
                    counts[fl]++;
                    unit_toks += fl;
                    fi++;
                    cur += fl;
                    dlen -= fl;
                }
            } else {
                int32_t fl = dlen > L ? L : dlen;
                frags[fi].src_ptr = rptr;
                frags[fi].len = fl;
                counts[fl]++;
                unit_toks += fl;
                fi++;
            }
        }
        d += use;
        rem -= use;
    }
    nf = fi;
    if (unit_toks > (int64_t)INT32_MAX) return -1;

    int32_t pos = 0;
    for (int32_t lv = L; lv >= 1; lv--) {
        int32_t cnt = counts[lv];
        counts[lv] = pos;
        pos += cnt;
    }
    for (int32_t i = 0; i < nf; i++) {
        order[counts[frags[i].len]++] = i;
    }

    memset(q_head, -1, (size_t)(L + 1) * sizeof(int32_t));
    memset(q_tail, -1, (size_t)(L + 1) * sizeof(int32_t));

    int32_t n_bins = 0;
    if (L <= 4096) {
        uint64_t lvl1[64];
        memset(lvl1, 0, sizeof(lvl1));
        int lidx = L - 1;
        lvl1[lidx >> 6] = 1ULL << (lidx & 63);
        uint64_t root = 1ULL << (lidx >> 6);
        for (int32_t k = 0; k < nf; k++) {
            int32_t f = order[k];
            int32_t flen = frags[f].len;
            int idx = flen - 1;
            int w = idx >> 6;
            uint64_t m = lvl1[w] & (~0ULL << (idx & 63));
            int bit;
            if (m) {
                bit = (w << 6) + __builtin_ctzll(m);
            } else {
                uint64_t rm = root & (~0ULL << (w + 1));
                int w2 = __builtin_ctzll(rm);
                bit = (w2 << 6) + __builtin_ctzll(lvl1[w2]);
            }
            int32_t space = bit + 1;
            int32_t bid;
            if (space < L) {
                bid = q_head[space];
                q_head[space] = bin_qnext[bid];
                if (q_head[space] < 0) {
                    q_tail[space] = -1;
                    int sb = space - 1;
                    int sw = sb >> 6;
                    lvl1[sw] &= ~(1ULL << (sb & 63));
                    if (lvl1[sw] == 0) root &= ~(1ULL << sw);
                }
                frag_next[bin_last[bid]] = f;
                bin_last[bid] = f;
                bin_len[bid] += flen;
                bin_count[bid]++;
            } else {
                bid = n_bins++;
                bin_first[bid] = f;
                bin_last[bid] = f;
                bin_len[bid] = flen;
                bin_count[bid] = 1;
            }
            frag_next[f] = -1;
            int32_t rem_sp = space - flen;
            bin_qnext[bid] = -1;
            if (q_tail[rem_sp] < 0) {
                q_head[rem_sp] = bid;
                q_tail[rem_sp] = bid;
                if (rem_sp > 0) {
                    int rb = rem_sp - 1;
                    int rw = rb >> 6;
                    lvl1[rw] |= 1ULL << (rb & 63);
                    root |= 1ULL << rw;
                }
            } else {
                bin_qnext[q_tail[rem_sp]] = bid;
                q_tail[rem_sp] = bid;
            }
        }
    } else {
        int32_t *tree = j->bfd_tree;
        int32_t tree_size = j->bfd_tree_size;
        memset(tree, 0, (size_t)(2 * tree_size) * sizeof(int32_t));
        fused_seg_set(tree, tree_size, L, L);
        for (int32_t k = 0; k < nf; k++) {
            int32_t f = order[k];
            int32_t flen = frags[f].len;
            int32_t space = fused_seg_search(tree, tree_size, flen);
            int32_t bid;
            if (space < L) {
                bid = q_head[space];
                q_head[space] = bin_qnext[bid];
                if (q_head[space] < 0) {
                    q_tail[space] = -1;
                    fused_seg_set(tree, tree_size, space, 0);
                }
                frag_next[bin_last[bid]] = f;
                bin_last[bid] = f;
                bin_len[bid] += flen;
                bin_count[bid]++;
            } else {
                bid = n_bins++;
                bin_first[bid] = f;
                bin_last[bid] = f;
                bin_len[bid] = flen;
                bin_count[bid] = 1;
            }
            frag_next[f] = -1;
            int32_t rem_sp = space - flen;
            bin_qnext[bid] = -1;
            if (q_tail[rem_sp] < 0) {
                q_head[rem_sp] = bid;
                q_tail[rem_sp] = bid;
            } else {
                bin_qnext[q_tail[rem_sp]] = bid;
                q_tail[rem_sp] = bid;
            }
            if (rem_sp > 0) fused_seg_set(tree, tree_size, rem_sp, rem_sp);
        }
    }

    int64_t off_idv = 0, off_slo = 0, off_slv = 0, body_len = 0;
    uint8_t hdr[288];
    write_arrow_rb_header(hdr, n_bins, unit_toks, nf, &off_idv, &off_slo, &off_slv, &body_len);
    size_t msg_bytes = (size_t)(288LL + body_len);
    if (msg_bytes > j->wbuf_cap) {
        size_t nc = j->wbuf_cap ? j->wbuf_cap * 2u : (1u << 22);
        while (nc < msg_bytes) nc *= 2u;
        uint8_t *nb = (uint8_t *)realloc(j->wbuf, nc);
        if (!nb) return -1;
        j->wbuf = nb;
        j->wbuf_cap = nc;
    }

    memcpy(j->wbuf, hdr, 288);
    uint8_t *body = j->wbuf + 288;
    int64_t len_ido = ((int64_t)n_bins + 1LL) * 4LL;
    int64_t len_idv = unit_toks * 4LL;
    int64_t len_slo = len_ido;
    int64_t len_slv = (int64_t)nf * 4LL;
    if (off_idv > len_ido) memset(body + len_ido, 0, (size_t)(off_idv - len_ido));
    if (off_slo > off_idv + len_idv) memset(body + off_idv + len_idv, 0, (size_t)(off_slo - (off_idv + len_idv)));
    if (off_slv > off_slo + len_slo) memset(body + off_slo + len_slo, 0, (size_t)(off_slv - (off_slo + len_slo)));
    if (body_len > off_slv + len_slv) memset(body + off_slv + len_slv, 0, (size_t)(body_len - (off_slv + len_slv)));

    int32_t *id_offs = (int32_t *)(body);
    int32_t *id_vals = (int32_t *)(body + off_idv);
    int32_t *sl_offs = (int32_t *)(body + off_slo);
    int32_t *sl_vals = (int32_t *)(body + off_slv);
    int32_t tok_cur = 0;
    int32_t frag_cur = 0;
    for (int32_t b = 0; b < n_bins; b++) {
        id_offs[b] = tok_cur;
        sl_offs[b] = frag_cur;
        for (int32_t f = bin_first[b]; f >= 0; f = frag_next[f]) {
            int32_t flen = frags[f].len;
            memcpy(id_vals + tok_cur, frags[f].src_ptr, (size_t)flen * sizeof(int32_t));
            tok_cur += flen;
            sl_vals[frag_cur++] = flen;
        }
    }
    id_offs[n_bins] = tok_cur;
    sl_offs[n_bins] = frag_cur;

    /* Free every fully-consumed page slab before writing to disk so peak heap stays bounded (~20 MB). */
    while (p < j->scan_page && d >= j->slabs[p].n_kept) { p++; d = 0; }
    for (int fp = start_page; fp < p; fp++) {
        free(j->slabs[fp].toks);
        free(j->slabs[fp].offs);
        j->slabs[fp].toks = NULL;
        j->slabs[fp].offs = NULL;
    }
    j->drain_page = p;
    j->drain_doc = d;

    if (write_all(j->out_fd, j->wbuf, msg_bytes) != 0) return -1;
    j->total_output_rows += n_bins;
    j->total_output_tokens += unit_toks;
    j->drain_us += fused_now_us() - t0;
    return 0;
}

static void try_drain_units_locked(FusedJob *j, int flush_all) {
    while (j->scan_page < j->n_pages &&
           __atomic_load_n(&j->page_ready[j->scan_page], __ATOMIC_ACQUIRE)) {
        j->avail_kept += j->slabs[j->scan_page].n_kept;
        j->scan_page++;
    }
    while (!__atomic_load_n(&j->err, __ATOMIC_RELAXED) &&
           (j->avail_kept >= j->batch_rows || (flush_all && j->avail_kept > 0))) {
        int32_t take = (j->avail_kept >= j->batch_rows) ? j->batch_rows : (int32_t)j->avail_kept;
        if (drain_pack_and_write_unit(j, take) != 0) {
            __atomic_store_n(&j->err, 1, __ATOMIC_RELAXED);
            return;
        }
        j->avail_kept -= take;
        j->total_kept += take;
        while (j->scan_page < j->n_pages &&
               __atomic_load_n(&j->page_ready[j->scan_page], __ATOMIC_ACQUIRE)) {
            j->avail_kept += j->slabs[j->scan_page].n_kept;
            j->scan_page++;
        }
    }
}

static void *fused_worker(void *arg) {
    FusedWorkerArg *wa = (FusedWorkerArg *)arg;
    FusedJob *j = wa->job;

    void *bpe_cache = bpe_cache_create();
    uint8_t *scratch = (uint8_t *)malloc(j->max_uncomp + 64u);
    uint8_t *valid_buf = (j->max_def_level == 1 && j->max_pvals > 0) ? (uint8_t *)malloc((size_t)j->max_pvals) : NULL;
    uint32_t *dict_idxs = NULL;
    size_t dict_idxs_cap = 0;

    if (!bpe_cache || !scratch || (j->max_def_level == 1 && j->max_pvals > 0 && !valid_buf)) {
        __atomic_store_n(&j->err, 1, __ATOMIC_RELAXED);
    } else {
        for (;;) {
            if (__atomic_load_n(&j->err, __ATOMIC_RELAXED)) break;
            int p = __sync_fetch_and_add(&j->next_page, 1);
            if (p >= j->n_pages) break;
            int rc = fused_decode_encode_page(
                j, p, bpe_cache, scratch, valid_buf, &dict_idxs, &dict_idxs_cap, &j->slabs[p]
            );
            if (rc != 0) {
                int code = (rc == -2) ? 2 : 1;
                __atomic_store_n(&j->err, code, __ATOMIC_RELAXED);
                break;
            }
            __atomic_store_n(&j->page_ready[p], 1u, __ATOMIC_RELEASE);
            if (pthread_mutex_trylock(&j->drain_mu) == 0) {
                try_drain_units_locked(j, 0);
                pthread_mutex_unlock(&j->drain_mu);
            }
        }
    }
    bpe_cache_destroy(bpe_cache);
    free(scratch);
    free(valid_buf);
    free(dict_idxs);
    return NULL;
}

int fused_parquet_bpe_bfd_write_arrow(
    const char *parquet_path,
    int n_row_groups,
    const int64_t *rg_starts,
    const int64_t *rg_nvals,
    const int32_t *rg_comp,
    int max_def_level,
    const void *bpe_model,
    int check_nfc,
    int32_t seq_length,
    int is_split,
    int32_t eos_id,
    int32_t batch_rows,
    int n_threads,
    const char *arrow_out_path,
    const uint8_t *schema_bytes,
    int64_t schema_len,
    int64_t *out_kept_docs,
    int64_t *out_rows,
    int64_t *out_tokens,
    int64_t *out_phase_us
) {
    int64_t t_start = fused_now_us();
    if (!parquet_path || !bpe_model || !arrow_out_path || !schema_bytes || schema_len <= 0 ||
        n_row_groups <= 0 || seq_length <= 0 || batch_rows <= 0 ||
        (max_def_level != 0 && max_def_level != 1)) {
        return -1;
    }

    int fd = open(parquet_path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 12) { close(fd); return -1; }
    size_t fsize = (size_t)st.st_size;
    const uint8_t *file_buf = (const uint8_t *)mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (file_buf == MAP_FAILED) return -1;

    const uint8_t *file_end = file_buf + fsize;
    PqDict *dicts = (PqDict *)calloc((size_t)n_row_groups, sizeof(PqDict));
    int page_cap = 256, n_pages = 0;
    PqPageDesc *pages = (PqPageDesc *)malloc((size_t)page_cap * sizeof(PqPageDesc));
    if (!dicts || !pages) goto fail_scan;

    for (int r = 0; r < n_row_groups; r++) {
        if (rg_starts[r] < 0 || (size_t)rg_starts[r] >= fsize || rg_nvals[r] < 0) goto fail_scan;
        const uint8_t *p = file_buf + rg_starts[r];
        int64_t seen = 0, target = rg_nvals[r];
        while (seen < target) {
            PqPageHeader ph;
            if (parse_page_header(&p, file_end, &ph) != 0) goto fail_scan;
            if (ph.comp_size < 0 || ph.uncomp_size < 0 || (size_t)ph.comp_size > (size_t)(file_end - p)) goto fail_scan;
            const uint8_t *payload = p;
            p += ph.comp_size;

            if (ph.page_type == 1) {
                continue;
            } else if (ph.page_type == 2) {
                if (dicts[r].entries != NULL || (ph.encoding != 0 && ph.encoding != 2) || ph.num_values < 0) {
                    goto fail_scan;
                }
                const uint8_t *dbuf = NULL;
                if (rg_comp[r] == 1) {
                    dicts[r].raw_buf = (uint8_t *)malloc((size_t)ph.uncomp_size + 64u);
                    if (!dicts[r].raw_buf) goto fail_scan;
                    if (snappy_decompress_fast(payload, (size_t)ph.comp_size, dicts[r].raw_buf, (size_t)ph.uncomp_size) != 0) {
                        goto fail_scan;
                    }
                    dbuf = dicts[r].raw_buf;
                } else if (rg_comp[r] == 0) {
                    if (ph.comp_size != ph.uncomp_size) goto fail_scan;
                    dbuf = payload;
                } else {
                    goto fail_scan;
                }
                PqDictEntry *ents = (PqDictEntry *)malloc((ph.num_values > 0 ? (size_t)ph.num_values : 1u) * sizeof(PqDictEntry));
                if (!ents) goto fail_scan;
                const uint8_t *dp = dbuf, *dend = dbuf + ph.uncomp_size;
                for (int32_t i = 0; i < ph.num_values; i++) {
                    if ((size_t)(dend - dp) < 4u) { free(ents); goto fail_scan; }
                    uint32_t slen = pq_read_le32(dp);
                    dp += 4;
                    if ((size_t)slen > (size_t)(dend - dp)) { free(ents); goto fail_scan; }
                    ents[i].ptr = dp;
                    ents[i].len = slen;
                    dp += slen;
                }
                dicts[r].entries = ents;
                dicts[r].count = ph.num_values;
            } else if (ph.page_type == 0 || ph.page_type == 3) {
                if (ph.num_values < 0 || (ph.encoding != 0 && ph.encoding != 2 && ph.encoding != 8)) goto fail_scan;
                if (n_pages == page_cap) {
                    page_cap *= 2;
                    PqPageDesc *np = (PqPageDesc *)realloc(pages, (size_t)page_cap * sizeof(PqPageDesc));
                    if (!np) goto fail_scan;
                    pages = np;
                }
                PqPageDesc *pg = &pages[n_pages++];
                pg->rg_idx = r;
                pg->page_type = ph.page_type;
                pg->payload = payload;
                pg->comp_size = ph.comp_size;
                pg->uncomp_size = ph.uncomp_size;
                pg->num_values = ph.num_values;
                pg->encoding = ph.encoding;
                pg->def_encoding = ph.def_encoding;
                pg->def_len_v2 = ph.def_len_v2;
                pg->rep_len_v2 = ph.rep_len_v2;
                pg->is_compressed_v2 = ph.is_compressed_v2;
                seen += ph.num_values;
            } else {
                goto fail_scan;
            }
        }
        if (seen != target) goto fail_scan;
    }

    if (n_pages == 0) goto fail_scan;

    size_t max_uncomp = 0;
    int32_t max_pvals = 0;
    for (int p = 0; p < n_pages; p++) {
        if ((size_t)pages[p].uncomp_size > max_uncomp) max_uncomp = (size_t)pages[p].uncomp_size;
        if (pages[p].num_values > max_pvals) max_pvals = pages[p].num_values;
    }

    int out_fd = open(arrow_out_path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (out_fd < 0) goto fail_scan;
    if (write_all(out_fd, schema_bytes, (size_t)schema_len) != 0) {
        close(out_fd);
        unlink(arrow_out_path);
        goto fail_scan;
    }

    int T = n_threads < 1 ? 1 : (n_threads > 64 ? 64 : n_threads);
    PageTokSlab *slabs = (PageTokSlab *)calloc((size_t)n_pages, sizeof(PageTokSlab));
    uint8_t *page_ready = (uint8_t *)calloc((size_t)n_pages, 1);
    int32_t tree_size = 1;
    while (tree_size < seq_length) tree_size <<= 1;
    int32_t *bfd_tree = (seq_length > 4096) ? (int32_t *)malloc((size_t)(2 * tree_size) * sizeof(int32_t)) : NULL;
    int32_t *bfd_counts = (int32_t *)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    int32_t *bfd_qhead = (int32_t *)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    int32_t *bfd_qtail = (int32_t *)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    if (!slabs || !page_ready || (seq_length > 4096 && !bfd_tree) || !bfd_counts || !bfd_qhead || !bfd_qtail) {
        free(slabs); free(page_ready); free(bfd_tree); free(bfd_counts); free(bfd_qhead); free(bfd_qtail);
        close(out_fd);
        unlink(arrow_out_path);
        goto fail_scan;
    }

    FusedJob job;
    memset(&job, 0, sizeof(job));
    job.bpe_model = bpe_model;
    job.nfc_bm = check_nfc ? bpe_static_nfc_bitmap() : NULL;
    job.check_nfc = check_nfc ? 1 : 0;
    job.seq_length = seq_length;
    job.is_split = is_split ? 1 : 0;
    job.eos_id = eos_id;
    job.batch_rows = batch_rows;
    job.pages = pages;
    job.n_pages = n_pages;
    job.max_uncomp = max_uncomp;
    job.max_pvals = max_pvals;
    job.dicts = dicts;
    job.rg_comp = rg_comp;
    job.max_def_level = max_def_level;
    job.n_threads = T;
    job.slabs = slabs;
    job.page_ready = page_ready;
    job.out_fd = out_fd;
    job.bfd_tree_size = tree_size;
    job.bfd_tree = bfd_tree;
    job.bfd_counts = bfd_counts;
    job.bfd_qhead = bfd_qhead;
    job.bfd_qtail = bfd_qtail;
    pthread_mutex_init(&job.drain_mu, NULL);

    int64_t t_scan_done = fused_now_us();

    pthread_t pths[64];
    FusedWorkerArg wargs[64];
    for (int t = 0; t < T; t++) { wargs[t].job = &job; wargs[t].tid = t; }
    for (int t = 1; t < T; t++) pthread_create(&pths[t], NULL, fused_worker, &wargs[t]);
    fused_worker(&wargs[0]);
    for (int t = 1; t < T; t++) pthread_join(pths[t], NULL);

    int64_t t_stream_done = fused_now_us();

    if (!job.err) {
        try_drain_units_locked(&job, 1);
        if (!job.err && job.total_kept == 0) {
            job.err = 3;
        }
        if (!job.err) {
            uint8_t eos[8] = {0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0};
            if (write_all(job.out_fd, eos, 8u) != 0) job.err = 1;
        }
    }

    int64_t t_tail_done = fused_now_us();

    pthread_mutex_destroy(&job.drain_mu);
    if (close(job.out_fd) != 0) job.err = 1;

    for (int p = 0; p < n_pages; p++) {
        free(slabs[p].toks);
        free(slabs[p].offs);
    }
    free(slabs);
    free(page_ready);
    free(job.bfd_tree);
    free(job.bfd_counts);
    free(job.bfd_qhead);
    free(job.bfd_qtail);
    free(job.bfd_frags);
    free(job.bfd_order);
    free(job.bfd_fnext);
    free(job.bfd_bfirst);
    free(job.bfd_blast);
    free(job.bfd_blen);
    free(job.bfd_bcount);
    free(job.bfd_bqnext);
    free(job.wbuf);
    free(pages);
    for (int r = 0; r < n_row_groups; r++) {
        free(dicts[r].raw_buf);
        free(dicts[r].entries);
    }
    free(dicts);
    munmap((void *)file_buf, fsize);

    int64_t t_end = fused_now_us();

    if (job.err) {
        unlink(arrow_out_path);
        return -job.err;
    }

    if (out_kept_docs) *out_kept_docs = job.total_kept;
    if (out_rows) *out_rows = job.total_output_rows;
    if (out_tokens) *out_tokens = job.total_output_tokens;
    if (out_phase_us) {
        out_phase_us[0] = t_scan_done - t_start;
        out_phase_us[1] = t_stream_done - t_scan_done;
        out_phase_us[2] = t_tail_done - t_stream_done;
        out_phase_us[3] = t_end - t_tail_done;
        out_phase_us[4] = job.drain_us;
    }
    return 0;

fail_scan:
    free(pages);
    if (dicts) {
        for (int r = 0; r < n_row_groups; r++) {
            free(dicts[r].raw_buf);
            free(dicts[r].entries);
        }
        free(dicts);
    }
    munmap((void *)file_buf, fsize);
    return -1;
}
"""

_fused_lib_lock = threading.Lock()
_fused_lib: ctypes.CDLL | None = None
_schema_bytes_cache: bytes | None = None


def _configure_fused_bake_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.fused_parquet_bpe_bfd_write_arrow.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.fused_parquet_bpe_bfd_write_arrow.restype = ctypes.c_int
    return lib


def bind_fused_bake_lib(lib: ctypes.CDLL | None) -> None:
    """Attach the unified C11 shared library carrying ``fused_parquet_bpe_bfd_write_arrow``."""
    global _fused_lib
    if lib is None:
        return
    with _fused_lib_lock:
        _fused_lib = _configure_fused_bake_lib(lib)


def _packed_schema_ipc_prefix() -> bytes:
    """Arrow IPC stream schema message prefix (without the 8-byte EOS marker) for packed ``input_ids``/``seq_lengths``."""
    global _schema_bytes_cache
    if _schema_bytes_cache is None:
        hf_meta = json.dumps({"info": {"features": _PACKED_FEATURES_DICT}}).encode("utf-8")
        schema = pa.schema(
            [
                pa.field("input_ids", pa.list_(pa.int32())),
                pa.field("seq_lengths", pa.list_(pa.int32())),
            ],
            metadata={b"huggingface": hf_meta},
        )
        sink = pa.BufferOutputStream()
        with pa_ipc.new_stream(sink, schema):
            pass
        _schema_bytes_cache = sink.getvalue().to_pybytes()[:-8]
    return _schema_bytes_cache


def inspect_parquet_string_column(
    path: str, column: str
) -> tuple[int, Any, Any, Any, int, int] | None:
    """Validates a local Parquet file for fused text baking; returns ``(n_rg, starts, nvals, comps, max_def, num_rows)``."""
    if not os.path.isfile(path):
        return None
    try:
        pf = pq.ParquetFile(path)
    except OSError:
        return None
    meta = pf.metadata
    if meta is None or meta.num_rows == 0 or meta.num_row_groups == 0:
        return None
    arrow_schema = pf.schema_arrow
    if set(arrow_schema.names) & set(VLM_IMAGE_COLUMNS):
        return None
    col_idx = arrow_schema.get_field_index(column)
    if col_idx < 0:
        return None
    field = arrow_schema.field(col_idx)
    if not (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)):
        return None

    pq_schema = pf.schema
    leaf_idx = -1
    for i in range(len(pq_schema)):
        if pq_schema.column(i).path == column:
            leaf_idx = i
            break
    if leaf_idx < 0:
        return None
    col_desc = pq_schema.column(leaf_idx)
    if col_desc.physical_type != "BYTE_ARRAY" or col_desc.max_repetition_level != 0:
        return None
    max_def = col_desc.max_definition_level
    if max_def not in (0, 1):
        return None

    n_rg = meta.num_row_groups
    rg_starts = (ctypes.c_int64 * n_rg)()
    rg_nvals = (ctypes.c_int64 * n_rg)()
    rg_comp = (ctypes.c_int32 * n_rg)()
    for rg in range(n_rg):
        cc = meta.row_group(rg).column(leaf_idx)
        comp_code = _COMPRESSION_CODES.get(cc.compression)
        if comp_code is None:
            return None
        data_off = cc.data_page_offset
        dict_off = cc.dictionary_page_offset if cc.has_dictionary_page else None
        rg_starts[rg] = dict_off if (dict_off is not None and dict_off < data_off) else data_off
        rg_nvals[rg] = cc.num_values
        rg_comp[rg] = comp_code
    return n_rg, rg_starts, rg_nvals, rg_comp, max_def, meta.num_rows


def try_fused_parquet_bake(
    *,
    parquet_path: str,
    tokenizer: Any,
    config: PreprocessingConfig,
    output_dir: str,
    num_proc: int,
    batch_rows: int = 1000,
) -> PreprocessedDatasetMetadata | None:
    """Runs the single-pass fused C11 Parquet -> BPE -> BFD -> Arrow IPC bake into ``output_dir``, or returns None."""
    lib = _fused_lib
    native = getattr(tokenizer, "native_bpe", None)
    if lib is None or native is None or not native.uses_static_unicode_tables:
        return None
    if config.packing_strategy not in ("bfd", "bfd_split"):
        return None

    inspected = inspect_parquet_string_column(parquet_path, config.text_field)
    if inspected is None:
        return None
    n_rg, rg_starts, rg_nvals, rg_comp, max_def, total_input_rows = inspected

    eos_id = int(tokenizer.eos_token_id) if (config.append_eos and tokenizer.eos_token_id is not None) else -1
    threads = max(1, min(num_proc, available_cpu_count()))
    schema_bytes = _packed_schema_ipc_prefix()

    train_dir = os.path.join(output_dir, "train")
    os.makedirs(train_dir, exist_ok=True)
    arrow_path = os.path.join(train_dir, "data-00000-of-00001.arrow")

    out_kept_docs = ctypes.c_int64(0)
    out_rows = ctypes.c_int64(0)
    out_tokens = ctypes.c_int64(0)
    phase_us = (ctypes.c_int64 * 5)()

    logger.info("[baking train] Main (rank 0)...")
    rc = lib.fused_parquet_bpe_bfd_write_arrow(
        os.fsencode(parquet_path),
        n_rg,
        rg_starts,
        rg_nvals,
        rg_comp,
        max_def,
        ctypes.c_void_p(native.handle),
        1 if native.has_nfc else 0,
        int(config.max_length),
        1 if config.packing_strategy == "bfd_split" else 0,
        eos_id,
        int(batch_rows),
        threads,
        os.fsencode(arrow_path),
        schema_bytes,
        len(schema_bytes),
        ctypes.byref(out_kept_docs),
        ctypes.byref(out_rows),
        ctypes.byref(out_tokens),
        phase_us,
    )
    if rc != 0 or out_rows.value <= 0:
        logger.debug("Fused Parquet bake deferred to standard path (rc=%d)", rc)
        return None
    logger.info("[baking train] Main (rank 0) completed")
    logger.debug(
        "Fused bake phases (ms): scan=%.2f stream=%.2f tail=%.2f close=%.2f overlapped_drain=%.2f "
        "(input=%d kept=%d packed=%d tokens=%d)",
        phase_us[0] / 1000.0,
        phase_us[1] / 1000.0,
        phase_us[2] / 1000.0,
        phase_us[3] / 1000.0,
        phase_us[4] / 1000.0,
        total_input_rows,
        out_kept_docs.value,
        out_rows.value,
        out_tokens.value,
    )

    stat = os.stat(parquet_path)
    fp_key = (
        f"{os.path.abspath(parquet_path)}:{stat.st_size}:{stat.st_mtime_ns}:"
        f"{config.model_name_or_path}:{config.max_length}:{config.packing_strategy}:{eos_id}"
    )
    fingerprint = hashlib.md5(fp_key.encode()).hexdigest()[:16]

    with open(os.path.join(output_dir, "dataset_dict.json"), "w", encoding="utf-8") as handle:
        json.dump({"splits": ["train"]}, handle)
    with open(os.path.join(train_dir, "dataset_info.json"), "w", encoding="utf-8") as handle:
        handle.write(_DATASET_INFO_JSON)
    state = {
        "_data_files": [{"filename": "data-00000-of-00001.arrow"}],
        "_fingerprint": fingerprint,
        "_format_columns": None,
        "_format_kwargs": {},
        "_format_type": None,
        "_output_all_columns": False,
        "_split": "train",
    }
    with open(os.path.join(train_dir, "state.json"), "w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2, sort_keys=True)

    metadata = PreprocessedDatasetMetadata(
        model_name=config.model_name_or_path,
        tokenizer_vocab_size=len(tokenizer),
        rendered_chat_template=None,
        eos_token_ids=None,
        final_turn_closer_ids=None,
        max_length=config.max_length,
        packed=True,
        packing_strategy=config.packing_strategy,
        train_on_completions_only=False,
        is_vlm=False,
        has_pixel_values=False,
        num_shards=1,
        total_train_examples=int(out_rows.value),
        total_test_examples=0,
        config=asdict(config),
    )
    write_stamped_sidecar(os.path.join(output_dir, METADATA_FILE), metadata)
    logger.info(f"Saved metadata to {os.path.join(output_dir, METADATA_FILE)}")
    return metadata
