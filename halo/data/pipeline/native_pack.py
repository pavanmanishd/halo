"""Parallel C11 best-fit-decreasing sequence packer over raw PyArrow ``input_ids`` buffers (single- or multi-chunk),
bit-identical to TRL's per-unit ``_pack_bfd`` for both ``bfd`` (truncate) and ``bfd_split`` (split)."""

from __future__ import annotations

import ctypes
import threading

import pyarrow as pa

from halo.data.pipeline.native_compile import compile_c_shared_lib, wrap_foreign_array

BFD_C_SOURCE = r"""
#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int count;
    int waiting;
    int phase;
} BfdBarrier;

static void bfd_barrier_init(BfdBarrier *b, int count) {
    pthread_mutex_init(&b->mu, NULL);
    pthread_cond_init(&b->cv, NULL);
    b->count = count;
    b->waiting = 0;
    b->phase = 0;
}

static void bfd_barrier_destroy(BfdBarrier *b) {
    pthread_mutex_destroy(&b->mu);
    pthread_cond_destroy(&b->cv);
}

static void bfd_barrier_wait(BfdBarrier *b) {
    pthread_mutex_lock(&b->mu);
    int p = b->phase;
    if (++b->waiting == b->count) {
        b->waiting = 0;
        b->phase = p + 1;
        pthread_cond_broadcast(&b->cv);
    } else {
        while (b->phase == p) pthread_cond_wait(&b->cv, &b->mu);
    }
    pthread_mutex_unlock(&b->mu);
}

typedef struct {
    const uint8_t *src_ptr;
    int32_t len;
} BfdFrag;

typedef struct {
    BfdFrag *frags;
    int32_t *frag_next;
    int32_t *bin_first;
    int32_t *bin_len;
    int32_t *bin_count;
    int32_t n_bins;
    int32_t n_frags;
    int64_t n_tokens;
} BfdUnit;

typedef struct {
    int n_chunks;
    const uint8_t *const *chunk_vals;
    const void *const *chunk_offs;
    const int32_t *chunk_is_large;
    const int64_t *chunk_base_off;
    const int64_t *chunk_row_starts;
    int64_t n_rows;
    int elem_bytes;
    int32_t seq_length;
    int is_split;
    int32_t batch_rows;
    int n_units;
    int n_threads;

    BfdUnit *units;
    int64_t *unit_bin_base;
    int64_t *unit_tok_base;
    int64_t *unit_frag_base;

    int64_t total_bins;
    int64_t total_toks;
    int64_t total_frags;
    int out_is_large;
    uint8_t *out_values;
    void *out_offsets;
    int32_t *out_sl_values;
    int32_t *out_sl_offsets;
    int err;
    BfdBarrier barrier;
} BfdJob;

typedef struct {
    BfdJob *job;
    int tid;
} BfdWorkerArg;

static inline void seg_set(int32_t *tree, int32_t tree_size, int32_t val, int32_t set_to) {
    int32_t i = tree_size + val - 1;
    tree[i] = set_to;
    while (i > 1) {
        i >>= 1;
        int32_t l = tree[i << 1], r = tree[(i << 1) + 1];
        tree[i] = l >= r ? l : r;
    }
}

static inline int32_t seg_search(const int32_t *tree, int32_t tree_size, int32_t val) {
    int32_t i = 1;
    while (i < tree_size) {
        i = (tree[i << 1] >= val) ? (i << 1) : ((i << 1) + 1);
    }
    return tree[i];
}

static inline int find_chunk_for_row(const int64_t *row_starts, int n_chunks, int64_t r) {
    int lo = 0, hi = n_chunks - 1;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (r >= row_starts[mid + 1]) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static inline void read_row_span(const BfdJob *j, int c, int64_t r, const uint8_t **ptr_out, int64_t *len_out) {
    int64_t ai = j->chunk_base_off[c] + (r - j->chunk_row_starts[c]);
    int64_t s, e;
    if (j->chunk_is_large[c]) {
        const int64_t *off64 = (const int64_t *)j->chunk_offs[c];
        s = off64[ai];
        e = off64[ai + 1];
    } else {
        const int32_t *off32 = (const int32_t *)j->chunk_offs[c];
        s = (int64_t)off32[ai];
        e = (int64_t)off32[ai + 1];
    }
    *ptr_out = j->chunk_vals[c] + s * (int64_t)j->elem_bytes;
    *len_out = e - s;
}

static int pack_one_unit(
    const BfdJob *j, int u, int32_t *tree, int32_t tree_size,
    int32_t *counts, int32_t *q_head, int32_t *q_tail
) {
    int64_t r0 = (int64_t)u * j->batch_rows;
    int64_t r1 = r0 + j->batch_rows;
    if (r1 > j->n_rows) r1 = j->n_rows;
    int32_t L = j->seq_length;

    int c0 = find_chunk_for_row(j->chunk_row_starts, j->n_chunks, r0);
    int c = c0;
    int32_t nf = 0;
    for (int64_t r = r0; r < r1; r++) {
        while (r >= j->chunk_row_starts[c + 1]) c++;
        const uint8_t *rptr;
        int64_t dlen;
        read_row_span(j, c, r, &rptr, &dlen);
        if (dlen <= 0) continue;
        nf += j->is_split ? (int32_t)((dlen + L - 1) / L) : 1;
    }
    BfdUnit *unit = &j->units[u];
    memset(unit, 0, sizeof(*unit));
    if (nf == 0) return 0;

    BfdFrag *frags = (BfdFrag *)malloc((size_t)nf * sizeof(BfdFrag));
    int32_t *order = (int32_t *)malloc((size_t)nf * sizeof(int32_t));
    int32_t *frag_next = (int32_t *)malloc((size_t)nf * sizeof(int32_t));
    int32_t *bin_first = (int32_t *)malloc((size_t)nf * sizeof(int32_t));
    int32_t *bin_last = (int32_t *)malloc((size_t)nf * sizeof(int32_t));
    int32_t *bin_len = (int32_t *)malloc((size_t)nf * sizeof(int32_t));
    int32_t *bin_count = (int32_t *)malloc((size_t)nf * sizeof(int32_t));
    int32_t *bin_qnext = (int32_t *)malloc((size_t)nf * sizeof(int32_t));
    if (!frags || !order || !frag_next || !bin_first || !bin_last || !bin_len || !bin_count || !bin_qnext) {
        free(frags); free(order); free(frag_next); free(bin_first);
        free(bin_last); free(bin_len); free(bin_count); free(bin_qnext);
        return -1;
    }

    memset(counts, 0, (size_t)(L + 1) * sizeof(int32_t));
    int32_t fi = 0;
    int64_t unit_toks = 0;
    int64_t eb = (int64_t)j->elem_bytes;
    c = c0;
    for (int64_t r = r0; r < r1; r++) {
        while (r >= j->chunk_row_starts[c + 1]) c++;
        const uint8_t *rptr;
        int64_t dlen;
        read_row_span(j, c, r, &rptr, &dlen);
        if (dlen <= 0) continue;
        if (j->is_split) {
            const uint8_t *cur = rptr;
            while (dlen > 0) {
                int32_t fl = dlen > L ? L : (int32_t)dlen;
                frags[fi].src_ptr = cur;
                frags[fi].len = fl;
                counts[fl]++;
                unit_toks += fl;
                fi++;
                cur += (int64_t)fl * eb;
                dlen -= fl;
            }
        } else {
            int32_t fl = dlen > L ? L : (int32_t)dlen;
            frags[fi].src_ptr = rptr;
            frags[fi].len = fl;
            counts[fl]++;
            unit_toks += fl;
            fi++;
        }
    }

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
            int32_t rem = space - flen;
            bin_qnext[bid] = -1;
            if (q_tail[rem] < 0) {
                q_head[rem] = bid;
                q_tail[rem] = bid;
                if (rem > 0) {
                    int rb = rem - 1;
                    int rw = rb >> 6;
                    lvl1[rw] |= 1ULL << (rb & 63);
                    root |= 1ULL << rw;
                }
            } else {
                bin_qnext[q_tail[rem]] = bid;
                q_tail[rem] = bid;
            }
        }
    } else {
        memset(tree, 0, (size_t)(2 * tree_size) * sizeof(int32_t));
        seg_set(tree, tree_size, L, L);
        for (int32_t k = 0; k < nf; k++) {
            int32_t f = order[k];
            int32_t flen = frags[f].len;
            int32_t space = seg_search(tree, tree_size, flen);
            int32_t bid;
            if (space < L) {
                bid = q_head[space];
                q_head[space] = bin_qnext[bid];
                if (q_head[space] < 0) {
                    q_tail[space] = -1;
                    seg_set(tree, tree_size, space, 0);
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
            int32_t rem = space - flen;
            bin_qnext[bid] = -1;
            if (q_tail[rem] < 0) {
                q_head[rem] = bid;
                q_tail[rem] = bid;
            } else {
                bin_qnext[q_tail[rem]] = bid;
                q_tail[rem] = bid;
            }
            if (rem > 0) seg_set(tree, tree_size, rem, rem);
        }
    }

    free(order);
    free(bin_last);
    free(bin_qnext);
    unit->frags = frags;
    unit->frag_next = frag_next;
    unit->bin_first = bin_first;
    unit->bin_len = bin_len;
    unit->bin_count = bin_count;
    unit->n_bins = n_bins;
    unit->n_frags = nf;
    unit->n_tokens = unit_toks;
    return 0;
}

static void *bfd_worker(void *arg) {
    BfdWorkerArg *wa = (BfdWorkerArg *)arg;
    BfdJob *j = wa->job;
    int tid = wa->tid;
    int u0 = (j->n_units * tid) / j->n_threads;
    int u1 = (j->n_units * (tid + 1)) / j->n_threads;

    int32_t L = j->seq_length;
    int32_t tree_size = 1;
    while (tree_size < L) tree_size <<= 1;
    int32_t *tree = (int32_t *)malloc((size_t)(2 * tree_size) * sizeof(int32_t));
    int32_t *counts = (int32_t *)malloc((size_t)(L + 1) * sizeof(int32_t));
    int32_t *q_head = (int32_t *)malloc((size_t)(L + 1) * sizeof(int32_t));
    int32_t *q_tail = (int32_t *)malloc((size_t)(L + 1) * sizeof(int32_t));
    if (!tree || !counts || !q_head || !q_tail) {
        __atomic_store_n(&j->err, 1, __ATOMIC_RELAXED);
    } else {
        for (int u = u0; u < u1; u++) {
            if (pack_one_unit(j, u, tree, tree_size, counts, q_head, q_tail) < 0) {
                __atomic_store_n(&j->err, 1, __ATOMIC_RELAXED);
                break;
            }
        }
    }
    free(tree); free(counts); free(q_head); free(q_tail);

    bfd_barrier_wait(&j->barrier);

    if (tid == 0 && !j->err) {
        int64_t bb = 0, tb = 0, fb = 0;
        for (int u = 0; u < j->n_units; u++) {
            j->unit_bin_base[u] = bb;
            j->unit_tok_base[u] = tb;
            j->unit_frag_base[u] = fb;
            bb += j->units[u].n_bins;
            tb += j->units[u].n_tokens;
            fb += j->units[u].n_frags;
        }
        j->total_bins = bb;
        j->total_toks = tb;
        j->total_frags = fb;
        j->out_is_large = (tb > INT32_MAX);
        size_t off_sz = j->out_is_large ? sizeof(int64_t) : sizeof(int32_t);
        j->out_values = (uint8_t *)malloc((size_t)(tb ? tb : 1) * (size_t)j->elem_bytes);
        j->out_offsets = malloc((size_t)(bb + 1) * off_sz);
        j->out_sl_values = (int32_t *)malloc((size_t)(fb ? fb : 1) * sizeof(int32_t));
        j->out_sl_offsets = (int32_t *)malloc((size_t)(bb + 1) * sizeof(int32_t));
        if (!j->out_values || !j->out_offsets || !j->out_sl_values || !j->out_sl_offsets) {
            j->err = 1;
        } else {
            if (j->out_is_large) ((int64_t *)j->out_offsets)[0] = 0;
            else ((int32_t *)j->out_offsets)[0] = 0;
            j->out_sl_offsets[0] = 0;
        }
    }

    bfd_barrier_wait(&j->barrier);

    if (!j->err) {
        size_t eb = (size_t)j->elem_bytes;
        for (int u = u0; u < u1; u++) {
            BfdUnit *unit = &j->units[u];
            int64_t bin_pos = j->unit_bin_base[u];
            int64_t tok_pos = j->unit_tok_base[u];
            int64_t sl_pos = j->unit_frag_base[u];
            for (int32_t b = 0; b < unit->n_bins; b++) {
                for (int32_t f = unit->bin_first[b]; f >= 0; f = unit->frag_next[f]) {
                    int32_t fl = unit->frags[f].len;
                    memcpy(
                        j->out_values + tok_pos * (int64_t)eb,
                        unit->frags[f].src_ptr,
                        (size_t)fl * eb
                    );
                    tok_pos += fl;
                    j->out_sl_values[sl_pos++] = fl;
                }
                bin_pos++;
                if (j->out_is_large) ((int64_t *)j->out_offsets)[bin_pos] = tok_pos;
                else ((int32_t *)j->out_offsets)[bin_pos] = (int32_t)tok_pos;
                j->out_sl_offsets[bin_pos] = (int32_t)sl_pos;
            }
        }
    }

    for (int u = u0; u < u1; u++) {
        free(j->units[u].frags);
        free(j->units[u].frag_next);
        free(j->units[u].bin_first);
        free(j->units[u].bin_len);
        free(j->units[u].bin_count);
    }
    return NULL;
}

void bfd_free_buf(void *ptr) { free(ptr); }

int pack_bfd_arrow_chunks(
    int n_chunks,
    const void *const *chunk_vals,
    const void *const *chunk_offs,
    const int32_t *chunk_is_large,
    const int64_t *chunk_base_off,
    const int64_t *chunk_row_starts,
    int64_t n_rows,
    int elem_bytes,
    int32_t seq_length,
    int is_split,
    int32_t batch_rows,
    int n_threads,
    void **out_values,
    void **out_offsets,
    void **out_sl_values,
    void **out_sl_offsets,
    int64_t *out_n_bins,
    int64_t *out_n_tokens,
    int64_t *out_n_frags,
    int *out_is_large
) {
    if (n_chunks <= 0 || n_rows <= 0 || seq_length <= 0 || batch_rows <= 0) return -1;
    int n_units = (int)((n_rows + batch_rows - 1) / batch_rows);
    int T = n_threads < 1 ? 1 : (n_threads > 64 ? 64 : n_threads);
    if (n_units < T) T = n_units;

    BfdJob job;
    memset(&job, 0, sizeof(job));
    job.n_chunks = n_chunks;
    job.chunk_vals = (const uint8_t *const *)chunk_vals;
    job.chunk_offs = chunk_offs;
    job.chunk_is_large = chunk_is_large;
    job.chunk_base_off = chunk_base_off;
    job.chunk_row_starts = chunk_row_starts;
    job.n_rows = n_rows;
    job.elem_bytes = elem_bytes;
    job.seq_length = seq_length;
    job.is_split = is_split;
    job.batch_rows = batch_rows;
    job.n_units = n_units;
    job.n_threads = T;
    job.units = (BfdUnit *)calloc((size_t)n_units, sizeof(BfdUnit));
    job.unit_bin_base = (int64_t *)malloc((size_t)n_units * sizeof(int64_t));
    job.unit_tok_base = (int64_t *)malloc((size_t)n_units * sizeof(int64_t));
    job.unit_frag_base = (int64_t *)malloc((size_t)n_units * sizeof(int64_t));
    if (!job.units || !job.unit_bin_base || !job.unit_tok_base || !job.unit_frag_base) {
        free(job.units); free(job.unit_bin_base); free(job.unit_tok_base); free(job.unit_frag_base);
        return -1;
    }

    bfd_barrier_init(&job.barrier, T);
    pthread_t pths[64];
    BfdWorkerArg wargs[64];
    for (int t = 0; t < T; t++) { wargs[t].job = &job; wargs[t].tid = t; }
    for (int t = 1; t < T; t++) pthread_create(&pths[t], NULL, bfd_worker, &wargs[t]);
    bfd_worker(&wargs[0]);
    for (int t = 1; t < T; t++) pthread_join(pths[t], NULL);
    bfd_barrier_destroy(&job.barrier);

    free(job.units);
    free(job.unit_bin_base);
    free(job.unit_tok_base);
    free(job.unit_frag_base);

    if (job.err) {
        free(job.out_values);
        free(job.out_offsets);
        free(job.out_sl_values);
        free(job.out_sl_offsets);
        return -1;
    }
    *out_values = job.out_values;
    *out_offsets = job.out_offsets;
    *out_sl_values = job.out_sl_values;
    *out_sl_offsets = job.out_sl_offsets;
    *out_n_bins = job.total_bins;
    *out_n_tokens = job.total_toks;
    *out_n_frags = job.total_frags;
    *out_is_large = job.out_is_large;
    return 0;
}
"""

_pack_lock = threading.Lock()
_pack_lib: ctypes.CDLL | None = None
_pack_attempted = False


def _configure_pack_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.bfd_free_buf.argtypes = [ctypes.c_void_p]
    lib.bfd_free_buf.restype = None
    lib.pack_bfd_arrow_chunks.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.pack_bfd_arrow_chunks.restype = ctypes.c_int
    return lib


def bind_pack_lib(lib: ctypes.CDLL | None) -> None:
    """Attach an already-compiled shared library carrying the ``bfd_*`` / ``pack_bfd_*`` entrypoints."""
    global _pack_lib, _pack_attempted
    if lib is None:
        return
    with _pack_lock:
        _pack_lib = _configure_pack_lib(lib)
        _pack_attempted = True


def get_native_pack_lib() -> ctypes.CDLL | None:
    """Returns the compiled C11 BFD packer library, compiling standalone if not already bound."""
    global _pack_lib, _pack_attempted
    if _pack_attempted:
        return _pack_lib
    with _pack_lock:
        if _pack_attempted:
            return _pack_lib
        loaded = compile_c_shared_lib({"pack.c": BFD_C_SOURCE}, prefix="halo-bfd-")
        if loaded is not None:
            _configure_pack_lib(loaded)
        _pack_lib = loaded
        _pack_attempted = True
        return _pack_lib


def pack_arrow_bfd(
    table: pa.Table,
    seq_length: int,
    *,
    strategy: str,
    batch_rows: int,
    num_proc: int,
) -> pa.Table | None:
    """Packs a single-column ``input_ids`` Arrow table with BFD in C11+pthreads, bit-identical to TRL ``_pack_bfd``."""
    if strategy not in ("bfd", "bfd_split") or table.column_names != ["input_ids"] or len(table) == 0:
        return None
    lib = get_native_pack_lib()
    if lib is None:
        return None
    col = table.column("input_ids")
    chunks = [chunk for chunk in col.chunks if len(chunk) > 0]
    if not chunks:
        return None

    first_kind = chunks[0].type
    if not (pa.types.is_list(first_kind) or pa.types.is_large_list(first_kind)):
        return None
    val_type = first_kind.value_type
    if val_type not in (pa.int32(), pa.int64()):
        return None
    elem_bytes = 4 if val_type == pa.int32() else 8

    n_chunks = len(chunks)
    chunk_vals = (ctypes.c_void_p * n_chunks)()
    chunk_offs = (ctypes.c_void_p * n_chunks)()
    chunk_is_large = (ctypes.c_int32 * n_chunks)()
    chunk_base_off = (ctypes.c_int64 * n_chunks)()
    chunk_row_starts = (ctypes.c_int64 * (n_chunks + 1))()
    keepalive = []
    row_acc = 0
    for idx, arr in enumerate(chunks):
        if arr.null_count > 0:
            return None
        kind = arr.type
        if not (pa.types.is_list(kind) or pa.types.is_large_list(kind)) or kind.value_type != val_type:
            return None
        vals_arr = arr.values
        if vals_arr.null_count > 0:
            return None
        off_buf = arr.buffers()[1]
        val_buf = vals_arr.buffers()[1]
        if off_buf is None or val_buf is None:
            return None
        keepalive.append((arr, vals_arr, off_buf, val_buf))
        chunk_vals[idx] = val_buf.address + vals_arr.offset * elem_bytes
        chunk_offs[idx] = off_buf.address
        chunk_is_large[idx] = 1 if pa.types.is_large_list(kind) else 0
        chunk_base_off[idx] = arr.offset
        chunk_row_starts[idx] = row_acc
        row_acc += len(arr)
    chunk_row_starts[n_chunks] = row_acc

    out_vals = ctypes.c_void_p(0)
    out_offs = ctypes.c_void_p(0)
    out_sl_vals = ctypes.c_void_p(0)
    out_sl_offs = ctypes.c_void_p(0)
    out_bins = ctypes.c_int64(0)
    out_toks = ctypes.c_int64(0)
    out_frags = ctypes.c_int64(0)
    out_large = ctypes.c_int(0)
    rc = lib.pack_bfd_arrow_chunks(
        n_chunks,
        chunk_vals,
        chunk_offs,
        chunk_is_large,
        chunk_base_off,
        chunk_row_starts,
        row_acc,
        elem_bytes,
        seq_length,
        1 if strategy == "bfd_split" else 0,
        batch_rows,
        num_proc,
        ctypes.byref(out_vals),
        ctypes.byref(out_offs),
        ctypes.byref(out_sl_vals),
        ctypes.byref(out_sl_offs),
        ctypes.byref(out_bins),
        ctypes.byref(out_toks),
        ctypes.byref(out_frags),
        ctypes.byref(out_large),
    )
    if rc != 0:
        return None

    n_bins = int(out_bins.value)
    n_toks = int(out_toks.value)
    n_frags = int(out_frags.value)
    res_large = bool(out_large.value)
    packed_vals = wrap_foreign_array(out_vals.value, n_toks * elem_bytes, lib.bfd_free_buf, val_type)
    off_type = pa.int64() if res_large else pa.int32()
    packed_offs = wrap_foreign_array(
        out_offs.value, (n_bins + 1) * (8 if res_large else 4), lib.bfd_free_buf, off_type
    )
    sl_vals = wrap_foreign_array(out_sl_vals.value, n_frags * 4, lib.bfd_free_buf, pa.int32())
    sl_offs = wrap_foreign_array(out_sl_offs.value, (n_bins + 1) * 4, lib.bfd_free_buf, pa.int32())
    list_cls = pa.LargeListArray if res_large else pa.ListArray
    return pa.Table.from_arrays(
        [list_cls.from_arrays(packed_offs, packed_vals), pa.ListArray.from_arrays(sl_offs, sl_vals)],
        names=["input_ids", "seq_lengths"],
    )
