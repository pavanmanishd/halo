"""Parallel C11 BPE encoder over raw PyArrow buffers, compiled once from stdlib/POSIX C11 with no external tokenizer
dependency. Supports the ByteLevel regex families (Tekken, o200k, Qwen/cl100k) and space-replaced SentencePiece BPE
(Gemma 4); unsupported pipelines return None and keep the existing encoder."""

from __future__ import annotations

import ctypes
import json
import logging
import threading
import unicodedata
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa
from tokenizers import Regex
from tokenizers.normalizers import NFC
from tokenizers.pre_tokenizers import Split

from halo.data.pipeline.native_compile import compile_c_shared_lib, wrap_foreign_array
from halo.data.pipeline.native_pack import BFD_C_SOURCE, bind_pack_lib
from halo.data.pipeline.native_parquet import PARQUET_C_SOURCE, bind_parquet_lib

logger = logging.getLogger(__name__)

MODE_TEKKEN = 0
MODE_O200K = 1
MODE_CL100K_QWEN = 2
MODE_GEMMA_SP = 3

_TEKKEN_REGEX = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_O200K_REGEX = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_CL100K_QWEN_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

_REGEX_TO_MODE = {
    _TEKKEN_REGEX: MODE_TEKKEN,
    _O200K_REGEX: MODE_O200K,
    _CL100K_QWEN_REGEX: MODE_CL100K_QWEN,
}

# Unicode class bits shared with the C engine.
_UC_LU_LT = 1
_UC_LL = 2
_UC_LM_LO = 4
_UC_M = 8
_UC_N = 16
_UC_S = 32

# Header scan ceiling: all tokenizer.json metadata precedes "vocab", under 512 KB even for 2048 added tokens.
_HEADER_SCAN_SIZES = (1 << 19, 1 << 22)

_BPE_C_SOURCE = r"""
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum {
    MODE_TEKKEN = 0,
    MODE_O200K = 1,
    MODE_CL100K_QWEN = 2,
    MODE_GEMMA_SP = 3
};

enum {
    UC_LU_LT = 1,
    UC_LL    = 2,
    UC_LM_LO = 4,
    UC_M     = 8,
    UC_N     = 16,
    UC_S     = 32,
    UC_L     = (UC_LU_LT | UC_LL | UC_LM_LO),
    UC_U_SET = (UC_LU_LT | UC_LM_LO | UC_M),
    UC_L_SET = (UC_LL | UC_LM_LO | UC_M)
};

#define MAX_TOK_BYTES 4096
#define HOT_SLOTS 32768
#define HOT_SHIFT (64 - 15)
#define HOT_MAX_LEN 12
#define HOT_VAL_MAX ((1u << 22) - 1u)
#define CACHE_SLOTS 32768
#define CACHE_MASK (CACHE_SLOTS - 1)
#define CACHE_MAX_KEY 64
#define CACHE_MAX_VAL 16
#define EMPTY_MERGE_KEY UINT64_MAX

typedef struct {
    uint32_t hash32;
    uint32_t off;
    int32_t  id;
    uint16_t len;
    uint16_t pad;
} VocabSlot;

typedef struct {
    uint64_t key;
    uint32_t rank;
    int32_t  merged_id;
} MergeSlot;

typedef struct {
    int32_t  token_id;
    uint32_t child_start;
    uint16_t child_count;
} TrieNode;

typedef struct {
    uint8_t  byte;
    uint32_t next_node;
} TrieEdge;

typedef struct {
    int mode;
    int ignore_merges;
    int byte_fallback;
    int32_t unk_id;
    int32_t metaspace_id;
    int32_t total_vocab_size;

    uint8_t *vocab_arena;
    size_t vocab_arena_len;
    VocabSlot *vocab_table;
    size_t vocab_mask;

    MergeSlot *merge_table;
    size_t merge_mask;

    int32_t byte_ids[256];
    int32_t ascii_ids[128];
    uint8_t added_first[256];
    int n_first_bytes;
    uint8_t first_b0;
    uint8_t first_b1;
    uint64_t first_mask0;
    uint64_t first_mask1;
    TrieNode *trie_nodes;
    TrieEdge *trie_edges;
    uint32_t trie_node_count;

    uint8_t cut_before_space[128];
    uint8_t cut_after_nl[128];

    uint8_t *ucat;
    uint8_t *ucat_known;
    int16_t bl_inv[324];
} BpeModel;

static inline uint64_t hash_bytes(const uint8_t *data, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL ^ ((uint64_t)len * 0x9E3779B97F4A7C15ULL);
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t w;
        memcpy(&w, data + i, 8);
        h ^= w;
        h *= 0x9E3779B97F4A7C15ULL;
        h ^= h >> 31;
    }
    if (i < len) {
        uint64_t tail = 0;
        size_t rem = len - i;
        unsigned sh = 0;
        if (rem >= 4) { uint32_t v; memcpy(&v, data + i, 4); tail = (uint64_t)v; i += 4; rem -= 4; sh = 32; }
        if (rem >= 2) { uint16_t v; memcpy(&v, data + i, 2); tail |= (uint64_t)v << sh; i += 2; rem -= 2; sh += 16; }
        if (rem) { tail |= (uint64_t)data[i] << sh; }
        h ^= tail;
        h *= 0x9E3779B97F4A7C15ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h ? h : 1;
}

static inline uint64_t hash_pair(uint64_t key) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    key *= 0xc4ceb9fe1a85ec53ULL;
    key ^= key >> 33;
    return key;
}

static inline size_t next_pow2(size_t n) {
    size_t p = 16;
    while (p < n) p <<= 1;
    return p;
}

static void init_bl_inv(int16_t bl_inv[324]) {
    for (int i = 0; i < 324; i++) bl_inv[i] = -1;
    int seen[256] = {0};
    for (int b = '!'; b <= '~'; b++) { bl_inv[b] = (int16_t)b; seen[b] = 1; }
    for (int b = 0xA1; b <= 0xAC; b++) { bl_inv[b] = (int16_t)b; seen[b] = 1; }
    for (int b = 0xAE; b <= 0xFF; b++) { bl_inv[b] = (int16_t)b; seen[b] = 1; }
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if (!seen[b]) bl_inv[256 + n++] = (int16_t)b;
    }
}

static inline size_t utf8_decode(const uint8_t *p, const uint8_t *end, uint32_t *cp) {
    uint8_t b0 = p[0];
    if (b0 < 0x80) {
        *cp = b0;
        return 1;
    }
    if ((b0 & 0xE0) == 0xC0 && p + 2 <= end) {
        *cp = ((uint32_t)(b0 & 0x1F) << 6) | (uint32_t)(p[1] & 0x3F);
        return 2;
    }
    if ((b0 & 0xF0) == 0xE0 && p + 3 <= end) {
        *cp = ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(p[1] & 0x3F) << 6) | (uint32_t)(p[2] & 0x3F);
        return 3;
    }
    if ((b0 & 0xF8) == 0xF0 && p + 4 <= end) {
        uint32_t c = ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(p[1] & 0x3F) << 12) |
                     ((uint32_t)(p[2] & 0x3F) << 6) | (uint32_t)(p[3] & 0x3F);
        *cp = c <= 0x10FFFF ? c : 0xFFFD;
        return 4;
    }
    *cp = 0xFFFD;
    return 1;
}

static inline int utf8_encode(uint32_t cp, uint8_t *out) {
    if (cp < 0x80) {
        out[0] = (uint8_t)cp;
        return 1;
    }
    if (cp < 0x800) {
        out[0] = (uint8_t)(0xC0 | (cp >> 6));
        out[1] = (uint8_t)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (uint8_t)(0xE0 | (cp >> 12));
        out[1] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (uint8_t)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (uint8_t)(0xF0 | (cp >> 18));
    out[1] = (uint8_t)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (uint8_t)(0x80 | (cp & 0x3F));
    return 4;
}

static inline int hex_val(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static inline int parse_hex4(const uint8_t *p, uint32_t *out) {
    int h0 = hex_val(p[0]), h1 = hex_val(p[1]), h2 = hex_val(p[2]), h3 = hex_val(p[3]);
    if ((h0 | h1 | h2 | h3) < 0) return -1;
    *out = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
    return 0;
}

static int decode_json_str(
    const uint8_t **pp, const uint8_t *end, uint8_t *out, int max_out,
    int byte_level, const int16_t bl_inv[324], int *out_len
) {
    const uint8_t *p = *pp;
    if (p >= end || *p != '"') return -1;
    p++;
    uint8_t tmp[MAX_TOK_BYTES];
    int tlen = 0;
    while (p < end && *p != '"') {
        uint8_t c = *p++;
        if (c == '\\') {
            if (p >= end) return -1;
            uint8_t e = *p++;
            if (e == '"' || e == '\\' || e == '/') {
                if (tlen >= MAX_TOK_BYTES) return -1;
                tmp[tlen++] = e;
            } else if (e == 'n') { if (tlen >= MAX_TOK_BYTES) return -1; tmp[tlen++] = '\n'; }
            else if (e == 'r') { if (tlen >= MAX_TOK_BYTES) return -1; tmp[tlen++] = '\r'; }
            else if (e == 't') { if (tlen >= MAX_TOK_BYTES) return -1; tmp[tlen++] = '\t'; }
            else if (e == 'b') { if (tlen >= MAX_TOK_BYTES) return -1; tmp[tlen++] = '\b'; }
            else if (e == 'f') { if (tlen >= MAX_TOK_BYTES) return -1; tmp[tlen++] = '\f'; }
            else if (e == 'u') {
                if (p + 4 > end) return -1;
                uint32_t u1;
                if (parse_hex4(p, &u1) < 0) return -1;
                p += 4;
                uint32_t cp = u1;
                if (u1 >= 0xD800 && u1 <= 0xDBFF && p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                    uint32_t u2;
                    if (parse_hex4(p + 2, &u2) == 0 && u2 >= 0xDC00 && u2 <= 0xDFFF) {
                        cp = 0x10000 + ((u1 - 0xD800) << 10) + (u2 - 0xDC00);
                        p += 6;
                    }
                }
                if (tlen + 4 > MAX_TOK_BYTES) return -1;
                tlen += utf8_encode(cp, tmp + tlen);
            } else {
                return -1;
            }
        } else {
            if (tlen >= MAX_TOK_BYTES) return -1;
            tmp[tlen++] = c;
        }
    }
    if (p >= end || *p != '"') return -1;
    *pp = p + 1;
    if (!byte_level) {
        if (tlen > max_out) return -1;
        memcpy(out, tmp, (size_t)tlen);
        *out_len = tlen;
        return 0;
    }
    int olen = 0;
    const uint8_t *q = tmp, *qend = tmp + tlen;
    while (q < qend) {
        uint32_t cp;
        q += utf8_decode(q, qend, &cp);
        if (cp >= 324 || bl_inv[cp] < 0) return -2;
        if (olen >= max_out) return -1;
        out[olen++] = (uint8_t)bl_inv[cp];
    }
    *out_len = olen;
    return 0;
}

static inline int32_t vocab_find_hashed(const BpeModel *m, const uint8_t *s, size_t len, uint64_t h) {
    size_t idx = (size_t)h & m->vocab_mask;
    uint32_t h32 = (uint32_t)(h ^ (h >> 32));
    const VocabSlot *tbl = m->vocab_table;
    const uint8_t *arena = m->vocab_arena;
    for (;;) {
        int32_t id = tbl[idx].id;
        if (id < 0) return -1;
        if (tbl[idx].hash32 == h32 && tbl[idx].len == len && memcmp(arena + tbl[idx].off, s, len) == 0) {
            return id;
        }
        idx = (idx + 1) & m->vocab_mask;
    }
}

static inline int32_t vocab_find(const BpeModel *m, const uint8_t *s, size_t len) {
    return vocab_find_hashed(m, s, len, hash_bytes(s, len));
}

static inline int32_t merge_find(const BpeModel *m, int32_t a, int32_t b, uint32_t *rank_out) {
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    size_t idx = (size_t)hash_pair(key) & m->merge_mask;
    const MergeSlot *tbl = m->merge_table;
    for (;;) {
        uint64_t k = tbl[idx].key;
        if (k == EMPTY_MERGE_KEY) return -1;
        if (k == key) {
            *rank_out = tbl[idx].rank;
            return tbl[idx].merged_id;
        }
        idx = (idx + 1) & m->merge_mask;
    }
}

typedef struct {
    int32_t token_id;
    int32_t first_edge;
} BuildNode;

typedef struct {
    uint8_t byte;
    int32_t next_node;
    int32_t next_edge;
} BuildEdge;

static int build_added_trie(
    BpeModel *m, const uint8_t *bytes, const int32_t *offs, const int32_t *ids, int32_t n_added
) {
    memset(m->added_first, 0, sizeof(m->added_first));
    m->n_first_bytes = 0;
    if (n_added <= 0) {
        m->trie_nodes = NULL;
        m->trie_edges = NULL;
        m->trie_node_count = 0;
        return 0;
    }
    size_t cap_nodes = 64, cap_edges = 64;
    BuildNode *bn = (BuildNode *)malloc(cap_nodes * sizeof(BuildNode));
    BuildEdge *be = (BuildEdge *)malloc(cap_edges * sizeof(BuildEdge));
    if (!bn || !be) { free(bn); free(be); return -1; }
    size_t nn = 1, ne = 0;
    bn[0].token_id = -1;
    bn[0].first_edge = -1;
    for (int32_t a = 0; a < n_added; a++) {
        int32_t st = offs[a], en = offs[a + 1];
        if (en <= st) continue;
        m->added_first[bytes[st]] = 1;
        int32_t cur = 0;
        for (int32_t i = st; i < en; i++) {
            uint8_t ch = bytes[i];
            int32_t found = -1;
            for (int32_t e = bn[cur].first_edge; e >= 0; e = be[e].next_edge) {
                if (be[e].byte == ch) { found = be[e].next_node; break; }
            }
            if (found < 0) {
                if (nn == cap_nodes) {
                    cap_nodes *= 2;
                    BuildNode *nbn = (BuildNode *)realloc(bn, cap_nodes * sizeof(BuildNode));
                    if (!nbn) { free(bn); free(be); return -1; }
                    bn = nbn;
                }
                if (ne == cap_edges) {
                    cap_edges *= 2;
                    BuildEdge *nbe = (BuildEdge *)realloc(be, cap_edges * sizeof(BuildEdge));
                    if (!nbe) { free(bn); free(be); return -1; }
                    be = nbe;
                }
                found = (int32_t)nn++;
                bn[found].token_id = -1;
                bn[found].first_edge = -1;
                be[ne].byte = ch;
                be[ne].next_node = found;
                be[ne].next_edge = bn[cur].first_edge;
                bn[cur].first_edge = (int32_t)ne++;
            }
            cur = found;
        }
        bn[cur].token_id = ids[a];
    }
    for (int b = 0; b < 256; b++) {
        if (m->added_first[b]) {
            if (m->n_first_bytes == 0) m->first_b0 = (uint8_t)b;
            else if (m->n_first_bytes == 1) m->first_b1 = (uint8_t)b;
            m->n_first_bytes++;
        }
    }
    m->first_mask0 = 0x0101010101010101ULL * (uint64_t)m->first_b0;
    m->first_mask1 = 0x0101010101010101ULL * (uint64_t)m->first_b1;
    m->trie_nodes = (TrieNode *)malloc(nn * sizeof(TrieNode));
    m->trie_edges = (TrieEdge *)malloc((ne ? ne : 1) * sizeof(TrieEdge));
    if (!m->trie_nodes || !m->trie_edges) { free(bn); free(be); return -1; }
    uint32_t epos = 0;
    for (size_t i = 0; i < nn; i++) {
        m->trie_nodes[i].token_id = bn[i].token_id;
        m->trie_nodes[i].child_start = epos;
        uint16_t cnt = 0;
        for (int32_t e = bn[i].first_edge; e >= 0; e = be[e].next_edge) {
            m->trie_edges[epos].byte = be[e].byte;
            m->trie_edges[epos].next_node = (uint32_t)be[e].next_node;
            epos++;
            cnt++;
        }
        m->trie_nodes[i].child_count = cnt;
    }
    m->trie_node_count = (uint32_t)nn;
    free(bn);
    free(be);
    return 0;
}

static inline int32_t trie_match_longest(
    const BpeModel *m, const uint8_t *p, const uint8_t *end, size_t *match_len
) {
    uint32_t node = 0;
    int32_t best_id = -1;
    size_t best_len = 0;
    const uint8_t *q = p;
    while (q < end) {
        uint8_t b = *q;
        uint32_t st = m->trie_nodes[node].child_start;
        uint16_t cnt = m->trie_nodes[node].child_count;
        uint32_t nxt = UINT32_MAX;
        for (uint16_t i = 0; i < cnt; i++) {
            if (m->trie_edges[st + i].byte == b) {
                nxt = m->trie_edges[st + i].next_node;
                break;
            }
        }
        if (nxt == UINT32_MAX) break;
        node = nxt;
        q++;
        if (m->trie_nodes[node].token_id >= 0) {
            best_id = m->trie_nodes[node].token_id;
            best_len = (size_t)(q - p);
        }
    }
    *match_len = best_len;
    return best_id;
}

typedef struct {
    uint32_t off;
    uint16_t len;
    int32_t  id;
    uint64_t hash;
} ParsedVocabItem;

typedef struct {
    const uint8_t *start;
    const uint8_t *end;
    int byte_level;
    int is_gemma;
    const int16_t *bl_inv;
    uint8_t *arena;
    size_t arena_len;
    size_t arena_cap;
    ParsedVocabItem *items;
    size_t count;
    size_t cap;
    uint8_t cut_before_space[128];
    uint8_t cut_after_nl[128];
    int err;
} VocabSliceTask;

static inline const uint8_t *skip_ws(const uint8_t *p, const uint8_t *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

static void *parse_vocab_slice(void *arg) {
    VocabSliceTask *t = (VocabSliceTask *)arg;
    const uint8_t *p = t->start, *end = t->end;
    size_t span = (size_t)(end - p);
    t->arena_cap = span / 2 + 4096;
    t->cap = span / 16 + 256;
    t->arena = (uint8_t *)malloc(t->arena_cap);
    t->items = (ParsedVocabItem *)malloc(t->cap * sizeof(ParsedVocabItem));
    if (!t->arena || !t->items) { t->err = -1; return NULL; }
    memset(t->cut_before_space, 0, sizeof(t->cut_before_space));
    memset(t->cut_after_nl, 0, sizeof(t->cut_after_nl));

    uint8_t tok[MAX_TOK_BYTES];
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end || *p == '}') break;
        if (*p == ',') { p++; continue; }
        int tlen = 0;
        int rc = decode_json_str(&p, end, tok, MAX_TOK_BYTES, t->byte_level, t->bl_inv, &tlen);
        if (rc < 0) {
            if (rc == -2) {
                p = skip_ws(p, end);
                if (p < end && *p == ':') p++;
                p = skip_ws(p, end);
                while (p < end && *p >= '0' && *p <= '9') p++;
                continue;
            }
            t->err = -1;
            return NULL;
        }
        p = skip_ws(p, end);
        if (p >= end || *p != ':') { t->err = -1; return NULL; }
        p = skip_ws(p + 1, end);
        if (p >= end || *p < '0' || *p > '9') { t->err = -1; return NULL; }
        int64_t val = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            val = val * 10 + (*p++ - '0');
        }
        if (t->is_gemma) {
            for (int i = 0; i + 3 < tlen; i++) {
                if (tok[i] >= 0x21 && tok[i] <= 0x7E &&
                    tok[i + 1] == 0xE2 && tok[i + 2] == 0x96 && tok[i + 3] == 0x81) {
                    t->cut_before_space[tok[i]] = 1;
                }
            }
            for (int i = 0; i + 1 < tlen; i++) {
                if (tok[i] == '\n' && tok[i + 1] < 128) {
                    t->cut_after_nl[tok[i + 1]] = 1;
                }
            }
        }
        if (t->arena_len + (size_t)tlen > t->arena_cap) {
            t->arena_cap = t->arena_cap * 2 + (size_t)tlen;
            uint8_t *na = (uint8_t *)realloc(t->arena, t->arena_cap);
            if (!na) { t->err = -1; return NULL; }
            t->arena = na;
        }
        if (t->count == t->cap) {
            t->cap *= 2;
            ParsedVocabItem *ni = (ParsedVocabItem *)realloc(t->items, t->cap * sizeof(ParsedVocabItem));
            if (!ni) { t->err = -1; return NULL; }
            t->items = ni;
        }
        memcpy(t->arena + t->arena_len, tok, (size_t)tlen);
        t->items[t->count].off = (uint32_t)t->arena_len;
        t->items[t->count].len = (uint16_t)tlen;
        t->items[t->count].id = (int32_t)val;
        t->items[t->count].hash = hash_bytes(tok, (size_t)tlen);
        t->arena_len += (size_t)tlen;
        t->count++;
    }
    return NULL;
}

typedef struct {
    uint64_t key;
    int32_t  merged_id;
} ParsedMerge;

typedef struct {
    const BpeModel *m;
    const uint8_t *start;
    const uint8_t *end;
    int byte_level;
    int is_list_format;
    ParsedMerge *items;
    size_t count;
    size_t cap;
    int err;
} MergeSliceTask;

static void *parse_merge_slice(void *arg) {
    MergeSliceTask *t = (MergeSliceTask *)arg;
    const BpeModel *m = t->m;
    const uint8_t *p = t->start, *end = t->end;
    size_t span = (size_t)(end - p);
    t->cap = span / 24 + 256;
    t->items = (ParsedMerge *)malloc(t->cap * sizeof(ParsedMerge));
    if (!t->items) { t->err = -1; return NULL; }

    uint8_t a[MAX_TOK_BYTES], b[MAX_TOK_BYTES], ab[MAX_TOK_BYTES * 2];
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end || *p == ']') break;
        if (*p == ',') { p++; continue; }
        int alen = 0, blen = 0;
        if (t->is_list_format) {
            if (*p != '[') { t->err = -1; return NULL; }
            p = skip_ws(p + 1, end);
            if (decode_json_str(&p, end, a, MAX_TOK_BYTES, t->byte_level, m->bl_inv, &alen) < 0) {
                t->err = -1; return NULL;
            }
            p = skip_ws(p, end);
            if (p >= end || *p != ',') { t->err = -1; return NULL; }
            p = skip_ws(p + 1, end);
            if (decode_json_str(&p, end, b, MAX_TOK_BYTES, t->byte_level, m->bl_inv, &blen) < 0) {
                t->err = -1; return NULL;
            }
            p = skip_ws(p, end);
            if (p >= end || *p != ']') { t->err = -1; return NULL; }
            p++;
        } else {
            uint8_t raw[MAX_TOK_BYTES * 2];
            int rlen = 0;
            if (decode_json_str(&p, end, raw, MAX_TOK_BYTES * 2, 0, m->bl_inv, &rlen) < 0) {
                t->err = -1; return NULL;
            }
            const uint8_t *sp = (const uint8_t *)memchr(raw, ' ', (size_t)rlen);
            if (!sp) { t->err = -1; return NULL; }
            int ra = (int)(sp - raw), rb = rlen - ra - 1;
            if (!t->byte_level) {
                memcpy(a, raw, (size_t)ra); alen = ra;
                memcpy(b, sp + 1, (size_t)rb); blen = rb;
            } else {
                const uint8_t *q = raw, *qe = raw + ra;
                while (q < qe) {
                    uint32_t cp; q += utf8_decode(q, qe, &cp);
                    if (cp >= 324 || m->bl_inv[cp] < 0) { t->err = -1; return NULL; }
                    a[alen++] = (uint8_t)m->bl_inv[cp];
                }
                q = sp + 1; qe = raw + rlen;
                while (q < qe) {
                    uint32_t cp; q += utf8_decode(q, qe, &cp);
                    if (cp >= 324 || m->bl_inv[cp] < 0) { t->err = -1; return NULL; }
                    b[blen++] = (uint8_t)m->bl_inv[cp];
                }
            }
        }
        int32_t id_a = vocab_find(m, a, (size_t)alen);
        int32_t id_b = vocab_find(m, b, (size_t)blen);
        if (id_a < 0 || id_b < 0 || alen + blen > MAX_TOK_BYTES * 2) { t->err = -1; return NULL; }
        memcpy(ab, a, (size_t)alen);
        memcpy(ab + alen, b, (size_t)blen);
        int32_t id_ab = vocab_find(m, ab, (size_t)(alen + blen));
        if (id_ab < 0) { t->err = -1; return NULL; }
        if (t->count == t->cap) {
            t->cap *= 2;
            ParsedMerge *ni = (ParsedMerge *)realloc(t->items, t->cap * sizeof(ParsedMerge));
            if (!ni) { t->err = -1; return NULL; }
            t->items = ni;
        }
        t->items[t->count].key = ((uint64_t)(uint32_t)id_a << 32) | (uint32_t)id_b;
        t->items[t->count].merged_id = id_ab;
        t->count++;
    }
    return NULL;
}

static const uint8_t *find_matching_delim(const uint8_t *p, const uint8_t *end, uint8_t open_c, uint8_t close_c) {
    int depth = 0, in_str = 0;
    while (p < end) {
        uint8_t c = *p++;
        if (in_str) {
            if (c == '\\') { if (p < end) p++; }
            else if (c == '"') in_str = 0;
        } else {
            if (c == '"') in_str = 1;
            else if (c == open_c) depth++;
            else if (c == close_c && --depth == 0) return p - 1;
        }
    }
    return NULL;
}

void bpe_free(void *handle) {
    BpeModel *m = (BpeModel *)handle;
    if (!m) return;
    free(m->vocab_arena);
    free(m->vocab_table);
    free(m->merge_table);
    free(m->trie_nodes);
    free(m->trie_edges);
    free(m->ucat);
    free(m->ucat_known);
    free(m);
}

void *bpe_load_file(
    const char *path,
    int mode,
    int ignore_merges,
    int byte_fallback,
    const char *unk_token,
    int64_t vocab_brace_off,
    int64_t merges_bracket_off,
    const uint8_t *added_bytes,
    const int32_t *added_offsets,
    const int32_t *added_ids,
    int32_t n_added,
    int n_threads,
    int32_t *out_vocab_size
) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) < 0 || st.st_size <= 0) { close(fd); return NULL; }
    size_t fsize = (size_t)st.st_size;
    const uint8_t *buf = (const uint8_t *)mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (buf == MAP_FAILED) return NULL;

    BpeModel *m = (BpeModel *)calloc(1, sizeof(BpeModel));
    if (!m) { munmap((void *)buf, fsize); return NULL; }
    m->mode = mode;
    m->ignore_merges = ignore_merges;
    m->byte_fallback = byte_fallback;
    m->unk_id = -1;
    m->metaspace_id = -1;
    init_bl_inv(m->bl_inv);

    m->ucat = (uint8_t *)calloc(0x110000, 1);
    m->ucat_known = (uint8_t *)calloc(0x110000 / 8 + 1, 1);
    if (!m->ucat || !m->ucat_known) goto fail;

    for (int c = 0; c < 128; c++) {
        uint8_t cat = 0;
        if (c >= 'A' && c <= 'Z') cat = UC_LU_LT;
        else if (c >= 'a' && c <= 'z') cat = UC_LL;
        else if (c >= '0' && c <= '9') cat = UC_N;
        else if ((c >= 0x09 && c <= 0x0D) || c == 0x20) cat = UC_S;
        m->ucat[c] = cat;
        m->ucat_known[c >> 3] |= (uint8_t)(1u << (c & 7));
    }

    if (build_added_trie(m, added_bytes, added_offsets, added_ids, n_added) < 0) goto fail;

    if (vocab_brace_off < 0 || (size_t)vocab_brace_off >= fsize || buf[vocab_brace_off] != '{') goto fail;
    if (merges_bracket_off < 0 || (size_t)merges_bracket_off >= fsize || buf[merges_bracket_off] != '[') goto fail;

    const uint8_t *v_open = buf + vocab_brace_off;
    const uint8_t *v_end = NULL;
    if (merges_bracket_off > vocab_brace_off) {
        const uint8_t *q = buf + merges_bracket_off;
        while (q > v_open && *q != '}') q--;
        if (q > v_open && *q == '}') v_end = q;
    }
    if (!v_end) v_end = find_matching_delim(v_open, buf + fsize, '{', '}');
    if (!v_end) goto fail;

    const uint8_t *mg_open = buf + merges_bracket_off;
    const uint8_t *mg_end = NULL;
    {
        const uint8_t *q = buf + fsize;
        while (q > mg_open && (q[-1] == ' ' || q[-1] == '\n' || q[-1] == '\r' || q[-1] == '\t' || q[-1] == '}')) q--;
        if (q > mg_open && q[-1] == ']') mg_end = q - 1;
    }
    if (!mg_end) mg_end = find_matching_delim(mg_open, buf + fsize, '[', ']');
    if (!mg_end) goto fail;

    int T = n_threads < 1 ? 1 : (n_threads > 64 ? 64 : n_threads);
    int byte_level = (mode != MODE_GEMMA_SP);
    int is_gemma = (mode == MODE_GEMMA_SP);

    int v_threads = (v_open + 1 < v_end && v_open[1] == '\n' && (size_t)(v_end - v_open) > 65536) ? T : 1;
    VocabSliceTask vtasks[64];
    pthread_t pths[64];
    memset(vtasks, 0, (size_t)v_threads * sizeof(VocabSliceTask));
    const uint8_t *v_body = v_open + 1;
    size_t v_span = (size_t)(v_end - v_body);
    for (int t = 0; t < v_threads; t++) {
        const uint8_t *s = (t == 0) ? v_body : vtasks[t - 1].end;
        const uint8_t *e;
        if (t == v_threads - 1) {
            e = v_end;
        } else {
            e = v_body + (v_span * (size_t)(t + 1)) / (size_t)v_threads;
            if (e < s) e = s;
            while (e < v_end && *e != '\n') e++;
            if (e < v_end) e++;
        }
        vtasks[t].start = s;
        vtasks[t].end = e;
        vtasks[t].byte_level = byte_level;
        vtasks[t].is_gemma = is_gemma;
        vtasks[t].bl_inv = m->bl_inv;
    }
    for (int t = 1; t < v_threads; t++) pthread_create(&pths[t], NULL, parse_vocab_slice, &vtasks[t]);
    parse_vocab_slice(&vtasks[0]);
    for (int t = 1; t < v_threads; t++) pthread_join(pths[t], NULL);

    size_t total_vocab = 0, total_arena = 0;
    int v_err = 0;
    for (int t = 0; t < v_threads; t++) {
        if (vtasks[t].err) v_err = 1;
        total_vocab += vtasks[t].count;
        total_arena += vtasks[t].arena_len;
    }
    if (v_err || total_vocab == 0) {
        for (int t = 0; t < v_threads; t++) { free(vtasks[t].arena); free(vtasks[t].items); }
        goto fail;
    }

    if (is_gemma) {
        for (int c = 0x21; c <= 0x7E; c++) m->cut_before_space[c] = 1;
        for (int c = 'A'; c <= 'Z'; c++) m->cut_after_nl[c] = 1;
        for (int c = 'a'; c <= 'z'; c++) m->cut_after_nl[c] = 1;
        for (int c = '0'; c <= '9'; c++) m->cut_after_nl[c] = 1;
        for (int t = 0; t < v_threads; t++) {
            for (int c = 0; c < 128; c++) {
                if (vtasks[t].cut_before_space[c]) m->cut_before_space[c] = 0;
                if (vtasks[t].cut_after_nl[c]) m->cut_after_nl[c] = 0;
            }
        }
    }

    m->vocab_arena = (uint8_t *)malloc(total_arena ? total_arena : 1);
    size_t vcap = next_pow2(total_vocab * 2 + 16);
    m->vocab_table = (VocabSlot *)malloc(vcap * sizeof(VocabSlot));
    if (!m->vocab_arena || !m->vocab_table) {
        for (int t = 0; t < v_threads; t++) { free(vtasks[t].arena); free(vtasks[t].items); }
        goto fail;
    }
    for (size_t i = 0; i < vcap; i++) m->vocab_table[i].id = -1;
    m->vocab_mask = vcap - 1;

    int32_t max_id = 0;
    size_t a_off = 0;
    for (int t = 0; t < v_threads; t++) {
        memcpy(m->vocab_arena + a_off, vtasks[t].arena, vtasks[t].arena_len);
        for (size_t i = 0; i < vtasks[t].count; i++) {
            ParsedVocabItem it = vtasks[t].items[i];
            if (it.id > max_id) max_id = it.id;
            size_t idx = (size_t)it.hash & m->vocab_mask;
            while (m->vocab_table[idx].id >= 0) idx = (idx + 1) & m->vocab_mask;
            m->vocab_table[idx].hash32 = (uint32_t)(it.hash ^ (it.hash >> 32));
            m->vocab_table[idx].off = (uint32_t)(a_off + it.off);
            m->vocab_table[idx].len = it.len;
            m->vocab_table[idx].id = it.id;
        }
        a_off += vtasks[t].arena_len;
        free(vtasks[t].arena);
        free(vtasks[t].items);
    }
    m->vocab_arena_len = total_arena;

    for (int32_t i = 0; i < n_added; i++) {
        if (added_ids[i] > max_id) max_id = added_ids[i];
    }
    size_t id_bits_len = (size_t)(max_id / 8 + 2);
    uint8_t *id_seen = (uint8_t *)calloc(id_bits_len, 1);
    if (!id_seen) goto fail;
    int32_t unique_ids = 0;
    for (size_t i = 0; i < vcap; i++) {
        int32_t id = m->vocab_table[i].id;
        if (id >= 0 && !(id_seen[id >> 3] & (1u << (id & 7)))) {
            id_seen[id >> 3] |= (uint8_t)(1u << (id & 7));
            unique_ids++;
        }
    }
    for (int32_t i = 0; i < n_added; i++) {
        int32_t id = added_ids[i];
        if (id >= 0 && !(id_seen[id >> 3] & (1u << (id & 7)))) {
            id_seen[id >> 3] |= (uint8_t)(1u << (id & 7));
            unique_ids++;
        }
    }
    free(id_seen);
    m->total_vocab_size = unique_ids;
    if (out_vocab_size) *out_vocab_size = unique_ids;

    if (unk_token && unk_token[0]) {
        m->unk_id = vocab_find(m, (const uint8_t *)unk_token, strlen(unk_token));
    }

    if (byte_level) {
        for (int b = 0; b < 256; b++) {
            uint8_t bb = (uint8_t)b;
            int32_t id = vocab_find(m, &bb, 1);
            if (id < 0) goto fail;
            m->byte_ids[b] = id;
        }
    } else {
        static const uint8_t METASPACE[3] = {0xE2, 0x96, 0x81};
        m->metaspace_id = vocab_find(m, METASPACE, 3);
        static const char HEX[] = "0123456789ABCDEF";
        uint8_t hex_tok[6] = {'<', '0', 'x', '0', '0', '>'};
        for (int b = 0; b < 256; b++) {
            hex_tok[3] = (uint8_t)HEX[b >> 4];
            hex_tok[4] = (uint8_t)HEX[b & 0xF];
            int32_t id = vocab_find(m, hex_tok, 6);
            if (byte_fallback && id < 0) goto fail;
            m->byte_ids[b] = id;
        }
        for (int b = 0; b < 128; b++) {
            uint8_t bb = (uint8_t)b;
            m->ascii_ids[b] = vocab_find(m, &bb, 1);
        }
    }

    const uint8_t *mg_first = skip_ws(mg_open + 1, mg_end);
    int is_list_fmt = (mg_first < mg_end && *mg_first == '[');
    int mg_threads = (is_list_fmt && mg_open + 1 < mg_end && mg_open[1] == '\n' && (size_t)(mg_end - mg_open) > 65536) ? T : 1;

    MergeSliceTask mtasks[64];
    memset(mtasks, 0, (size_t)mg_threads * sizeof(MergeSliceTask));
    const uint8_t *mg_body = mg_open + 1;
    size_t mg_span = (size_t)(mg_end - mg_body);
    for (int t = 0; t < mg_threads; t++) {
        const uint8_t *s = (t == 0) ? mg_body : mtasks[t - 1].end;
        const uint8_t *e;
        if (t == mg_threads - 1) {
            e = mg_end;
        } else {
            e = mg_body + (mg_span * (size_t)(t + 1)) / (size_t)mg_threads;
            if (e < s) e = s;
            while (e < mg_end) {
                while (e < mg_end && *e != '\n') e++;
                if (e >= mg_end) break;
                const uint8_t *q = e + 1;
                while (q < mg_end && (*q == ' ' || *q == '\t')) q++;
                if (q + 2 < mg_end && q[0] == ']' && q[1] == ',' && (q[2] == '\n' || q[2] == '\r')) {
                    e = q + 3;
                    break;
                }
                e++;
            }
            if (e > mg_end) e = mg_end;
        }
        mtasks[t].m = m;
        mtasks[t].start = s;
        mtasks[t].end = e;
        mtasks[t].byte_level = byte_level;
        mtasks[t].is_list_format = is_list_fmt;
    }
    for (int t = 1; t < mg_threads; t++) pthread_create(&pths[t], NULL, parse_merge_slice, &mtasks[t]);
    parse_merge_slice(&mtasks[0]);
    for (int t = 1; t < mg_threads; t++) pthread_join(pths[t], NULL);

    size_t total_merges = 0;
    int m_err = 0;
    for (int t = 0; t < mg_threads; t++) {
        if (mtasks[t].err) m_err = 1;
        total_merges += mtasks[t].count;
    }
    if (m_err) {
        for (int t = 0; t < mg_threads; t++) free(mtasks[t].items);
        goto fail;
    }

    size_t mcap = next_pow2(total_merges * 2 + 16);
    m->merge_table = (MergeSlot *)malloc(mcap * sizeof(MergeSlot));
    if (!m->merge_table) {
        for (int t = 0; t < mg_threads; t++) free(mtasks[t].items);
        goto fail;
    }
    for (size_t i = 0; i < mcap; i++) m->merge_table[i].key = EMPTY_MERGE_KEY;
    m->merge_mask = mcap - 1;

    uint32_t rank = 0;
    for (int t = 0; t < mg_threads; t++) {
        for (size_t i = 0; i < mtasks[t].count; i++) {
            uint64_t k = mtasks[t].items[i].key;
            int32_t mid = mtasks[t].items[i].merged_id;
            size_t idx = (size_t)hash_pair(k) & m->merge_mask;
            for (;;) {
                if (m->merge_table[idx].key == EMPTY_MERGE_KEY) {
                    m->merge_table[idx].key = k;
                    m->merge_table[idx].rank = rank;
                    m->merge_table[idx].merged_id = mid;
                    break;
                }
                if (m->merge_table[idx].key == k) break;
                idx = (idx + 1) & m->merge_mask;
            }
            rank++;
        }
        free(mtasks[t].items);
    }

    munmap((void *)buf, fsize);
    return m;

fail:
    munmap((void *)buf, fsize);
    bpe_free(m);
    return NULL;
}

int32_t bpe_token_to_id(void *handle, const uint8_t *token, int32_t token_len, int byte_level_encode) {
    BpeModel *m = (BpeModel *)handle;
    if (!m || token_len <= 0) return -1;
    if (m->trie_node_count > 0 && m->added_first[token[0]]) {
        size_t mlen = 0;
        int32_t aid = trie_match_longest(m, token, token + token_len, &mlen);
        if (aid >= 0 && (int32_t)mlen == token_len) return aid;
    }
    if (!byte_level_encode || m->mode == MODE_GEMMA_SP) {
        return vocab_find(m, token, (size_t)token_len);
    }
    uint8_t raw[MAX_TOK_BYTES];
    int rlen = 0;
    const uint8_t *p = token, *end = token + token_len;
    while (p < end) {
        uint32_t cp;
        p += utf8_decode(p, end, &cp);
        if (cp >= 324 || m->bl_inv[cp] < 0) return -1;
        if (rlen >= MAX_TOK_BYTES) return -1;
        raw[rlen++] = (uint8_t)m->bl_inv[cp];
    }
    return vocab_find(m, raw, (size_t)rlen);
}

typedef struct {
    const BpeModel *m;
    const uint8_t *data;
    size_t start;
    size_t end;
    uint32_t *found;
    size_t count;
    size_t cap;
    uint8_t *local_seen;
} ScanTask;

static void *scan_non_ascii_worker(void *arg) {
    ScanTask *t = (ScanTask *)arg;
    const uint8_t *p = t->data + t->start;
    const uint8_t *end = t->data + t->end;
    const uint8_t *known = t->m->ucat_known;
    if (t->start > 0) {
        while (p < end && (*p & 0xC0) == 0x80) p++;
    }
    while (p < end) {
        while (p + 8 <= end) {
            uint64_t w;
            memcpy(&w, p, 8);
            if (w & 0x8080808080808080ULL) break;
            p += 8;
        }
        if (p >= end) break;
        if (*p < 0x80) { p++; continue; }
        uint32_t cp;
        p += utf8_decode(p, end, &cp);
        if (cp >= 0x80 && cp < 0x110000 && !(known[cp >> 3] & (1u << (cp & 7)))) {
            if (!t->local_seen) {
                t->local_seen = (uint8_t *)calloc(0x110000 / 8 + 1, 1);
                if (!t->local_seen) return NULL;
            }
            if (!(t->local_seen[cp >> 3] & (1u << (cp & 7)))) {
                t->local_seen[cp >> 3] |= (uint8_t)(1u << (cp & 7));
                if (t->count == t->cap) {
                    t->cap = t->cap ? t->cap * 2 : 256;
                    uint32_t *nf = (uint32_t *)realloc(t->found, t->cap * sizeof(uint32_t));
                    if (!nf) return NULL;
                    t->found = nf;
                }
                t->found[t->count++] = cp;
            }
        }
    }
    return NULL;
}

int32_t bpe_scan_unknown_non_ascii(
    void *handle, const uint8_t *data, int64_t total_bytes, int n_threads, uint32_t **out_cps
) {
    BpeModel *m = (BpeModel *)handle;
    *out_cps = NULL;
    if (!m || total_bytes <= 0) return 0;
    int T = n_threads < 1 ? 1 : (n_threads > 64 ? 64 : n_threads);
    if (total_bytes < 65536) T = 1;
    ScanTask tasks[64];
    pthread_t pths[64];
    memset(tasks, 0, (size_t)T * sizeof(ScanTask));
    for (int t = 0; t < T; t++) {
        tasks[t].m = m;
        tasks[t].data = data;
        tasks[t].start = ((size_t)total_bytes * (size_t)t) / (size_t)T;
        tasks[t].end = ((size_t)total_bytes * (size_t)(t + 1)) / (size_t)T;
    }
    for (int t = 1; t < T; t++) pthread_create(&pths[t], NULL, scan_non_ascii_worker, &tasks[t]);
    scan_non_ascii_worker(&tasks[0]);
    for (int t = 1; t < T; t++) pthread_join(pths[t], NULL);

    size_t total = 0;
    for (int t = 0; t < T; t++) total += tasks[t].count;
    if (total == 0) {
        for (int t = 0; t < T; t++) { free(tasks[t].found); free(tasks[t].local_seen); }
        return 0;
    }
    uint8_t *merged = (uint8_t *)calloc(0x110000 / 8 + 1, 1);
    uint32_t *res = (uint32_t *)malloc(total * sizeof(uint32_t));
    size_t out_n = 0;
    if (merged && res) {
        for (int t = 0; t < T; t++) {
            for (size_t i = 0; i < tasks[t].count; i++) {
                uint32_t cp = tasks[t].found[i];
                if (!(merged[cp >> 3] & (1u << (cp & 7)))) {
                    merged[cp >> 3] |= (uint8_t)(1u << (cp & 7));
                    res[out_n++] = cp;
                }
            }
        }
    }
    free(merged);
    for (int t = 0; t < T; t++) { free(tasks[t].found); free(tasks[t].local_seen); }
    *out_cps = res;
    return (int32_t)out_n;
}

typedef struct {
    const BpeModel *m;
    const uint8_t *const *chunk_data;
    const int64_t *chunk_sizes;
    int n_chunks;
    volatile int next_chunk;
    uint32_t *found[64];
    size_t count[64];
    size_t cap[64];
    uint8_t *local_seen[64];
} ScanChunksJob;

typedef struct {
    ScanChunksJob *job;
    int tid;
} ScanChunksArg;

static void scan_non_ascii_span(
    const BpeModel *m, const uint8_t *p, const uint8_t *end,
    uint32_t **found, size_t *count, size_t *cap, uint8_t **local_seen
) {
    const uint8_t *known = m->ucat_known;
    while (p < end) {
        while (p + 8 <= end) {
            uint64_t w;
            memcpy(&w, p, 8);
            if (w & 0x8080808080808080ULL) break;
            p += 8;
        }
        if (p >= end) break;
        if (*p < 0x80) { p++; continue; }
        uint32_t cp;
        p += utf8_decode(p, end, &cp);
        if (cp >= 0x80 && cp < 0x110000 && !(known[cp >> 3] & (1u << (cp & 7)))) {
            if (!*local_seen) {
                *local_seen = (uint8_t *)calloc(0x110000 / 8 + 1, 1);
                if (!*local_seen) return;
            }
            if (!((*local_seen)[cp >> 3] & (1u << (cp & 7)))) {
                (*local_seen)[cp >> 3] |= (uint8_t)(1u << (cp & 7));
                if (*count == *cap) {
                    size_t nc = *cap ? *cap * 2 : 256;
                    uint32_t *nf = (uint32_t *)realloc(*found, nc * sizeof(uint32_t));
                    if (!nf) return;
                    *found = nf;
                    *cap = nc;
                }
                (*found)[(*count)++] = cp;
            }
        }
    }
}

static void *scan_chunks_worker(void *arg) {
    ScanChunksArg *a = (ScanChunksArg *)arg;
    ScanChunksJob *j = a->job;
    int tid = a->tid;
    for (;;) {
        int c = __sync_fetch_and_add(&j->next_chunk, 1);
        if (c >= j->n_chunks) break;
        const uint8_t *buf = j->chunk_data[c];
        int64_t sz = j->chunk_sizes[c];
        if (buf && sz > 0) {
            scan_non_ascii_span(
                j->m, buf, buf + sz, &j->found[tid], &j->count[tid], &j->cap[tid], &j->local_seen[tid]
            );
        }
    }
    return NULL;
}

int32_t bpe_scan_unknown_non_ascii_chunks(
    void *handle, int n_chunks, const void *const *chunk_data, const int64_t *chunk_sizes,
    int n_threads, uint32_t **out_cps
) {
    BpeModel *m = (BpeModel *)handle;
    *out_cps = NULL;
    if (!m || n_chunks <= 0) return 0;
    if (n_chunks == 1) {
        return bpe_scan_unknown_non_ascii(handle, (const uint8_t *)chunk_data[0], chunk_sizes[0], n_threads, out_cps);
    }
    int T = n_threads < 1 ? 1 : (n_threads > 64 ? 64 : n_threads);
    if (T > n_chunks) T = n_chunks;
    ScanChunksJob job;
    memset(&job, 0, sizeof(job));
    job.m = m;
    job.chunk_data = (const uint8_t *const *)chunk_data;
    job.chunk_sizes = chunk_sizes;
    job.n_chunks = n_chunks;

    pthread_t pths[64];
    ScanChunksArg args[64];
    for (int t = 0; t < T; t++) { args[t].job = &job; args[t].tid = t; }
    for (int t = 1; t < T; t++) pthread_create(&pths[t], NULL, scan_chunks_worker, &args[t]);
    scan_chunks_worker(&args[0]);
    for (int t = 1; t < T; t++) pthread_join(pths[t], NULL);

    size_t total = 0;
    for (int t = 0; t < T; t++) total += job.count[t];
    if (total == 0) {
        for (int t = 0; t < T; t++) { free(job.found[t]); free(job.local_seen[t]); }
        return 0;
    }
    uint8_t *merged = (uint8_t *)calloc(0x110000 / 8 + 1, 1);
    uint32_t *res = (uint32_t *)malloc(total * sizeof(uint32_t));
    size_t out_n = 0;
    if (merged && res) {
        for (int t = 0; t < T; t++) {
            for (size_t i = 0; i < job.count[t]; i++) {
                uint32_t cp = job.found[t][i];
                if (!(merged[cp >> 3] & (1u << (cp & 7)))) {
                    merged[cp >> 3] |= (uint8_t)(1u << (cp & 7));
                    res[out_n++] = cp;
                }
            }
        }
    }
    free(merged);
    for (int t = 0; t < T; t++) { free(job.found[t]); free(job.local_seen[t]); }
    *out_cps = res;
    return (int32_t)out_n;
}

void bpe_set_unicode_cats(void *handle, const uint32_t *cps, const uint8_t *cats, int32_t count) {
    BpeModel *m = (BpeModel *)handle;
    if (!m) return;
    for (int32_t i = 0; i < count; i++) {
        uint32_t cp = cps[i];
        if (cp < 0x110000) {
            m->ucat[cp] = cats[i];
            m->ucat_known[cp >> 3] |= (uint8_t)(1u << (cp & 7));
        }
    }
}

int32_t bpe_find_docs_with_bitmap(
    const uint8_t *data, const void *offsets_ptr, int is_large, int64_t base_off,
    const uint8_t *null_bm, int64_t n_docs, const uint8_t *active_bm, int32_t **out_doc_ids
) {
    *out_doc_ids = NULL;
    size_t cap = 64, cnt = 0;
    int32_t *ids = NULL;
    const int32_t *off32 = (const int32_t *)offsets_ptr;
    const int64_t *off64 = (const int64_t *)offsets_ptr;
    for (int64_t d = 0; d < n_docs; d++) {
        int64_t ai = base_off + d;
        if (null_bm && !(null_bm[ai >> 3] & (1u << (ai & 7)))) continue;
        int64_t s = is_large ? off64[ai] : (int64_t)off32[ai];
        int64_t e = is_large ? off64[ai + 1] : (int64_t)off32[ai + 1];
        const uint8_t *p = data + s, *end = data + e;
        int hit = 0;
        while (p < end) {
            while (p + 8 <= end) {
                uint64_t w;
                memcpy(&w, p, 8);
                if (w & 0x8080808080808080ULL) break;
                p += 8;
            }
            if (p >= end) break;
            if (*p < 0x80) { p++; continue; }
            uint32_t cp;
            p += utf8_decode(p, end, &cp);
            if (cp < 0x110000 && (active_bm[cp >> 3] & (1u << (cp & 7)))) {
                hit = 1;
                break;
            }
        }
        if (hit) {
            if (cnt == cap || !ids) {
                cap = ids ? cap * 2 : 64;
                int32_t *ni = (int32_t *)realloc(ids, cap * sizeof(int32_t));
                if (!ni) { free(ids); return -1; }
                ids = ni;
            }
            ids[cnt++] = (int32_t)d;
        }
    }
    *out_doc_ids = ids;
    return (int32_t)cnt;
}

void bpe_free_buf(void *ptr) { free(ptr); }

typedef struct {
    uint64_t k0;
    uint32_t k1;
    uint32_t meta; /* bits 0..21: id_or_off; bits 22..25: len (0=empty, 1..12); bits 26..31: n_ids */
} HotSlot;

typedef struct {
    uint32_t hash32;
    uint32_t key_off;
    uint32_t val_off;
    uint8_t  key_len;
    uint8_t  val_len;
    uint16_t pad;
} CacheSlot;

typedef struct {
    HotSlot *hot;
    CacheSlot *slots;
    uint8_t *key_arena;
    size_t key_len;
    size_t key_cap;
    int32_t *val_arena;
    size_t val_len;
    size_t val_cap;
} WordCache;

static int cache_init(WordCache *c) {
    c->hot = (HotSlot *)calloc(HOT_SLOTS, sizeof(HotSlot));
    c->slots = (CacheSlot *)calloc(CACHE_SLOTS, sizeof(CacheSlot));
    c->key_cap = 524288;
    c->val_cap = 262144;
    c->key_arena = (uint8_t *)malloc(c->key_cap);
    c->val_arena = (int32_t *)malloc(c->val_cap * sizeof(int32_t));
    c->key_len = 0;
    c->val_len = 0;
    return (c->hot && c->slots && c->key_arena && c->val_arena) ? 0 : -1;
}

static void cache_free(WordCache *c) {
    free(c->hot);
    free(c->slots);
    free(c->key_arena);
    free(c->val_arena);
}

static inline int cache_append_vals(WordCache *c, const int32_t *vals, int vlen, uint32_t *out_off) {
    if (c->val_len + (size_t)vlen > c->val_cap) {
        if (c->val_cap >= (1u << 21)) return -1;
        size_t ncap = c->val_cap * 2;
        int32_t *na = (int32_t *)realloc(c->val_arena, ncap * sizeof(int32_t));
        if (!na) return -1;
        c->val_arena = na;
        c->val_cap = ncap;
    }
    uint32_t voff = (uint32_t)c->val_len;
    memcpy(c->val_arena + voff, vals, (size_t)vlen * sizeof(int32_t));
    c->val_len += (size_t)vlen;
    *out_off = voff;
    return 0;
}

static inline void hot_insert_meta(
    HotSlot *slot, uint64_t k0, uint32_t k1, size_t klen, uint32_t id_or_off, int vlen
) {
    if (vlen <= 0 || vlen > CACHE_MAX_VAL || id_or_off > HOT_VAL_MAX) return;
    slot->k0 = k0;
    slot->k1 = k1;
    slot->meta = id_or_off | ((uint32_t)klen << 22) | ((uint32_t)vlen << 26);
}

static inline int cache_lookup_voff(
    const WordCache *c, const uint8_t *key, size_t klen, uint64_t h, const int32_t **vals_out, uint32_t *voff_out
) {
    size_t idx = (size_t)h & CACHE_MASK;
    uint32_t h32 = (uint32_t)(h ^ (h >> 32));
    for (int probe = 0; probe < 4; probe++) {
        const CacheSlot *s = &c->slots[(idx + (size_t)probe) & CACHE_MASK];
        if (s->key_len == 0) return -1;
        if (s->hash32 == h32 && s->key_len == klen && memcmp(c->key_arena + s->key_off, key, klen) == 0) {
            *vals_out = c->val_arena + s->val_off;
            if (voff_out) *voff_out = s->val_off;
            return (int)s->val_len;
        }
    }
    return -1;
}

static inline uint32_t cache_insert(
    WordCache *c, const uint8_t *key, size_t klen, uint64_t h, const int32_t *vals, int vlen, int no_evict
) {
    if (klen == 0 || klen > CACHE_MAX_KEY || vlen <= 0 || vlen > CACHE_MAX_VAL) return UINT32_MAX;
    size_t idx = (size_t)h & CACHE_MASK;
    size_t target = idx;
    int found_empty = 0;
    for (int probe = 0; probe < 4; probe++) {
        size_t pos = (idx + (size_t)probe) & CACHE_MASK;
        if (c->slots[pos].key_len == 0) {
            target = pos;
            found_empty = 1;
            break;
        }
    }
    if (no_evict && !found_empty) return UINT32_MAX;
    if (c->key_len + klen > c->key_cap) {
        if (c->key_cap >= (1u << 23)) return UINT32_MAX;
        size_t ncap = c->key_cap * 2;
        uint8_t *na = (uint8_t *)realloc(c->key_arena, ncap);
        if (!na) return UINT32_MAX;
        c->key_arena = na;
        c->key_cap = ncap;
    }
    uint32_t voff = 0;
    if (cache_append_vals(c, vals, vlen, &voff) != 0) return UINT32_MAX;
    uint32_t koff = (uint32_t)c->key_len;
    memcpy(c->key_arena + koff, key, klen);
    c->key_len += klen;
    c->slots[target].hash32 = (uint32_t)(h ^ (h >> 32));
    c->slots[target].key_off = koff;
    c->slots[target].val_off = voff;
    c->slots[target].key_len = (uint8_t)klen;
    c->slots[target].val_len = (uint8_t)vlen;
    return voff;
}

typedef struct {
    uint32_t rank;
    int32_t  pos;
    int32_t  left_id;
    int32_t  right_id;
    int32_t  merged_id;
} HeapItem;

static inline int heap_less(HeapItem a, HeapItem b) {
    return a.rank < b.rank || (a.rank == b.rank && a.pos < b.pos);
}

static int heap_push(HeapItem **hp, size_t *hlen, size_t *hcap, HeapItem it) {
    if (*hlen == *hcap) {
        size_t nc = *hcap ? *hcap * 2 : 256;
        HeapItem *nh = (HeapItem *)realloc(*hp, nc * sizeof(HeapItem));
        if (!nh) return -1;
        *hp = nh;
        *hcap = nc;
    }
    size_t i = (*hlen)++;
    HeapItem *h = *hp;
    while (i > 0) {
        size_t par = (i - 1) >> 1;
        if (!heap_less(it, h[par])) break;
        h[i] = h[par];
        i = par;
    }
    h[i] = it;
    return 0;
}

static inline HeapItem heap_pop(HeapItem *h, size_t *hlen) {
    HeapItem top = h[0];
    size_t n = --(*hlen);
    if (n > 0) {
        HeapItem last = h[n];
        size_t i = 0;
        for (;;) {
            size_t l = (i << 1) + 1;
            if (l >= n) break;
            size_t r = l + 1;
            size_t best = (r < n && heap_less(h[r], h[l])) ? r : l;
            if (!heap_less(h[best], last)) break;
            h[i] = h[best];
            i = best;
        }
        h[i] = last;
    }
    return top;
}

typedef struct {
    int32_t *buf;
    size_t len;
    size_t cap;
} IdVec;

static inline int idvec_reserve(IdVec *v, size_t extra) {
    if (v->len + extra <= v->cap) return 0;
    size_t ncap = v->cap ? v->cap * 2 : 4096;
    while (ncap < v->len + extra) ncap *= 2;
    int32_t *nb = (int32_t *)realloc(v->buf, ncap * sizeof(int32_t));
    if (!nb) return -1;
    v->buf = nb;
    v->cap = ncap;
    return 0;
}

static int bpe_merge_large(const BpeModel *m, int32_t *syms, int n, IdVec *out) {
    int32_t *prev = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *next = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    uint8_t *alive = (uint8_t *)malloc((size_t)n);
    HeapItem *heap = NULL;
    size_t hlen = 0, hcap = 0;
    if (!prev || !next || !alive) { free(prev); free(next); free(alive); return -1; }
    for (int i = 0; i < n; i++) {
        prev[i] = i - 1;
        next[i] = (i + 1 < n) ? (i + 1) : -1;
        alive[i] = 1;
    }
    for (int i = 0; i < n - 1; i++) {
        uint32_t r;
        int32_t mid = merge_find(m, syms[i], syms[i + 1], &r);
        if (mid >= 0) {
            HeapItem it = {r, i, syms[i], syms[i + 1], mid};
            if (heap_push(&heap, &hlen, &hcap, it) < 0) goto err;
        }
    }
    while (hlen > 0) {
        HeapItem top = heap_pop(heap, &hlen);
        int32_t p = top.pos;
        if (!alive[p]) continue;
        int32_t nx = next[p];
        if (nx < 0 || !alive[nx] || syms[p] != top.left_id || syms[nx] != top.right_id) continue;
        syms[p] = top.merged_id;
        alive[nx] = 0;
        int32_t nx2 = next[nx];
        next[p] = nx2;
        if (nx2 >= 0) prev[nx2] = p;
        int32_t pr = prev[p];
        if (pr >= 0) {
            uint32_t r;
            int32_t mid = merge_find(m, syms[pr], syms[p], &r);
            if (mid >= 0) {
                HeapItem it = {r, pr, syms[pr], syms[p], mid};
                if (heap_push(&heap, &hlen, &hcap, it) < 0) goto err;
            }
        }
        if (nx2 >= 0) {
            uint32_t r;
            int32_t mid = merge_find(m, syms[p], syms[nx2], &r);
            if (mid >= 0) {
                HeapItem it = {r, p, syms[p], syms[nx2], mid};
                if (heap_push(&heap, &hlen, &hcap, it) < 0) goto err;
            }
        }
    }
    int out_cnt = 0;
    for (int i = 0; i >= 0; i = next[i]) out_cnt++;
    if (idvec_reserve(out, (size_t)out_cnt) < 0) goto err;
    for (int i = 0; i >= 0; i = next[i]) out->buf[out->len++] = syms[i];
    free(heap); free(prev); free(next); free(alive);
    return 0;
err:
    free(heap); free(prev); free(next); free(alive);
    return -1;
}

static int bpe_merge_and_emit(const BpeModel *m, int32_t *syms, int n, IdVec *out) {
    if (n <= 0) return 0;
    if (n == 1) {
        if (idvec_reserve(out, 1) < 0) return -1;
        out->buf[out->len++] = syms[0];
        return 0;
    }
    if (n > 64) return bpe_merge_large(m, syms, n, out);
    uint32_t pr[64];
    int32_t pm[64];
    for (int i = 0; i < n - 1; i++) {
        uint32_t r;
        int32_t mid = merge_find(m, syms[i], syms[i + 1], &r);
        pr[i] = (mid >= 0) ? r : UINT32_MAX;
        pm[i] = mid;
    }
    while (n > 1) {
        uint32_t best_r = UINT32_MAX;
        int best_i = -1;
        for (int i = 0; i < n - 1; i++) {
            if (pr[i] < best_r) {
                best_r = pr[i];
                best_i = i;
            }
        }
        if (best_i < 0) break;
        syms[best_i] = pm[best_i];
        int rem = n - 1 - (best_i + 1);
        if (rem > 0) {
            memmove(syms + best_i + 1, syms + best_i + 2, (size_t)rem * sizeof(int32_t));
            memmove(pr + best_i + 1, pr + best_i + 2, (size_t)(rem - 1) * sizeof(uint32_t));
            memmove(pm + best_i + 1, pm + best_i + 2, (size_t)(rem - 1) * sizeof(int32_t));
        }
        n--;
        if (best_i > 0) {
            uint32_t r;
            int32_t mid = merge_find(m, syms[best_i - 1], syms[best_i], &r);
            pr[best_i - 1] = (mid >= 0) ? r : UINT32_MAX;
            pm[best_i - 1] = mid;
        }
        if (best_i < n - 1) {
            uint32_t r;
            int32_t mid = merge_find(m, syms[best_i], syms[best_i + 1], &r);
            pr[best_i] = (mid >= 0) ? r : UINT32_MAX;
            pm[best_i] = mid;
        }
    }
    if (idvec_reserve(out, (size_t)n) < 0) return -1;
    memcpy(out->buf + out->len, syms, (size_t)n * sizeof(int32_t));
    out->len += (size_t)n;
    return 0;
}

static inline int encode_byte_level_piece(
    const BpeModel *m, WordCache *cache, const uint8_t *ptr, size_t len, const uint8_t *seg_end, IdVec *out
) {
    if (len == 0) return 0;
    if (len == 1) {
        if (idvec_reserve(out, 1) < 0) return -1;
        out->buf[out->len++] = m->byte_ids[ptr[0]];
        return 0;
    }
    if (len <= HOT_MAX_LEN) {
        uint64_t k0 = 0;
        uint32_t k1 = 0;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        if (len <= 8) {
            if (ptr + 8 <= seg_end) {
                uint64_t w;
                memcpy(&w, ptr, 8);
                k0 = w & (UINT64_MAX >> (64 - (len << 3)));
            } else {
                memcpy(&k0, ptr, len);
            }
        } else {
            memcpy(&k0, ptr, 8);
            size_t r = len - 8;
            if (ptr + 12 <= seg_end) {
                uint32_t w;
                memcpy(&w, ptr + 8, 4);
                k1 = w & (UINT32_MAX >> (32 - (r << 3)));
            } else {
                memcpy(&k1, ptr + 8, r);
            }
        }
#else
        if (len <= 8) {
            memcpy(&k0, ptr, len);
        } else {
            memcpy(&k0, ptr, 8);
            memcpy(&k1, ptr + 8, len - 8);
        }
#endif
        size_t hidx = (size_t)(((k0 ^ ((uint64_t)k1 << 17) ^ ((uint64_t)len << 56)) * 0x9E3779B97F4A7C15ULL) >> HOT_SHIFT);
        HotSlot *slot = &cache->hot[hidx];
        uint32_t meta = slot->meta;
        if (((meta >> 22) & 0xFu) == (uint32_t)len && slot->k0 == k0 && slot->k1 == k1) {
            int n = (int)(meta >> 26);
            uint32_t id_or_off = meta & HOT_VAL_MAX;
            if (n == 1) {
                if (idvec_reserve(out, 1) < 0) return -1;
                out->buf[out->len++] = (int32_t)id_or_off;
                return 0;
            }
            if (idvec_reserve(out, (size_t)n) < 0) return -1;
            memcpy(out->buf + out->len, cache->val_arena + id_or_off, (size_t)n * sizeof(int32_t));
            out->len += (size_t)n;
            return 0;
        }
        uint64_t h = hash_bytes(ptr, len);
        if (m->ignore_merges) {
            int32_t vid = vocab_find_hashed(m, ptr, len, h);
            if (vid >= 0) {
                if (idvec_reserve(out, 1) < 0) return -1;
                out->buf[out->len++] = vid;
                hot_insert_meta(slot, k0, k1, len, (uint32_t)vid, 1);
                return 0;
            }
        }
        const int32_t *cached = NULL;
        uint32_t voff = 0;
        int n_cached = cache_lookup_voff(cache, ptr, len, h, &cached, &voff);
        if (n_cached > 0) {
            if (idvec_reserve(out, (size_t)n_cached) < 0) return -1;
            memcpy(out->buf + out->len, cached, (size_t)n_cached * sizeof(int32_t));
            out->len += (size_t)n_cached;
            uint32_t payload = (n_cached == 1) ? (uint32_t)cached[0] : voff;
            hot_insert_meta(slot, k0, k1, len, payload, n_cached);
            return 0;
        }
        size_t before = out->len;
        int32_t syms[HOT_MAX_LEN];
        for (size_t i = 0; i < len; i++) syms[i] = m->byte_ids[ptr[i]];
        if (bpe_merge_and_emit(m, syms, (int)len, out) < 0) return -1;
        int n_out = (int)(out->len - before);
        uint32_t cvoff = cache_insert(cache, ptr, len, h, out->buf + before, n_out, 0);
        if (n_out == 1) {
            hot_insert_meta(slot, k0, k1, len, (uint32_t)out->buf[before], 1);
        } else if (cvoff != UINT32_MAX) {
            hot_insert_meta(slot, k0, k1, len, cvoff, n_out);
        } else if (cache_append_vals(cache, out->buf + before, n_out, &voff) == 0) {
            hot_insert_meta(slot, k0, k1, len, voff, n_out);
        }
        return 0;
    }

    uint64_t h = hash_bytes(ptr, len);
    if (len <= CACHE_MAX_KEY) {
        const int32_t *cached = NULL;
        int n_cached = cache_lookup_voff(cache, ptr, len, h, &cached, NULL);
        if (n_cached > 0) {
            if (idvec_reserve(out, (size_t)n_cached) < 0) return -1;
            memcpy(out->buf + out->len, cached, (size_t)n_cached * sizeof(int32_t));
            out->len += (size_t)n_cached;
            return 0;
        }
    }
    if (m->ignore_merges) {
        int32_t vid = vocab_find_hashed(m, ptr, len, h);
        if (vid >= 0) {
            if (idvec_reserve(out, 1) < 0) return -1;
            out->buf[out->len++] = vid;
            if (len <= CACHE_MAX_KEY) cache_insert(cache, ptr, len, h, &vid, 1, 1);
            return 0;
        }
    }
    size_t before = out->len;
    if (len <= 64) {
        int32_t syms[64];
        for (size_t i = 0; i < len; i++) syms[i] = m->byte_ids[ptr[i]];
        if (bpe_merge_and_emit(m, syms, (int)len, out) < 0) return -1;
    } else {
        int32_t *syms = (int32_t *)malloc(len * sizeof(int32_t));
        if (!syms) return -1;
        for (size_t i = 0; i < len; i++) syms[i] = m->byte_ids[ptr[i]];
        int rc = bpe_merge_and_emit(m, syms, (int)len, out);
        free(syms);
        if (rc < 0) return -1;
    }
    if (len <= CACHE_MAX_KEY) {
        cache_insert(cache, ptr, len, h, out->buf + before, (int)(out->len - before), 0);
    }
    return 0;
}

static int encode_gemma_chunk(
    const BpeModel *m, WordCache *cache, const uint8_t *ptr, size_t len, IdVec *out
) {
    if (len == 0) return 0;
    HotSlot *hot_slot = NULL;
    uint64_t hk0 = 0;
    uint32_t hk1 = 0;
    if (len <= HOT_MAX_LEN) {
        if (len <= 8) {
            memcpy(&hk0, ptr, len);
        } else {
            memcpy(&hk0, ptr, 8);
            memcpy(&hk1, ptr + 8, len - 8);
        }
        size_t hidx = (size_t)(((hk0 ^ ((uint64_t)hk1 << 17) ^ ((uint64_t)len << 56)) * 0x9E3779B97F4A7C15ULL) >> HOT_SHIFT);
        hot_slot = &cache->hot[hidx];
        uint32_t meta = hot_slot->meta;
        if (((meta >> 22) & 0xFu) == (uint32_t)len && hot_slot->k0 == hk0 && hot_slot->k1 == hk1) {
            int n = (int)(meta >> 26);
            uint32_t id_or_off = meta & HOT_VAL_MAX;
            if (n == 1) {
                if (idvec_reserve(out, 1) < 0) return -1;
                out->buf[out->len++] = (int32_t)id_or_off;
                return 0;
            }
            if (idvec_reserve(out, (size_t)n) < 0) return -1;
            memcpy(out->buf + out->len, cache->val_arena + id_or_off, (size_t)n * sizeof(int32_t));
            out->len += (size_t)n;
            return 0;
        }
    }
    uint64_t h = 0;
    if (len <= CACHE_MAX_KEY) {
        h = hash_bytes(ptr, len);
        const int32_t *cached = NULL;
        uint32_t voff = 0;
        int n_cached = cache_lookup_voff(cache, ptr, len, h, &cached, &voff);
        if (n_cached > 0) {
            if (idvec_reserve(out, (size_t)n_cached) < 0) return -1;
            memcpy(out->buf + out->len, cached, (size_t)n_cached * sizeof(int32_t));
            out->len += (size_t)n_cached;
            if (hot_slot) {
                uint32_t payload = (n_cached == 1) ? (uint32_t)cached[0] : voff;
                hot_insert_meta(hot_slot, hk0, hk1, len, payload, n_cached);
            }
            return 0;
        }
    }
    size_t max_syms = len * 4 + 4;
    int32_t stack_syms[256];
    int32_t *syms = (max_syms <= 256) ? stack_syms : (int32_t *)malloc(max_syms * sizeof(int32_t));
    if (!syms) return -1;
    int32_t ms_id = m->metaspace_id;
    int ns = 0;
    const uint8_t *p = ptr, *end = ptr + len;
    while (p < end) {
        uint8_t b0 = *p;
        if (b0 == ' ') {
            if (ms_id >= 0) {
                syms[ns++] = ms_id;
            } else {
                syms[ns++] = m->byte_ids[0xE2];
                syms[ns++] = m->byte_ids[0x96];
                syms[ns++] = m->byte_ids[0x81];
            }
            p++;
            continue;
        }
        size_t clen;
        int32_t id;
        if (b0 < 0x80) {
            clen = 1;
            id = m->ascii_ids[b0];
        } else {
            uint32_t cp;
            clen = utf8_decode(p, end, &cp);
            id = vocab_find(m, p, clen);
        }
        if (id >= 0) {
            syms[ns++] = id;
        } else if (m->byte_fallback) {
            for (size_t k = 0; k < clen; k++) syms[ns++] = m->byte_ids[p[k]];
        } else if (m->unk_id >= 0) {
            if (ns == 0 || syms[ns - 1] != m->unk_id) syms[ns++] = m->unk_id;
        }
        p += clen;
    }
    size_t before = out->len;
    int rc = bpe_merge_and_emit(m, syms, ns, out);
    if (syms != stack_syms) free(syms);
    if (rc < 0) return -1;
    int n_out = (int)(out->len - before);
    if (len <= CACHE_MAX_KEY) {
        uint32_t cvoff = cache_insert(cache, ptr, len, h, out->buf + before, n_out, 0);
        if (hot_slot) {
            if (n_out == 1) {
                hot_insert_meta(hot_slot, hk0, hk1, len, (uint32_t)out->buf[before], 1);
            } else if (cvoff != UINT32_MAX) {
                hot_insert_meta(hot_slot, hk0, hk1, len, cvoff, n_out);
            }
        }
    }
    return 0;
}

static inline size_t match_contraction(const uint8_t *p, const uint8_t *end) {
    if (p + 2 > end || p[0] != '\'') return 0;
    uint8_t c1 = p[1] | 0x20;
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (p + 3 <= end) {
        uint8_t c2 = p[2] | 0x20;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

static inline const uint8_t *try_tekken_b1(
    const uint8_t *ucat, const uint8_t *start_q, const uint8_t *end
) {
    const uint8_t *q = start_q;
    const uint8_t *last_l_end = NULL;
    while (q < end) {
        uint32_t cp;
        size_t cl = utf8_decode(q, end, &cp);
        uint8_t cat = ucat[cp];
        if (!(cat & UC_U_SET)) break;
        q += cl;
        if (cat & UC_L_SET) last_l_end = q;
    }
    if (q < end) {
        uint32_t cp;
        size_t cl = utf8_decode(q, end, &cp);
        if (ucat[cp] & UC_L_SET) {
            q += cl;
            while (q < end) {
                cl = utf8_decode(q, end, &cp);
                if (!(ucat[cp] & UC_L_SET)) break;
                q += cl;
            }
            return q;
        }
    }
    return last_l_end;
}

static inline const uint8_t *match_ws_branches(const uint8_t *ucat, const uint8_t *p, const uint8_t *end) {
    const uint8_t *q = p;
    const uint8_t *last_nl_end = NULL;
    const uint8_t *prev_ws_start = p;
    int ws_count = 0;
    while (q < end) {
        uint32_t cp;
        size_t cl = utf8_decode(q, end, &cp);
        if (!(ucat[cp] & UC_S)) break;
        prev_ws_start = q;
        q += cl;
        ws_count++;
        if (cp == '\r' || cp == '\n') last_nl_end = q;
    }
    if (last_nl_end) return last_nl_end;
    if (q == end) return q;
    if (ws_count >= 2) return prev_ws_start;
    return q;
}

static inline const uint8_t *next_pretoken_tekken_o200k(
    const uint8_t *ucat, const uint8_t *p, const uint8_t *end, int is_o200k
) {
    uint8_t b0 = *p;
    if (b0 < 0x80) {
        if (b0 == ' ' && p + 1 < end) {
            uint8_t b1 = p[1];
            if (b1 >= 'a' && b1 <= 'z') {
                const uint8_t *q = p + 2;
                while (q < end && *q >= 'a' && *q <= 'z') q++;
                if (q == end || (*q < 0x80 && (!is_o200k || *q != '\''))) return q;
            } else if (b1 >= 'A' && b1 <= 'Z') {
                const uint8_t *q = p + 2;
                while (q < end && *q >= 'A' && *q <= 'Z') q++;
                while (q < end && *q >= 'a' && *q <= 'z') q++;
                if (q == end || (*q < 0x80 && (!is_o200k || *q != '\''))) return q;
            }
        } else if (b0 >= 'a' && b0 <= 'z') {
            const uint8_t *q = p + 1;
            while (q < end && *q >= 'a' && *q <= 'z') q++;
            if (q == end || (*q < 0x80 && (!is_o200k || *q != '\''))) return q;
        } else if (b0 >= 'A' && b0 <= 'Z') {
            const uint8_t *q = p + 1;
            while (q < end && *q >= 'A' && *q <= 'Z') q++;
            while (q < end && *q >= 'a' && *q <= 'z') q++;
            if (q == end || (*q < 0x80 && (!is_o200k || *q != '\''))) return q;
        } else if (b0 >= '0' && b0 <= '9') {
            if (!is_o200k) return p + 1;
            const uint8_t *q = p + 1;
            if (q < end && *q >= '0' && *q <= '9') {
                q++;
                if (q < end && *q >= '0' && *q <= '9') q++;
            }
            if (q == end || *q < 0x80) return q;
        } else if (b0 == '\n') {
            if (p + 1 == end || (p[1] >= 0x21 && p[1] < 0x80)) return p + 1;
        } else if (b0 != ' ' && b0 != '\r' && b0 != '\t' && b0 != '\v' && b0 != '\f') {
            if (p + 1 == end || p[1] == ' ' || p[1] == '\t' || (p[1] >= '0' && p[1] <= '9')) return p + 1;
        }
    }
    uint32_t cp0;
    size_t len0 = utf8_decode(p, end, &cp0);
    uint8_t c0 = ucat[cp0];
    int p0_is_P = (cp0 != '\r' && cp0 != '\n' && !(c0 & (UC_L | UC_N)));

    const uint8_t *m_end = NULL;
    if (p0_is_P) m_end = try_tekken_b1(ucat, p + len0, end);
    if (!m_end && (c0 & (UC_U_SET | UC_L_SET))) m_end = try_tekken_b1(ucat, p, end);
    if (m_end) {
        if (is_o200k) m_end += match_contraction(m_end, end);
        return m_end;
    }

    const uint8_t *sq = p0_is_P ? (p + len0) : p;
    if (sq < end) {
        uint32_t cp;
        size_t cl = utf8_decode(sq, end, &cp);
        if (ucat[cp] & UC_U_SET) {
            const uint8_t *q = sq + cl;
            while (q < end) {
                cl = utf8_decode(q, end, &cp);
                if (!(ucat[cp] & UC_U_SET)) break;
                q += cl;
            }
            while (q < end) {
                cl = utf8_decode(q, end, &cp);
                if (!(ucat[cp] & UC_L_SET)) break;
                q += cl;
            }
            if (is_o200k) q += match_contraction(q, end);
            return q;
        }
    }

    if (c0 & UC_N) {
        const uint8_t *q = p + len0;
        if (is_o200k) {
            for (int k = 1; k < 3 && q < end; k++) {
                uint32_t cp;
                size_t cl = utf8_decode(q, end, &cp);
                if (!(ucat[cp] & UC_N)) break;
                q += cl;
            }
        }
        return q;
    }

    const uint8_t *q4 = (cp0 == ' ') ? (p + 1) : p;
    if (q4 < end) {
        uint32_t cp;
        size_t cl = utf8_decode(q4, end, &cp);
        if (!(ucat[cp] & (UC_S | UC_L | UC_N))) {
            const uint8_t *q = q4 + cl;
            while (q < end) {
                cl = utf8_decode(q, end, &cp);
                if (ucat[cp] & (UC_S | UC_L | UC_N)) break;
                q += cl;
            }
            while (q < end && (*q == '\r' || *q == '\n' || *q == '/')) q++;
            return q;
        }
    }

    return match_ws_branches(ucat, p, end);
}

static inline const uint8_t *next_pretoken_cl100k_qwen(
    const uint8_t *ucat, const uint8_t *p, const uint8_t *end
) {
    uint8_t b0 = *p;
    if (b0 < 0x80) {
        if (b0 == ' ' && p + 1 < end && ((p[1] >= 'a' && p[1] <= 'z') || (p[1] >= 'A' && p[1] <= 'Z'))) {
            const uint8_t *q = p + 2;
            while (q < end && ((*q >= 'a' && *q <= 'z') || (*q >= 'A' && *q <= 'Z'))) q++;
            if (q == end || *q < 0x80) return q;
        } else if ((b0 >= 'a' && b0 <= 'z') || (b0 >= 'A' && b0 <= 'Z')) {
            const uint8_t *q = p + 1;
            while (q < end && ((*q >= 'a' && *q <= 'z') || (*q >= 'A' && *q <= 'Z'))) q++;
            if (q == end || *q < 0x80) return q;
        } else if (b0 >= '0' && b0 <= '9') {
            return p + 1;
        } else if (b0 == '\n') {
            if (p + 1 == end || (p[1] >= 0x21 && p[1] < 0x80)) return p + 1;
        } else if (b0 != ' ' && b0 != '\r' && b0 != '\t' && b0 != '\v' && b0 != '\f' && b0 != '\'') {
            if (p + 1 == end || p[1] == ' ' || p[1] == '\t' || (p[1] >= '0' && p[1] <= '9')) return p + 1;
        }
    }
    size_t cm = match_contraction(p, end);
    if (cm) return p + cm;

    uint32_t cp0;
    size_t len0 = utf8_decode(p, end, &cp0);
    uint8_t c0 = ucat[cp0];

    if (c0 & UC_L) {
        const uint8_t *q = p + len0;
        while (q < end) {
            uint32_t cp;
            size_t cl = utf8_decode(q, end, &cp);
            if (!(ucat[cp] & UC_L)) break;
            q += cl;
        }
        return q;
    }
    if (cp0 != '\r' && cp0 != '\n' && !(c0 & UC_N)) {
        const uint8_t *q = p + len0;
        if (q < end) {
            uint32_t cp;
            size_t cl = utf8_decode(q, end, &cp);
            if (ucat[cp] & UC_L) {
                q += cl;
                while (q < end) {
                    cl = utf8_decode(q, end, &cp);
                    if (!(ucat[cp] & UC_L)) break;
                    q += cl;
                }
                return q;
            }
        }
    }

    if (c0 & UC_N) return p + len0;

    const uint8_t *q4 = (cp0 == ' ') ? (p + 1) : p;
    if (q4 < end) {
        uint32_t cp;
        size_t cl = utf8_decode(q4, end, &cp);
        if (!(ucat[cp] & (UC_S | UC_L | UC_N))) {
            const uint8_t *q = q4 + cl;
            while (q < end) {
                cl = utf8_decode(q, end, &cp);
                if (ucat[cp] & (UC_S | UC_L | UC_N)) break;
                q += cl;
            }
            while (q < end && (*q == '\r' || *q == '\n')) q++;
            return q;
        }
    }

    return match_ws_branches(ucat, p, end);
}

static int encode_segment(
    const BpeModel *m, WordCache *cache, const uint8_t *seg, const uint8_t *seg_end, IdVec *out
) {
    if (seg >= seg_end) return 0;
    if (m->mode == MODE_GEMMA_SP) {
        const uint8_t *c_start = seg;
        const uint8_t *p = seg + 1;
        while (p < seg_end) {
            uint8_t prev = p[-1], cur = p[0];
            if ((prev < 128 && m->cut_before_space[prev] && cur == ' ') ||
                (prev == '\n' && cur < 128 && m->cut_after_nl[cur])) {
                if (encode_gemma_chunk(m, cache, c_start, (size_t)(p - c_start), out) < 0) return -1;
                c_start = p;
            }
            p++;
        }
        return encode_gemma_chunk(m, cache, c_start, (size_t)(seg_end - c_start), out);
    }
    const uint8_t *ucat = m->ucat;
    const uint8_t *p = seg;
    if (m->mode == MODE_CL100K_QWEN) {
        while (p < seg_end) {
            const uint8_t *nxt = next_pretoken_cl100k_qwen(ucat, p, seg_end);
            if (encode_byte_level_piece(m, cache, p, (size_t)(nxt - p), seg_end, out) < 0) return -1;
            p = nxt;
        }
    } else {
        int is_o200k = (m->mode == MODE_O200K);
        while (p < seg_end) {
            const uint8_t *nxt = next_pretoken_tekken_o200k(ucat, p, seg_end, is_o200k);
            if (encode_byte_level_piece(m, cache, p, (size_t)(nxt - p), seg_end, out) < 0) return -1;
            p = nxt;
        }
    }
    return 0;
}

static inline const uint8_t *find_added_candidate(const BpeModel *m, const uint8_t *p, const uint8_t *end) {
    if (m->n_first_bytes == 1) {
        const uint8_t *hit = (const uint8_t *)memchr(p, m->first_b0, (size_t)(end - p));
        return hit ? hit : end;
    }
    if (m->n_first_bytes == 2) {
        uint64_t m0 = m->first_mask0, m1 = m->first_mask1;
        while (p + 8 <= end) {
            uint64_t w;
            memcpy(&w, p, 8);
            uint64_t x0 = w ^ m0, x1 = w ^ m1;
            if ((((x0 - 0x0101010101010101ULL) & ~x0) | ((x1 - 0x0101010101010101ULL) & ~x1)) & 0x8080808080808080ULL) {
                break;
            }
            p += 8;
        }
        uint8_t b0 = m->first_b0, b1 = m->first_b1;
        while (p < end && *p != b0 && *p != b1) p++;
        return p;
    }
    const uint8_t *af = m->added_first;
    while (p < end && !af[*p]) p++;
    return p;
}

static int encode_document(
    const BpeModel *m, WordCache *cache, const uint8_t *doc, const uint8_t *doc_end, IdVec *out
) {
    if (m->trie_node_count == 0) {
        return encode_segment(m, cache, doc, doc_end, out);
    }
    const uint8_t *seg = doc;
    const uint8_t *p = doc;
    while (p < doc_end) {
        p = find_added_candidate(m, p, doc_end);
        if (p >= doc_end) break;
        size_t mlen = 0;
        int32_t aid = trie_match_longest(m, p, doc_end, &mlen);
        if (aid >= 0) {
            if (p > seg && encode_segment(m, cache, seg, p, out) < 0) return -1;
            if (idvec_reserve(out, 1) < 0) return -1;
            out->buf[out->len++] = aid;
            p += mlen;
            seg = p;
        } else {
            p++;
        }
    }
    if (seg < doc_end) {
        return encode_segment(m, cache, seg, doc_end, out);
    }
    return 0;
}

#define MAX_ENCODE_BLOCKS 128

typedef struct {
    const BpeModel *m;
    int n_chunks;
    const uint8_t *const *chunk_data;
    const void *const *chunk_offs;
    const int32_t *chunk_is_large;
    const int64_t *chunk_base_off;
    const uint8_t *const *chunk_null_bm;
    const int64_t *chunk_row_starts;
    int32_t cap;
    int32_t eos_id;
    int64_t n_overrides;
    const int64_t *ov_doc_ids;
    const uint8_t *ov_data;
    const int64_t *ov_offs;
    int n_threads;
    int n_blocks;
    volatile int next_block;

    int64_t doc_starts[MAX_ENCODE_BLOCKS + 1];
    int64_t span_bytes[MAX_ENCODE_BLOCKS];
    int64_t out_rows[MAX_ENCODE_BLOCKS];
    int64_t out_toks[MAX_ENCODE_BLOCKS];
    int32_t out_is_large[MAX_ENCODE_BLOCKS];
    int32_t *out_vals[MAX_ENCODE_BLOCKS];
    void *out_offs[MAX_ENCODE_BLOCKS];
    int err;
} EncodeJob;

typedef struct {
    EncodeJob *job;
    int tid;
} EncodeWorkerArg;

static inline int find_text_chunk(const int64_t *row_starts, int n_chunks, int64_t d) {
    int lo = 0, hi = n_chunks - 1;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (d >= row_starts[mid + 1]) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static void *encode_worker(void *arg) {
    EncodeWorkerArg *wa = (EncodeWorkerArg *)arg;
    EncodeJob *j = wa->job;
    WordCache cache;
    if (cache_init(&cache) < 0) {
        __atomic_store_n(&j->err, 1, __ATOMIC_RELAXED);
        return NULL;
    }

    for (;;) {
        if (__atomic_load_n(&j->err, __ATOMIC_RELAXED)) break;
        int b = __sync_fetch_and_add(&j->next_block, 1);
        if (b >= j->n_blocks) break;
        int64_t ds = j->doc_starts[b], de = j->doc_starts[b + 1];
        int64_t nd = de - ds;
        if (nd <= 0) continue;

        int64_t span_bytes = j->span_bytes[b];
        IdVec ids = {NULL, 0, (size_t)(span_bytes / 3 + nd * 2 + 1024)};
        ids.buf = (int32_t *)malloc(ids.cap * sizeof(int32_t));
        int32_t *offs32 = (int32_t *)malloc((size_t)(nd + 1) * sizeof(int32_t));
        int64_t *offs64 = NULL;
        int local_err = (!ids.buf || !offs32);

        int64_t kept = 0;
        if (!local_err) {
            offs32[0] = 0;
            int c = find_text_chunk(j->chunk_row_starts, j->n_chunks, ds);
            int64_t ov_idx = 0;
            int64_t ov_n = j->n_overrides;
            const int64_t *ov_ids = j->ov_doc_ids;
            if (ov_n > 0) {
                int64_t lo = 0, hi = ov_n;
                while (lo < hi) {
                    int64_t mid = lo + ((hi - lo) >> 1);
                    if (ov_ids[mid] < ds) lo = mid + 1;
                    else hi = mid;
                }
                ov_idx = lo;
            }
            for (int64_t d = ds; d < de; d++) {
                while (d >= j->chunk_row_starts[c + 1]) c++;
                const uint8_t *doc_ptr;
                const uint8_t *doc_end;
                if (__builtin_expect(ov_idx < ov_n && d == ov_ids[ov_idx], 0)) {
                    int64_t os = j->ov_offs[ov_idx], oe = j->ov_offs[ov_idx + 1];
                    ov_idx++;
                    if (oe <= os) continue;
                    doc_ptr = j->ov_data + os;
                    doc_end = j->ov_data + oe;
                } else {
                    int64_t ai = j->chunk_base_off[c] + (d - j->chunk_row_starts[c]);
                    const uint8_t *nbm = j->chunk_null_bm[c];
                    if (nbm && !(nbm[ai >> 3] & (1u << (ai & 7)))) continue;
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
                    if (e <= s) continue;
                    const uint8_t *cdata = j->chunk_data[c];
                    doc_ptr = cdata + s;
                    doc_end = cdata + e;
                }

                size_t tok_start = ids.len;
                if (encode_document(j->m, &cache, doc_ptr, doc_end, &ids) < 0) {
                    local_err = 1;
                    break;
                }
                int64_t dlen = (int64_t)(ids.len - tok_start);
                if (j->cap >= 0 && dlen > (int64_t)j->cap) {
                    ids.len = tok_start + (size_t)j->cap;
                    dlen = (int64_t)j->cap;
                }
                if (j->eos_id >= 0) {
                    if (idvec_reserve(&ids, 1) < 0) { local_err = 1; break; }
                    ids.buf[ids.len++] = j->eos_id;
                    dlen++;
                }
                if (dlen > 0) {
                    if (!offs64 && ids.len > (size_t)INT32_MAX) {
                        offs64 = (int64_t *)malloc((size_t)(nd + 1) * sizeof(int64_t));
                        if (!offs64) { local_err = 1; break; }
                        for (int64_t k = 0; k <= kept; k++) offs64[k] = (int64_t)offs32[k];
                        free(offs32);
                        offs32 = NULL;
                    }
                    kept++;
                    if (offs64) offs64[kept] = (int64_t)ids.len;
                    else offs32[kept] = (int32_t)ids.len;
                }
            }
        }

        if (local_err) {
            free(ids.buf);
            free(offs32);
            free(offs64);
            __atomic_store_n(&j->err, 1, __ATOMIC_RELAXED);
            break;
        }
        if (kept == 0) {
            free(ids.buf);
            free(offs32);
            free(offs64);
            continue;
        }
        j->out_rows[b] = kept;
        j->out_toks[b] = (int64_t)ids.len;
        j->out_is_large[b] = offs64 ? 1 : 0;
        j->out_vals[b] = ids.buf;
        j->out_offs[b] = offs64 ? (void *)offs64 : (void *)offs32;
    }

    cache_free(&cache);
    return NULL;
}

int bpe_encode_arrow_chunks(
    void *handle,
    int n_chunks,
    const void *const *chunk_data,
    const void *const *chunk_offs,
    const int32_t *chunk_is_large,
    const int64_t *chunk_base_off,
    const void *const *chunk_null_bm,
    const int64_t *chunk_row_starts,
    int64_t total_docs,
    int64_t n_overrides,
    const int64_t *ov_doc_ids,
    const uint8_t *ov_data,
    const int64_t *ov_offs,
    int32_t cap,
    int32_t eos_id,
    int n_threads,
    int max_out_chunks,
    int *out_n_chunks,
    void **out_vals_arr,
    void **out_offs_arr,
    int64_t *out_rows_arr,
    int64_t *out_toks_arr,
    int32_t *out_large_arr
) {
    BpeModel *m = (BpeModel *)handle;
    *out_n_chunks = 0;
    if (!m || n_chunks <= 0 || total_docs < 0 || max_out_chunks <= 0) return -1;
    if (total_docs == 0) return 0;

    int T = n_threads < 1 ? 1 : (n_threads > 64 ? 64 : n_threads);
    if (total_docs < T) T = (int)total_docs;

    int B = (T > 1 && total_docs >= 256) ? (T * 4) : T;
    if (B > MAX_ENCODE_BLOCKS) B = MAX_ENCODE_BLOCKS;
    if (B > max_out_chunks) B = max_out_chunks;
    if (total_docs < B) B = (int)total_docs;
    if (T > B) T = B;

    int64_t *c_byte_starts = (int64_t *)malloc((size_t)(n_chunks + 1) * sizeof(int64_t));
    int64_t *c_b0 = (int64_t *)malloc((size_t)n_chunks * sizeof(int64_t));
    if (!c_byte_starts || !c_b0) {
        free(c_byte_starts);
        free(c_b0);
        return -1;
    }
    c_byte_starts[0] = 0;
    for (int c = 0; c < n_chunks; c++) {
        int64_t clen = chunk_row_starts[c + 1] - chunk_row_starts[c];
        int64_t bo = chunk_base_off[c];
        int64_t b0, b1;
        if (chunk_is_large[c]) {
            const int64_t *o64 = (const int64_t *)chunk_offs[c];
            b0 = o64[bo];
            b1 = o64[bo + clen];
        } else {
            const int32_t *o32 = (const int32_t *)chunk_offs[c];
            b0 = (int64_t)o32[bo];
            b1 = (int64_t)o32[bo + clen];
        }
        c_b0[c] = b0;
        c_byte_starts[c + 1] = c_byte_starts[c] + (b1 - b0);
    }
    int64_t total_bytes = c_byte_starts[n_chunks];

    EncodeJob job;
    memset(&job, 0, sizeof(job));
    job.m = m;
    job.n_chunks = n_chunks;
    job.chunk_data = (const uint8_t *const *)chunk_data;
    job.chunk_offs = chunk_offs;
    job.chunk_is_large = chunk_is_large;
    job.chunk_base_off = chunk_base_off;
    job.chunk_null_bm = (const uint8_t *const *)chunk_null_bm;
    job.chunk_row_starts = chunk_row_starts;
    job.cap = cap;
    job.eos_id = eos_id;
    job.n_overrides = n_overrides;
    job.ov_doc_ids = ov_doc_ids;
    job.ov_data = ov_data;
    job.ov_offs = ov_offs;
    job.n_threads = T;
    job.n_blocks = B;

    job.doc_starts[0] = 0;
    job.doc_starts[B] = total_docs;
    int64_t byte_marks[MAX_ENCODE_BLOCKS + 1];
    byte_marks[0] = 0;
    byte_marks[B] = total_bytes;
    for (int b = 1; b < B; b++) {
        if (total_bytes <= 0) {
            job.doc_starts[b] = (total_docs * b) / B;
            byte_marks[b] = 0;
        } else {
            int64_t target = (total_bytes * b) / B;
            int lo_c = 0, hi_c = n_chunks - 1;
            while (lo_c < hi_c) {
                int mid_c = lo_c + ((hi_c - lo_c) >> 1);
                if (target >= c_byte_starts[mid_c + 1]) lo_c = mid_c + 1;
                else hi_c = mid_c;
            }
            int c = lo_c;
            int64_t local_target = c_b0[c] + (target - c_byte_starts[c]);
            int64_t clen = chunk_row_starts[c + 1] - chunk_row_starts[c];
            int64_t bo = chunk_base_off[c];
            int64_t lo = 0, hi = clen;
            while (lo < hi) {
                int64_t mid = lo + ((hi - lo) >> 1);
                int64_t v = chunk_is_large[c]
                    ? ((const int64_t *)chunk_offs[c])[bo + mid]
                    : (int64_t)((const int32_t *)chunk_offs[c])[bo + mid];
                if (v < local_target) lo = mid + 1;
                else hi = mid;
            }
            int64_t gdoc = chunk_row_starts[c] + lo;
            if (gdoc < job.doc_starts[b - 1]) gdoc = job.doc_starts[b - 1];
            job.doc_starts[b] = gdoc;
            byte_marks[b] = target;
        }
    }
    for (int b = 0; b < B; b++) {
        int64_t sb = byte_marks[b + 1] - byte_marks[b];
        job.span_bytes[b] = sb > 0 ? sb : 0;
    }
    free(c_byte_starts);
    free(c_b0);

    pthread_t pths[64];
    EncodeWorkerArg wargs[64];
    for (int t = 0; t < T; t++) { wargs[t].job = &job; wargs[t].tid = t; }
    for (int t = 1; t < T; t++) pthread_create(&pths[t], NULL, encode_worker, &wargs[t]);
    encode_worker(&wargs[0]);
    for (int t = 1; t < T; t++) pthread_join(pths[t], NULL);

    if (job.err) {
        for (int b = 0; b < B; b++) {
            free(job.out_vals[b]);
            free(job.out_offs[b]);
        }
        return -1;
    }

    int nc = 0;
    for (int b = 0; b < B; b++) {
        if (job.out_rows[b] > 0) {
            out_vals_arr[nc] = job.out_vals[b];
            out_offs_arr[nc] = job.out_offs[b];
            out_rows_arr[nc] = job.out_rows[b];
            out_toks_arr[nc] = job.out_toks[b];
            out_large_arr[nc] = job.out_is_large[b];
            nc++;
        }
    }
    *out_n_chunks = nc;
    return 0;
}
"""

_MAX_OUT_CHUNKS = 128
_lib_lock = threading.Lock()
_lib: ctypes.CDLL | None = None
_lib_attempted: bool = False
_splitters: tuple[tuple[int, Split], ...] | None = None
_nfc_normalizer: NFC | None = None


@dataclass(frozen=True)
class TokenizerHeader:
    """Parsed metadata prefix of a local ``tokenizer.json``, read without parsing ``vocab`` or ``merges``."""

    mode: int
    ignore_merges: bool
    byte_fallback: bool
    has_nfc: bool
    unk_token: str | None
    vocab_brace_off: int
    merges_bracket_off: int
    added_tokens: tuple[tuple[str, int], ...]


def _configure_bpe_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.bpe_load_file.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.bpe_load_file.restype = ctypes.c_void_p
    lib.bpe_free.argtypes = [ctypes.c_void_p]
    lib.bpe_free.restype = None
    lib.bpe_free_buf.argtypes = [ctypes.c_void_p]
    lib.bpe_free_buf.restype = None
    lib.bpe_token_to_id.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int]
    lib.bpe_token_to_id.restype = ctypes.c_int32
    lib.bpe_scan_unknown_non_ascii.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.bpe_scan_unknown_non_ascii.restype = ctypes.c_int32
    lib.bpe_scan_unknown_non_ascii_chunks.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.bpe_scan_unknown_non_ascii_chunks.restype = ctypes.c_int32
    lib.bpe_set_unicode_cats.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
    lib.bpe_set_unicode_cats.restype = None
    lib.bpe_find_docs_with_bitmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.bpe_find_docs_with_bitmap.restype = ctypes.c_int32
    lib.bpe_encode_arrow_chunks.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.bpe_encode_arrow_chunks.restype = ctypes.c_int
    return lib


def get_native_bpe_lib() -> ctypes.CDLL | None:
    """Returns the unified C11 library (BPE + BFD packer + Parquet decoder), compiling it once if needed."""
    global _lib, _lib_attempted
    if _lib_attempted:
        return _lib
    with _lib_lock:
        if _lib_attempted:
            return _lib
        loaded = compile_c_shared_lib(
            {"bpe.c": _BPE_C_SOURCE, "pack.c": BFD_C_SOURCE, "parquet.c": PARQUET_C_SOURCE},
            prefix="halo-native-",
        )
        if loaded is not None:
            _lib = _configure_bpe_lib(loaded)
            bind_pack_lib(loaded)
            bind_parquet_lib(loaded)
        _lib_attempted = True
        return _lib


def _unicode_splitters() -> tuple[tuple[int, Split], ...]:
    global _splitters
    if _splitters is None:
        _splitters = (
            (_UC_LU_LT, Split(Regex(r"[\p{Lu}\p{Lt}]"), behavior="removed")),
            (_UC_LL, Split(Regex(r"\p{Ll}"), behavior="removed")),
            (_UC_LM_LO, Split(Regex(r"[\p{Lm}\p{Lo}]"), behavior="removed")),
            (_UC_M, Split(Regex(r"\p{M}"), behavior="removed")),
            (_UC_N, Split(Regex(r"\p{N}"), behavior="removed")),
            (_UC_S, Split(Regex(r"\s"), behavior="removed")),
        )
    return _splitters


def _classify_codepoints(cps: np.ndarray) -> np.ndarray:
    """Exact Rust ``tokenizers`` Unicode categories for the unique non-ASCII codepoints ``cps``."""
    ch_list = [chr(int(cp)) for cp in cps]
    chars = "".join(ch_list)
    cats = np.zeros(len(cps), dtype=np.uint8)
    ch_to_idx = [(ch, idx) for idx, ch in enumerate(ch_list)]
    for bit, splitter in _unicode_splitters():
        kept = set("".join(seg for seg, _ in splitter.pre_tokenize_str(chars)))
        for ch, idx in ch_to_idx:
            if ch not in kept:
                cats[idx] |= bit
    return cats


def _get_nfc_normalizer() -> NFC:
    global _nfc_normalizer
    if _nfc_normalizer is None:
        _nfc_normalizer = NFC()
    return _nfc_normalizer


def _flatten_steps(component: dict | None, key: str) -> list[dict]:
    if component is None:
        return []
    pending, steps = [component], []
    while pending:
        step = pending.pop(0)
        if step.get("type") == "Sequence":
            pending[:0] = step.get(key, [])
        else:
            steps.append(step)
    return steps


def _resolve_mode_from_header(header: dict) -> tuple[int, bool] | None:
    if header.get("truncation") is not None or header.get("padding") is not None:
        return None
    model = header.get("model") or {}
    if model.get("type") != "BPE" or model.get("dropout"):
        return None
    if model.get("continuing_subword_prefix") not in (None, "") or model.get("end_of_word_suffix") not in (None, ""):
        return None

    normalizers = _flatten_steps(header.get("normalizer"), "normalizers")
    pre_tokenizers = _flatten_steps(header.get("pre_tokenizer"), "pretokenizers")
    byte_fallback = bool(model.get("byte_fallback", False))

    if (
        len(normalizers) == 1
        and normalizers[0].get("type") == "Replace"
        and normalizers[0].get("pattern") == {"String": " "}
        and normalizers[0].get("content") == "\u2581"
        and byte_fallback
        and not model.get("ignore_merges", False)
    ):
        for step in pre_tokenizers:
            if not (step.get("type") == "Split" and step.get("pattern") == {"String": " "}):
                return None
        return MODE_GEMMA_SP, False

    if byte_fallback:
        return None
    has_nfc = False
    if len(normalizers) == 1 and normalizers[0].get("type") == "NFC":
        has_nfc = True
    elif normalizers:
        return None

    if len(pre_tokenizers) != 2:
        return None
    split_step, bl_step = pre_tokenizers
    if not (
        split_step.get("type") == "Split"
        and split_step.get("behavior") == "Isolated"
        and not split_step.get("invert", False)
        and isinstance(split_step.get("pattern"), dict)
        and "Regex" in split_step["pattern"]
    ):
        return None
    if not (
        bl_step.get("type") == "ByteLevel"
        and not bl_step.get("add_prefix_space", False)
        and not bl_step.get("use_regex", False)
    ):
        return None
    mode = _REGEX_TO_MODE.get(split_step["pattern"]["Regex"])
    if mode is None:
        return None
    if has_nfc and mode != MODE_CL100K_QWEN:
        return None
    return mode, has_nfc


def _decode_top_field(text: str, key: str, decoder: json.JSONDecoder, start_hint: int = 0) -> tuple[Any, int] | None:
    needle = f'"{key}"'
    pos = text.find(needle, start_hint)
    if pos < 0:
        return None
    colon = text.find(":", pos + len(needle))
    if colon < 0:
        return None
    i = colon + 1
    n = len(text)
    while i < n and text[i] in " \t\r\n":
        i += 1
    if i >= n:
        return None
    try:
        return decoder.raw_decode(text, i)
    except json.JSONDecodeError:
        return None


def _find_key_byte_offset(path: str, needle: bytes, start: int = 0) -> int:
    chunk_size = 1 << 20
    overlap = len(needle) + 32
    with open(path, "rb") as handle:
        handle.seek(start)
        pos = start
        tail = b""
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                return -1
            buf = tail + chunk
            found = buf.find(needle)
            if found >= 0:
                abs_pos = pos - len(tail) + found + len(needle)
                handle.seek(abs_pos)
                after = handle.read(64)
                for j, byte in enumerate(after):
                    if byte in (ord("{"), ord("[")):
                        return abs_pos + j
                return -1
            pos += len(chunk)
            tail = buf[-overlap:] if len(buf) > overlap else buf


def parse_tokenizer_header(tokenizer_json_path: str) -> TokenizerHeader | None:
    """Reads the metadata prefix of ``tokenizer.json`` without loading ``vocab`` or ``merges`` into Python."""
    decoder = json.JSONDecoder()
    prefix = ""
    vocab_pos = -1
    with open(tokenizer_json_path, "rb") as handle:
        for size in _HEADER_SCAN_SIZES:
            handle.seek(0)
            raw = handle.read(size)
            mp = raw.find(b'"model"')
            vp = raw.find(b'"vocab"', mp) if mp >= 0 else -1
            if vp >= 0:
                prefix = raw[:vp].decode("utf-8")
                vocab_pos = vp
                break
    if vocab_pos < 0:
        return None

    added_res = _decode_top_field(prefix, "added_tokens", decoder)
    if added_res is None or not isinstance(added_res[0], list):
        return None
    added_pairs: list[tuple[str, int]] = []
    for entry in added_res[0]:
        if not isinstance(entry, dict) or "content" not in entry or "id" not in entry:
            return None
        content = entry["content"]
        if (
            not isinstance(content, str)
            or not content
            or not content.isascii()
            or entry.get("lstrip")
            or entry.get("rstrip")
            or entry.get("single_word")
            or entry.get("normalized")
            or any(ch.isspace() for ch in content)
        ):
            return None
        added_pairs.append((content, int(entry["id"])))

    trunc_res = _decode_top_field(prefix, "truncation", decoder)
    pad_res = _decode_top_field(prefix, "padding", decoder)
    norm_res = _decode_top_field(prefix, "normalizer", decoder)
    pre_res = _decode_top_field(prefix, "pre_tokenizer", decoder)
    model_at = prefix.find('"model"')
    if model_at < 0:
        return None
    model_brace = prefix.find("{", model_at + len('"model"'))
    if model_brace < 0:
        return None
    model_head_str = prefix[model_brace:].rstrip().rstrip(",") + "}"
    try:
        model_opts = json.loads(model_head_str)
    except json.JSONDecodeError:
        return None

    header_dict = {
        "truncation": trunc_res[0] if trunc_res else None,
        "padding": pad_res[0] if pad_res else None,
        "normalizer": norm_res[0] if norm_res else None,
        "pre_tokenizer": pre_res[0] if pre_res else None,
        "model": model_opts,
    }
    resolved = _resolve_mode_from_header(header_dict)
    if resolved is None:
        return None
    mode, has_nfc = resolved

    vocab_brace_off = _find_key_byte_offset(tokenizer_json_path, b'"vocab"', vocab_pos)
    if vocab_brace_off < 0:
        return None
    merges_bracket_off = _find_key_byte_offset(tokenizer_json_path, b'"merges"', vocab_brace_off)
    if merges_bracket_off < 0:
        return None

    return TokenizerHeader(
        mode=mode,
        ignore_merges=bool(model_opts.get("ignore_merges", False)),
        byte_fallback=bool(model_opts.get("byte_fallback", False)),
        has_nfc=has_nfc,
        unk_token=model_opts.get("unk_token"),
        vocab_brace_off=vocab_brace_off,
        merges_bracket_off=merges_bracket_off,
        added_tokens=tuple(added_pairs),
    )


class NativeBpeModel:
    """Loaded C11 BPE model for one local ``tokenizer.json``, safe for concurrent multi-threaded encoding."""

    def __init__(self, path: str, header: TokenizerHeader, lib: ctypes.CDLL, n_threads: int) -> None:
        self._lib = lib
        self._header = header
        self._handle: int | None = None
        self._cat_lock = threading.Lock()
        self._nfc_active_bm = bytearray(0x110000 // 8 + 1)
        self._has_nfc_active = False

        added_bytes_parts: list[bytes] = []
        added_offs = [0]
        added_ids: list[int] = []
        for content, tid in header.added_tokens:
            enc = content.encode("utf-8")
            added_bytes_parts.append(enc)
            added_offs.append(added_offs[-1] + len(enc))
            added_ids.append(tid)
        added_blob = b"".join(added_bytes_parts)
        offs_arr = np.asarray(added_offs, dtype=np.int32)
        ids_arr = np.asarray(added_ids, dtype=np.int32)
        blob_arr = np.frombuffer(added_blob, dtype=np.uint8)

        out_vocab_size = ctypes.c_int32(0)
        unk_bytes = header.unk_token.encode("utf-8") if isinstance(header.unk_token, str) else None
        handle = lib.bpe_load_file(
            path.encode("utf-8"),
            header.mode,
            1 if header.ignore_merges else 0,
            1 if header.byte_fallback else 0,
            unk_bytes,
            header.vocab_brace_off,
            header.merges_bracket_off,
            blob_arr.ctypes.data if len(blob_arr) else 0,
            offs_arr.ctypes.data,
            ids_arr.ctypes.data if len(ids_arr) else 0,
            len(added_ids),
            n_threads,
            ctypes.byref(out_vocab_size),
        )
        if not handle:
            raise RuntimeError(f"Native BPE failed to parse {path}")
        self._handle = int(handle)
        self.vocab_size = int(out_vocab_size.value)
        self.added_tokens = header.added_tokens

    def matches_backend(self, backend: Any) -> bool:
        """Whether a live ``tokenizers.Tokenizer`` backend still matches this loaded file's pipeline and added tokens."""
        added = backend.get_added_tokens_decoder()
        if len(added) != len(self.added_tokens):
            return False
        for content, tid in self.added_tokens:
            tok = added.get(tid)
            if tok is None or tok.content != content or tok.lstrip or tok.rstrip or tok.single_word or tok.normalized:
                return False
        norm = json.loads(backend.normalizer.__getstate__()) if backend.normalizer is not None else None
        pre = json.loads(backend.pre_tokenizer.__getstate__()) if backend.pre_tokenizer is not None else None
        resolved = _resolve_mode_from_header(
            {
                "truncation": backend.truncation,
                "padding": backend.padding,
                "normalizer": norm,
                "pre_tokenizer": pre,
                "model": {
                    "type": type(backend.model).__name__,
                    "dropout": getattr(backend.model, "dropout", None),
                    "continuing_subword_prefix": getattr(backend.model, "continuing_subword_prefix", None),
                    "end_of_word_suffix": getattr(backend.model, "end_of_word_suffix", None),
                    "byte_fallback": self._header.byte_fallback,
                    "ignore_merges": self._header.ignore_merges,
                },
            }
        )
        return resolved == (self._header.mode, self._header.has_nfc)

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._handle = None
            self._lib.bpe_free(handle)

    def token_to_id(self, token: str) -> int | None:
        if not token:
            return None
        raw = token.encode("utf-8")
        tid = self._lib.bpe_token_to_id(self._handle, raw, len(raw), 1)
        if tid < 0 and self._header.mode != MODE_GEMMA_SP:
            tid = self._lib.bpe_token_to_id(self._handle, raw, len(raw), 0)
        return int(tid) if tid >= 0 else None

    def _ensure_unicode_categories_chunks(self, chunks: list[pa.Array], num_proc: int) -> None:
        if self._header.mode == MODE_GEMMA_SP or not chunks:
            return
        ptrs = []
        sizes = []
        keepalive = []
        for chunk in chunks:
            bufs = chunk.buffers()
            if bufs[2] is not None and bufs[2].size > 0:
                keepalive.append(bufs)
                ptrs.append(bufs[2].address)
                sizes.append(bufs[2].size)
        if not ptrs:
            return
        n = len(ptrs)
        c_ptrs = (ctypes.c_void_p * n)(*ptrs)
        c_sizes = (ctypes.c_int64 * n)(*sizes)
        with self._cat_lock:
            out_cps = ctypes.c_void_p(0)
            count = self._lib.bpe_scan_unknown_non_ascii_chunks(
                self._handle, n, c_ptrs, c_sizes, num_proc, ctypes.byref(out_cps)
            )
            if count <= 0:
                return
            try:
                cps = np.ctypeslib.as_array((ctypes.c_uint32 * count).from_address(out_cps.value)).copy()
            finally:
                self._lib.bpe_free_buf(out_cps)
            cats = _classify_codepoints(cps)
            self._lib.bpe_set_unicode_cats(self._handle, cps.ctypes.data, cats.ctypes.data, count)
            if self._header.has_nfc:
                nfc = _get_nfc_normalizer()
                for cp_val, cat_val in zip(cps.tolist(), cats.tolist(), strict=True):
                    ch = chr(cp_val)
                    if (
                        (cat_val & _UC_M)
                        or (0x1100 <= cp_val <= 0x11FF)
                        or unicodedata.combining(ch) != 0
                        or nfc.normalize_str(ch) != ch
                    ):
                        self._nfc_active_bm[cp_val >> 3] |= 1 << (cp_val & 7)
                        self._has_nfc_active = True

    def _ensure_unicode_categories(self, data_ptr: int, total_bytes: int, num_proc: int) -> None:
        if self._header.mode == MODE_GEMMA_SP or total_bytes <= 0:
            return
        with self._cat_lock:
            out_cps = ctypes.c_void_p(0)
            count = self._lib.bpe_scan_unknown_non_ascii(
                self._handle, data_ptr, total_bytes, num_proc, ctypes.byref(out_cps)
            )
            if count <= 0:
                return
            try:
                cps = np.ctypeslib.as_array((ctypes.c_uint32 * count).from_address(out_cps.value)).copy()
            finally:
                self._lib.bpe_free_buf(out_cps)
            cats = _classify_codepoints(cps)
            self._lib.bpe_set_unicode_cats(self._handle, cps.ctypes.data, cats.ctypes.data, count)
            if self._header.has_nfc:
                nfc = _get_nfc_normalizer()
                for cp_val, cat_val in zip(cps.tolist(), cats.tolist(), strict=True):
                    ch = chr(cp_val)
                    if (
                        (cat_val & _UC_M)
                        or (0x1100 <= cp_val <= 0x11FF)
                        or unicodedata.combining(ch) != 0
                        or nfc.normalize_str(ch) != ch
                    ):
                        self._nfc_active_bm[cp_val >> 3] |= 1 << (cp_val & 7)
                        self._has_nfc_active = True

    def _build_nfc_overrides(
        self, active_chunks: list[pa.Array], num_proc: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if not (self._header.has_nfc and self._has_nfc_active):
            return None
        bm_arr = np.frombuffer(self._nfc_active_bm, dtype=np.uint8)
        nfc = _get_nfc_normalizer()
        ov_doc_ids: list[int] = []
        ov_parts: list[bytes] = []
        ov_offs: list[int] = [0]
        byte_acc = 0
        row_acc = 0
        for chunk in active_chunks:
            n_rows = len(chunk)
            bufs = chunk.buffers()
            is_large = pa.types.is_large_string(chunk.type)
            null_ptr = bufs[0].address if bufs[0] is not None and chunk.null_count > 0 else 0
            out_ids = ctypes.c_void_p(0)
            count = self._lib.bpe_find_docs_with_bitmap(
                bufs[2].address if bufs[2] is not None else 0,
                bufs[1].address,
                1 if is_large else 0,
                chunk.offset,
                null_ptr,
                n_rows,
                bm_arr.ctypes.data,
                ctypes.byref(out_ids),
            )
            if count > 0:
                try:
                    local_ids = np.ctypeslib.as_array((ctypes.c_int32 * count).from_address(out_ids.value)).tolist()
                finally:
                    self._lib.bpe_free_buf(out_ids)
                for idx in local_ids:
                    val = chunk[idx].as_py()
                    if isinstance(val, str):
                        raw = nfc.normalize_str(val).encode("utf-8")
                        ov_doc_ids.append(row_acc + idx)
                        ov_parts.append(raw)
                        byte_acc += len(raw)
                        ov_offs.append(byte_acc)
            row_acc += n_rows
        if not ov_doc_ids:
            return None
        ov_ids_arr = np.asarray(ov_doc_ids, dtype=np.int64)
        ov_offs_arr = np.asarray(ov_offs, dtype=np.int64)
        ov_blob = b"".join(ov_parts)
        ov_data_arr = np.frombuffer(ov_blob, dtype=np.uint8)
        if len(ov_data_arr) > 0:
            self._ensure_unicode_categories(ov_data_arr.ctypes.data, len(ov_data_arr), num_proc)
        return ov_ids_arr, ov_data_arr, ov_offs_arr

    def encode_arrow_column(
        self,
        texts: pa.ChunkedArray | pa.Array,
        *,
        max_length: int,
        append_eos: bool,
        eos_id: int | None,
        truncate: bool,
        keep_attention_mask: bool,
        num_proc: int,
    ) -> pa.Table:
        """Encodes a single- or multi-chunk PyArrow string column in one parallel pass into zero-copy Arrow chunks."""
        add_eos = append_eos and eos_id is not None
        cap = (max_length - 1 if add_eos else max_length) if truncate else -1
        c_eos = int(eos_id) if add_eos else -1

        raw_chunks = list(texts.chunks) if isinstance(texts, pa.ChunkedArray) else [texts]
        active_chunks: list[pa.Array] = [
            chunk
            for chunk in raw_chunks
            if len(chunk) > 0 and (pa.types.is_string(chunk.type) or pa.types.is_large_string(chunk.type))
        ]
        if not active_chunks:
            empty_ids = pa.array([], type=pa.list_(pa.int32()))
            cols: dict[str, pa.Array | pa.ChunkedArray] = {"input_ids": empty_ids}
            if keep_attention_mask:
                cols["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
            return pa.table(cols)

        self._ensure_unicode_categories_chunks(active_chunks, num_proc)
        overrides = self._build_nfc_overrides(active_chunks, num_proc)
        n_overrides = len(overrides[0]) if overrides is not None else 0
        ov_ids_ptr = overrides[0].ctypes.data if overrides is not None else 0
        ov_data_ptr = overrides[1].ctypes.data if (overrides is not None and len(overrides[1]) > 0) else 0
        ov_offs_ptr = overrides[2].ctypes.data if overrides is not None else 0

        n_in = len(active_chunks)
        c_data = (ctypes.c_void_p * n_in)()
        c_offs = (ctypes.c_void_p * n_in)()
        c_large = (ctypes.c_int32 * n_in)()
        c_base = (ctypes.c_int64 * n_in)()
        c_null = (ctypes.c_void_p * n_in)()
        c_rstarts = (ctypes.c_int64 * (n_in + 1))()
        keepalive = []
        row_acc = 0
        for idx, chunk in enumerate(active_chunks):
            bufs = chunk.buffers()
            keepalive.append((chunk, bufs))
            c_data[idx] = bufs[2].address if bufs[2] is not None else 0
            c_offs[idx] = bufs[1].address
            c_large[idx] = 1 if pa.types.is_large_string(chunk.type) else 0
            c_base[idx] = chunk.offset
            c_null[idx] = bufs[0].address if bufs[0] is not None and chunk.null_count > 0 else 0
            c_rstarts[idx] = row_acc
            row_acc += len(chunk)
        c_rstarts[n_in] = row_acc

        out_n_chunks = ctypes.c_int(0)
        out_vals = (ctypes.c_void_p * _MAX_OUT_CHUNKS)()
        out_offs = (ctypes.c_void_p * _MAX_OUT_CHUNKS)()
        out_rows = (ctypes.c_int64 * _MAX_OUT_CHUNKS)()
        out_toks = (ctypes.c_int64 * _MAX_OUT_CHUNKS)()
        out_large = (ctypes.c_int32 * _MAX_OUT_CHUNKS)()

        rc = self._lib.bpe_encode_arrow_chunks(
            self._handle,
            n_in,
            c_data,
            c_offs,
            c_large,
            c_base,
            c_null,
            c_rstarts,
            row_acc,
            n_overrides,
            ov_ids_ptr,
            ov_data_ptr,
            ov_offs_ptr,
            cap,
            c_eos,
            num_proc,
            _MAX_OUT_CHUNKS,
            ctypes.byref(out_n_chunks),
            out_vals,
            out_offs,
            out_rows,
            out_toks,
            out_large,
        )
        if rc != 0:
            raise RuntimeError("Native BPE parallel encoding failed")

        nc = int(out_n_chunks.value)
        if nc == 0:
            empty_ids = pa.array([], type=pa.list_(pa.int32()))
            cols = {"input_ids": empty_ids}
            if keep_attention_mask:
                cols["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
            return pa.table(cols)

        any_large = any(bool(out_large[i]) for i in range(nc))
        id_arrays: list[pa.Array] = []
        mask_arrays: list[pa.Array] = []
        free_fn = self._lib.bpe_free_buf
        for i in range(nc):
            n_rows = int(out_rows[i])
            n_toks = int(out_toks[i])
            off_large = bool(out_large[i])
            vals_arr = wrap_foreign_array(out_vals[i], n_toks * 4, free_fn, pa.int32())
            offs_arr = wrap_foreign_array(
                out_offs[i],
                (n_rows + 1) * (8 if off_large else 4),
                free_fn,
                pa.int64() if off_large else pa.int32(),
            )
            list_cls = pa.LargeListArray if off_large else pa.ListArray
            ids_chunk = list_cls.from_arrays(offs_arr, vals_arr)
            if any_large and not off_large:
                ids_chunk = ids_chunk.cast(pa.large_list(pa.int32()))
            id_arrays.append(ids_chunk)
            if keep_attention_mask:
                mask_vals = pa.array(np.ones(n_toks, dtype=np.int8), type=pa.int8())
                mask_chunk = list_cls.from_arrays(offs_arr, mask_vals)
                if any_large and not off_large:
                    mask_chunk = mask_chunk.cast(pa.large_list(pa.int8()))
                mask_arrays.append(mask_chunk)

        cols = {"input_ids": id_arrays[0] if len(id_arrays) == 1 else pa.chunked_array(id_arrays)}
        if keep_attention_mask:
            cols["attention_mask"] = mask_arrays[0] if len(mask_arrays) == 1 else pa.chunked_array(mask_arrays)
        return pa.table(cols)


def load_native_bpe_model(tokenizer_json_path: str, n_threads: int) -> NativeBpeModel | None:
    """Loads a local ``tokenizer.json`` into the C11 BPE engine, or returns None when unsupported or uncompiled."""
    header = parse_tokenizer_header(tokenizer_json_path)
    if header is None:
        return None
    lib = get_native_bpe_lib()
    if lib is None:
        return None
    try:
        return NativeBpeModel(tokenizer_json_path, header, lib, n_threads)
    except (OSError, RuntimeError) as exc:
        logger.debug("Falling back from native BPE for %s: %s", tokenizer_json_path, exc)
        return None


# Build the static model- and data-independent native shared library once at import, like any C extension module.
get_native_bpe_lib()
