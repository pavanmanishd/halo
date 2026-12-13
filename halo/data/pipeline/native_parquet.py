"""Parallel single-pass C11 Parquet string-column page decoder: scans Thrift page headers once over an ``mmap``'d file,
then each POSIX thread Snappy-decompresses its contiguous page slice into an L2-resident scratch buffer and writes a
zero-copy PyArrow ``StringArray``/``LargeStringArray`` chunk directly with no intermediate full-column copy."""

from __future__ import annotations

import ctypes
import os
import threading

import pyarrow as pa
import pyarrow.parquet as pq

from halo.data.pipeline.native_compile import compile_c_shared_lib, wrap_foreign_buffer
from halo.hardware import available_cpu_count

PARQUET_DECODE_H = r"""
#ifndef HALO_PQ_DECODE_H
#define HALO_PQ_DECODE_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__SSSE3__)
#include <tmmintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

static inline uint32_t pq_read_le32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline int pq_read_uvarint(const uint8_t **pp, const uint8_t *end, uint64_t *out) {
    const uint8_t *p = *pp;
    uint64_t v = 0;
    unsigned shift = 0;
    for (;;) {
        if (p >= end || shift >= 64) return -1;
        uint8_t b = *p++;
        v |= (uint64_t)(b & 0x7Fu) << shift;
        if (!(b & 0x80u)) {
            *pp = p;
            *out = v;
            return 0;
        }
        shift += 7;
    }
}

static inline int pq_read_zigzag_i32(const uint8_t **pp, const uint8_t *end, int32_t *out) {
    uint64_t u = 0;
    if (pq_read_uvarint(pp, end, &u) != 0) return -1;
    *out = (int32_t)((u >> 1) ^ (uint64_t)(-(int64_t)(u & 1u)));
    return 0;
}

static int thrift_skip_val(const uint8_t **pp, const uint8_t *end, uint8_t ttype, int in_container, int depth);

static int thrift_skip_struct(const uint8_t **pp, const uint8_t *end, int depth) {
    if (depth > 16) return -1;
    const uint8_t *p = *pp;
    while (p < end) {
        uint8_t h = *p++;
        if (h == 0) { *pp = p; return 0; }
        uint8_t delta = h >> 4, ftype = h & 0x0Fu;
        if (delta == 0) {
            uint64_t dummy;
            if (pq_read_uvarint(&p, end, &dummy) != 0) return -1;
        }
        if (thrift_skip_val(&p, end, ftype, 0, depth + 1) != 0) return -1;
    }
    return -1;
}

static int thrift_skip_val(const uint8_t **pp, const uint8_t *end, uint8_t ttype, int in_container, int depth) {
    if (depth > 16) return -1;
    const uint8_t *p = *pp;
    uint64_t u = 0;
    switch (ttype) {
        case 1:
        case 2:
            if (in_container) {
                if (p >= end) return -1;
                p += 1;
            }
            *pp = p;
            return 0;
        case 3:
            if (p >= end) return -1;
            *pp = p + 1;
            return 0;
        case 4:
        case 5:
        case 6:
            return pq_read_uvarint(pp, end, &u);
        case 7:
            if ((size_t)(end - p) < 8) return -1;
            *pp = p + 8;
            return 0;
        case 8:
            if (pq_read_uvarint(&p, end, &u) != 0) return -1;
            if (u > (uint64_t)(end - p)) return -1;
            *pp = p + u;
            return 0;
        case 9:
        case 10: {
            if (p >= end) return -1;
            uint8_t lh = *p++;
            uint64_t sz = lh >> 4;
            uint8_t etype = lh & 0x0Fu;
            if (sz == 15) {
                if (pq_read_uvarint(&p, end, &sz) != 0) return -1;
            }
            for (uint64_t i = 0; i < sz; i++) {
                if (thrift_skip_val(&p, end, etype, 1, depth + 1) != 0) return -1;
            }
            *pp = p;
            return 0;
        }
        case 11: {
            uint64_t sz = 0;
            if (pq_read_uvarint(&p, end, &sz) != 0) return -1;
            if (sz > 0) {
                if (p >= end) return -1;
                uint8_t kv = *p++;
                uint8_t kt = kv >> 4, vt = kv & 0x0Fu;
                for (uint64_t i = 0; i < sz; i++) {
                    if (thrift_skip_val(&p, end, kt, 1, depth + 1) != 0) return -1;
                    if (thrift_skip_val(&p, end, vt, 1, depth + 1) != 0) return -1;
                }
            }
            *pp = p;
            return 0;
        }
        case 12:
            return thrift_skip_struct(pp, end, depth + 1);
        case 13:
            if ((size_t)(end - p) < 16) return -1;
            *pp = p + 16;
            return 0;
        default:
            return -1;
    }
}

typedef struct {
    int32_t page_type;
    int32_t uncomp_size;
    int32_t comp_size;
    int32_t num_values;
    int32_t encoding;
    int32_t def_encoding;
    int32_t rep_encoding;
    int32_t def_len_v2;
    int32_t rep_len_v2;
    int is_compressed_v2;
} PqPageHeader;

static int parse_data_page_v1_hdr(const uint8_t **pp, const uint8_t *end, PqPageHeader *ph) {
    const uint8_t *p = *pp;
    int16_t fid = 0;
    while (p < end) {
        uint8_t h = *p++;
        if (h == 0) { *pp = p; return 0; }
        uint8_t delta = h >> 4, ftype = h & 0x0Fu;
        if (delta) fid += (int16_t)delta;
        else {
            int32_t v = 0;
            if (pq_read_zigzag_i32(&p, end, &v) != 0) return -1;
            fid = (int16_t)v;
        }
        if (fid == 1 && ftype == 5) {
            if (pq_read_zigzag_i32(&p, end, &ph->num_values) != 0) return -1;
        } else if (fid == 2 && ftype == 5) {
            if (pq_read_zigzag_i32(&p, end, &ph->encoding) != 0) return -1;
        } else if (fid == 3 && ftype == 5) {
            if (pq_read_zigzag_i32(&p, end, &ph->def_encoding) != 0) return -1;
        } else if (fid == 4 && ftype == 5) {
            if (pq_read_zigzag_i32(&p, end, &ph->rep_encoding) != 0) return -1;
        } else {
            if (thrift_skip_val(&p, end, ftype, 0, 1) != 0) return -1;
        }
    }
    return -1;
}

static int parse_dict_page_hdr(const uint8_t **pp, const uint8_t *end, PqPageHeader *ph) {
    const uint8_t *p = *pp;
    int16_t fid = 0;
    while (p < end) {
        uint8_t h = *p++;
        if (h == 0) { *pp = p; return 0; }
        uint8_t delta = h >> 4, ftype = h & 0x0Fu;
        if (delta) fid += (int16_t)delta;
        else {
            int32_t v = 0;
            if (pq_read_zigzag_i32(&p, end, &v) != 0) return -1;
            fid = (int16_t)v;
        }
        if (fid == 1 && ftype == 5) {
            if (pq_read_zigzag_i32(&p, end, &ph->num_values) != 0) return -1;
        } else if (fid == 2 && ftype == 5) {
            if (pq_read_zigzag_i32(&p, end, &ph->encoding) != 0) return -1;
        } else {
            if (thrift_skip_val(&p, end, ftype, 0, 1) != 0) return -1;
        }
    }
    return -1;
}

static int parse_data_page_v2_hdr(const uint8_t **pp, const uint8_t *end, PqPageHeader *ph) {
    const uint8_t *p = *pp;
    int16_t fid = 0;
    ph->is_compressed_v2 = 1;
    while (p < end) {
        uint8_t h = *p++;
        if (h == 0) { *pp = p; return 0; }
        uint8_t delta = h >> 4, ftype = h & 0x0Fu;
        if (delta) fid += (int16_t)delta;
        else {
            int32_t v = 0;
            if (pq_read_zigzag_i32(&p, end, &v) != 0) return -1;
            fid = (int16_t)v;
        }
        if (fid == 1 && ftype == 5) {
            if (pq_read_zigzag_i32(&p, end, &ph->num_values) != 0) return -1;
        } else if (fid == 4 && ftype == 5) {
            if (pq_read_zigzag_i32(&p, end, &ph->encoding) != 0) return -1;
        } else if (fid == 5 && ftype == 5) {
            if (pq_read_zigzag_i32(&p, end, &ph->def_len_v2) != 0) return -1;
        } else if (fid == 6 && ftype == 5) {
            if (pq_read_zigzag_i32(&p, end, &ph->rep_len_v2) != 0) return -1;
        } else if (fid == 7 && (ftype == 1 || ftype == 2)) {
            ph->is_compressed_v2 = (ftype == 1) ? 1 : 0;
        } else {
            if (thrift_skip_val(&p, end, ftype, 0, 1) != 0) return -1;
        }
    }
    return -1;
}

static int parse_page_header(const uint8_t **pp, const uint8_t *end, PqPageHeader *ph) {
    memset(ph, 0, sizeof(*ph));
    ph->page_type = -1;
    ph->is_compressed_v2 = 1;
    const uint8_t *p = *pp;
    int16_t fid = 0;
    while (p < end) {
        uint8_t h = *p++;
        if (h == 0) { *pp = p; return 0; }
        uint8_t delta = h >> 4, ftype = h & 0x0Fu;
        if (delta) fid += (int16_t)delta;
        else {
            int32_t v = 0;
            if (pq_read_zigzag_i32(&p, end, &v) != 0) return -1;
            fid = (int16_t)v;
        }
        if (fid == 1 && ftype == 5) {
            if (pq_read_zigzag_i32(&p, end, &ph->page_type) != 0) return -1;
        } else if (fid == 2 && ftype == 5) {
            if (pq_read_zigzag_i32(&p, end, &ph->uncomp_size) != 0) return -1;
        } else if (fid == 3 && ftype == 5) {
            if (pq_read_zigzag_i32(&p, end, &ph->comp_size) != 0) return -1;
        } else if (fid == 5 && ftype == 12) {
            if (parse_data_page_v1_hdr(&p, end, ph) != 0) return -1;
        } else if (fid == 7 && ftype == 12) {
            if (parse_dict_page_hdr(&p, end, ph) != 0) return -1;
        } else if (fid == 8 && ftype == 12) {
            if (parse_data_page_v2_hdr(&p, end, ph) != 0) return -1;
        } else {
            if (thrift_skip_val(&p, end, ftype, 0, 1) != 0) return -1;
        }
    }
    return -1;
}

#if defined(__SSSE3__) || defined(__ARM_NEON)
static const uint8_t SNAPPY_PAT_SHUF[8][16] = {
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1},
    {0,1,2,0,1,2,0,1,2,0,1,2,0,1,2,0},
    {0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3},
    {0,1,2,3,4,0,1,2,3,4,0,1,2,3,4,0},
    {0,1,2,3,4,5,0,1,2,3,4,5,0,1,2,3},
    {0,1,2,3,4,5,6,0,1,2,3,4,5,6,0,1}
};
static const uint8_t SNAPPY_PAT_STEP[8] = {16, 16, 16, 15, 16, 15, 12, 14};
#endif

static const uint16_t SNAPPY_COPY_TBL[256] = {
    0x0000u,0x0104u,0x0201u,0x0401u,0x0000u,0x0105u,0x0202u,0x0402u,0x0000u,0x0106u,0x0203u,0x0403u,0x0000u,0x0107u,0x0204u,0x0404u,
    0x0000u,0x0108u,0x0205u,0x0405u,0x0000u,0x0109u,0x0206u,0x0406u,0x0000u,0x010Au,0x0207u,0x0407u,0x0000u,0x010Bu,0x0208u,0x0408u,
    0x0000u,0x0904u,0x0209u,0x0409u,0x0000u,0x0905u,0x020Au,0x040Au,0x0000u,0x0906u,0x020Bu,0x040Bu,0x0000u,0x0907u,0x020Cu,0x040Cu,
    0x0000u,0x0908u,0x020Du,0x040Du,0x0000u,0x0909u,0x020Eu,0x040Eu,0x0000u,0x090Au,0x020Fu,0x040Fu,0x0000u,0x090Bu,0x0210u,0x0410u,
    0x0000u,0x1104u,0x0211u,0x0411u,0x0000u,0x1105u,0x0212u,0x0412u,0x0000u,0x1106u,0x0213u,0x0413u,0x0000u,0x1107u,0x0214u,0x0414u,
    0x0000u,0x1108u,0x0215u,0x0415u,0x0000u,0x1109u,0x0216u,0x0416u,0x0000u,0x110Au,0x0217u,0x0417u,0x0000u,0x110Bu,0x0218u,0x0418u,
    0x0000u,0x1904u,0x0219u,0x0419u,0x0000u,0x1905u,0x021Au,0x041Au,0x0000u,0x1906u,0x021Bu,0x041Bu,0x0000u,0x1907u,0x021Cu,0x041Cu,
    0x0000u,0x1908u,0x021Du,0x041Du,0x0000u,0x1909u,0x021Eu,0x041Eu,0x0000u,0x190Au,0x021Fu,0x041Fu,0x0000u,0x190Bu,0x0220u,0x0420u,
    0x0000u,0x2104u,0x0221u,0x0421u,0x0000u,0x2105u,0x0222u,0x0422u,0x0000u,0x2106u,0x0223u,0x0423u,0x0000u,0x2107u,0x0224u,0x0424u,
    0x0000u,0x2108u,0x0225u,0x0425u,0x0000u,0x2109u,0x0226u,0x0426u,0x0000u,0x210Au,0x0227u,0x0427u,0x0000u,0x210Bu,0x0228u,0x0428u,
    0x0000u,0x2904u,0x0229u,0x0429u,0x0000u,0x2905u,0x022Au,0x042Au,0x0000u,0x2906u,0x022Bu,0x042Bu,0x0000u,0x2907u,0x022Cu,0x042Cu,
    0x0000u,0x2908u,0x022Du,0x042Du,0x0000u,0x2909u,0x022Eu,0x042Eu,0x0000u,0x290Au,0x022Fu,0x042Fu,0x0000u,0x290Bu,0x0230u,0x0430u,
    0x0000u,0x3104u,0x0231u,0x0431u,0x0000u,0x3105u,0x0232u,0x0432u,0x0000u,0x3106u,0x0233u,0x0433u,0x0000u,0x3107u,0x0234u,0x0434u,
    0x0000u,0x3108u,0x0235u,0x0435u,0x0000u,0x3109u,0x0236u,0x0436u,0x0000u,0x310Au,0x0237u,0x0437u,0x0000u,0x310Bu,0x0238u,0x0438u,
    0x0000u,0x3904u,0x0239u,0x0439u,0x0000u,0x3905u,0x023Au,0x043Au,0x0000u,0x3906u,0x023Bu,0x043Bu,0x0000u,0x3907u,0x023Cu,0x043Cu,
    0x0000u,0x3908u,0x023Du,0x043Du,0x0000u,0x3909u,0x023Eu,0x043Eu,0x0000u,0x390Au,0x023Fu,0x043Fu,0x0000u,0x390Bu,0x0240u,0x0440u
};
static const uint32_t SNAPPY_EXTRA_MASK[5] = {0u, 0xFFu, 0xFFFFu, 0xFFFFFFu, 0xFFFFFFFFu};

static inline void snappy_copy_overlap(uint8_t *d, size_t off, size_t len) {
    if (off >= 16u) {
        const uint8_t *csrc = d - off;
        uint8_t *end_out = d + len;
        do {
            memcpy(d, csrc, 16);
            d += 16;
            csrc += 16;
        } while (d < end_out);
        return;
    }
    if (off >= 8u) {
        const uint8_t *csrc = d - off;
        uint8_t *end_out = d + len;
        do {
            memcpy(d, csrc, 8);
            d += 8;
            csrc += 8;
        } while (d < end_out);
        return;
    }
#if defined(__SSSE3__)
    __m128i raw = _mm_loadu_si128((const __m128i *)(d - off));
    __m128i shuf = _mm_loadu_si128((const __m128i *)SNAPPY_PAT_SHUF[off]);
    __m128i pat = _mm_shuffle_epi8(raw, shuf);
    size_t step = SNAPPY_PAT_STEP[off];
    uint8_t *end_out = d + len;
    do {
        _mm_storeu_si128((__m128i *)d, pat);
        d += step;
    } while (d < end_out);
#elif defined(__ARM_NEON) && defined(__aarch64__)
    uint8x16_t raw = vld1q_u8(d - off);
    uint8x16_t shuf = vld1q_u8(SNAPPY_PAT_SHUF[off]);
    uint8x16_t pat = vqtbl1q_u8(raw, shuf);
    size_t step = SNAPPY_PAT_STEP[off];
    uint8_t *end_out = d + len;
    do {
        vst1q_u8(d, pat);
        d += step;
    } while (d < end_out);
#else
    const uint8_t *csrc = d - off;
    for (size_t i = 0; i < len; i++) d[i] = csrc[i];
#endif
}

/* Expects dst to have at least 64 bytes of writable slop past expected_dst_len for fast wide SIMD copies. */
static int snappy_decompress_fast(const uint8_t *src, size_t src_len, uint8_t *dst, size_t expected_dst_len) {
    const uint8_t *s = src, *send = src + src_len;
    size_t ulen = 0;
    unsigned shift = 0;
    for (;;) {
        if (s >= send || shift >= 35) return -1;
        uint8_t b = *s++;
        ulen |= (size_t)(b & 0x7Fu) << shift;
        if (!(b & 0x80u)) break;
        shift += 7;
    }
    if (ulen != expected_dst_len) return -1;

    uint8_t *d = dst, *dend = dst + expected_dst_len;
    const uint8_t *s_fast = (src_len >= 64u) ? (send - 64u) : src;
    uint8_t *d_fast = (expected_dst_len >= 64u) ? (dend - 64u) : dst;

    while (s < s_fast && d < d_fast) {
        uint8_t tag = *s++;
        uint16_t entry = SNAPPY_COPY_TBL[tag];
        if (entry != 0u) {
            size_t len = entry & 0x7Fu;
            size_t extra = (entry >> 8) & 7u;
            uint32_t raw = pq_read_le32(s);
            s += extra;
            uint32_t mask = (uint32_t)((1ULL << (extra << 3)) - 1ULL);
            size_t off = ((size_t)(entry & 0x3800u) >> 3) + (size_t)(raw & mask);
            if (__builtin_expect(off == 0 || off > (size_t)(d - dst), 0)) return -1;
            if (__builtin_expect(off >= 16u, 1)) {
                const uint8_t *csrc = d - off;
                memcpy(d, csrc, 16);
                if (__builtin_expect(len > 16u, 0)) {
                    memcpy(d + 16, csrc + 16, 16);
                    if (len > 32u) {
                        memcpy(d + 32, csrc + 32, 16);
                        memcpy(d + 48, csrc + 48, 16);
                    }
                }
            } else {
                snappy_copy_overlap(d, off, len);
            }
            d += len;
        } else {
            size_t len = (size_t)(tag >> 2);
            if (__builtin_expect(len < 60u, 1)) {
                len += 1u;
                memcpy(d, s, 16);
                if (__builtin_expect(len > 16u, 0)) {
                    memcpy(d + 16, s + 16, 16);
                    if (len > 32u) {
                        memcpy(d + 32, s + 32, 16);
                        memcpy(d + 48, s + 48, 16);
                    }
                }
                s += len;
                d += len;
            } else {
                size_t nb = len - 59u;
                len = (size_t)(pq_read_le32(s) & SNAPPY_EXTRA_MASK[nb]) + 1u;
                s += nb;
                if (__builtin_expect((size_t)(send - s) < len || (size_t)(dend - d) < len, 0)) return -1;
                memcpy(d, s, len);
                s += len;
                d += len;
            }
        }
    }

    while (s < send) {
        uint8_t tag = *s++;
        uint8_t kind = tag & 3u;
        if (kind == 0u) {
            size_t len = (size_t)(tag >> 2);
            if (len < 60u) {
                len += 1u;
            } else {
                size_t nb = len - 59u;
                if ((size_t)(send - s) < nb) return -1;
                len = 0;
                for (size_t i = 0; i < nb; i++) len |= (size_t)s[i] << (8u * i);
                s += nb;
                len += 1u;
            }
            if ((size_t)(send - s) < len || (size_t)(dend - d) < len) return -1;
            memcpy(d, s, len);
            s += len;
            d += len;
        } else {
            size_t len, off;
            if (kind == 1u) {
                if (s >= send) return -1;
                len = (size_t)((tag >> 2) & 7u) + 4u;
                off = ((size_t)(tag & 0xE0u) << 3) | (size_t)(*s++);
            } else if (kind == 2u) {
                if ((size_t)(send - s) < 2u) return -1;
                len = (size_t)(tag >> 2) + 1u;
                off = (size_t)s[0] | ((size_t)s[1] << 8);
                s += 2;
            } else {
                if ((size_t)(send - s) < 4u) return -1;
                len = (size_t)(tag >> 2) + 1u;
                off = (size_t)s[0] | ((size_t)s[1] << 8) | ((size_t)s[2] << 16) | ((size_t)s[3] << 24);
                s += 4;
            }
            if (off == 0 || off > (size_t)(d - dst) || (size_t)(dend - d) < len) return -1;
            if (off >= len) {
                memcpy(d, d - off, len);
            } else {
                snappy_copy_overlap(d, off, len);
            }
            d += len;
        }
    }
    return (d == dend) ? 0 : -1;
}

static int decode_rle_def1_buf(
    const uint8_t *src, size_t len, int32_t num_values,
    uint8_t *valid_buf, int32_t *out_non_null, int *out_all_valid
) {
    const uint8_t *s = src, *end = src + len;
    if (num_values == 0) {
        *out_non_null = 0;
        *out_all_valid = 1;
        return 0;
    }
    uint64_t first_hdr = 0;
    if (pq_read_uvarint(&s, end, &first_hdr) != 0) return -1;
    if ((first_hdr & 1u) == 0u && (first_hdr >> 1) >= (uint64_t)num_values) {
        if (s >= end) return -1;
        if (*s == 1u) {
            *out_non_null = num_values;
            *out_all_valid = 1;
            return 0;
        }
    }

    s = src;
    int32_t idx = 0, nn = 0;
    while (idx < num_values) {
        uint64_t hdr = 0;
        if (pq_read_uvarint(&s, end, &hdr) != 0) return -1;
        if ((hdr & 1u) == 0u) {
            uint64_t cnt = hdr >> 1;
            if (s >= end) return -1;
            uint8_t v = *s++ & 1u;
            int32_t take = (cnt > (uint64_t)(num_values - idx)) ? (num_values - idx) : (int32_t)cnt;
            memset(valid_buf + idx, v, (size_t)take);
            if (v) nn += take;
            idx += take;
        } else {
            uint64_t groups = hdr >> 1;
            if (groups > (uint64_t)(end - s)) return -1;
            for (uint64_t g = 0; g < groups; g++) {
                uint8_t b = *s++;
                for (int k = 0; k < 8 && idx < num_values; k++) {
                    uint8_t v = (b >> k) & 1u;
                    valid_buf[idx++] = v;
                    nn += (int32_t)v;
                }
            }
        }
    }
    *out_non_null = nn;
    *out_all_valid = (nn == num_values) ? 1 : 0;
    return 0;
}

static int decode_rle_u32(
    const uint8_t *src, size_t len, int32_t count, int bit_width, uint32_t *out
) {
    if (count == 0) return 0;
    if (bit_width < 0 || bit_width > 32) return -1;
    const uint8_t *s = src, *end = src + len;
    int byte_width = (bit_width + 7) >> 3;
    uint32_t mask = (bit_width == 32) ? 0xFFFFFFFFu : ((1u << bit_width) - 1u);
    int32_t idx = 0;
    while (idx < count) {
        uint64_t hdr = 0;
        if (pq_read_uvarint(&s, end, &hdr) != 0) return -1;
        if ((hdr & 1u) == 0u) {
            uint64_t run = hdr >> 1;
            if ((size_t)(end - s) < (size_t)byte_width) return -1;
            uint32_t val = 0;
            for (int b = 0; b < byte_width; b++) val |= (uint32_t)s[b] << (8 * b);
            s += byte_width;
            int32_t take = (run > (uint64_t)(count - idx)) ? (count - idx) : (int32_t)run;
            for (int32_t i = 0; i < take; i++) out[idx++] = val;
        } else {
            uint64_t groups = hdr >> 1;
            uint64_t total_bytes = groups * (uint64_t)bit_width;
            if (total_bytes > (uint64_t)(end - s)) return -1;
            const uint8_t *run_end = s + total_bytes;
            int32_t rem_vals = count - idx;
            int32_t take = (groups * 8u > (uint64_t)rem_vals) ? rem_vals : (int32_t)(groups * 8u);
            if (bit_width == 0) {
                memset(out + idx, 0, (size_t)take * sizeof(uint32_t));
                idx += take;
            } else {
                uint64_t acc = 0;
                int bits = 0;
                for (int32_t i = 0; i < take; i++) {
                    while (bits < bit_width) {
                        acc |= (uint64_t)(*s++) << bits;
                        bits += 8;
                    }
                    out[idx++] = (uint32_t)(acc & mask);
                    acc >>= bit_width;
                    bits -= bit_width;
                }
            }
            s = run_end;
        }
    }
    return 0;
}

typedef struct {
    const uint8_t *ptr;
    uint32_t len;
} PqDictEntry;

typedef struct {
    uint8_t *raw_buf;
    PqDictEntry *entries;
    int32_t count;
} PqDict;

typedef struct {
    int rg_idx;
    int32_t page_type;
    const uint8_t *payload;
    int32_t comp_size;
    int32_t uncomp_size;
    int32_t num_values;
    int32_t encoding;
    int32_t def_encoding;
    int32_t def_len_v2;
    int32_t rep_len_v2;
    int is_compressed_v2;
} PqPageDesc;

#endif /* HALO_PQ_DECODE_H */
"""

PARQUET_C_SOURCE = r"""
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "pq_decode.h"

typedef struct {
    uint8_t *data;
    void *offsets;
    uint8_t *null_bm;
    int64_t n_rows;
    int64_t n_bytes;
    int64_t n_nulls;
    int err;
} PqChunkOut;

#define PQ_MAX_BLOCKS 128

typedef struct {
    const PqPageDesc *pages;
    int block_p_start[PQ_MAX_BLOCKS];
    int block_p_end[PQ_MAX_BLOCKS];
    int n_blocks;
    volatile int next_block;
    size_t max_uncomp;
    int32_t max_pvals;
    const PqDict *dicts;
    const int32_t *rg_comp;
    int max_def_level;
    int out_is_large;
    PqChunkOut outs[PQ_MAX_BLOCKS];
    int err;
} PqJob;

static int ensure_data_cap(uint8_t **buf, size_t *cap, size_t need) {
    if (need <= *cap) return 0;
    size_t ncap = *cap ? *cap * 2u : 4096u;
    while (ncap < need) ncap *= 2u;
    uint8_t *nb = (uint8_t *)realloc(*buf, ncap);
    if (!nb) return -1;
    *buf = nb;
    *cap = ncap;
    return 0;
}

static int pq_decode_block(
    const PqJob *job,
    int b,
    uint8_t *scratch,
    uint8_t *valid_buf,
    uint32_t **dict_idxs_ptr,
    size_t *dict_idxs_cap,
    PqChunkOut *out
) {
    memset(out, 0, sizeof(*out));
    int p_start = job->block_p_start[b];
    int p_end = job->block_p_end[b];

    int64_t total_rows = 0;
    size_t init_cap = 0;
    for (int p = p_start; p < p_end; p++) {
        const PqPageDesc *pg = &job->pages[p];
        total_rows += pg->num_values;
        init_cap += (size_t)pg->uncomp_size;
    }

    int is_large = job->out_is_large;
    size_t data_cap = init_cap > 0 ? init_cap : 64u;
    uint8_t *data = (uint8_t *)malloc(data_cap);
    void *offsets = malloc((size_t)(total_rows + 1) * (is_large ? sizeof(int64_t) : sizeof(int32_t)));
    uint8_t *null_bm = NULL;

    if (!data || !offsets) {
        out->err = 1;
        free(data);
        free(offsets);
        return -1;
    }

    int32_t *off32 = (int32_t *)offsets;
    int64_t *off64 = (int64_t *)offsets;
    int64_t row = 0;
    size_t cur = 0;
    int64_t n_nulls = 0;

    for (int p = p_start; p < p_end; p++) {
        const PqPageDesc *pg = &job->pages[p];
        int comp = job->rg_comp[pg->rg_idx];
        const uint8_t *def_ptr = NULL;
        size_t def_len = 0;
        const uint8_t *val_ptr = NULL;
        const uint8_t *val_end = NULL;

        if (pg->page_type == 0) {
            const uint8_t *buf = NULL;
            if (comp == 1) {
                if (snappy_decompress_fast(pg->payload, (size_t)pg->comp_size, scratch, (size_t)pg->uncomp_size) != 0) {
                    out->err = 1;
                    goto fail_block;
                }
                buf = scratch;
            } else if (comp == 0) {
                if (pg->comp_size != pg->uncomp_size) { out->err = 1; goto fail_block; }
                buf = pg->payload;
            } else {
                out->err = 1;
                goto fail_block;
            }
            const uint8_t *q = buf, *qend = buf + pg->uncomp_size;
            if (job->max_def_level == 1) {
                if (pg->def_encoding != 3 || (size_t)(qend - q) < 4u) { out->err = 1; goto fail_block; }
                def_len = (size_t)pq_read_le32(q);
                q += 4;
                if (def_len > (size_t)(qend - q)) { out->err = 1; goto fail_block; }
                def_ptr = q;
                q += def_len;
            }
            val_ptr = q;
            val_end = qend;
        } else if (pg->page_type == 3) {
            if (pg->rep_len_v2 != 0 || pg->def_len_v2 < 0 ||
                pg->def_len_v2 > pg->comp_size || pg->def_len_v2 > pg->uncomp_size) {
                out->err = 1;
                goto fail_block;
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
                    if (snappy_decompress_fast(vsrc, vc_len, scratch, vu_len) != 0) { out->err = 1; goto fail_block; }
                    val_ptr = scratch;
                    val_end = scratch + vu_len;
                }
            } else {
                if (vc_len != vu_len) { out->err = 1; goto fail_block; }
                val_ptr = vsrc;
                val_end = vsrc + vu_len;
            }
        } else {
            out->err = 1;
            goto fail_block;
        }

        int32_t non_null = pg->num_values;
        int all_valid = 1;
        if (job->max_def_level == 1) {
            if (decode_rle_def1_buf(def_ptr, def_len, pg->num_values, valid_buf, &non_null, &all_valid) != 0) {
                out->err = 1;
                goto fail_block;
            }
        }

        if (!all_valid) {
            if (!null_bm) {
                size_t bm_bytes = (size_t)((total_rows + 7) >> 3);
                null_bm = (uint8_t *)calloc(bm_bytes > 0 ? bm_bytes : 1u, 1);
                if (!null_bm) { out->err = 1; goto fail_block; }
                /* All rows before ``row`` were valid. */
                size_t full_bytes = (size_t)(row >> 3);
                if (full_bytes) memset(null_bm, 0xFF, full_bytes);
                for (int64_t r = (int64_t)(full_bytes << 3); r < row; r++) {
                    null_bm[r >> 3] |= (uint8_t)(1u << (r & 7));
                }
            }
            for (int32_t i = 0; i < pg->num_values; i++) {
                if (valid_buf[i]) {
                    int64_t r = row + i;
                    null_bm[r >> 3] |= (uint8_t)(1u << (r & 7));
                }
            }
            n_nulls += (int64_t)(pg->num_values - non_null);
        } else if (null_bm) {
            for (int32_t i = 0; i < pg->num_values; i++) {
                int64_t r = row + i;
                null_bm[r >> 3] |= (uint8_t)(1u << (r & 7));
            }
        }

        if (pg->encoding == 0) {
            const uint8_t *vp = val_ptr;
            size_t page_rem = (size_t)(val_end - val_ptr);
            if (ensure_data_cap(&data, &data_cap, cur + page_rem) != 0) { out->err = 1; goto fail_block; }
            if (all_valid) {
                if (!is_large) {
                    for (int32_t i = 0; i < pg->num_values; i++) {
                        if ((size_t)(val_end - vp) < 4u) { out->err = 1; goto fail_block; }
                        uint32_t slen = pq_read_le32(vp);
                        vp += 4;
                        if ((size_t)slen > (size_t)(val_end - vp)) { out->err = 1; goto fail_block; }
                        off32[row + i] = (int32_t)cur;
                        if (slen) {
                            memcpy(data + cur, vp, slen);
                            cur += slen;
                            vp += slen;
                        }
                    }
                } else {
                    for (int32_t i = 0; i < pg->num_values; i++) {
                        if ((size_t)(val_end - vp) < 4u) { out->err = 1; goto fail_block; }
                        uint32_t slen = pq_read_le32(vp);
                        vp += 4;
                        if ((size_t)slen > (size_t)(val_end - vp)) { out->err = 1; goto fail_block; }
                        off64[row + i] = (int64_t)cur;
                        if (slen) {
                            memcpy(data + cur, vp, slen);
                            cur += slen;
                            vp += slen;
                        }
                    }
                }
            } else {
                for (int32_t i = 0; i < pg->num_values; i++) {
                    if (is_large) off64[row + i] = (int64_t)cur;
                    else off32[row + i] = (int32_t)cur;
                    if (valid_buf[i]) {
                        if ((size_t)(val_end - vp) < 4u) { out->err = 1; goto fail_block; }
                        uint32_t slen = pq_read_le32(vp);
                        vp += 4;
                        if ((size_t)slen > (size_t)(val_end - vp)) { out->err = 1; goto fail_block; }
                        if (slen) {
                            memcpy(data + cur, vp, slen);
                            cur += slen;
                            vp += slen;
                        }
                    }
                }
            }
        } else if (pg->encoding == 8 || pg->encoding == 2) {
            if (non_null == 0) {
                for (int32_t i = 0; i < pg->num_values; i++) {
                    if (is_large) off64[row + i] = (int64_t)cur;
                    else off32[row + i] = (int32_t)cur;
                }
            } else {
                const PqDict *dict = &job->dicts[pg->rg_idx];
                if (!dict->entries || dict->count <= 0 || val_ptr >= val_end) { out->err = 1; goto fail_block; }
                int bw = (int)(*val_ptr++);
                if ((size_t)non_null > *dict_idxs_cap) {
                    free(*dict_idxs_ptr);
                    *dict_idxs_ptr = (uint32_t *)malloc((size_t)non_null * sizeof(uint32_t));
                    if (!*dict_idxs_ptr) { *dict_idxs_cap = 0; out->err = 1; goto fail_block; }
                    *dict_idxs_cap = (size_t)non_null;
                }
                uint32_t *dict_idxs = *dict_idxs_ptr;
                if (decode_rle_u32(val_ptr, (size_t)(val_end - val_ptr), non_null, bw, dict_idxs) != 0) {
                    out->err = 1;
                    goto fail_block;
                }
                uint32_t dcnt = (uint32_t)dict->count;
                const PqDictEntry *ents = dict->entries;
                size_t need = 0;
                for (int32_t i = 0; i < non_null; i++) {
                    if (dict_idxs[i] >= dcnt) { out->err = 1; goto fail_block; }
                    need += ents[dict_idxs[i]].len;
                }
                if (ensure_data_cap(&data, &data_cap, cur + need) != 0) { out->err = 1; goto fail_block; }
                int32_t di = 0;
                if (all_valid) {
                    for (int32_t i = 0; i < pg->num_values; i++) {
                        if (is_large) off64[row + i] = (int64_t)cur;
                        else off32[row + i] = (int32_t)cur;
                        PqDictEntry de = ents[dict_idxs[i]];
                        if (de.len) {
                            memcpy(data + cur, de.ptr, de.len);
                            cur += de.len;
                        }
                    }
                } else {
                    for (int32_t i = 0; i < pg->num_values; i++) {
                        if (is_large) off64[row + i] = (int64_t)cur;
                        else off32[row + i] = (int32_t)cur;
                        if (valid_buf[i]) {
                            PqDictEntry de = ents[dict_idxs[di++]];
                            if (de.len) {
                                memcpy(data + cur, de.ptr, de.len);
                                cur += de.len;
                            }
                        }
                    }
                }
            }
        } else {
            out->err = 1;
            goto fail_block;
        }

        if (!is_large && cur > 0x7FFFFFFFu) {
            out->err = 1;
            goto fail_block;
        }
        row += pg->num_values;
    }

    if (is_large) off64[total_rows] = (int64_t)cur;
    else off32[total_rows] = (int32_t)cur;

    out->data = data;
    out->offsets = offsets;
    out->null_bm = null_bm;
    out->n_rows = total_rows;
    out->n_bytes = (int64_t)cur;
    out->n_nulls = n_nulls;
    return 0;

fail_block:
    free(data);
    free(offsets);
    free(null_bm);
    return -1;
}

static void *pq_chunk_worker(void *arg) {
    PqJob *job = (PqJob *)arg;
    uint8_t *scratch = (uint8_t *)malloc(job->max_uncomp + 64u);
    uint8_t *valid_buf = (job->max_def_level == 1 && job->max_pvals > 0) ? (uint8_t *)malloc((size_t)job->max_pvals) : NULL;
    uint32_t *dict_idxs = NULL;
    size_t dict_idxs_cap = 0;
    if (!scratch || (job->max_def_level == 1 && job->max_pvals > 0 && !valid_buf)) {
        __atomic_store_n(&job->err, 1, __ATOMIC_RELAXED);
        free(scratch);
        free(valid_buf);
        return NULL;
    }

    for (;;) {
        if (__atomic_load_n(&job->err, __ATOMIC_RELAXED)) break;
        int b = __sync_fetch_and_add(&job->next_block, 1);
        if (b >= job->n_blocks) break;
        if (pq_decode_block(job, b, scratch, valid_buf, &dict_idxs, &dict_idxs_cap, &job->outs[b]) != 0) {
            __atomic_store_n(&job->err, 1, __ATOMIC_RELAXED);
            break;
        }
    }

    free(scratch);
    free(valid_buf);
    free(dict_idxs);
    return NULL;
}

void pq_free_buffer(void *p) {
    free(p);
}

int pq_read_string_chunks(
    const char *path,
    int n_row_groups,
    const int64_t *rg_starts,
    const int64_t *rg_nvals,
    const int32_t *rg_comp,
    int max_def_level,
    int force_large,
    int n_threads,
    int max_chunks,
    int *out_n_chunks,
    int *out_is_large,
    void **out_data_arr,
    void **out_offsets_arr,
    void **out_null_bm_arr,
    int64_t *out_rows_arr,
    int64_t *out_bytes_arr,
    int64_t *out_nulls_arr
) {
    *out_n_chunks = 0;
    *out_is_large = force_large ? 1 : 0;
    if (n_row_groups <= 0 || max_chunks <= 0 || (max_def_level != 0 && max_def_level != 1)) return -1;

    int fd = open(path, O_RDONLY);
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
    if (!dicts || !pages) goto fail;

    int64_t total_uncomp = 0;
    for (int r = 0; r < n_row_groups; r++) {
        if (rg_starts[r] < 0 || (size_t)rg_starts[r] >= fsize || rg_nvals[r] < 0) goto fail;
        const uint8_t *p = file_buf + rg_starts[r];
        int64_t seen = 0, target = rg_nvals[r];
        while (seen < target) {
            PqPageHeader ph;
            if (parse_page_header(&p, file_end, &ph) != 0) goto fail;
            if (ph.comp_size < 0 || ph.uncomp_size < 0 || (size_t)ph.comp_size > (size_t)(file_end - p)) goto fail;
            const uint8_t *payload = p;
            p += ph.comp_size;

            if (ph.page_type == 1) {
                continue;
            } else if (ph.page_type == 2) {
                if (dicts[r].entries != NULL || (ph.encoding != 0 && ph.encoding != 2) || ph.num_values < 0) goto fail;
                const uint8_t *dbuf = NULL;
                if (rg_comp[r] == 1) {
                    dicts[r].raw_buf = (uint8_t *)malloc((size_t)ph.uncomp_size + 64u);
                    if (!dicts[r].raw_buf) goto fail;
                    if (snappy_decompress_fast(payload, (size_t)ph.comp_size, dicts[r].raw_buf, (size_t)ph.uncomp_size) != 0) {
                        goto fail;
                    }
                    dbuf = dicts[r].raw_buf;
                } else if (rg_comp[r] == 0) {
                    if (ph.comp_size != ph.uncomp_size) goto fail;
                    dbuf = payload;
                } else {
                    goto fail;
                }
                PqDictEntry *ents = (PqDictEntry *)malloc((ph.num_values > 0 ? (size_t)ph.num_values : 1u) * sizeof(PqDictEntry));
                if (!ents) goto fail;
                const uint8_t *dp = dbuf, *dend = dbuf + ph.uncomp_size;
                for (int32_t i = 0; i < ph.num_values; i++) {
                    if ((size_t)(dend - dp) < 4u) { free(ents); goto fail; }
                    uint32_t slen = pq_read_le32(dp);
                    dp += 4;
                    if ((size_t)slen > (size_t)(dend - dp)) { free(ents); goto fail; }
                    ents[i].ptr = dp;
                    ents[i].len = slen;
                    dp += slen;
                }
                dicts[r].entries = ents;
                dicts[r].count = ph.num_values;
            } else if (ph.page_type == 0 || ph.page_type == 3) {
                if (ph.num_values < 0 || (ph.encoding != 0 && ph.encoding != 2 && ph.encoding != 8)) goto fail;
                if (n_pages == page_cap) {
                    page_cap *= 2;
                    PqPageDesc *np = (PqPageDesc *)realloc(pages, (size_t)page_cap * sizeof(PqPageDesc));
                    if (!np) goto fail;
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
                total_uncomp += ph.uncomp_size;
            } else {
                goto fail;
            }
        }
        if (seen != target) goto fail;
    }

    if (n_pages == 0) goto fail;

    int T = n_threads < 1 ? 1 : (n_threads > 64 ? 64 : n_threads);
    int B = (T > 1 && n_pages >= T * 2) ? (T * 4) : T;
    if (B > PQ_MAX_BLOCKS) B = PQ_MAX_BLOCKS;
    if (B > max_chunks) B = max_chunks;
    if (B > n_pages) B = n_pages;
    if (T > B) T = B;

    size_t max_uncomp = 0;
    int32_t max_pvals = 0;
    for (int p = 0; p < n_pages; p++) {
        if ((size_t)pages[p].uncomp_size > max_uncomp) max_uncomp = (size_t)pages[p].uncomp_size;
        if (pages[p].num_values > max_pvals) max_pvals = pages[p].num_values;
    }

    int is_large = force_large ? 1 : 0;
    PqJob job;
    memset(&job, 0, sizeof(job));
    job.pages = pages;
    job.max_uncomp = max_uncomp;
    job.max_pvals = max_pvals;
    job.dicts = dicts;
    job.rg_comp = rg_comp;
    job.max_def_level = max_def_level;
    job.out_is_large = is_large;

    int n_blocks = 0;
    int p_cur = 0;
    int64_t rem_bytes = total_uncomp;
    for (int b = 0; b < B && p_cur < n_pages; b++) {
        int rem_blocks = B - b;
        int p_start = p_cur;
        int p_end;
        if (rem_blocks == 1) {
            p_end = n_pages;
        } else {
            int64_t target = rem_bytes / rem_blocks;
            int64_t acc = 0;
            int max_end = n_pages - (rem_blocks - 1);
            p_end = p_start;
            while (p_end < max_end) {
                acc += pages[p_end].uncomp_size;
                p_end++;
                if (acc >= target) break;
            }
            rem_bytes -= acc;
        }
        job.block_p_start[n_blocks] = p_start;
        job.block_p_end[n_blocks] = p_end;
        n_blocks++;
        p_cur = p_end;
    }
    job.n_blocks = n_blocks;
    if (T > n_blocks) T = n_blocks;

    pthread_t pths[64];
    for (int t = 1; t < T; t++) pthread_create(&pths[t], NULL, pq_chunk_worker, &job);
    pq_chunk_worker(&job);
    for (int t = 1; t < T; t++) pthread_join(pths[t], NULL);

    int any_err = job.err;
    for (int b = 0; b < n_blocks; b++) {
        if (job.outs[b].err) any_err = 1;
    }
    free(pages);
    for (int r = 0; r < n_row_groups; r++) {
        free(dicts[r].raw_buf);
        free(dicts[r].entries);
    }
    free(dicts);
    munmap((void *)file_buf, fsize);

    if (any_err) {
        for (int b = 0; b < n_blocks; b++) {
            free(job.outs[b].data);
            free(job.outs[b].offsets);
            free(job.outs[b].null_bm);
        }
        return -1;
    }

    *out_n_chunks = n_blocks;
    *out_is_large = is_large;
    for (int b = 0; b < n_blocks; b++) {
        out_data_arr[b] = job.outs[b].data;
        out_offsets_arr[b] = job.outs[b].offsets;
        out_null_bm_arr[b] = job.outs[b].null_bm;
        out_rows_arr[b] = job.outs[b].n_rows;
        out_bytes_arr[b] = job.outs[b].n_bytes;
        out_nulls_arr[b] = job.outs[b].n_nulls;
    }
    return 0;

fail:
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

_COMPRESSION_CODES = {"UNCOMPRESSED": 0, "SNAPPY": 1}
_MAX_CHUNKS = 128

_pq_lib_lock = threading.Lock()
_pq_lib: ctypes.CDLL | None = None
_pq_lib_attempted = False


def _configure_parquet_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.pq_free_buffer.argtypes = [ctypes.c_void_p]
    lib.pq_free_buffer.restype = None
    lib.pq_read_string_chunks.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.pq_read_string_chunks.restype = ctypes.c_int
    return lib


def bind_parquet_lib(lib: ctypes.CDLL | None) -> None:
    """Attach an already-compiled shared library carrying the ``pq_*`` entrypoints."""
    global _pq_lib, _pq_lib_attempted
    if lib is None:
        return
    with _pq_lib_lock:
        _pq_lib = _configure_parquet_lib(lib)
        _pq_lib_attempted = True


def _get_parquet_lib() -> ctypes.CDLL | None:
    global _pq_lib, _pq_lib_attempted
    if _pq_lib_attempted:
        return _pq_lib
    with _pq_lib_lock:
        if _pq_lib_attempted:
            return _pq_lib
        lib = compile_c_shared_lib(
            {"pq_decode.h": PARQUET_DECODE_H, "parquet.c": PARQUET_C_SOURCE},
            prefix="halo-pq-",
        )
        if lib is not None:
            _configure_parquet_lib(lib)
        _pq_lib = lib
        _pq_lib_attempted = True
        return _pq_lib


def read_parquet_string_column(path: str, column: str, num_proc: int | None = None) -> pa.Table | None:
    """Read one top-level string column of a local Parquet file across ``num_proc`` C11 threads, or None to fall back."""
    lib = _get_parquet_lib()
    if lib is None or not os.path.isfile(path):
        return None
    try:
        pf = pq.ParquetFile(path)
    except OSError:
        return None
    meta = pf.metadata
    if meta is None or meta.num_rows == 0 or meta.num_row_groups == 0:
        return None
    arrow_schema = pf.schema_arrow
    col_idx = arrow_schema.get_field_index(column)
    if col_idx < 0:
        return None
    field = arrow_schema.field(col_idx)
    is_arrow_large = pa.types.is_large_string(field.type)
    if not (pa.types.is_string(field.type) or is_arrow_large):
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
        start = dict_off if (dict_off is not None and dict_off < data_off) else data_off
        rg_starts[rg] = start
        rg_nvals[rg] = cc.num_values
        rg_comp[rg] = comp_code

    threads = num_proc if (num_proc is not None and num_proc >= 1) else max(1, min(available_cpu_count(), _MAX_CHUNKS))
    n_chunks = ctypes.c_int()
    out_is_large = ctypes.c_int()
    data_arr = (ctypes.c_void_p * _MAX_CHUNKS)()
    off_arr = (ctypes.c_void_p * _MAX_CHUNKS)()
    null_arr = (ctypes.c_void_p * _MAX_CHUNKS)()
    rows_arr = (ctypes.c_int64 * _MAX_CHUNKS)()
    bytes_arr = (ctypes.c_int64 * _MAX_CHUNKS)()
    nulls_arr = (ctypes.c_int64 * _MAX_CHUNKS)()

    rc = lib.pq_read_string_chunks(
        os.fsencode(path),
        n_rg,
        rg_starts,
        rg_nvals,
        rg_comp,
        max_def,
        1 if is_arrow_large else 0,
        threads,
        _MAX_CHUNKS,
        ctypes.byref(n_chunks),
        ctypes.byref(out_is_large),
        data_arr,
        off_arr,
        null_arr,
        rows_arr,
        bytes_arr,
        nulls_arr,
    )
    if rc != 0 or n_chunks.value <= 0:
        return None

    large = bool(out_is_large.value)
    arr_type = pa.large_string() if large else pa.string()
    free_fn = lib.pq_free_buffer
    chunks = []
    for i in range(n_chunks.value):
        n_rows = int(rows_arr[i])
        n_bytes = int(bytes_arr[i])
        n_nulls = int(nulls_arr[i])
        off_buf = wrap_foreign_buffer(off_arr[i], (n_rows + 1) * (8 if large else 4), free_fn)
        data_buf = wrap_foreign_buffer(data_arr[i], n_bytes, free_fn)
        null_buf = wrap_foreign_buffer(null_arr[i], (n_rows + 7) // 8, free_fn) if null_arr[i] else None
        chunks.append(pa.Array.from_buffers(arr_type, n_rows, [null_buf, off_buf, data_buf], null_count=n_nulls))

    out_field = pa.field(column, arr_type, nullable=field.nullable, metadata=field.metadata)
    return pa.Table.from_arrays([pa.chunked_array(chunks, type=arr_type)], schema=pa.schema([out_field]))
