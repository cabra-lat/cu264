/*
 * Shared ITU-T Rec. H.264 Clause 9.3 CABAC arithmetic coder, decoder & context helpers.
 * Copyright (C) 2026 cabra-lat
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#ifndef CU264_CABAC_H
#define CU264_CABAC_H

#include <stdint.h>
#include <string.h>

#include "cu264_cabac_tables.h"

/* Block categories (ctxBlockCat 0..4, frame coding, transform_size_8x8_flag == 0) */
enum {
    CU264_CABAC_CAT_I16_DC    = 0,
    CU264_CABAC_CAT_I16_AC    = 1,
    CU264_CABAC_CAT_LUMA_4X4  = 2,
    CU264_CABAC_CAT_CHROMA_DC = 3,
    CU264_CABAC_CAT_CHROMA_AC = 4,
    CU264_CABAC_CAT_LUMA_8X8  = 5
};

static const uint16_t g_cabac_cbf_base[5]      = {  85,  89,  93,  97, 101 };
static const uint16_t g_cabac_sig_base[6]      = { 105, 120, 134, 149, 152, 402 };
static const uint16_t g_cabac_last_base[6]     = { 166, 181, 195, 210, 213, 417 };
static const uint16_t g_cabac_abs_base[6]      = { 227, 237, 247, 257, 266, 426 };

/* ITU-T Table 9-43 frame 8x8 context index increments for scan idx 0..62 */
static const uint8_t g_cabac_sig8_ctx[63] = {
    0, 1, 2, 3, 4, 5, 5, 4, 4, 3, 3, 4, 4, 4, 5, 5,
    4, 4, 4, 4, 3, 3, 6, 7, 7, 7, 8, 9,10, 9, 8, 7,
    7, 6,11,12,13,11, 6, 7, 8, 9,14,10, 9, 8, 6,11,
    12,13,11, 6, 9,14,10, 9,11,12,13,11,14,10,12
};

static const uint8_t g_cabac_last8_ctx[63] = {
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8
};

/* Node state 0..3 => numEq1=0..3 (gt1==0); 4..7 => gt1>=1 (min(4, gt1)+3) */
static const uint8_t g_cabac_abs_eq1_ctx[8]    = { 1, 2, 3, 4, 0, 0, 0, 0 };
static const uint8_t g_cabac_abs_gt1_ctx[2][8] = {
    { 5, 5, 5, 5, 6, 7, 8, 9 }, /* cat != ChromaDC (max inc = 9) */
    { 5, 5, 5, 5, 6, 7, 8, 8 }  /* cat == ChromaDC (max inc = 8) */
};
static const uint8_t g_cabac_abs_next[2][8]    = {
    { 1, 2, 3, 3, 4, 5, 6, 7 }, /* after abs == 1 */
    { 4, 4, 4, 4, 5, 6, 7, 7 }  /* after abs > 1  */
};

/*
 * ITU-T H.264 §9.3.1.1 initialization:
 * Packed state byte = (pStateIdx << 1) | valMPS.
 */
static inline uint8_t cu264_cabac_pre_state(int m, int n, int qp) {
    int prod = m * qp;
    /* Arithmetic shift right by 4 (floor division by 16) matching §9.3.1.1 */
    int scaled = (prod >= 0) ? (prod >> 4) : -(((-prod) + 15) >> 4);
    int pre = scaled + n;
    if (pre < 1) pre = 1;
    if (pre > 126) pre = 126;
    return (pre <= 63) ? (uint8_t)((63 - pre) << 1) : (uint8_t)(((pre - 64) << 1) | 1);
}

static inline void cu264_cabac_init_states(
    uint8_t state[276], int is_i_slice, int cabac_init_idc, int slice_qp
) {
    int qp = slice_qp;
    if (qp < 0) qp = 0;
    if (qp > 51) qp = 51;
    int idc = (cabac_init_idc < 0 || cabac_init_idc > 2) ? 0 : cabac_init_idc;
    const int8_t (*tab)[2] = is_i_slice ? g_cabac_init_i : g_cabac_init_p[idc];

    for (int i = 0; i < 276; i++) {
        state[i] = cu264_cabac_pre_state((int)tab[i][0], (int)tab[i][1], qp);
    }
}

static inline void cu264_cabac_init_states_hp(
    uint8_t state[436], int is_i_slice, int cabac_init_idc, int slice_qp
) {
    cu264_cabac_init_states(state, is_i_slice, cabac_init_idc, slice_qp);
    int qp = slice_qp;
    if (qp < 0) qp = 0;
    if (qp > 51) qp = 51;
    int idc = (cabac_init_idc < 0 || cabac_init_idc > 2) ? 0 : cabac_init_idc;
    const int8_t (*tab8)[2] = is_i_slice ? g_cabac_init_i_8x8 : g_cabac_init_p_8x8[idc];
    for (int i = 0; i < 37; i++) {
        state[399 + i] = cu264_cabac_pre_state((int)tab8[i][0], (int)tab8[i][1], qp);
    }
}

/* ────────────────────── ITU-T §9.3.4 CABAC Encoder ────────────────────── */

typedef struct {
    uint32_t low;
    uint32_t range;
    uint32_t outstanding;
    int      first_bit;
    uint64_t bin_count;

    uint8_t *buf;
    int      cap;
    int      len;
    int      zero_run;
    uint32_t bit_buf;
    int      bit_cnt;
} Cu264CabacEnc;

static inline void cabac_enc_emit_byte(Cu264CabacEnc *e, uint8_t b) {
    if (e->zero_run >= 2 && b <= 0x03) {
        if (e->len < e->cap) e->buf[e->len++] = 0x03;
        e->zero_run = 0;
    }
    if (e->len < e->cap) e->buf[e->len++] = b;
    e->zero_run = (b == 0x00) ? (e->zero_run + 1) : 0;
}

static inline void cabac_enc_write_bit(Cu264CabacEnc *e, uint32_t bit) {
    e->bit_buf = (e->bit_buf << 1) | (bit & 1u);
    e->bit_cnt++;
    if (e->bit_cnt == 8) {
        cabac_enc_emit_byte(e, (uint8_t)(e->bit_buf & 0xFFu));
        e->bit_buf = 0;
        e->bit_cnt = 0;
    }
}

static inline void cabac_enc_put_bit_follow(Cu264CabacEnc *e, uint32_t bit) {
    if (e->first_bit) {
        e->first_bit = 0;
    } else {
        cabac_enc_write_bit(e, bit);
    }
    uint32_t inv = bit ^ 1u;
    while (e->outstanding > 0) {
        cabac_enc_write_bit(e, inv);
        e->outstanding--;
    }
}

static inline void cabac_enc_renorm(Cu264CabacEnc *e) {
    while (e->range < 0x100u) {
        if (e->low < 0x100u) {
            cabac_enc_put_bit_follow(e, 0);
        } else if (e->low >= 0x200u) {
            e->low -= 0x200u;
            cabac_enc_put_bit_follow(e, 1);
        } else {
            e->low -= 0x100u;
            e->outstanding++;
        }
        e->range <<= 1;
        e->low <<= 1;
    }
}

static inline void cabac_enc_init(
    Cu264CabacEnc *e, uint8_t *buf, int cap, int start_len, int zero_run
) {
    e->low = 0;
    e->range = 0x1FEu;
    e->outstanding = 0;
    e->first_bit = 1;
    e->bin_count = 0;
    e->buf = buf;
    e->cap = cap;
    e->len = start_len;
    e->zero_run = zero_run;
    e->bit_buf = 0;
    e->bit_cnt = 0;
}

static inline void cabac_enc_bin(Cu264CabacEnc *e, uint8_t *state, int bin_val) {
    uint8_t s = *state;
    uint32_t val_mps = (uint32_t)(s & 1u);
    uint32_t p_state = (uint32_t)(s >> 1);
    uint32_t r_lps = g_cabac_range_lps[p_state][(e->range >> 6) & 3u];
    e->range -= r_lps;
    if ((uint32_t)bin_val != val_mps) {
        e->low += e->range;
        e->range = r_lps;
        if (p_state == 0) val_mps ^= 1u;
        p_state = g_cabac_trans_lps[p_state];
    } else {
        p_state = g_cabac_trans_mps[p_state];
    }
    *state = (uint8_t)((p_state << 1) | val_mps);
    e->bin_count++;
    cabac_enc_renorm(e);
}

static inline void cabac_enc_bypass(Cu264CabacEnc *e, int bin_val) {
    e->low <<= 1;
    if (bin_val) e->low += e->range;
    if (e->low >= 0x400u) {
        e->low -= 0x400u;
        cabac_enc_put_bit_follow(e, 1);
    } else if (e->low < 0x200u) {
        cabac_enc_put_bit_follow(e, 0);
    } else {
        e->low -= 0x200u;
        e->outstanding++;
    }
    e->bin_count++;
}

static inline void cabac_enc_terminate(Cu264CabacEnc *e, int bin_val) {
    e->range -= 2u;
    e->bin_count++;
    if (!bin_val) {
        cabac_enc_renorm(e);
        return;
    }
    e->low += e->range;
    e->range = 2u;
    cabac_enc_renorm(e);
    /* §9.3.4.5 EncodeFlush */
    cabac_enc_put_bit_follow(e, (e->low >> 9) & 1u);
    cabac_enc_write_bit(e, (e->low >> 8) & 1u);
    cabac_enc_write_bit(e, 1u); /* rbsp_stop_one_bit merged into flush LSB */
    if (e->bit_cnt > 0) {
        uint8_t padded = (uint8_t)((e->bit_buf << (8 - e->bit_cnt)) & 0xFFu);
        cabac_enc_emit_byte(e, padded);
        e->bit_buf = 0;
        e->bit_cnt = 0;
    }
}

/* Enforce ITU-T H.264 §7.4.2.10 bin-count-to-bytes ceiling via cabac_zero_word. */
static inline void cabac_enc_stuff_words(Cu264CabacEnc *e, int slice_start_len, int num_mbs) {
    uint64_t slice_bytes = (uint64_t)(e->len - slice_start_len);
    uint64_t raw_allowance = (uint64_t)num_mbs * 96ULL;
    if (e->bin_count <= raw_allowance) return;
    uint64_t req_bytes = ((e->bin_count - raw_allowance) * 3ULL + 31ULL) / 32ULL;
    while (slice_bytes < req_bytes && e->len + 3 < e->cap) {
        cabac_enc_emit_byte(e, 0x00);
        cabac_enc_emit_byte(e, 0x00);
        slice_bytes = (uint64_t)(e->len - slice_start_len);
    }
}

/* ────────────────────── ITU-T §9.3.3.2 CABAC Decoder ────────────────────── */

typedef struct {
    uint32_t range;
    uint32_t offset;
    const uint8_t *rbsp;
    int      rbsp_len;
    int      bit_pos; /* next unread bit index in rbsp */
    int      err;
} Cu264CabacDec;

static inline uint32_t cabac_dec_read_bit(Cu264CabacDec *d) {
    int byte_idx = d->bit_pos >> 3;
    if (byte_idx >= d->rbsp_len) {
        if (d->bit_pos > d->rbsp_len * 8 + 16) d->err = 1;
        d->bit_pos++;
        return 0;
    }
    uint32_t b = (uint32_t)((d->rbsp[byte_idx] >> (7 - (d->bit_pos & 7))) & 1u);
    d->bit_pos++;
    return b;
}

static inline int cabac_dec_init(
    Cu264CabacDec *d, const uint8_t *rbsp, int rbsp_len, int start_bit_pos
) {
    d->rbsp = rbsp;
    d->rbsp_len = rbsp_len;
    d->bit_pos = start_bit_pos;
    d->err = 0;
    d->range = 0x1FEu;
    d->offset = 0;
    if ((start_bit_pos >> 3) >= rbsp_len) return -1;
    for (int i = 0; i < 9; i++) {
        d->offset = (d->offset << 1) | cabac_dec_read_bit(d);
    }
    if (d->offset >= d->range) {
        d->err = 1;
        return -1;
    }
    return 0;
}

static inline int cabac_dec_bin(Cu264CabacDec *d, uint8_t *state) {
    uint8_t s = *state;
    uint32_t val_mps = (uint32_t)(s & 1u);
    uint32_t p_state = (uint32_t)(s >> 1);
    uint32_t r_lps = g_cabac_range_lps[p_state][(d->range >> 6) & 3u];
    d->range -= r_lps;
    uint32_t bin_val;
    if (d->offset < d->range) {
        bin_val = val_mps;
        p_state = g_cabac_trans_mps[p_state];
    } else {
        bin_val = val_mps ^ 1u;
        d->offset -= d->range;
        d->range = r_lps;
        if (p_state == 0) val_mps ^= 1u;
        p_state = g_cabac_trans_lps[p_state];
    }
    *state = (uint8_t)((p_state << 1) | val_mps);
    while (d->range < 0x100u) {
        d->range <<= 1;
        d->offset = (d->offset << 1) | cabac_dec_read_bit(d);
    }
    return (int)bin_val;
}

static inline int cabac_dec_bypass(Cu264CabacDec *d) {
    d->offset = (d->offset << 1) | cabac_dec_read_bit(d);
    if (d->offset >= d->range) {
        d->offset -= d->range;
        return 1;
    }
    return 0;
}

static inline int cabac_dec_terminate(Cu264CabacDec *d) {
    d->range -= 2u;
    if (d->offset >= d->range) {
        return 1;
    }
    while (d->range < 0x100u) {
        d->range <<= 1;
        d->offset = (d->offset << 1) | cabac_dec_read_bit(d);
    }
    return 0;
}

#endif /* CU264_CABAC_H */
