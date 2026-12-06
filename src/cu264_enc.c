/*
 * cu264 CUDA H.264 Constrained Baseline Encoder v2
 * Supports: 6-tap Half-Pel ME/MC, Intra I_16x16 inside P-frames, ITU-T Deblocking, CBR Rate Control
 * Copyright (C) 2026 cabra-lat
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <unistd.h>
#endif

#include "cu264.h"
#include "cu264_cuda.h"
#include "cu264_tables.h"
#include "cu264_cabac.h"

/* Lightweight BitWriter matching nv_h264_enc.c (64-bit accumulator) */
typedef struct {
    uint8_t *buf;
    int      cap;
    int      len;
    uint64_t acc;
    int      bits_in_acc;
    int      zero_run;
    int      epb_enabled;
} Cu264BitWriter;

static inline void bw_init(Cu264BitWriter *bw, uint8_t *buf, int cap) {
    bw->buf = buf;
    bw->cap = cap;
    bw->len = 0;
    bw->acc = 0;
    bw->bits_in_acc = 0;
    bw->zero_run = 0;
    bw->epb_enabled = 0;
}

static inline void bw_emit_byte(Cu264BitWriter *bw, uint8_t b) {
    if (bw->epb_enabled && bw->zero_run >= 2 && b <= 0x03) {
        if (bw->len < bw->cap) bw->buf[bw->len++] = 0x03;
        bw->zero_run = 0;
    }
    if (bw->len < bw->cap) bw->buf[bw->len++] = b;
    if (bw->epb_enabled) {
        bw->zero_run = (b == 0x00) ? (bw->zero_run + 1) : 0;
    }
}

static inline void bw_flush_bytes(Cu264BitWriter *bw) {
    while (bw->bits_in_acc >= 32 && bw->epb_enabled && bw->zero_run == 0 && bw->len + 4 <= bw->cap) {
        uint32_t w = (uint32_t)(bw->acc >> (bw->bits_in_acc - 32));
        if (((w - 0x01010101u) & ~w & 0x80808080u) != 0) break;
        uint8_t *dst = bw->buf + bw->len;
        dst[0] = (uint8_t)(w >> 24);
        dst[1] = (uint8_t)(w >> 16);
        dst[2] = (uint8_t)(w >> 8);
        dst[3] = (uint8_t)w;
        bw->len += 4;
        bw->bits_in_acc -= 32;
    }
    while (bw->bits_in_acc >= 8) {
        bw->bits_in_acc -= 8;
        uint8_t out_b = (uint8_t)((bw->acc >> bw->bits_in_acc) & 0xFFu);
        bw_emit_byte(bw, out_b);
    }
}

static inline void bw_put_bits(Cu264BitWriter *bw, uint32_t val, int n) {
    if (n <= 0) return;
    if (bw->bits_in_acc + n > 64) bw_flush_bytes(bw);
    if (n == 32) {
        bw->acc = (bw->acc << 32) | (uint64_t)val;
        bw->bits_in_acc += 32;
        bw_flush_bytes(bw);
        return;
    }
    uint64_t mask = (1ULL << n) - 1ULL;
    bw->acc = (bw->acc << n) | ((uint64_t)val & mask);
    bw->bits_in_acc += n;
    if (bw->bits_in_acc >= 32) bw_flush_bytes(bw);
}

static inline void bw_put_ue(Cu264BitWriter *bw, uint32_t v) {
    uint32_t x = v + 1u;
    int bits = 32 - cu264_clz32(x);
    if (bits <= 16) {
        bw_put_bits(bw, x, 2 * bits - 1);
    } else {
        bw_put_bits(bw, 0, bits - 1);
        bw_put_bits(bw, x, bits);
    }
}

static inline void bw_put_se(Cu264BitWriter *bw, int v) {
    uint32_t u = (v <= 0) ? (uint32_t)(-2 * v) : (uint32_t)(2 * v - 1);
    bw_put_ue(bw, u);
}

static inline void bw_start_nal(Cu264BitWriter *bw, uint8_t nal_header) {
    bw->acc = 0;
    bw->bits_in_acc = 0;
    bw->zero_run = 0;
    bw->epb_enabled = 0;
    bw_emit_byte(bw, 0x00);
    bw_emit_byte(bw, 0x00);
    bw_emit_byte(bw, 0x00);
    bw_emit_byte(bw, 0x01);
    bw_emit_byte(bw, nal_header);
    bw->epb_enabled = 1;
}

static inline void bw_rbsp_trailing(Cu264BitWriter *bw) {
    bw_put_bits(bw, 1, 1);
    if (bw->bits_in_acc > 0) {
        int rem = bw->bits_in_acc & 7;
        if (rem > 0) bw_put_bits(bw, 0, 8 - rem);
        bw_flush_bytes(bw);
    }
    bw->epb_enabled = 0;
}

static inline void emit_cavlc_zero_block(Cu264BitWriter *bw, int nC) {
    if (nC < 0) {
        Cu264Vlc v = g_chroma_dc_ct_vlc[0][0];
        bw_put_bits(bw, v.code, v.len);
    } else if (nC < 2) {
        Cu264Vlc v = g_coeff_token_vlc[0][0][0];
        bw_put_bits(bw, v.code, v.len);
    } else if (nC < 4) {
        Cu264Vlc v = g_coeff_token_vlc[1][0][0];
        bw_put_bits(bw, v.code, v.len);
    } else if (nC < 8) {
        Cu264Vlc v = g_coeff_token_vlc[2][0][0];
        bw_put_bits(bw, v.code, v.len);
    } else {
        bw_put_bits(bw, 0x03, 6);
    }
}

static int encode_cavlc_block(
    Cu264BitWriter *bw,
    const int16_t *z,
    int start,
    int max_coeff,
    int nC
) {
    int nz_pos[16], nz_val[16];
    int k = 0;
    const int16_t *zs = z + start;
    for (int i = 0; i < max_coeff; i++) {
        int v = (int)zs[i];
        if (v != 0) {
            nz_pos[k] = i;
            nz_val[k] = v;
            k++;
        }
    }
    int t1 = 0;
    uint32_t t1_signs = 0;
    while (t1 < 3 && t1 < k) {
        int v = nz_val[k - 1 - t1];
        if (v == 1 || v == -1) {
            t1_signs = (t1_signs << 1) | (uint32_t)(v < 0);
            t1++;
        } else {
            break;
        }
    }

    if (nC < 0) {
        Cu264Vlc v = g_chroma_dc_ct_vlc[k][t1];
        bw_put_bits(bw, v.code, v.len);
    } else if (nC < 2) {
        Cu264Vlc v = g_coeff_token_vlc[0][k][t1];
        bw_put_bits(bw, v.code, v.len);
    } else if (nC < 4) {
        Cu264Vlc v = g_coeff_token_vlc[1][k][t1];
        bw_put_bits(bw, v.code, v.len);
    } else if (nC < 8) {
        Cu264Vlc v = g_coeff_token_vlc[2][k][t1];
        bw_put_bits(bw, v.code, v.len);
    } else {
        if (k == 0) bw_put_bits(bw, 0x03, 6);
        else bw_put_bits(bw, (uint32_t)(((k - 1) << 2) | t1), 6);
    }

    if (k == 0) return 0;

    if (t1 > 0) bw_put_bits(bw, t1_signs, t1);

    int suffix_len = (k > 10 && t1 < 3) ? 1 : 0;
    for (int i = t1; i < k; i++) {
        int v = nz_val[k - 1 - i];
        int level_code = (v > 0) ? (2 * v - 2) : (-2 * v - 1);
        if (i == t1 && t1 < 3) level_code -= 2;

        int prefix, suffix, suffix_bits;
        if ((level_code >> suffix_len) < 14) {
            prefix = level_code >> suffix_len;
            suffix = level_code & ((1 << suffix_len) - 1);
            suffix_bits = suffix_len;
        } else if (suffix_len == 0 && level_code < 30) {
            prefix = 14;
            suffix = level_code - 14;
            suffix_bits = 4;
        } else if (suffix_len > 0 && (level_code >> suffix_len) == 14) {
            prefix = 14;
            suffix = level_code - (14 << suffix_len);
            suffix_bits = suffix_len;
        } else {
            int base = (suffix_len == 0) ? 30 : (15 << suffix_len);
            int rem = level_code - base;
            prefix = 15;
            suffix_bits = 12;
            while (rem >= (1 << suffix_bits)) {
                rem -= (1 << suffix_bits);
                prefix++;
                suffix_bits = prefix - 3;
            }
            suffix = rem;
        }

        if (prefix < 15 && prefix + 1 + suffix_bits <= 30) {
            bw_put_bits(bw, (1u << suffix_bits) | (uint32_t)suffix, prefix + 1 + suffix_bits);
        } else {
            if (prefix > 0) bw_put_bits(bw, 0, prefix);
            bw_put_bits(bw, 1, 1);
            if (suffix_bits > 0) bw_put_bits(bw, (uint32_t)suffix, suffix_bits);
        }

        if (suffix_len == 0) suffix_len = 1;
        int av = v < 0 ? -v : v;
        if (av > (3 << (suffix_len - 1)) && suffix_len < 6) suffix_len++;
    }

    int zeros_left = (nz_pos[k - 1] + 1) - k;
    if (k < max_coeff) {
        Cu264Vlc zv = (max_coeff <= 4) ? g_chroma_dc_tz_vlc[k - 1][zeros_left]
                                       : g_total_zeros_vlc[k - 1][zeros_left];
        bw_put_bits(bw, zv.code, zv.len);
    }

    for (int i = k - 1; i >= 1 && zeros_left > 0; i--) {
        int rb = nz_pos[i] - nz_pos[i - 1] - 1;
        int zl_idx = (zeros_left > 7 ? 7 : zeros_left) - 1;
        Cu264Vlc rv = g_run_before_vlc[zl_idx][rb];
        bw_put_bits(bw, rv.code, rv.len);
        zeros_left -= rb;
    }

    return k;
}

static inline int calc_nc(const uint8_t *nz, int stride, int gx, int gy) {
    int has_a = (gx > 0);
    int has_b = (gy > 0);
    if (has_a && has_b) {
        return ((int)nz[gy * stride + gx - 1] + (int)nz[(gy - 1) * stride + gx] + 1) >> 1;
    }
    if (has_a) return (int)nz[gy * stride + gx - 1];
    if (has_b) return (int)nz[(gy - 1) * stride + gx];
    return 0;
}

static inline int16_t median3(int16_t a, int16_t b, int16_t c) {
    if (a > b) { int16_t t = a; a = b; b = t; }
    if (b > c) { b = c; if (a > b) b = a; }
    return b;
}

/* ITU-T H.264 8.4.1.3.1 & 8.4.1.1 handling Inter & Intra neighbors across 8x8 quadrants */
static inline int enc_raster_to_z(int bx4, int by4) {
    return ((by4 & 2) << 2) | ((bx4 & 2) << 1) | ((by4 & 1) << 1) | (bx4 & 1);
}

static void get_mv_neighbor_enc(
    const int16_t (*mvs)[2], const uint8_t *mb_is_intra, int mb_w, int mb_h,
    int mb_x, int mb_y, int bx4, int by4,
    int *out_avail, int8_t *out_ref, int16_t *out_mvx, int16_t *out_mvy
) {
    int n_mb_x = mb_x, n_mb_y = mb_y;
    int n_bx = bx4, n_by = by4;
    if (n_bx < 0) { n_mb_x--; n_bx += 4; }
    else if (n_bx >= 4) { n_mb_x++; n_bx -= 4; }
    if (n_by < 0) { n_mb_y--; n_by += 4; }
    else if (n_by >= 4) { n_mb_y++; n_by -= 4; }
    if (n_mb_x < 0 || n_mb_x >= mb_w || n_mb_y < 0 || n_mb_y >= mb_h) {
        *out_avail = 0; *out_ref = -1; *out_mvx = 0; *out_mvy = 0;
        return;
    }
    int n_mb = n_mb_y * mb_w + n_mb_x;
    *out_avail = 1;
    if (mb_is_intra[n_mb]) {
        *out_ref = -1; *out_mvx = 0; *out_mvy = 0;
    } else {
        int q = ((n_by >> 1) << 1) | (n_bx >> 1);
        *out_ref = 0;
        *out_mvx = mvs[n_mb * 4 + q][0];
        *out_mvy = mvs[n_mb * 4 + q][1];
    }
}

static void predict_mv_enc(
    const int16_t (*mvs)[2], const uint8_t *mb_is_intra, int mb_w, int mb_h,
    int mb_x, int mb_y, int x0, int y0, int pw, int ph,
    int16_t *pmvx, int16_t *pmvy, int16_t *skipx, int16_t *skipy
) {
    int bx4 = x0 >> 2, by4 = y0 >> 2;
    int tr_bx4 = (x0 + pw) >> 2, tr_by4 = by4 - 1;
    int av_a = 0, av_b = 0, av_c = 0;
    int8_t rf_a = -1, rf_b = -1, rf_c = -1;
    int16_t ax = 0, ay = 0, bx = 0, by = 0, cx = 0, cy = 0;
    get_mv_neighbor_enc(mvs, mb_is_intra, mb_w, mb_h, mb_x, mb_y, bx4 - 1, by4, &av_a, &rf_a, &ax, &ay);
    get_mv_neighbor_enc(mvs, mb_is_intra, mb_w, mb_h, mb_x, mb_y, bx4, by4 - 1, &av_b, &rf_b, &bx, &by);

    int c_possible = 1;
    if (tr_by4 >= 0) {
        if (tr_bx4 >= 4 || enc_raster_to_z(tr_bx4, tr_by4) > enc_raster_to_z(bx4, by4)) c_possible = 0;
    }
    if (c_possible) get_mv_neighbor_enc(mvs, mb_is_intra, mb_w, mb_h, mb_x, mb_y, tr_bx4, tr_by4, &av_c, &rf_c, &cx, &cy);
    if (!av_c) get_mv_neighbor_enc(mvs, mb_is_intra, mb_w, mb_h, mb_x, mb_y, bx4 - 1, by4 - 1, &av_c, &rf_c, &cx, &cy);

    int used_dir = 0;
    if (pw == 16 && ph == 8) {
        if (y0 == 0 && av_b && rf_b == 0) { *pmvx = bx; *pmvy = by; used_dir = 1; }
        else if (y0 == 8 && av_a && rf_a == 0) { *pmvx = ax; *pmvy = ay; used_dir = 1; }
    } else if (pw == 8 && ph == 16) {
        if (x0 == 0 && av_a && rf_a == 0) { *pmvx = ax; *pmvy = ay; used_dir = 1; }
        else if (x0 == 8 && av_c && rf_c == 0) { *pmvx = cx; *pmvy = cy; used_dir = 1; }
    }

    if (!used_dir) {
        if (av_a && !av_b && !av_c) {
            *pmvx = ax; *pmvy = ay;
        } else if (!av_a && !av_b && !av_c) {
            *pmvx = 0; *pmvy = 0;
        } else {
            int m_cnt = (av_a && rf_a == 0) + (av_b && rf_b == 0) + (av_c && rf_c == 0);
            if (m_cnt == 1) {
                if (av_a && rf_a == 0) { *pmvx = ax; *pmvy = ay; }
                else if (av_b && rf_b == 0) { *pmvx = bx; *pmvy = by; }
                else { *pmvx = cx; *pmvy = cy; }
            } else {
                *pmvx = median3(ax, bx, cx);
                *pmvy = median3(ay, by, cy);
            }
        }
    }

    if (skipx && skipy) {
        if (!av_a || !av_b || (rf_a == 0 && ax == 0 && ay == 0) || (rf_b == 0 && bx == 0 && by == 0)) {
            *skipx = 0; *skipy = 0;
        } else {
            *skipx = *pmvx; *skipy = *pmvy;
        }
    }
}

typedef struct {
    int orig_w, orig_h;
    int width, height, fps, bitrate_kbps, gop_size;
    int enable_deblock, enable_halfpel, enable_p_intra;
    int preset, profile;
    int me_flags, enable_aq;
    int mb_w, mb_h, num_mbs;
    int frame_idx;
    int frames_since_idr;
    int idr_pic_id;
    int cur_qp;
    uint32_t aq_pivot;
    double rc_total_bytes;
    double rc_wanted_bytes;
    double rc_cplx_sum;
    double rc_wanted_sum;
    double rc_p_qp_sum;
    double rc_p_norm;

    CUdevice   cu_dev;
    CUcontext  cu_ctx;
    int        cu_is_primary;
    CUmodule   cu_mod;
    CUstream   stream;
    CUstream   d2h_stream;
    CUevent    ev_enc_done;
    CUevent    ev_ext_in;
    CUfunction fn_me;
    CUfunction fn_pframe;
    CUfunction fn_iframe;
    CUfunction fn_iframe_persist;
    CUfunction fn_iframe_i16_persist;
    CUfunction fn_pintra;
    CUfunction fn_pintra_persist;
    CUfunction fn_aq_resolve;
    CUfunction fn_deblock;
    CUfunction fn_deblock_persist;
    CUfunction fn_stage_yuv;
    CUfunction fn_stage_rgb;
    CUfunction fn_pad_nv12;

    int        persist_grid_iframe;
    int        persist_grid_iframe_i16;
    int        persist_grid_pintra;
    int        persist_grid_deblock;
    int        rec_buf_idx;
    int        graphs_ready;
    CUgraphExec iframe_graph[2][2]; /* [rec_buf_idx][only_marked_intra] */
    CUgraphExec deblock_graph[2];   /* [rec_buf_idx] */

    CUdeviceptr d_src_y, d_src_uv;
    CUdeviceptr d_ref_y, d_ref_u, d_ref_v;
    CUdeviceptr d_rec_y, d_rec_u, d_rec_v;
    CUdeviceptr d_meta;
    CUdeviceptr d_prev_meta;
    CUdeviceptr d_eff_qp;
    CUdeviceptr d_nz_blocks;
    CUdeviceptr d_scalar;
    CUdeviceptr d_wave_state;

    uint8_t *h_src_y;
    uint8_t *h_src_uv;
    Cu264EncMbMeta *h_meta;
    int16_t *h_nz_blocks;
    uint32_t h_scalar[6];

    uint8_t *out_buf;
    int      out_cap;
    uint8_t *nz_y, *nz_u, *nz_v;
    int16_t (*mvs)[2];
    uint8_t *mb_is_intra;
    uint8_t *i4_top;

    /* CABAC Main/High-profile host state arrays (NULL unless Main/High profile) */
    uint8_t  *cabac_mb_skip;
    uint8_t  *cabac_mb_kind;
    uint8_t  *cabac_chroma_mode;
    uint16_t *cabac_cbp;
    uint8_t (*cabac_mvd)[2];
    uint8_t  *cabac_t8x8;

    /* Zero-copy graphics/external memory staging state */
    CUdeviceptr d_stage_tmp;
    size_t      stage_tmp_cap;
    struct {
        int      used;
        int      kind;     /* 0=GL image, 1=GL buffer, 2=D3D11 resource */
        uint32_t id;
        int      target;
        void    *ptr;
        CUgraphicsResource res;
    } gfx_cache[64];
    int gfx_cache_next;
    struct {
        int               used;
        uint64_t          handle_val;
        int               is_nt;
        CUexternalMemory  ext_mem;
        CUmipmappedArray  mipmap;
        CUarray           arr_y;
        CUarray           arr_uv;
    } d3d_ext_cache[32];
    int d3d_ext_next;
} Cu264EncCtx;

static uint8_t select_h264_level_idc(int mb_w, int mb_h, int fps, int bitrate_kbps) {
    static const struct {
        uint8_t level_idc;
        int max_mbps;
        int max_fs;
        int max_br_kbps;
    } levels[] = {
        {10,    1485,    99,     64},
        {11,    3000,   396,    192},
        {12,    6000,   396,    384},
        {13,   11880,   396,    768},
        {20,   11880,   396,   2000},
        {21,   19800,   792,   4000},
        {22,   20250,  1620,   4000},
        {30,   40500,  1620,  10000},
        {31,  108000,  3600,  14000},
        {32,  216000,  5120,  20000},
        {40,  245760,  8192,  20000},
        {41,  245760,  8192,  50000},
        {42,  522240,  8704,  50000},
        {50,  589824, 22080, 135000},
        {51,  983040, 36864, 240000},
        {52, 2073600, 36864, 240000},
    };
    int64_t fs = (int64_t)mb_w * (int64_t)mb_h;
    int64_t mbps = fs * (int64_t)(fps > 0 ? fps : 30);
    for (int i = 0; i < (int)(sizeof(levels) / sizeof(levels[0])); i++) {
        if (fs <= levels[i].max_fs && mbps <= levels[i].max_mbps && bitrate_kbps <= levels[i].max_br_kbps) {
            return levels[i].level_idc;
        }
    }
    return 52;
}

static void write_sps_pps(Cu264BitWriter *bw, Cu264EncCtx *c) {
    int is_main  = (c->profile == CU264_PROFILE_MAIN);
    int is_high  = (c->profile == CU264_PROFILE_HIGH);
    int is_cabac = is_main || is_high;
    bw_start_nal(bw, 0x67);
    bw_put_bits(bw, is_high ? 100u : (is_main ? 77u : 66u), 8); // 100=High, 77=Main, 66=Constrained Baseline
    bw_put_bits(bw, (is_main || is_high) ? 0u : 1u, 1);         // constraint_set0_flag
    bw_put_bits(bw, is_high ? 0u : 1u, 1);                      // constraint_set1_flag
    bw_put_bits(bw, 0, 2);                                      // constraint_set2..3_flag
    bw_put_bits(bw, is_high ? 1u : 0u, 1);                      // constraint_set4_flag (Constrained High)
    bw_put_bits(bw, is_high ? 1u : 0u, 1);                      // constraint_set5_flag (B=0)
    bw_put_bits(bw, 0, 2);
    bw_put_bits(bw, select_h264_level_idc(c->mb_w, c->mb_h, c->fps, c->bitrate_kbps), 8);
    bw_put_ue(bw, 0);                // sps_id
    if (is_high) {
        bw_put_ue(bw, 1);            // chroma_format_idc = 1 (4:2:0)
        bw_put_ue(bw, 0);            // bit_depth_luma_minus8 = 0
        bw_put_ue(bw, 0);            // bit_depth_chroma_minus8 = 0
        bw_put_bits(bw, 0, 1);       // qpprime_y_zero_transform_bypass_flag
        bw_put_bits(bw, 0, 1);       // seq_scaling_matrix_present_flag
    }
    bw_put_ue(bw, 4);                // log2_max_frame_num_minus4 = 4 (8 bits)
    bw_put_ue(bw, 2);                // pic_order_cnt_type = 2
    bw_put_ue(bw, 1);                // max_num_ref_frames = 1
    bw_put_bits(bw, 0, 1);           // gaps_in_frame_num_value_allowed_flag
    bw_put_ue(bw, (uint32_t)(c->mb_w - 1));
    bw_put_ue(bw, (uint32_t)(c->mb_h - 1));
    bw_put_bits(bw, 1, 1);           // frame_mbs_only_flag
    bw_put_bits(bw, 1, 1);           // direct_8x8_inference_flag

    int crop_r = (c->width - c->orig_w) >> 1;
    int crop_b = (c->height - c->orig_h) >> 1;
    if (crop_r > 0 || crop_b > 0) {
        bw_put_bits(bw, 1, 1);
        bw_put_ue(bw, 0);
        bw_put_ue(bw, (uint32_t)crop_r);
        bw_put_ue(bw, 0);
        bw_put_ue(bw, (uint32_t)crop_b);
    } else {
        bw_put_bits(bw, 0, 1);
    }

    bw_put_bits(bw, 1, 1);           // vui_parameters_present_flag
    bw_put_bits(bw, 1, 1);           // aspect_ratio_info_present_flag
    bw_put_bits(bw, 1, 8);           // 1:1 SAR
    bw_put_bits(bw, 0, 1);
    bw_put_bits(bw, 0, 1);
    bw_put_bits(bw, 0, 1);
    bw_put_bits(bw, 1, 1);           // timing_info_present_flag
    bw_put_bits(bw, 1, 32);
    bw_put_bits(bw, (uint32_t)(c->fps * 2), 32);
    bw_put_bits(bw, 1, 1);           // fixed_frame_rate_flag
    bw_put_bits(bw, 0, 1);
    bw_put_bits(bw, 0, 1);
    bw_put_bits(bw, 0, 1);
    bw_put_bits(bw, 1, 1);           // bitstream_restriction_flag
    bw_put_bits(bw, 1, 1);
    bw_put_ue(bw, 0);
    bw_put_ue(bw, 0);
    bw_put_ue(bw, 11);
    bw_put_ue(bw, 11);
    bw_put_ue(bw, 0);
    bw_put_ue(bw, 1);
    bw_rbsp_trailing(bw);

    bw_start_nal(bw, 0x68);
    bw_put_ue(bw, 0);
    bw_put_ue(bw, 0);
    bw_put_bits(bw, is_cabac ? 1u : 0u, 1);          // 0=CAVLC, 1=CABAC
    bw_put_bits(bw, 0, 1);
    bw_put_ue(bw, 0);
    bw_put_ue(bw, 0);
    bw_put_ue(bw, 0);
    bw_put_bits(bw, 0, 1);
    bw_put_bits(bw, 0, 2);
    bw_put_se(bw, 0);
    bw_put_se(bw, 0);
    bw_put_se(bw, 0);
    bw_put_bits(bw, 1, 1);           // deblocking_filter_control_present_flag = 1
    bw_put_bits(bw, 0, 1);           // constrained_intra_pred_flag = 0
    bw_put_bits(bw, 0, 1);           // redundant_pic_cnt_present_flag = 0
    if (is_high) {
        bw_put_bits(bw, 1, 1);       // transform_8x8_mode_flag = 1
        bw_put_bits(bw, 0, 1);       // pic_scaling_matrix_present_flag = 0
        bw_put_se(bw, 0);            // second_chroma_qp_index_offset = 0
    }
    bw_rbsp_trailing(bw);
}

static inline void write_mb_qp_delta(Cu264BitWriter *bw, int mb_qp, int *prev_qp) {
    int dqp = mb_qp - *prev_qp;
    if (dqp < -26) dqp += 52;
    else if (dqp > 25) dqp -= 52;
    bw_put_se(bw, dqp);
    *prev_qp = mb_qp;
}

static void write_chroma_residual(
    Cu264BitWriter *bw, Cu264EncCtx *c, const Cu264EncMbMeta *m,
    int mb_x, int mb_y, const int16_t *pblk
) {
    int sc_stride = c->mb_w * 2;
    uint32_t mask = m->block_mask;

    if (m->cbp_chroma >= 1) {
        if (mask & (1u << 25)) { encode_cavlc_block(bw, pblk, 0, 4, -1); pblk += 16; }
        else emit_cavlc_zero_block(bw, -1);
        if (mask & (1u << 26)) { encode_cavlc_block(bw, pblk, 0, 4, -1); pblk += 16; }
        else emit_cavlc_zero_block(bw, -1);
    }

    if (m->cbp_chroma == 2) {
        uint8_t *nz_planes[2] = { c->nz_u, c->nz_v };
        for (int pl = 0; pl < 2; pl++) {
            uint8_t *nz = nz_planes[pl];
            int mask_base = 16 + pl * 4;
            for (int b = 0; b < 4; b++) {
                int gx = mb_x * 2 + (b & 1), gy = mb_y * 2 + (b >> 1);
                int nc = calc_nc(nz, sc_stride, gx, gy);
                int tc = 0;
                if (mask & (1u << (mask_base + b))) { tc = encode_cavlc_block(bw, pblk, 1, 15, nc); pblk += 16; }
                else emit_cavlc_zero_block(bw, nc);
                nz[gy * sc_stride + gx] = (uint8_t)tc;
            }
        }
    }
}

static void write_4x4_cbp_residual(
    Cu264BitWriter *bw, Cu264EncCtx *c, const Cu264EncMbMeta *m, int mb_x, int mb_y
) {
    int sy_stride = c->mb_w * 4;
    const int16_t *pblk = &c->h_nz_blocks[m->coeff_offset * 16u];
    uint32_t mask = m->block_mask;

    for (int q = 0; q < 4; q++) {
        if (!((m->cbp_luma >> q) & 1)) continue;
        for (int sb = 0; sb < 4; sb++) {
            int b = q * 4 + sb;
            int bx4 = ((b & 1) | ((b & 4) >> 1));
            int by4 = (((b & 2) >> 1) | ((b & 8) >> 2));
            int gx = mb_x * 4 + bx4, gy = mb_y * 4 + by4;
            int nc = calc_nc(c->nz_y, sy_stride, gx, gy);
            int tc = 0;
            if (mask & (1u << b)) {
                tc = encode_cavlc_block(bw, pblk, 0, 16, nc);
                pblk += 16;
            } else {
                emit_cavlc_zero_block(bw, nc);
            }
            c->nz_y[gy * sy_stride + gx] = (uint8_t)tc;
        }
    }

    write_chroma_residual(bw, c, m, mb_x, mb_y, pblk);
}

static void write_i4_mb_residual(
    Cu264BitWriter *bw, Cu264EncCtx *c, const Cu264EncMbMeta *m, int mb_x, int mb_y,
    uint8_t left_i4[4], uint8_t top_i4[4], int mb_type_val, int *prev_qp
) {
    static const int8_t z_left[16] = { -1, 0, -1, 2, 1, 4, 3, 6, -1, 8, -1, 10, 9, 12, 11, 14 };
    static const int8_t z_top[16]  = { -1, -1, 0, 1, -1, -1, 4, 5, 2, 3, 8, 9, 6, 7, 12, 13 };
    bw_put_ue(bw, (uint32_t)mb_type_val);
    const uint8_t *modes = m->i4_modes;
    for (int b = 0; b < 16; b++) {
        int bx4 = ((b & 1) | ((b & 4) >> 1));
        int by4 = (((b & 2) >> 1) | ((b & 8) >> 2));
        int mode_a = (z_left[b] >= 0) ? (int)modes[z_left[b]] : (mb_x > 0 ? (int)left_i4[by4] : -1);
        int mode_b = (z_top[b] >= 0)  ? (int)modes[z_top[b]]  : (mb_y > 0 ? (int)top_i4[bx4]  : -1);
        int mpm = (mode_a < 0 || mode_b < 0) ? 2 : ((mode_a < mode_b) ? mode_a : mode_b);
        int mode = (int)modes[b];
        if (mode == mpm) {
            bw_put_bits(bw, 1, 1);
        } else {
            int rem = (mode < mpm) ? mode : (mode - 1);
            bw_put_bits(bw, (uint32_t)rem, 4);
        }
    }
    left_i4[0] = modes[5];  left_i4[1] = modes[7];  left_i4[2] = modes[13]; left_i4[3] = modes[15];
    top_i4[0]  = modes[10]; top_i4[1]  = modes[11]; top_i4[2]  = modes[14]; top_i4[3]  = modes[15];

    bw_put_ue(bw, (uint32_t)m->chroma_mode);
    int cbp = ((int)m->cbp_chroma << 4) | (int)m->cbp_luma;
    bw_put_ue(bw, (uint32_t)g_cbp_intra_code[cbp]);
    if (cbp == 0) return;

    write_mb_qp_delta(bw, (int)m->qp, prev_qp);
    write_4x4_cbp_residual(bw, c, m, mb_x, mb_y);
}

static void write_i16_mb_residual(
    Cu264BitWriter *bw, Cu264EncCtx *c, const Cu264EncMbMeta *m, int mb_x, int mb_y, int mb_type_val, int *prev_qp
) {
    int sy_stride = c->mb_w * 4;

    bw_put_ue(bw, (uint32_t)mb_type_val);
    bw_put_ue(bw, (uint32_t)m->chroma_mode);
    write_mb_qp_delta(bw, (int)m->qp, prev_qp);

    const int16_t *pblk = &c->h_nz_blocks[m->coeff_offset * 16u];
    uint32_t mask = m->block_mask;

    int nc_dc = calc_nc(c->nz_y, sy_stride, mb_x * 4, mb_y * 4);
    if (mask & (1u << 24)) {
        encode_cavlc_block(bw, pblk, 0, 16, nc_dc);
        pblk += 16;
    } else {
        emit_cavlc_zero_block(bw, nc_dc);
    }

    if (m->cbp_luma) {
        for (int b = 0; b < 16; b++) {
            int bx4 = ((b & 1) | ((b & 4) >> 1));
            int by4 = (((b & 2) >> 1) | ((b & 8) >> 2));
            int gx = mb_x * 4 + bx4, gy = mb_y * 4 + by4;
            int nc = calc_nc(c->nz_y, sy_stride, gx, gy);
            int tc = 0;
            if (mask & (1u << b)) {
                tc = encode_cavlc_block(bw, pblk, 1, 15, nc);
                pblk += 16;
            } else {
                emit_cavlc_zero_block(bw, nc);
            }
            c->nz_y[gy * sy_stride + gx] = (uint8_t)tc;
        }
    }

    write_chroma_residual(bw, c, m, mb_x, mb_y, pblk);
}

static void write_deblock_slice_hdr(Cu264BitWriter *bw, int enable_deblock) {
    if (enable_deblock) {
        bw_put_ue(bw, 0);
        bw_put_se(bw, 0);
        bw_put_se(bw, 0);
    } else {
        bw_put_ue(bw, 1);
    }
}

static void pack_iframe(Cu264BitWriter *bw, Cu264EncCtx *c, int qp) {
    bw_start_nal(bw, 0x65);
    bw_put_ue(bw, 0);
    bw_put_ue(bw, 7);
    bw_put_ue(bw, 0);
    bw_put_bits(bw, 0, 8);
    bw_put_ue(bw, (uint32_t)(c->idr_pic_id & 0xFFFF));
    bw_put_bits(bw, 0, 1);
    bw_put_bits(bw, 0, 1);
    bw_put_se(bw, qp - 26);
    write_deblock_slice_hdr(bw, c->enable_deblock);

    memset(c->nz_y, 0, (size_t)c->mb_w * c->mb_h * 16);
    memset(c->nz_u, 0, (size_t)c->mb_w * c->mb_h * 4);
    memset(c->nz_v, 0, (size_t)c->mb_w * c->mb_h * 4);
    memset(c->mvs, 0, (size_t)c->num_mbs * 4u * sizeof(int16_t) * 2);
    memset(c->mb_is_intra, 1, (size_t)c->num_mbs);
    memset(c->i4_top, 2, (size_t)c->mb_w * 4u);

    int prev_qp = qp;
    for (int mb_y = 0; mb_y < c->mb_h; mb_y++) {
        uint8_t left_i4[4] = {2, 2, 2, 2};
        for (int mb_x = 0; mb_x < c->mb_w; mb_x++) {
            const Cu264EncMbMeta *m = &c->h_meta[mb_y * c->mb_w + mb_x];
            uint8_t *top_i4 = &c->i4_top[mb_x * 4];
            if (m->is_intra == 2) {
                write_i4_mb_residual(bw, c, m, mb_x, mb_y, left_i4, top_i4, 0, &prev_qp);
            } else {
                memset(left_i4, 2, 4);
                memset(top_i4, 2, 4);
                int enc_mb_type = 1 + (int)m->mb_mode + 4 * (int)m->cbp_chroma + (m->cbp_luma ? 12 : 0);
                write_i16_mb_residual(bw, c, m, mb_x, mb_y, enc_mb_type, &prev_qp);
            }
        }
    }
    bw_rbsp_trailing(bw);
}

static void pack_pframe(Cu264BitWriter *bw, Cu264EncCtx *c, int qp, int frame_num, double *out_skip_pct) {
    bw_start_nal(bw, 0x41);
    bw_put_ue(bw, 0);
    bw_put_ue(bw, 5);
    bw_put_ue(bw, 0);
    bw_put_bits(bw, (uint32_t)(frame_num & 0xFF), 8);
    bw_put_bits(bw, 0, 1);
    bw_put_bits(bw, 0, 1);
    bw_put_bits(bw, 0, 1);
    bw_put_se(bw, qp - 26);
    write_deblock_slice_hdr(bw, c->enable_deblock);

    memset(c->nz_y, 0, (size_t)c->mb_w * c->mb_h * 16);
    memset(c->nz_u, 0, (size_t)c->mb_w * c->mb_h * 4);
    memset(c->nz_v, 0, (size_t)c->mb_w * c->mb_h * 4);
    memset(c->i4_top, 2, (size_t)c->mb_w * 4u);

    int skip_run = 0;
    int skipped_cnt = 0;
    int prev_qp = qp;

    for (int mb_y = 0; mb_y < c->mb_h; mb_y++) {
        uint8_t left_i4[4] = {2, 2, 2, 2};
        for (int mb_x = 0; mb_x < c->mb_w; mb_x++) {
            int mb_idx = mb_y * c->mb_w + mb_x;
            const Cu264EncMbMeta *m = &c->h_meta[mb_idx];
            uint8_t *top_i4 = &c->i4_top[mb_x * 4];

            if (m->is_intra) {
                bw_put_ue(bw, (uint32_t)skip_run);
                skip_run = 0;
                if (m->is_intra == 2) {
                    write_i4_mb_residual(bw, c, m, mb_x, mb_y, left_i4, top_i4, 5, &prev_qp);
                } else {
                    memset(left_i4, 2, 4);
                    memset(top_i4, 2, 4);
                    // In P-slice, I_16x16 starts at mb_type = 6 (i.e. 5 + I_slice_mb_type)
                    int p_i16_type = 5 + 1 + (int)m->mb_mode + 4 * (int)m->cbp_chroma + (m->cbp_luma ? 12 : 0);
                    write_i16_mb_residual(bw, c, m, mb_x, mb_y, p_i16_type, &prev_qp);
                }
                c->mb_is_intra[mb_idx] = 1;
                for (int q = 0; q < 4; q++) {
                    c->mvs[mb_idx * 4 + q][0] = 0;
                    c->mvs[mb_idx * 4 + q][1] = 0;
                }
                continue;
            }
            memset(left_i4, 2, 4);
            memset(top_i4, 2, 4);

            int16_t pmvx, pmvy, skipx, skipy;
            predict_mv_enc(c->mvs, c->mb_is_intra, c->mb_w, c->mb_h, mb_x, mb_y, 0, 0, 16, 16, &pmvx, &pmvy, &skipx, &skipy);

            if (m->mb_mode == 0 && m->cbp_luma == 0 && m->cbp_chroma == 0 && m->mvx == skipx && m->mvy == skipy) {
                skip_run++;
                skipped_cnt++;
                c->mb_is_intra[mb_idx] = 0;
                for (int q = 0; q < 4; q++) {
                    c->mvs[mb_idx * 4 + q][0] = skipx;
                    c->mvs[mb_idx * 4 + q][1] = skipy;
                }
                continue;
            }

            bw_put_ue(bw, (uint32_t)skip_run);
            skip_run = 0;
            c->mb_is_intra[mb_idx] = 0;

            if (m->mb_mode == 1) { // P_L0_L0_16x8
                bw_put_ue(bw, 1);
                predict_mv_enc(c->mvs, c->mb_is_intra, c->mb_w, c->mb_h, mb_x, mb_y, 0, 0, 16, 8, &pmvx, &pmvy, NULL, NULL);
                bw_put_se(bw, (int)m->mvx - (int)pmvx);
                bw_put_se(bw, (int)m->mvy - (int)pmvy);
                c->mvs[mb_idx * 4 + 0][0] = c->mvs[mb_idx * 4 + 1][0] = m->mvx;
                c->mvs[mb_idx * 4 + 0][1] = c->mvs[mb_idx * 4 + 1][1] = m->mvy;
                predict_mv_enc(c->mvs, c->mb_is_intra, c->mb_w, c->mb_h, mb_x, mb_y, 0, 8, 16, 8, &pmvx, &pmvy, NULL, NULL);
                bw_put_se(bw, (int)m->mv1x - (int)pmvx);
                bw_put_se(bw, (int)m->mv1y - (int)pmvy);
                c->mvs[mb_idx * 4 + 2][0] = c->mvs[mb_idx * 4 + 3][0] = m->mv1x;
                c->mvs[mb_idx * 4 + 2][1] = c->mvs[mb_idx * 4 + 3][1] = m->mv1y;
            } else if (m->mb_mode == 2) { // P_L0_L0_8x16
                bw_put_ue(bw, 2);
                predict_mv_enc(c->mvs, c->mb_is_intra, c->mb_w, c->mb_h, mb_x, mb_y, 0, 0, 8, 16, &pmvx, &pmvy, NULL, NULL);
                bw_put_se(bw, (int)m->mvx - (int)pmvx);
                bw_put_se(bw, (int)m->mvy - (int)pmvy);
                c->mvs[mb_idx * 4 + 0][0] = c->mvs[mb_idx * 4 + 2][0] = m->mvx;
                c->mvs[mb_idx * 4 + 0][1] = c->mvs[mb_idx * 4 + 2][1] = m->mvy;
                predict_mv_enc(c->mvs, c->mb_is_intra, c->mb_w, c->mb_h, mb_x, mb_y, 8, 0, 8, 16, &pmvx, &pmvy, NULL, NULL);
                bw_put_se(bw, (int)m->mv1x - (int)pmvx);
                bw_put_se(bw, (int)m->mv1y - (int)pmvy);
                c->mvs[mb_idx * 4 + 1][0] = c->mvs[mb_idx * 4 + 3][0] = m->mv1x;
                c->mvs[mb_idx * 4 + 1][1] = c->mvs[mb_idx * 4 + 3][1] = m->mv1y;
            } else {
                bw_put_ue(bw, 0); // P_L0_16x16
                bw_put_se(bw, (int)m->mvx - (int)pmvx);
                bw_put_se(bw, (int)m->mvy - (int)pmvy);
                for (int q = 0; q < 4; q++) {
                    c->mvs[mb_idx * 4 + q][0] = m->mvx;
                    c->mvs[mb_idx * 4 + q][1] = m->mvy;
                }
            }

            int cbp = ((int)m->cbp_chroma << 4) | (int)m->cbp_luma;
            bw_put_ue(bw, (uint32_t)g_cbp_inter_code[cbp]);
            if (cbp == 0) continue;

            write_mb_qp_delta(bw, (int)m->qp, &prev_qp);
            write_4x4_cbp_residual(bw, c, m, mb_x, mb_y);
        }
    }

    if (skip_run > 0) bw_put_ue(bw, (uint32_t)skip_run);
    bw_rbsp_trailing(bw);
    if (out_skip_pct) *out_skip_pct = 100.0 * (double)skipped_cnt / (double)c->num_mbs;
}

/* ────────────────────── Main Profile (CABAC) Encoder ────────────────────── */

static inline int cabac_cbf_ctx_grid(
    const uint8_t *nz, int stride, int gx, int gy, int cur_is_intra
) {
    int av_a = (gx > 0);
    int av_b = (gy > 0);
    int nz_a = av_a ? (int)nz[gy * stride + gx - 1] : 0;
    int nz_b = av_b ? (int)nz[(gy - 1) * stride + gx] : 0;
    int ta = av_a ? (nz_a > 0) : (cur_is_intra ? 1 : 0);
    int tb = av_b ? (nz_b > 0) : (cur_is_intra ? 1 : 0);
    return ta + 2 * tb;
}

static void cabac_enc_abs_levels(
    Cu264CabacEnc *cab, uint8_t *state,
    const int16_t *zs, int last_nz, int abs_base, int is_cdc
) {
    int node_ctx = 0;
    for (int i = last_nz; i >= 0; i--) {
        int v = (int)zs[i];
        if (v == 0) continue;
        int av = (v < 0) ? -v : v;
        int gt1 = (av > 1) ? 1 : 0;
        cabac_enc_bin(cab, &state[abs_base + g_cabac_abs_eq1_ctx[node_ctx]], gt1);
        if (gt1) {
            int gt1_ctx = abs_base + g_cabac_abs_gt1_ctx[is_cdc][node_ctx];
            int u_ones = (av < 15) ? (av - 2) : 13;
            for (int u = 0; u < u_ones; u++) cabac_enc_bin(cab, &state[gt1_ctx], 1);
            if (av < 15) {
                cabac_enc_bin(cab, &state[gt1_ctx], 0);
            } else {
                int rem = av - 15;
                int k = 0;
                while (rem >= (1 << k)) {
                    cabac_enc_bypass(cab, 1);
                    rem -= (1 << k);
                    k++;
                }
                cabac_enc_bypass(cab, 0);
                while (k-- > 0) cabac_enc_bypass(cab, (rem >> k) & 1);
            }
            node_ctx = g_cabac_abs_next[1][node_ctx];
        } else {
            node_ctx = g_cabac_abs_next[0][node_ctx];
        }
        cabac_enc_bypass(cab, (v < 0) ? 1 : 0);
    }
}

static int cabac_enc_residual_block(
    Cu264CabacEnc *cab, uint8_t *state,
    const int16_t *z, int start, int max_coeff,
    int cat, int cbf_ctx, uint8_t *out_nz
) {
    int nz_cnt = 0;
    int last_nz = -1;
    const int16_t *zs = z + start;
    for (int i = 0; i < max_coeff; i++) {
        if (zs[i] != 0) {
            nz_cnt++;
            last_nz = i;
        }
    }
    int cbf = (nz_cnt > 0) ? 1 : 0;
    cabac_enc_bin(cab, &state[g_cabac_cbf_base[cat] + cbf_ctx], cbf);
    if (out_nz) *out_nz = (uint8_t)nz_cnt;
    if (!cbf) return 0;

    int sig_base = g_cabac_sig_base[cat];
    int last_base = g_cabac_last_base[cat];
    for (int i = 0; i < last_nz; i++) {
        int sig = (zs[i] != 0) ? 1 : 0;
        cabac_enc_bin(cab, &state[sig_base + i], sig);
        if (sig) cabac_enc_bin(cab, &state[last_base + i], 0);
    }
    if (last_nz < max_coeff - 1) {
        cabac_enc_bin(cab, &state[sig_base + last_nz], 1);
        cabac_enc_bin(cab, &state[last_base + last_nz], 1);
    }

    cabac_enc_abs_levels(cab, state, zs, last_nz, g_cabac_abs_base[cat],
                         (cat == CU264_CABAC_CAT_CHROMA_DC) ? 1 : 0);
    return 1;
}

static void cabac_enc_residual_block_8x8(
    Cu264CabacEnc *cab, uint8_t *state, const int16_t blk64[64]
) {
    int last_nz = -1;
    for (int i = 0; i < 64; i++) {
        if (blk64[i] != 0) last_nz = i;
    }
    if (last_nz < 0) last_nz = 0;
    for (int i = 0; i < last_nz; i++) {
        int sig = (blk64[i] != 0) ? 1 : 0;
        cabac_enc_bin(cab, &state[402 + g_cabac_sig8_ctx[i]], sig);
        if (sig) cabac_enc_bin(cab, &state[417 + g_cabac_last8_ctx[i]], 0);
    }
    if (last_nz < 63) {
        cabac_enc_bin(cab, &state[402 + g_cabac_sig8_ctx[last_nz]], 1);
        cabac_enc_bin(cab, &state[417 + g_cabac_last8_ctx[last_nz]], 1);
    }
    cabac_enc_abs_levels(cab, state, blk64, last_nz, 426, 0);
}

static void cabac_enc_qp_delta(
    Cu264CabacEnc *cab, uint8_t state[276], int mb_qp, int *prev_qp, int *prev_dqp
) {
    int dqp = mb_qp - *prev_qp;
    if (dqp < -26) dqp += 52;
    else if (dqp > 25) dqp -= 52;
    *prev_qp = mb_qp;

    int val = (dqp == 0) ? 0 : ((dqp > 0) ? (2 * dqp - 1) : (-2 * dqp));
    int ctx0 = (*prev_dqp != 0) ? 1 : 0;
    *prev_dqp = dqp;
    if (val == 0) {
        cabac_enc_bin(cab, &state[60 + ctx0], 0);
        return;
    }
    cabac_enc_bin(cab, &state[60 + ctx0], 1);
    for (int k = 1; k < val; k++) {
        cabac_enc_bin(cab, &state[60 + ((k == 1) ? 2 : 3)], 1);
    }
    cabac_enc_bin(cab, &state[60 + ((val == 1) ? 2 : 3)], 0);
}

static void cabac_enc_cbp(
    Cu264CabacEnc *cab, uint8_t state[276], const Cu264EncCtx *c,
    int mb_x, int mb_y, int cbp_luma, int cbp_chroma, int cur_is_intra
) {
    int mb_idx = mb_y * c->mb_w + mb_x;
    uint16_t def_cbp = cur_is_intra ? 0x1CFu : 0x00Fu;
    uint16_t left_cbp = (mb_x > 0) ? c->cabac_cbp[mb_idx - 1] : def_cbp;
    uint16_t top_cbp = (mb_y > 0) ? c->cabac_cbp[mb_idx - c->mb_w] : def_cbp;

    int cur_l = 0;
    int ctx = (!(left_cbp & 0x02u)) + 2 * (!(top_cbp & 0x04u));
    int b0 = (cbp_luma >> 0) & 1;
    cabac_enc_bin(cab, &state[73 + ctx], b0); cur_l |= b0;

    ctx = (!(cur_l & 0x01)) + 2 * (!(top_cbp & 0x08u));
    int b1 = (cbp_luma >> 1) & 1;
    cabac_enc_bin(cab, &state[73 + ctx], b1); cur_l |= (b1 << 1);

    ctx = (!(left_cbp & 0x08u)) + 2 * (!(cur_l & 0x01));
    int b2 = (cbp_luma >> 2) & 1;
    cabac_enc_bin(cab, &state[73 + ctx], b2); cur_l |= (b2 << 2);

    ctx = (!(cur_l & 0x04)) + 2 * (!(cur_l & 0x02));
    int b3 = (cbp_luma >> 3) & 1;
    cabac_enc_bin(cab, &state[73 + ctx], b3);

    int la = (left_cbp >> 4) & 3;
    int tb = (top_cbp >> 4) & 3;
    ctx = (la > 0) + 2 * (tb > 0);
    if (cbp_chroma == 0) {
        cabac_enc_bin(cab, &state[77 + ctx], 0);
    } else {
        cabac_enc_bin(cab, &state[77 + ctx], 1);
        ctx = 4 + (la == 2) + 2 * (tb == 2);
        cabac_enc_bin(cab, &state[77 + ctx], (cbp_chroma == 2) ? 1 : 0);
    }
}

static void cabac_enc_chroma_residual(
    Cu264CabacEnc *cab, uint8_t state[276], Cu264EncCtx *c,
    const Cu264EncMbMeta *m, int mb_x, int mb_y, const int16_t *pblk,
    int cur_is_intra, uint16_t *inout_cbp
) {
    static const int16_t zero_blk[16] = {0};
    int mb_idx = mb_y * c->mb_w + mb_x;
    int sc_stride = c->mb_w * 2;
    uint32_t mask = m->block_mask;
    uint16_t def_cbp = cur_is_intra ? 0x1CFu : 0x00Fu;
    uint16_t left_cbp = (mb_x > 0) ? c->cabac_cbp[mb_idx - 1] : def_cbp;
    uint16_t top_cbp = (mb_y > 0) ? c->cabac_cbp[mb_idx - c->mb_w] : def_cbp;

    if (m->cbp_chroma >= 1) {
        for (int ci = 0; ci < 2; ci++) {
            int cbf_ctx = (((int)left_cbp >> (6 + ci)) & 1) + 2 * (((int)top_cbp >> (6 + ci)) & 1);
            const int16_t *blk = (mask & (1u << (25 + ci))) ? pblk : zero_blk;
            uint8_t dummy_nz = 0;
            int used = cabac_enc_residual_block(
                cab, state, blk, 0, 4, CU264_CABAC_CAT_CHROMA_DC, cbf_ctx, &dummy_nz
            );
            if (used) {
                *inout_cbp |= (uint16_t)(1u << (6 + ci));
                pblk += 16;
            }
        }
    }

    if (m->cbp_chroma == 2) {
        uint8_t *nz_planes[2] = { c->nz_u, c->nz_v };
        for (int pl = 0; pl < 2; pl++) {
            uint8_t *nz = nz_planes[pl];
            int mask_base = 16 + pl * 4;
            for (int b = 0; b < 4; b++) {
                int gx = mb_x * 2 + (b & 1), gy = mb_y * 2 + (b >> 1);
                int cbf_ctx = cabac_cbf_ctx_grid(nz, sc_stride, gx, gy, cur_is_intra);
                const int16_t *blk = (mask & (1u << (mask_base + b))) ? pblk : zero_blk;
                uint8_t nz_cnt = 0;
                if (cabac_enc_residual_block(
                        cab, state, blk, 1, 15, CU264_CABAC_CAT_CHROMA_AC, cbf_ctx, &nz_cnt)) {
                    pblk += 16;
                }
                nz[gy * sc_stride + gx] = nz_cnt;
            }
        }
    }
}

static void cabac_enc_4x4_cbp_residual(
    Cu264CabacEnc *cab, uint8_t state[276], Cu264EncCtx *c,
    const Cu264EncMbMeta *m, int mb_x, int mb_y, int cur_is_intra, uint16_t *inout_cbp
) {
    static const int16_t zero_blk[16] = {0};
    int sy_stride = c->mb_w * 4;
    const int16_t *pblk = &c->h_nz_blocks[m->coeff_offset * 16u];
    uint32_t mask = m->block_mask;

    for (int q = 0; q < 4; q++) {
        if (!((m->cbp_luma >> q) & 1)) continue;
        for (int sb = 0; sb < 4; sb++) {
            int b = q * 4 + sb;
            int bx4 = ((b & 1) | ((b & 4) >> 1));
            int by4 = (((b & 2) >> 1) | ((b & 8) >> 2));
            int gx = mb_x * 4 + bx4, gy = mb_y * 4 + by4;
            int cbf_ctx = cabac_cbf_ctx_grid(c->nz_y, sy_stride, gx, gy, cur_is_intra);
            const int16_t *blk = (mask & (1u << b)) ? pblk : zero_blk;
            uint8_t nz_cnt = 0;
            if (cabac_enc_residual_block(
                    cab, state, blk, 0, 16, CU264_CABAC_CAT_LUMA_4X4, cbf_ctx, &nz_cnt)) {
                pblk += 16;
            }
            c->nz_y[gy * sy_stride + gx] = nz_cnt;
        }
    }

    cabac_enc_chroma_residual(cab, state, c, m, mb_x, mb_y, pblk, cur_is_intra, inout_cbp);
}

static void cabac_enc_8x8_cbp_residual(
    Cu264CabacEnc *cab, uint8_t *state, Cu264EncCtx *c,
    const Cu264EncMbMeta *m, int mb_x, int mb_y, int cur_is_intra, uint16_t *inout_cbp
) {
    int sy_stride = c->mb_w * 4;
    const int16_t *pblk = &c->h_nz_blocks[m->coeff_offset * 16u];

    for (int q = 0; q < 4; q++) {
        int qx = q & 1, qy = q >> 1;
        int coded = ((m->cbp_luma >> q) & 1) != 0;
        if (coded) {
            cabac_enc_residual_block_8x8(cab, state, pblk);
            pblk += 64;
        }
        uint8_t val = coded ? 1u : 0u;
        for (int sy = 0; sy < 2; sy++) {
            for (int sx = 0; sx < 2; sx++) {
                c->nz_y[(mb_y * 4 + qy * 2 + sy) * sy_stride + (mb_x * 4 + qx * 2 + sx)] = val;
            }
        }
    }

    cabac_enc_chroma_residual(cab, state, c, m, mb_x, mb_y, pblk, cur_is_intra, inout_cbp);
}

static inline void cabac_enc_t8x8_flag(
    Cu264CabacEnc *cab, uint8_t *state, const Cu264EncCtx *c, int mb_x, int mb_y, int flag
) {
    int mb_idx = mb_y * c->mb_w + mb_x;
    int ctx = 0;
    if (mb_x > 0 && c->cabac_t8x8[mb_idx - 1]) ctx++;
    if (mb_y > 0 && c->cabac_t8x8[mb_idx - c->mb_w]) ctx++;
    cabac_enc_bin(cab, &state[399 + ctx], flag ? 1 : 0);
}

static void cabac_enc_intra_chroma_mode(
    Cu264CabacEnc *cab, uint8_t state[276], const Cu264EncCtx *c,
    int mb_x, int mb_y, int chroma_mode
) {
    int mb_idx = mb_y * c->mb_w + mb_x;
    int ctx = 0;
    if (mb_x > 0 && c->cabac_mb_kind[mb_idx - 1] != 0 && c->cabac_chroma_mode[mb_idx - 1] != 0) ctx++;
    if (mb_y > 0 && c->cabac_mb_kind[mb_idx - c->mb_w] != 0 && c->cabac_chroma_mode[mb_idx - c->mb_w] != 0) ctx++;

    if (chroma_mode == 0) {
        cabac_enc_bin(cab, &state[64 + ctx], 0);
        return;
    }
    cabac_enc_bin(cab, &state[64 + ctx], 1);
    if (chroma_mode == 1) {
        cabac_enc_bin(cab, &state[67], 0);
    } else {
        cabac_enc_bin(cab, &state[67], 1);
        cabac_enc_bin(cab, &state[67], (chroma_mode == 3) ? 1 : 0);
    }
}

static void cabac_enc_i4_mb(
    Cu264CabacEnc *cab, uint8_t state[276], Cu264EncCtx *c,
    const Cu264EncMbMeta *m, int mb_x, int mb_y,
    uint8_t left_i4[4], uint8_t top_i4[4], int is_i_slice,
    int *prev_qp, int *prev_dqp
) {
    static const int8_t z_left[16] = { -1, 0, -1, 2, 1, 4, 3, 6, -1, 8, -1, 10, 9, 12, 11, 14 };
    static const int8_t z_top[16]  = { -1, -1, 0, 1, -1, -1, 4, 5, 2, 3, 8, 9, 6, 7, 12, 13 };
    int mb_idx = mb_y * c->mb_w + mb_x;

    if (is_i_slice) {
        int ctx = 0;
        if (mb_x > 0 && (c->cabac_mb_kind[mb_idx - 1] == 1 || c->cabac_mb_kind[mb_idx - 1] == 3)) ctx++;
        if (mb_y > 0 && (c->cabac_mb_kind[mb_idx - c->mb_w] == 1 || c->cabac_mb_kind[mb_idx - c->mb_w] == 3)) ctx++;
        cabac_enc_bin(cab, &state[3 + ctx], 0);
    } else {
        cabac_enc_bin(cab, &state[14], 1); /* Intra prefix in P-slice */
        cabac_enc_bin(cab, &state[17], 0); /* I_NxN */
    }

    int t8 = (c->profile == CU264_PROFILE_HIGH && m->transform_8x8) ? 1 : 0;
    if (c->profile == CU264_PROFILE_HIGH) {
        cabac_enc_t8x8_flag(cab, state, c, mb_x, mb_y, t8);
    }

    const uint8_t *modes = m->i4_modes;
    int blk_step = t8 ? 4 : 1;
    for (int b = 0; b < 16; b += blk_step) {
        int bx4 = ((b & 1) | ((b & 4) >> 1));
        int by4 = (((b & 2) >> 1) | ((b & 8) >> 2));
        int mode_a = (z_left[b] >= 0) ? (int)modes[z_left[b]] : (mb_x > 0 ? (int)left_i4[by4] : -1);
        int mode_b = (z_top[b] >= 0)  ? (int)modes[z_top[b]]  : (mb_y > 0 ? (int)top_i4[bx4]  : -1);
        int mpm = (mode_a < 0 || mode_b < 0) ? 2 : ((mode_a < mode_b) ? mode_a : mode_b);
        int mode = (int)modes[b];
        if (mode == mpm) {
            cabac_enc_bin(cab, &state[68], 1);
        } else {
            int rem = (mode < mpm) ? mode : (mode - 1);
            cabac_enc_bin(cab, &state[68], 0);
            cabac_enc_bin(cab, &state[69], rem & 1);
            cabac_enc_bin(cab, &state[69], (rem >> 1) & 1);
            cabac_enc_bin(cab, &state[69], (rem >> 2) & 1);
        }
    }
    left_i4[0] = modes[5];  left_i4[1] = modes[7];  left_i4[2] = modes[13]; left_i4[3] = modes[15];
    top_i4[0]  = modes[10]; top_i4[1]  = modes[11]; top_i4[2]  = modes[14]; top_i4[3]  = modes[15];

    cabac_enc_intra_chroma_mode(cab, state, c, mb_x, mb_y, (int)m->chroma_mode);
    cabac_enc_cbp(cab, state, c, mb_x, mb_y, (int)m->cbp_luma, (int)m->cbp_chroma, 1);

    uint16_t cab_cbp = (uint16_t)(((int)m->cbp_chroma << 4) | (int)m->cbp_luma);
    if ((cab_cbp & 0x3Fu) == 0) {
        *prev_dqp = 0;
    } else {
        cabac_enc_qp_delta(cab, state, (int)m->qp, prev_qp, prev_dqp);
        if (t8) cabac_enc_8x8_cbp_residual(cab, state, c, m, mb_x, mb_y, 1, &cab_cbp);
        else    cabac_enc_4x4_cbp_residual(cab, state, c, m, mb_x, mb_y, 1, &cab_cbp);
    }
    c->cabac_mb_kind[mb_idx] = 2;
    c->cabac_chroma_mode[mb_idx] = m->chroma_mode;
    c->cabac_cbp[mb_idx] = cab_cbp;
    c->cabac_t8x8[mb_idx] = (uint8_t)t8;
}

static void cabac_enc_i16_mb(
    Cu264CabacEnc *cab, uint8_t state[276], Cu264EncCtx *c,
    const Cu264EncMbMeta *m, int mb_x, int mb_y, int is_i_slice,
    int *prev_qp, int *prev_dqp
) {
    static const int16_t zero_blk[16] = {0};
    int mb_idx = mb_y * c->mb_w + mb_x;
    int sy_stride = c->mb_w * 4;

    if (is_i_slice) {
        int ctx = 0;
        if (mb_x > 0 && (c->cabac_mb_kind[mb_idx - 1] == 1 || c->cabac_mb_kind[mb_idx - 1] == 3)) ctx++;
        if (mb_y > 0 && (c->cabac_mb_kind[mb_idx - c->mb_w] == 1 || c->cabac_mb_kind[mb_idx - c->mb_w] == 3)) ctx++;
        cabac_enc_bin(cab, &state[3 + ctx], 1);
        cabac_enc_terminate(cab, 0);
        cabac_enc_bin(cab, &state[6], m->cbp_luma ? 1 : 0);
        cabac_enc_bin(cab, &state[7], m->cbp_chroma > 0 ? 1 : 0);
        if (m->cbp_chroma > 0) cabac_enc_bin(cab, &state[8], (m->cbp_chroma == 2) ? 1 : 0);
        cabac_enc_bin(cab, &state[9], (m->mb_mode >> 1) & 1);
        cabac_enc_bin(cab, &state[10], m->mb_mode & 1);
    } else {
        cabac_enc_bin(cab, &state[14], 1); /* Intra prefix in P-slice */
        cabac_enc_bin(cab, &state[17], 1); /* I_16x16 / I_PCM */
        cabac_enc_terminate(cab, 0);
        cabac_enc_bin(cab, &state[18], m->cbp_luma ? 1 : 0);
        cabac_enc_bin(cab, &state[19], m->cbp_chroma > 0 ? 1 : 0);
        if (m->cbp_chroma > 0) cabac_enc_bin(cab, &state[19], (m->cbp_chroma == 2) ? 1 : 0);
        cabac_enc_bin(cab, &state[20], (m->mb_mode >> 1) & 1);
        cabac_enc_bin(cab, &state[20], m->mb_mode & 1);
    }

    cabac_enc_intra_chroma_mode(cab, state, c, mb_x, mb_y, (int)m->chroma_mode);
    cabac_enc_qp_delta(cab, state, (int)m->qp, prev_qp, prev_dqp);

    const int16_t *pblk = &c->h_nz_blocks[m->coeff_offset * 16u];
    uint32_t mask = m->block_mask;
    uint16_t cab_cbp = (uint16_t)(((int)m->cbp_chroma << 4) | (m->cbp_luma ? 15 : 0));

    int la_dc = (mb_x > 0) ? ((c->cabac_cbp[mb_idx - 1] >> 8) & 1) : 1;
    int tb_dc = (mb_y > 0) ? ((c->cabac_cbp[mb_idx - c->mb_w] >> 8) & 1) : 1;
    uint8_t dummy_dc_nz = 0;
    const int16_t *dc_blk = (mask & (1u << 24)) ? pblk : zero_blk;
    if (cabac_enc_residual_block(
            cab, state, dc_blk, 0, 16, CU264_CABAC_CAT_I16_DC, la_dc + 2 * tb_dc, &dummy_dc_nz)) {
        cab_cbp |= 0x100u;
        pblk += 16;
    }

    if (m->cbp_luma) {
        for (int b = 0; b < 16; b++) {
            int bx4 = ((b & 1) | ((b & 4) >> 1));
            int by4 = (((b & 2) >> 1) | ((b & 8) >> 2));
            int gx = mb_x * 4 + bx4, gy = mb_y * 4 + by4;
            int cbf_ctx = cabac_cbf_ctx_grid(c->nz_y, sy_stride, gx, gy, 1);
            const int16_t *ac_blk = (mask & (1u << b)) ? pblk : zero_blk;
            uint8_t nz_cnt = 0;
            if (cabac_enc_residual_block(
                    cab, state, ac_blk, 1, 15, CU264_CABAC_CAT_I16_AC, cbf_ctx, &nz_cnt)) {
                pblk += 16;
            }
            c->nz_y[gy * sy_stride + gx] = nz_cnt;
        }
    }

    cabac_enc_chroma_residual(cab, state, c, m, mb_x, mb_y, pblk, 1, &cab_cbp);
    c->cabac_mb_kind[mb_idx] = 1;
    c->cabac_chroma_mode[mb_idx] = m->chroma_mode;
    c->cabac_cbp[mb_idx] = cab_cbp;
    c->cabac_t8x8[mb_idx] = 0;
}

static uint8_t cabac_enc_mvd_comp(
    Cu264CabacEnc *cab, uint8_t state[276], int ctxbase, int amvd, int d
) {
    int ad = (d < 0) ? -d : d;
    int ctx0 = (amvd >= 3) + (amvd > 32);
    if (ad == 0) {
        cabac_enc_bin(cab, &state[ctxbase + ctx0], 0);
        return 0;
    }
    cabac_enc_bin(cab, &state[ctxbase + ctx0], 1);
    int bctx = ctxbase + 3;
    int cap_u = (ad < 9) ? ad : 9;
    for (int k = 1; k < cap_u; k++) {
        cabac_enc_bin(cab, &state[bctx], 1);
        if (k < 4) bctx++;
    }
    if (ad < 9) {
        cabac_enc_bin(cab, &state[bctx], 0);
    } else {
        int rem = ad - 9;
        int k = 3;
        while (rem >= (1 << k)) {
            cabac_enc_bypass(cab, 1);
            rem -= (1 << k);
            k++;
        }
        cabac_enc_bypass(cab, 0);
        while (k-- > 0) cabac_enc_bypass(cab, (rem >> k) & 1);
    }
    cabac_enc_bypass(cab, (d < 0) ? 1 : 0);
    return (uint8_t)(ad < 70 ? ad : 70);
}

static void cabac_enc_mvd_part(
    Cu264CabacEnc *cab, uint8_t state[276], Cu264EncCtx *c,
    int mb_x, int mb_y, int bx4, int by4, int bw4, int bh4, int dx, int dy
) {
    int stride4 = c->mb_w * 4;
    int gx = mb_x * 4 + bx4, gy = mb_y * 4 + by4;
    int amvd_x = ((gx > 0) ? (int)c->cabac_mvd[gy * stride4 + gx - 1][0] : 0) +
                 ((gy > 0) ? (int)c->cabac_mvd[(gy - 1) * stride4 + gx][0] : 0);
    int amvd_y = ((gx > 0) ? (int)c->cabac_mvd[gy * stride4 + gx - 1][1] : 0) +
                 ((gy > 0) ? (int)c->cabac_mvd[(gy - 1) * stride4 + gx][1] : 0);
    uint8_t cx = cabac_enc_mvd_comp(cab, state, 40, amvd_x, dx);
    uint8_t cy = cabac_enc_mvd_comp(cab, state, 47, amvd_y, dy);
    for (int py = 0; py < bh4; py++) {
        for (int px = 0; px < bw4; px++) {
            int idx = (gy + py) * stride4 + (gx + px);
            c->cabac_mvd[idx][0] = cx;
            c->cabac_mvd[idx][1] = cy;
        }
    }
}

static void pack_iframe_cabac(Cu264BitWriter *bw, Cu264EncCtx *c, int qp) {
    bw_start_nal(bw, 0x65);
    int nal_payload_start = bw->len;
    bw_put_ue(bw, 0);
    bw_put_ue(bw, 7);
    bw_put_ue(bw, 0);
    bw_put_bits(bw, 0, 8);
    bw_put_ue(bw, (uint32_t)(c->idr_pic_id & 0xFFFF));
    bw_put_bits(bw, 0, 1);
    bw_put_bits(bw, 0, 1);
    bw_put_se(bw, qp - 26);
    write_deblock_slice_hdr(bw, c->enable_deblock);
    while ((bw->bits_in_acc & 7) != 0) bw_put_bits(bw, 1, 1);
    bw_flush_bytes(bw);

    Cu264CabacEnc cab;
    cabac_enc_init(&cab, bw->buf, bw->cap, bw->len, bw->zero_run);
    uint8_t state[436];
    memset(state, 0, sizeof(state));
    if (c->profile == CU264_PROFILE_HIGH) cu264_cabac_init_states_hp(state, 1, 0, qp);
    else cu264_cabac_init_states(state, 1, 0, qp);

    memset(c->nz_y, 0, (size_t)c->mb_w * c->mb_h * 16);
    memset(c->nz_u, 0, (size_t)c->mb_w * c->mb_h * 4);
    memset(c->nz_v, 0, (size_t)c->mb_w * c->mb_h * 4);
    memset(c->mvs, 0, (size_t)c->num_mbs * 4u * sizeof(int16_t) * 2);
    memset(c->mb_is_intra, 1, (size_t)c->num_mbs);
    memset(c->i4_top, 2, (size_t)c->mb_w * 4u);
    memset(c->cabac_mb_skip, 0, (size_t)c->num_mbs);
    memset(c->cabac_mb_kind, 0, (size_t)c->num_mbs);
    memset(c->cabac_chroma_mode, 0, (size_t)c->num_mbs);
    memset(c->cabac_cbp, 0, (size_t)c->num_mbs * sizeof(uint16_t));
    memset(c->cabac_mvd, 0, (size_t)c->num_mbs * 16u * 2u);
    memset(c->cabac_t8x8, 0, (size_t)c->num_mbs);

    int prev_qp = qp, prev_dqp = 0;
    for (int mb_y = 0; mb_y < c->mb_h; mb_y++) {
        uint8_t left_i4[4] = {2, 2, 2, 2};
        for (int mb_x = 0; mb_x < c->mb_w; mb_x++) {
            int mb_idx = mb_y * c->mb_w + mb_x;
            const Cu264EncMbMeta *m = &c->h_meta[mb_idx];
            uint8_t *top_i4 = &c->i4_top[mb_x * 4];
            if (m->is_intra == 2) {
                cabac_enc_i4_mb(&cab, state, c, m, mb_x, mb_y, left_i4, top_i4, 1, &prev_qp, &prev_dqp);
            } else {
                memset(left_i4, 2, 4);
                memset(top_i4, 2, 4);
                cabac_enc_i16_mb(&cab, state, c, m, mb_x, mb_y, 1, &prev_qp, &prev_dqp);
            }
            cabac_enc_terminate(&cab, (mb_idx == c->num_mbs - 1) ? 1 : 0);
        }
    }
    cabac_enc_stuff_words(&cab, nal_payload_start - 1, c->num_mbs);
    bw->len = cab.len;
    bw->epb_enabled = 0;
}

static void pack_pframe_cabac(Cu264BitWriter *bw, Cu264EncCtx *c, int qp, int frame_num, double *out_skip_pct) {
    bw_start_nal(bw, 0x41);
    int nal_payload_start = bw->len;
    bw_put_ue(bw, 0);
    bw_put_ue(bw, 5);
    bw_put_ue(bw, 0);
    bw_put_bits(bw, (uint32_t)(frame_num & 0xFF), 8);
    bw_put_bits(bw, 0, 1);
    bw_put_bits(bw, 0, 1);
    bw_put_bits(bw, 0, 1);
    bw_put_ue(bw, 0); /* cabac_init_idc = 0 */
    bw_put_se(bw, qp - 26);
    write_deblock_slice_hdr(bw, c->enable_deblock);
    while ((bw->bits_in_acc & 7) != 0) bw_put_bits(bw, 1, 1);
    bw_flush_bytes(bw);

    Cu264CabacEnc cab;
    cabac_enc_init(&cab, bw->buf, bw->cap, bw->len, bw->zero_run);
    uint8_t state[436];
    memset(state, 0, sizeof(state));
    if (c->profile == CU264_PROFILE_HIGH) cu264_cabac_init_states_hp(state, 0, 0, qp);
    else cu264_cabac_init_states(state, 0, 0, qp);

    memset(c->nz_y, 0, (size_t)c->mb_w * c->mb_h * 16);
    memset(c->nz_u, 0, (size_t)c->mb_w * c->mb_h * 4);
    memset(c->nz_v, 0, (size_t)c->mb_w * c->mb_h * 4);
    memset(c->i4_top, 2, (size_t)c->mb_w * 4u);
    memset(c->cabac_mb_skip, 0, (size_t)c->num_mbs);
    memset(c->cabac_mb_kind, 0, (size_t)c->num_mbs);
    memset(c->cabac_chroma_mode, 0, (size_t)c->num_mbs);
    memset(c->cabac_cbp, 0, (size_t)c->num_mbs * sizeof(uint16_t));
    memset(c->cabac_mvd, 0, (size_t)c->num_mbs * 16u * 2u);
    memset(c->cabac_t8x8, 0, (size_t)c->num_mbs);

    int skipped_cnt = 0;
    int prev_qp = qp, prev_dqp = 0;
    int stride4 = c->mb_w * 4;

    for (int mb_y = 0; mb_y < c->mb_h; mb_y++) {
        uint8_t left_i4[4] = {2, 2, 2, 2};
        for (int mb_x = 0; mb_x < c->mb_w; mb_x++) {
            int mb_idx = mb_y * c->mb_w + mb_x;
            const Cu264EncMbMeta *m = &c->h_meta[mb_idx];
            uint8_t *top_i4 = &c->i4_top[mb_x * 4];
            int skip_ctx = ((mb_x > 0 && !c->cabac_mb_skip[mb_idx - 1]) ? 1 : 0) +
                           ((mb_y > 0 && !c->cabac_mb_skip[mb_idx - c->mb_w]) ? 1 : 0);

            if (m->is_intra) {
                cabac_enc_bin(&cab, &state[11 + skip_ctx], 0);
                if (m->is_intra == 2) {
                    cabac_enc_i4_mb(&cab, state, c, m, mb_x, mb_y, left_i4, top_i4, 0, &prev_qp, &prev_dqp);
                } else {
                    memset(left_i4, 2, 4);
                    memset(top_i4, 2, 4);
                    cabac_enc_i16_mb(&cab, state, c, m, mb_x, mb_y, 0, &prev_qp, &prev_dqp);
                }
                c->mb_is_intra[mb_idx] = 1;
                for (int q = 0; q < 4; q++) {
                    c->mvs[mb_idx * 4 + q][0] = 0;
                    c->mvs[mb_idx * 4 + q][1] = 0;
                }
                cabac_enc_terminate(&cab, (mb_idx == c->num_mbs - 1) ? 1 : 0);
                continue;
            }
            memset(left_i4, 2, 4);
            memset(top_i4, 2, 4);

            int16_t pmvx, pmvy, skipx, skipy;
            predict_mv_enc(c->mvs, c->mb_is_intra, c->mb_w, c->mb_h, mb_x, mb_y, 0, 0, 16, 16, &pmvx, &pmvy, &skipx, &skipy);

            if (m->mb_mode == 0 && m->cbp_luma == 0 && m->cbp_chroma == 0 && m->mvx == skipx && m->mvy == skipy) {
                cabac_enc_bin(&cab, &state[11 + skip_ctx], 1);
                c->cabac_mb_skip[mb_idx] = 1;
                c->mb_is_intra[mb_idx] = 0;
                prev_dqp = 0;
                skipped_cnt++;
                for (int q = 0; q < 4; q++) {
                    c->mvs[mb_idx * 4 + q][0] = skipx;
                    c->mvs[mb_idx * 4 + q][1] = skipy;
                }
                for (int py = 0; py < 4; py++) {
                    int row_off = (mb_y * 4 + py) * stride4 + mb_x * 4;
                    memset(&c->cabac_mvd[row_off][0], 0, 4u * 2u);
                }
                cabac_enc_terminate(&cab, (mb_idx == c->num_mbs - 1) ? 1 : 0);
                continue;
            }

            cabac_enc_bin(&cab, &state[11 + skip_ctx], 0);
            c->mb_is_intra[mb_idx] = 0;
            cabac_enc_bin(&cab, &state[14], 0); /* P-type */

            if (m->mb_mode == 1) { /* P_L0_L0_16x8 */
                cabac_enc_bin(&cab, &state[15], 1);
                cabac_enc_bin(&cab, &state[17], 1);
                predict_mv_enc(c->mvs, c->mb_is_intra, c->mb_w, c->mb_h, mb_x, mb_y, 0, 0, 16, 8, &pmvx, &pmvy, NULL, NULL);
                cabac_enc_mvd_part(&cab, state, c, mb_x, mb_y, 0, 0, 4, 2, (int)m->mvx - (int)pmvx, (int)m->mvy - (int)pmvy);
                c->mvs[mb_idx * 4 + 0][0] = c->mvs[mb_idx * 4 + 1][0] = m->mvx;
                c->mvs[mb_idx * 4 + 0][1] = c->mvs[mb_idx * 4 + 1][1] = m->mvy;
                predict_mv_enc(c->mvs, c->mb_is_intra, c->mb_w, c->mb_h, mb_x, mb_y, 0, 8, 16, 8, &pmvx, &pmvy, NULL, NULL);
                cabac_enc_mvd_part(&cab, state, c, mb_x, mb_y, 0, 2, 4, 2, (int)m->mv1x - (int)pmvx, (int)m->mv1y - (int)pmvy);
                c->mvs[mb_idx * 4 + 2][0] = c->mvs[mb_idx * 4 + 3][0] = m->mv1x;
                c->mvs[mb_idx * 4 + 2][1] = c->mvs[mb_idx * 4 + 3][1] = m->mv1y;
            } else if (m->mb_mode == 2) { /* P_L0_L0_8x16 */
                cabac_enc_bin(&cab, &state[15], 1);
                cabac_enc_bin(&cab, &state[17], 0);
                predict_mv_enc(c->mvs, c->mb_is_intra, c->mb_w, c->mb_h, mb_x, mb_y, 0, 0, 8, 16, &pmvx, &pmvy, NULL, NULL);
                cabac_enc_mvd_part(&cab, state, c, mb_x, mb_y, 0, 0, 2, 4, (int)m->mvx - (int)pmvx, (int)m->mvy - (int)pmvy);
                c->mvs[mb_idx * 4 + 0][0] = c->mvs[mb_idx * 4 + 2][0] = m->mvx;
                c->mvs[mb_idx * 4 + 0][1] = c->mvs[mb_idx * 4 + 2][1] = m->mvy;
                predict_mv_enc(c->mvs, c->mb_is_intra, c->mb_w, c->mb_h, mb_x, mb_y, 8, 0, 8, 16, &pmvx, &pmvy, NULL, NULL);
                cabac_enc_mvd_part(&cab, state, c, mb_x, mb_y, 2, 0, 2, 4, (int)m->mv1x - (int)pmvx, (int)m->mv1y - (int)pmvy);
                c->mvs[mb_idx * 4 + 1][0] = c->mvs[mb_idx * 4 + 3][0] = m->mv1x;
                c->mvs[mb_idx * 4 + 1][1] = c->mvs[mb_idx * 4 + 3][1] = m->mv1y;
            } else { /* P_L0_16x16 */
                cabac_enc_bin(&cab, &state[15], 0);
                cabac_enc_bin(&cab, &state[16], 0);
                cabac_enc_mvd_part(&cab, state, c, mb_x, mb_y, 0, 0, 4, 4, (int)m->mvx - (int)pmvx, (int)m->mvy - (int)pmvy);
                for (int q = 0; q < 4; q++) {
                    c->mvs[mb_idx * 4 + q][0] = m->mvx;
                    c->mvs[mb_idx * 4 + q][1] = m->mvy;
                }
            }

            cabac_enc_cbp(&cab, state, c, mb_x, mb_y, (int)m->cbp_luma, (int)m->cbp_chroma, 0);
            uint16_t cab_cbp = (uint16_t)(((int)m->cbp_chroma << 4) | (int)m->cbp_luma);
            int t8 = (c->profile == CU264_PROFILE_HIGH && m->cbp_luma != 0 && m->transform_8x8) ? 1 : 0;
            if (c->profile == CU264_PROFILE_HIGH && m->cbp_luma != 0) {
                cabac_enc_t8x8_flag(&cab, state, c, mb_x, mb_y, t8);
            }
            c->cabac_t8x8[mb_idx] = (uint8_t)t8;
            if ((cab_cbp & 0x3Fu) == 0) {
                prev_dqp = 0;
            } else {
                cabac_enc_qp_delta(&cab, state, (int)m->qp, &prev_qp, &prev_dqp);
                if (t8) cabac_enc_8x8_cbp_residual(&cab, state, c, m, mb_x, mb_y, 0, &cab_cbp);
                else    cabac_enc_4x4_cbp_residual(&cab, state, c, m, mb_x, mb_y, 0, &cab_cbp);
            }
            c->cabac_cbp[mb_idx] = cab_cbp;
            cabac_enc_terminate(&cab, (mb_idx == c->num_mbs - 1) ? 1 : 0);
        }
    }

    cabac_enc_stuff_words(&cab, nal_payload_start - 1, c->num_mbs);
    bw->len = cab.len;
    bw->epb_enabled = 0;
    if (out_skip_pct) *out_skip_pct = 100.0 * (double)skipped_cnt / (double)c->num_mbs;
}

static void launch_iframe_wavefront_raw(
    Cu264EncCtx *c, CUstream strm,
    CUdeviceptr src_y, CUdeviceptr src_uv,
    CUdeviceptr rec_y, CUdeviceptr rec_u, CUdeviceptr rec_v,
    CUdeviceptr meta_ptr, CUdeviceptr d_qp, int only_marked_intra
) {
    int w = c->width, h = c->height, mb_w = c->mb_w, mb_h = c->mb_h;
    if (only_marked_intra && c->persist_grid_pintra > 0 && c->d_wave_state) {
        int k = c->persist_grid_pintra;
        cu264_reset_wave_state(c->d_wave_state, k, mb_h, strm);
        void *args[14] = {
            &src_y, &src_uv,
            &rec_y, &rec_u, &rec_v,
            &meta_ptr, &c->d_nz_blocks, &c->d_scalar,
            &w, &h, &mb_w, &mb_h, &d_qp, &c->d_wave_state
        };
        g_cu264_cu.cuLaunchKernel(c->fn_pintra_persist, (unsigned)k, 1, 1, 32, 1, 1, 0, strm, args, NULL);
        return;
    }
    if (!only_marked_intra && c->d_wave_state) {
        int use_i16 = (c->preset == CU264_PRESET_ULTRAFAST && c->persist_grid_iframe_i16 > 0);
        int k = use_i16 ? c->persist_grid_iframe_i16 : c->persist_grid_iframe;
        CUfunction fn = use_i16 ? c->fn_iframe_i16_persist : c->fn_iframe_persist;
        if (k > 0 && fn) {
            cu264_reset_wave_state(c->d_wave_state, k, mb_h, strm);
            void *args[14] = {
                &src_y, &src_uv,
                &rec_y, &rec_u, &rec_v,
                &meta_ptr, &c->d_nz_blocks, &c->d_scalar,
                &w, &h, &mb_w, &mb_h, &d_qp, &c->d_wave_state
            };
            g_cu264_cu.cuLaunchKernel(fn, (unsigned)k, 1, 1, 32, 1, 1, 0, strm, args, NULL);
            return;
        }
    }
    if (only_marked_intra && c->profile != CU264_PROFILE_HIGH) {
        int max_diag = mb_w + mb_h - 2;
        for (int diag = 0; diag <= max_diag; diag++) {
            int max_y = (diag < mb_h) ? diag : (mb_h - 1);
            int min_y = (diag < mb_w) ? 0 : (diag - (mb_w - 1));
            int cnt = max_y - min_y + 1;
            if (cnt <= 0) continue;
            void *args[14] = {
                &src_y, &src_uv,
                &rec_y, &rec_u, &rec_v,
                &meta_ptr, &c->d_nz_blocks, &c->d_scalar,
                &w, &h, &mb_w, &mb_h, &diag, &d_qp
            };
            g_cu264_cu.cuLaunchKernel(c->fn_pintra, (unsigned)cnt, 1, 1, 32, 1, 1, 0, strm, args, NULL);
        }
    } else {
        CUfunction fn_skew = only_marked_intra ? c->fn_pintra : c->fn_iframe;
        int max_step = (mb_w - 1) + 2 * (mb_h - 1);
        for (int step = 0; step <= max_step; step++) {
            int y_min = step - (mb_w - 1);
            int min_my = (y_min > 0) ? ((y_min + 1) >> 1) : 0;
            int max_my = (step >> 1);
            if (max_my >= mb_h) max_my = mb_h - 1;
            int cnt = max_my - min_my + 1;
            if (cnt <= 0) continue;
            void *args[14] = {
                &src_y, &src_uv,
                &rec_y, &rec_u, &rec_v,
                &meta_ptr, &c->d_nz_blocks, &c->d_scalar,
                &w, &h, &mb_w, &mb_h, &step, &d_qp
            };
            g_cu264_cu.cuLaunchKernel(fn_skew, (unsigned)cnt, 1, 1, 32, 1, 1, 0, strm, args, NULL);
        }
    }
}

static void launch_enc_deblock_raw(
    Cu264EncCtx *c, CUstream strm,
    CUdeviceptr rec_y, CUdeviceptr rec_u, CUdeviceptr rec_v,
    CUdeviceptr meta_ptr, CUdeviceptr d_qp
) {
    int num_mbs = c->num_mbs;
    void *aq_args[4] = { &meta_ptr, &c->d_eff_qp, &num_mbs, &d_qp };
    g_cu264_cu.cuLaunchKernel(c->fn_aq_resolve, 1, 1, 1, 1024, 1, 1, 0, strm, aq_args, NULL);

    int w = c->width, mb_w = c->mb_w, mb_h = c->mb_h;
    if (c->persist_grid_deblock > 0 && c->d_wave_state) {
        int k = c->persist_grid_deblock;
        cu264_reset_wave_state(c->d_wave_state, k, mb_h, strm);
        void *args[9] = {
            &rec_y, &rec_u, &rec_v,
            &meta_ptr, &w, &mb_w, &mb_h, &c->d_eff_qp, &c->d_wave_state
        };
        g_cu264_cu.cuLaunchKernel(c->fn_deblock_persist, (unsigned)k, 1, 1, 32, 1, 1, 0, strm, args, NULL);
        return;
    }
    int max_step = (mb_w - 1) + 2 * (mb_h - 1);
    for (int step = 0; step <= max_step; step++) {
        int y_min = step - (mb_w - 1);
        int min_my = (y_min > 0) ? ((y_min + 1) >> 1) : 0;
        int max_my = (step >> 1);
        if (max_my >= mb_h) max_my = mb_h - 1;
        int cnt = max_my - min_my + 1;
        if (cnt <= 0) continue;
        void *args[9] = {
            &rec_y, &rec_u, &rec_v,
            &meta_ptr, &w, &mb_w, &mb_h, &step, &c->d_eff_qp
        };
        g_cu264_cu.cuLaunchKernel(c->fn_deblock, (unsigned)cnt, 1, 1, 32, 1, 1, 0, strm, args, NULL);
    }
}

static void destroy_enc_graphs(Cu264EncCtx *c) {
    if (!g_cu264_cu.ready || !g_cu264_cu.cuGraphExecDestroy) return;
    for (int b = 0; b < 2; b++) {
        for (int m = 0; m < 2; m++) {
            if (c->iframe_graph[b][m]) {
                g_cu264_cu.cuGraphExecDestroy(c->iframe_graph[b][m]);
                c->iframe_graph[b][m] = NULL;
            }
        }
        if (c->deblock_graph[b]) {
            g_cu264_cu.cuGraphExecDestroy(c->deblock_graph[b]);
            c->deblock_graph[b] = NULL;
        }
    }
    c->graphs_ready = 0;
}

static void init_enc_graphs(Cu264EncCtx *c) {
    if (!g_cu264_cu.has_graphs) return;
    CUdeviceptr d_qp = c->d_scalar + 12;
    for (int b = 0; b < 2; b++) {
        CUdeviceptr ry = (b == 0) ? c->d_rec_y : c->d_ref_y;
        CUdeviceptr ru = (b == 0) ? c->d_rec_u : c->d_ref_u;
        CUdeviceptr rv = (b == 0) ? c->d_rec_v : c->d_ref_v;
        CUdeviceptr dm = (b == 0) ? c->d_meta : c->d_prev_meta;
        for (int m = 0; m < 2; m++) {
            CUgraph g = NULL;
            if (g_cu264_cu.cuStreamBeginCapture_v2(c->stream, CU264_STREAM_CAPTURE_THREAD_LOCAL) != 0) goto fail;
            launch_iframe_wavefront_raw(c, c->stream, c->d_src_y, c->d_src_uv, ry, ru, rv, dm, d_qp, m);
            if (g_cu264_cu.cuStreamEndCapture(c->stream, &g) != 0 || !g) goto fail;
            int rc = g_cu264_cu.cuGraphInstantiate_v2(&c->iframe_graph[b][m], g, NULL, NULL, 0);
            g_cu264_cu.cuGraphDestroy(g);
            if (rc != 0 || !c->iframe_graph[b][m]) goto fail;
        }
        CUgraph gd = NULL;
        if (g_cu264_cu.cuStreamBeginCapture_v2(c->stream, CU264_STREAM_CAPTURE_THREAD_LOCAL) != 0) goto fail;
        launch_enc_deblock_raw(c, c->stream, ry, ru, rv, dm, d_qp);
        if (g_cu264_cu.cuStreamEndCapture(c->stream, &gd) != 0 || !gd) goto fail;
        int rc_d = g_cu264_cu.cuGraphInstantiate_v2(&c->deblock_graph[b], gd, NULL, NULL, 0);
        g_cu264_cu.cuGraphDestroy(gd);
        if (rc_d != 0 || !c->deblock_graph[b]) goto fail;
    }
    c->graphs_ready = 1;
    return;
fail:
    destroy_enc_graphs(c);
}

static void launch_iframe_wavefront(Cu264EncCtx *c, int qp, int only_marked_intra, CUdeviceptr src_y, CUdeviceptr src_uv) {
    CUdeviceptr d_qp = c->d_scalar + 12;
    g_cu264_cu.cuMemsetD32Async(d_qp, (uint32_t)qp, 1, c->stream);
    if (c->graphs_ready && src_y == c->d_src_y && src_uv == c->d_src_uv) {
        g_cu264_cu.cuGraphLaunch(c->iframe_graph[c->rec_buf_idx][only_marked_intra], c->stream);
    } else {
        launch_iframe_wavefront_raw(c, c->stream, src_y, src_uv, c->d_rec_y, c->d_rec_u, c->d_rec_v, c->d_meta, d_qp, only_marked_intra);
    }
}

static void launch_enc_deblock(Cu264EncCtx *c, int qp) {
    CUdeviceptr d_qp = c->d_scalar + 12;
    g_cu264_cu.cuMemsetD32Async(d_qp, (uint32_t)qp, 1, c->stream);
    if (c->graphs_ready) {
        g_cu264_cu.cuGraphLaunch(c->deblock_graph[c->rec_buf_idx], c->stream);
    } else {
        launch_enc_deblock_raw(c, c->stream, c->d_rec_y, c->d_rec_u, c->d_rec_v, c->d_meta, d_qp);
    }
}

static void enc_sync_d2h_meta_and_nz(
    Cu264EncCtx *c, int qp, int launch_db, int *out_deblock_async
) {
    CUstream dst_strm = c->stream;
    if (out_deblock_async) *out_deblock_async = 0;

    if (c->d2h_stream && c->ev_enc_done && g_cu264_cu.cuStreamWaitEvent && out_deblock_async) {
        g_cu264_cu.cuEventRecord(c->ev_enc_done, c->stream);
        if (launch_db) {
            launch_enc_deblock(c, qp);
            *out_deblock_async = 1;
        }
        g_cu264_cu.cuStreamWaitEvent(c->d2h_stream, c->ev_enc_done, 0);
        g_cu264_cu.cuMemcpyDtoHAsync_v2(c->h_scalar, c->d_scalar, sizeof(uint32_t) * 6, c->d2h_stream);
        g_cu264_cu.cuMemcpyDtoHAsync_v2(c->h_meta, c->d_meta, (size_t)c->num_mbs * sizeof(Cu264EncMbMeta), c->d2h_stream);
        g_cu264_cu.cuStreamSynchronize(c->d2h_stream);
        dst_strm = c->d2h_stream;
    } else {
        g_cu264_cu.cuMemcpyDtoHAsync_v2(c->h_scalar, c->d_scalar, sizeof(uint32_t) * 6, c->stream);
        g_cu264_cu.cuMemcpyDtoHAsync_v2(c->h_meta, c->d_meta, (size_t)c->num_mbs * sizeof(Cu264EncMbMeta), c->stream);
        if (launch_db) launch_enc_deblock(c, qp);
        g_cu264_cu.cuStreamSynchronize(c->stream);
    }

    if (c->num_mbs > 0) {
        c->aq_pivot = (c->h_scalar[4] + (uint32_t)(c->num_mbs / 2)) / (uint32_t)c->num_mbs;
    }
    uint32_t nz_cnt = c->h_scalar[0];
    if (nz_cnt > (uint32_t)(c->num_mbs * 27)) nz_cnt = (uint32_t)(c->num_mbs * 27);
    if (nz_cnt > 0) {
        g_cu264_cu.cuMemcpyDtoHAsync_v2(c->h_nz_blocks, c->d_nz_blocks, (size_t)nz_cnt * 16 * sizeof(int16_t), dst_strm);
        g_cu264_cu.cuStreamSynchronize(dst_strm);
    }
}

static void run_full_iframe_gpu(
    Cu264EncCtx *c, int qp, CUdeviceptr src_y, CUdeviceptr src_uv, int *out_deblock_async
) {
    g_cu264_cu.cuMemsetD32Async(c->d_scalar, 0, 5, c->stream);
    g_cu264_cu.cuMemsetD32Async(c->d_scalar + 20, c->aq_pivot, 1, c->stream);
    launch_iframe_wavefront(c, qp, 0, src_y, src_uv);
    enc_sync_d2h_meta_and_nz(c, qp, c->enable_deblock, out_deblock_async);
}

static void swap_refs(Cu264EncCtx *c) {
    CUdeviceptr t;
    t = c->d_ref_y; c->d_ref_y = c->d_rec_y; c->d_rec_y = t;
    t = c->d_ref_u; c->d_ref_u = c->d_rec_u; c->d_rec_u = t;
    t = c->d_ref_v; c->d_ref_v = c->d_rec_v; c->d_rec_v = t;
    t = c->d_meta; c->d_meta = c->d_prev_meta; c->d_prev_meta = t;
    c->rec_buf_idx ^= 1;
}

void cu264_enc_config_default(Cu264EncConfig *cfg, int width, int height, int fps, int bitrate_kbps) {
    if (!cfg) return;
    cfg->width = width;
    cfg->height = height;
    cfg->fps = fps > 0 ? fps : 30;
    cfg->bitrate_kbps = bitrate_kbps > 100 ? bitrate_kbps : 4500;
    cfg->gop_size = cfg->fps;
    cfg->enable_deblock = 1;
    cfg->enable_halfpel = 1;
    cfg->enable_p_intra = 1;
    cfg->preset = CU264_PRESET_MEDIUM;
    cfg->profile = CU264_PROFILE_BASELINE;
    cfg->device_id = -1;
}

int cu264_enc_config_preset(Cu264EncConfig *cfg, const char *preset_name) {
    if (!cfg || !preset_name) return -1;
    if (!strcmp(preset_name, "ultrafast")) {
        cfg->preset = CU264_PRESET_ULTRAFAST;
        cfg->enable_deblock = 0;
        cfg->enable_halfpel = 0;
        cfg->enable_p_intra = 0;
    } else if (!strcmp(preset_name, "superfast")) {
        cfg->preset = CU264_PRESET_SUPERFAST;
        cfg->enable_deblock = 1;
        cfg->enable_halfpel = 0;
        cfg->enable_p_intra = 0;
    } else if (!strcmp(preset_name, "veryfast")) {
        cfg->preset = CU264_PRESET_VERYFAST;
        cfg->enable_deblock = 1;
        cfg->enable_halfpel = 1;
        cfg->enable_p_intra = 1;
    } else if (!strcmp(preset_name, "faster")) {
        cfg->preset = CU264_PRESET_FASTER;
        cfg->enable_deblock = 1;
        cfg->enable_halfpel = 1;
        cfg->enable_p_intra = 1;
    } else if (!strcmp(preset_name, "fast")) {
        cfg->preset = CU264_PRESET_FAST;
        cfg->enable_deblock = 1;
        cfg->enable_halfpel = 1;
        cfg->enable_p_intra = 1;
    } else if (!strcmp(preset_name, "medium")) {
        cfg->preset = CU264_PRESET_MEDIUM;
        cfg->enable_deblock = 1;
        cfg->enable_halfpel = 1;
        cfg->enable_p_intra = 1;
    } else if (!strcmp(preset_name, "slow") || !strcmp(preset_name, "slower") || !strcmp(preset_name, "veryslow")) {
        cfg->preset = CU264_PRESET_SLOW;
        cfg->enable_deblock = 1;
        cfg->enable_halfpel = 1;
        cfg->enable_p_intra = 1;
    } else {
        return -1;
    }
    return 0;
}

int cu264_enc_config_profile(Cu264EncConfig *cfg, const char *profile_name) {
    if (!cfg || !profile_name) return -1;
    if (!strcmp(profile_name, "baseline") || !strcmp(profile_name, "constrained_baseline") ||
        !strcmp(profile_name, "constrained-baseline")) {
        cfg->profile = CU264_PROFILE_BASELINE;
        return 0;
    }
    if (!strcmp(profile_name, "main") || !strcmp(profile_name, "main_cabac") ||
        !strcmp(profile_name, "main-cabac")) {
        cfg->profile = CU264_PROFILE_MAIN;
        return 0;
    }
    if (!strcmp(profile_name, "high") || !strcmp(profile_name, "constrained_high") ||
        !strcmp(profile_name, "constrained-high") || !strcmp(profile_name, "high_8x8") ||
        !strcmp(profile_name, "high-8x8")) {
        cfg->profile = CU264_PROFILE_HIGH;
        return 0;
    }
    return -1;
}

static int enc_compute_me_flags(const Cu264EncCtx *c) {
    int qpel = 2, split = 1, csub = 0, fine = 2, slow_rdo = 0;
    switch (c->preset) {
    case CU264_PRESET_ULTRAFAST: qpel = 0; split = 0; csub = 1; fine = 0; break;
    case CU264_PRESET_SUPERFAST: qpel = 0; split = 0; csub = 1; fine = 1; break;
    case CU264_PRESET_VERYFAST:  qpel = 0; split = 0; csub = 1; fine = 2; break;
    case CU264_PRESET_FASTER:    qpel = 1; split = 0; csub = 1; fine = 2; break;
    case CU264_PRESET_FAST:      qpel = 1; split = 1; csub = 0; fine = 2; break;
    case CU264_PRESET_SLOW:      qpel = 2; split = 1; csub = 0; fine = 2; slow_rdo = 1; break;
    case CU264_PRESET_MEDIUM:
    default:                     qpel = 2; split = 1; csub = 0; fine = 2; break;
    }
    int flags = 0;
    if (c->enable_halfpel) {
        flags |= CU264_MEF_HALFPEL | (qpel << CU264_MEF_QPEL_SHIFT);
    } else {
        flags |= CU264_MEF_FAST_WIN;
    }
    if (c->enable_p_intra) flags |= CU264_MEF_PINTRA;
    if (split)             flags |= CU264_MEF_SPLIT;
    if (csub)              flags |= CU264_MEF_COARSE_SUB;
    flags |= (fine << CU264_MEF_FINE_SHIFT);
    if (slow_rdo)          flags |= CU264_MEF_SLOW_RDO;
    return flags;
}

void *cu264_enc_create(const Cu264EncConfig *cfg) {
    if (!cfg || cfg->width <= 0 || cfg->height <= 0) return NULL;
    if (cfg->profile != CU264_PROFILE_BASELINE && cfg->profile != CU264_PROFILE_MAIN &&
        cfg->profile != CU264_PROFILE_HIGH) {
        return NULL;
    }
    if (!cu264_load_cuda()) return NULL;

    Cu264EncCtx *c = (Cu264EncCtx *)calloc(1, sizeof(Cu264EncCtx));
    if (!c) return NULL;
    c->orig_w = cfg->width;
    c->orig_h = cfg->height;
    c->width = (cfg->width + 15) & ~15;
    c->height = (cfg->height + 15) & ~15;
    c->fps = cfg->fps > 0 ? cfg->fps : 30;
    c->bitrate_kbps = cfg->bitrate_kbps > 100 ? cfg->bitrate_kbps : 4500;
    c->gop_size = cfg->gop_size > 0 ? (cfg->gop_size > 250 ? 250 : cfg->gop_size) : c->fps;
    c->enable_deblock = cfg->enable_deblock ? 1 : 0;
    c->enable_halfpel = cfg->enable_halfpel ? 1 : 0;
    c->enable_p_intra = cfg->enable_p_intra ? 1 : 0;
    c->preset = (cfg->preset >= CU264_PRESET_MEDIUM && cfg->preset <= CU264_PRESET_SLOW)
              ? cfg->preset : CU264_PRESET_MEDIUM;
    c->profile = cfg->profile;
    c->enable_aq = (c->preset == CU264_PRESET_ULTRAFAST) ? 0 : 1;
    c->me_flags = enc_compute_me_flags(c);
    c->mb_w = c->width >> 4;
    c->mb_h = c->height >> 4;
    c->num_mbs = c->mb_w * c->mb_h;
    {
        double bpp = (double)c->bitrate_kbps * 1000.0 / ((double)c->width * (double)c->height * (double)c->fps);
        if (bpp < 0.005) bpp = 0.005;
        int init_qp = (int)llround(25.0 - 4.5 * log2(bpp / 0.10));
        if (init_qp < 14) init_qp = 14;
        if (init_qp > 42) init_qp = 42;
        c->cur_qp = init_qp;
    }
    c->aq_pivot = 104;

    if (cu264_resolve_device(cfg->device_id, &c->cu_dev) != 0) goto fail;
    if (cu264_ctx_acquire(c->cu_dev, &c->cu_ctx, &c->cu_is_primary) != 0) goto fail;
    if (g_cu264_cu.cuModuleLoadData(&c->cu_mod, cu264_get_ptx()) != 0) goto fail;
    if (g_cu264_cu.cuModuleGetFunction(&c->fn_me, c->cu_mod, "k_pframe_me") != 0) goto fail;
    if (g_cu264_cu.cuModuleGetFunction(&c->fn_pframe, c->cu_mod, "k_pframe_encode_mb") != 0) goto fail;
    {
        int is_high = (c->profile == CU264_PROFILE_HIGH);
        int high_i4 = (c->preset == CU264_PRESET_MEDIUM || c->preset == CU264_PRESET_FAST || c->preset == CU264_PRESET_SLOW);
        const char *if_diag = is_high ? (high_i4 ? "k_iframe_high_diag" : "k_iframe_high_fast_diag") : "k_iframe_diag";
        const char *if_pers = is_high ? (high_i4 ? "k_iframe_high_persistent" : "k_iframe_high_fast_persistent") : "k_iframe_persistent";
        const char *pi_diag = is_high ? "k_p_intra_high_diag" : "k_p_intra_diag";
        const char *pi_pers = is_high ? "k_p_intra_high_persistent" : "k_p_intra_persistent";
        if (g_cu264_cu.cuModuleGetFunction(&c->fn_iframe, c->cu_mod, if_diag) != 0) goto fail;
        if (g_cu264_cu.cuModuleGetFunction(&c->fn_iframe_persist, c->cu_mod, if_pers) != 0) goto fail;
        if (g_cu264_cu.cuModuleGetFunction(&c->fn_iframe_i16_persist, c->cu_mod, "k_iframe_i16_persistent") != 0) goto fail;
        if (g_cu264_cu.cuModuleGetFunction(&c->fn_pintra, c->cu_mod, pi_diag) != 0) goto fail;
        if (g_cu264_cu.cuModuleGetFunction(&c->fn_pintra_persist, c->cu_mod, pi_pers) != 0) goto fail;
    }
    if (g_cu264_cu.cuModuleGetFunction(&c->fn_aq_resolve, c->cu_mod, "k_aq_resolve") != 0) goto fail;
    if (g_cu264_cu.cuModuleGetFunction(&c->fn_deblock, c->cu_mod, "k_deblock_enc_diag") != 0) goto fail;
    if (g_cu264_cu.cuModuleGetFunction(&c->fn_deblock_persist, c->cu_mod, "k_deblock_enc_persistent") != 0) goto fail;
    if (g_cu264_cu.cuModuleGetFunction(&c->fn_stage_yuv, c->cu_mod, "k_enc_stage_yuv") != 0) goto fail;
    if (g_cu264_cu.cuModuleGetFunction(&c->fn_stage_rgb, c->cu_mod, "k_enc_stage_rgb32") != 0) goto fail;
    if (g_cu264_cu.cuModuleGetFunction(&c->fn_pad_nv12, c->cu_mod, "k_enc_pad_nv12") != 0) goto fail;
    c->persist_grid_iframe = cu264_compute_persistent_grid(c->cu_dev, c->fn_iframe_persist, c->mb_h);
    c->persist_grid_iframe_i16 = cu264_compute_persistent_grid(c->cu_dev, c->fn_iframe_i16_persist, c->mb_h);
    c->persist_grid_pintra = cu264_compute_persistent_grid(c->cu_dev, c->fn_pintra_persist, c->mb_h);
    c->persist_grid_deblock = cu264_compute_persistent_grid(c->cu_dev, c->fn_deblock_persist, c->mb_h);
    if (g_cu264_cu.cuStreamCreate(&c->stream, 0) != 0) goto fail;
    if (g_cu264_cu.cuStreamCreate(&c->d2h_stream, CU264_STREAM_NON_BLOCKING) != 0) c->d2h_stream = NULL;
    if (g_cu264_cu.has_events) {
        if (g_cu264_cu.cuEventCreate(&c->ev_enc_done, CU264_EVENT_DISABLE_TIMING) != 0) c->ev_enc_done = NULL;
        if (g_cu264_cu.cuEventCreate(&c->ev_ext_in, CU264_EVENT_DISABLE_TIMING) != 0) c->ev_ext_in = NULL;
    }

    size_t y_sz = (size_t)c->width * c->height;
    size_t c_sz = (size_t)(c->width >> 1) * (c->height >> 1);
    size_t uv_sz = y_sz >> 1;
    size_t meta_sz = (size_t)c->num_mbs * sizeof(Cu264EncMbMeta);
    size_t nz_sz = (size_t)c->num_mbs * 27u * 16u * sizeof(int16_t);

    if (g_cu264_cu.cuMemAlloc_v2(&c->d_src_y, y_sz) != 0) goto fail;
    if (g_cu264_cu.cuMemAlloc_v2(&c->d_src_uv, uv_sz) != 0) goto fail;
    if (g_cu264_cu.cuMemAlloc_v2(&c->d_ref_y, y_sz) != 0) goto fail;
    if (g_cu264_cu.cuMemAlloc_v2(&c->d_ref_u, c_sz) != 0) goto fail;
    if (g_cu264_cu.cuMemAlloc_v2(&c->d_ref_v, c_sz) != 0) goto fail;
    if (g_cu264_cu.cuMemAlloc_v2(&c->d_rec_y, y_sz) != 0) goto fail;
    if (g_cu264_cu.cuMemAlloc_v2(&c->d_rec_u, c_sz) != 0) goto fail;
    if (g_cu264_cu.cuMemAlloc_v2(&c->d_rec_v, c_sz) != 0) goto fail;
    if (g_cu264_cu.cuMemAlloc_v2(&c->d_meta, meta_sz) != 0) goto fail;
    if (g_cu264_cu.cuMemAlloc_v2(&c->d_prev_meta, meta_sz) != 0) goto fail;
    if (g_cu264_cu.cuMemAlloc_v2(&c->d_eff_qp, (size_t)c->num_mbs) != 0) goto fail;
    if (g_cu264_cu.cuMemAlloc_v2(&c->d_nz_blocks, nz_sz) != 0) goto fail;
    if (g_cu264_cu.cuMemAlloc_v2(&c->d_scalar, 32) != 0) goto fail;
    if (g_cu264_cu.cuMemAlloc_v2(&c->d_wave_state, (size_t)(1 + c->mb_h) * sizeof(uint32_t)) != 0) goto fail;

    if (g_cu264_cu.cuMemAllocHost_v2((void **)&c->h_src_y, y_sz) != 0) goto fail;
    if (g_cu264_cu.cuMemAllocHost_v2((void **)&c->h_src_uv, uv_sz) != 0) goto fail;
    if (g_cu264_cu.cuMemAllocHost_v2((void **)&c->h_meta, meta_sz) != 0) goto fail;
    if (g_cu264_cu.cuMemAllocHost_v2((void **)&c->h_nz_blocks, nz_sz) != 0) goto fail;

    c->out_cap = (int)(y_sz * 2 + 65536);
    c->out_buf = (uint8_t *)malloc((size_t)c->out_cap);
    c->nz_y = (uint8_t *)calloc((size_t)c->num_mbs * 16u, 1);
    c->nz_u = (uint8_t *)calloc((size_t)c->num_mbs * 4u, 1);
    c->nz_v = (uint8_t *)calloc((size_t)c->num_mbs * 4u, 1);
    c->mvs = (int16_t (*)[2])calloc((size_t)c->num_mbs * 4u, sizeof(int16_t) * 2);
    c->mb_is_intra = (uint8_t *)calloc((size_t)c->num_mbs, 1);
    c->i4_top = (uint8_t *)malloc((size_t)c->mb_w * 4u);
    if (!c->out_buf || !c->nz_y || !c->nz_u || !c->nz_v || !c->mvs || !c->mb_is_intra || !c->i4_top) goto fail;
    if (c->profile == CU264_PROFILE_MAIN || c->profile == CU264_PROFILE_HIGH) {
        c->cabac_mb_skip = (uint8_t *)calloc((size_t)c->num_mbs, 1);
        c->cabac_mb_kind = (uint8_t *)calloc((size_t)c->num_mbs, 1);
        c->cabac_chroma_mode = (uint8_t *)calloc((size_t)c->num_mbs, 1);
        c->cabac_cbp = (uint16_t *)calloc((size_t)c->num_mbs, sizeof(uint16_t));
        c->cabac_mvd = (uint8_t (*)[2])calloc((size_t)c->num_mbs * 16u, 2u);
        c->cabac_t8x8 = (uint8_t *)calloc((size_t)c->num_mbs, 1);
        if (!c->cabac_mb_skip || !c->cabac_mb_kind || !c->cabac_chroma_mode ||
            !c->cabac_cbp || !c->cabac_mvd || !c->cabac_t8x8) {
            goto fail;
        }
    }

    init_enc_graphs(c);
    return c;

fail:
    cu264_enc_destroy(c);
    return NULL;
}

void cu264_enc_set_bitrate(void *enc, int bitrate_kbps) {
    Cu264EncCtx *c = (Cu264EncCtx *)enc;
    if (c && bitrate_kbps >= 200) {
        c->bitrate_kbps = bitrate_kbps;
        c->rc_total_bytes = 0.0;
        c->rc_wanted_bytes = 0.0;
        c->rc_cplx_sum = 0.0;
        c->rc_wanted_sum = 0.0;
    }
}

void cu264_enc_force_idr(void *enc) {
    Cu264EncCtx *c = (Cu264EncCtx *)enc;
    if (c) c->frames_since_idr = c->gop_size;
}

static inline double rc_qp2qs(double qp) {
    return 0.85 * pow(2.0, (qp - 12.0) / 6.0);
}

static inline double rc_qs2qp(double qs) {
    return 12.0 + 6.0 * log2(qs / 0.85);
}

static int select_idr_qp(const Cu264EncCtx *c, int cur_qp) {
    if (c->frame_idx == 0) {
        double bpp = (double)c->bitrate_kbps * 1000.0 / ((double)c->width * (double)c->height * (double)c->fps);
        int adj = (bpp < 0.045) ? 0 : -2;
        int i_qp = cur_qp + adj;
        if (i_qp < 10) i_qp = 10;
        if (i_qp > 48) i_qp = 48;
        return i_qp;
    }
    double base_qp = (c->rc_p_norm > 0.5) ? (c->rc_p_qp_sum / c->rc_p_norm) : (double)cur_qp;
    double target_bytes = ((double)c->bitrate_kbps * 1000.0 / 8.0) / (double)c->fps;
    double abr_buf = 2.0 * target_bytes * (double)c->fps * fmax(1.0, sqrt((double)c->frame_idx / (double)c->fps));
    double over = (c->rc_total_bytes - c->rc_wanted_bytes) / abr_buf;
    if (over > 1.0) over = 1.0;
    if (over < -1.0) over = -1.0;
    int i_qp = (int)llround(base_qp - 3.0 + over * 1.5);
    if (i_qp < 10) i_qp = 10;
    if (i_qp > 46) i_qp = 46;
    return i_qp;
}

static void stage_luma_padded(Cu264EncCtx *c, const uint8_t *y_plane, int y_stride) {
    int w = c->width, h = c->height;
    int cw_bytes = c->orig_w;
    if (cw_bytes == w && y_stride == w) {
        memcpy(c->h_src_y, y_plane, (size_t)w * c->orig_h);
    } else {
        for (int y = 0; y < c->orig_h; y++) {
            memcpy(c->h_src_y + (size_t)y * w, y_plane + (size_t)y * y_stride, (size_t)cw_bytes);
            if (w > cw_bytes) memset(c->h_src_y + (size_t)y * w + cw_bytes, c->h_src_y[(size_t)y * w + cw_bytes - 1], (size_t)(w - cw_bytes));
        }
    }
    for (int y = c->orig_h; y < h; y++) {
        memcpy(c->h_src_y + (size_t)y * w, c->h_src_y + (size_t)(c->orig_h - 1) * w, (size_t)w);
    }
}

static int enc_submit_gpu_frame(
    Cu264EncCtx *c, CUdeviceptr src_y, CUdeviceptr src_uv, double t0, int force_idr,
    const uint8_t **out_buf, Cu264EncStats *out_stats
) {
    int w = c->width, h = c->height;

    int is_idr = (c->frame_idx == 0) || force_idr || (c->frames_since_idr >= c->gop_size);
    int qp = c->cur_qp;
    int intra_mbs = 0;
    int deblock_async = 0;

    if (is_idr) {
        int i_qp = select_idr_qp(c, qp);
        run_full_iframe_gpu(c, i_qp, src_y, src_uv, &deblock_async);
        qp = i_qp;
        intra_mbs = c->num_mbs;
    } else {
        g_cu264_cu.cuMemsetD32Async(c->d_scalar, 0, 5, c->stream);
        g_cu264_cu.cuMemsetD32Async(c->d_scalar + 20, c->aq_pivot, 1, c->stream);
        int mb_w = c->mb_w, mb_h = c->mb_h;
        int me_flags = c->me_flags;
        int pf_qp = qp | (c->enable_aq ? 0 : CU264_PF_NO_AQ) |
                    ((c->profile == CU264_PROFILE_HIGH) ? CU264_PF_HIGH_8X8 : 0);
        int prev_valid = (c->frames_since_idr > 1) ? 1 : 0;

        void *me_args[12] = {
            &src_y, &c->d_ref_y, &c->d_meta, &c->d_prev_meta, &c->d_scalar,
            &w, &h, &mb_w, &mb_h, &me_flags, &qp, &prev_valid
        };
        g_cu264_cu.cuLaunchKernel(c->fn_me, (unsigned)c->num_mbs, 1, 1, 64, 1, 1, 0, c->stream, me_args, NULL);

        void *pf_args[15] = {
            &src_y, &src_uv,
            &c->d_ref_y, &c->d_ref_u, &c->d_ref_v,
            &c->d_rec_y, &c->d_rec_u, &c->d_rec_v,
            &c->d_meta, &c->d_nz_blocks, &c->d_scalar,
            &w, &h, &mb_w, &pf_qp
        };
        g_cu264_cu.cuLaunchKernel(c->fn_pframe, (unsigned)c->num_mbs, 1, 1, 32, 1, 1, 0, c->stream, pf_args, NULL);

        int fast_no_pi_no_db = (!c->enable_p_intra && !c->enable_deblock);
        g_cu264_cu.cuMemcpyDtoHAsync_v2(c->h_scalar, c->d_scalar, sizeof(uint32_t) * 6, c->stream);
        if (fast_no_pi_no_db) {
            g_cu264_cu.cuMemcpyDtoHAsync_v2(c->h_meta, c->d_meta, (size_t)c->num_mbs * sizeof(Cu264EncMbMeta), c->stream);
        }
        g_cu264_cu.cuStreamSynchronize(c->stream);

        uint32_t avg_mb_sad = c->h_scalar[1] / (uint32_t)c->num_mbs;
        if (avg_mb_sad > 3600u && c->frames_since_idr >= (c->fps / 4)) {
            is_idr = 1;
            int i_qp = select_idr_qp(c, qp);
            run_full_iframe_gpu(c, i_qp, src_y, src_uv, &deblock_async);
            qp = i_qp;
            intra_mbs = c->num_mbs;
        } else {
            intra_mbs = (int)c->h_scalar[2];
            if (fast_no_pi_no_db) {
                if (c->num_mbs > 0) {
                    c->aq_pivot = (c->h_scalar[4] + (uint32_t)(c->num_mbs / 2)) / (uint32_t)c->num_mbs;
                }
                uint32_t nz_cnt = c->h_scalar[0];
                if (nz_cnt > (uint32_t)(c->num_mbs * 27)) nz_cnt = (uint32_t)(c->num_mbs * 27);
                if (nz_cnt > 0) {
                    g_cu264_cu.cuMemcpyDtoHAsync_v2(c->h_nz_blocks, c->d_nz_blocks, (size_t)nz_cnt * 16 * sizeof(int16_t), c->stream);
                    g_cu264_cu.cuStreamSynchronize(c->stream);
                }
            } else if (c->d2h_stream && c->ev_enc_done) {
                if (intra_mbs > 0) {
                    launch_iframe_wavefront(c, qp, 1, src_y, src_uv);
                    enc_sync_d2h_meta_and_nz(c, qp, c->enable_deblock, &deblock_async);
                } else {
                    if (c->num_mbs > 0) {
                        c->aq_pivot = (c->h_scalar[4] + (uint32_t)(c->num_mbs / 2)) / (uint32_t)c->num_mbs;
                    }
                    g_cu264_cu.cuMemcpyDtoHAsync_v2(c->h_meta, c->d_meta, (size_t)c->num_mbs * sizeof(Cu264EncMbMeta), c->d2h_stream);
                    uint32_t nz_cnt = c->h_scalar[0];
                    if (nz_cnt > (uint32_t)(c->num_mbs * 27)) nz_cnt = (uint32_t)(c->num_mbs * 27);
                    if (nz_cnt > 0) {
                        g_cu264_cu.cuMemcpyDtoHAsync_v2(c->h_nz_blocks, c->d_nz_blocks, (size_t)nz_cnt * 16 * sizeof(int16_t), c->d2h_stream);
                    }
                    if (c->enable_deblock) { launch_enc_deblock(c, qp); deblock_async = 1; }
                    g_cu264_cu.cuStreamSynchronize(c->d2h_stream);
                }
            } else {
                if (intra_mbs > 0) {
                    launch_iframe_wavefront(c, qp, 1, src_y, src_uv);
                    g_cu264_cu.cuMemcpyDtoHAsync_v2(c->h_scalar, c->d_scalar, sizeof(uint32_t) * 6, c->stream);
                }
                g_cu264_cu.cuMemcpyDtoHAsync_v2(c->h_meta, c->d_meta, (size_t)c->num_mbs * sizeof(Cu264EncMbMeta), c->stream);
                if (c->enable_deblock) launch_enc_deblock(c, qp);
                g_cu264_cu.cuStreamSynchronize(c->stream);
                if (c->num_mbs > 0) {
                    c->aq_pivot = (c->h_scalar[4] + (uint32_t)(c->num_mbs / 2)) / (uint32_t)c->num_mbs;
                }
                uint32_t nz_cnt = c->h_scalar[0];
                if (nz_cnt > (uint32_t)(c->num_mbs * 27)) nz_cnt = (uint32_t)(c->num_mbs * 27);
                if (nz_cnt > 0) {
                    g_cu264_cu.cuMemcpyDtoHAsync_v2(c->h_nz_blocks, c->d_nz_blocks, (size_t)nz_cnt * 16 * sizeof(int16_t), c->stream);
                    g_cu264_cu.cuStreamSynchronize(c->stream);
                }
            }
        }
    }

    double t_pack_start = cu264_mono_ms();

    Cu264BitWriter bw;
    bw_init(&bw, c->out_buf, c->out_cap);
    double skip_pct = 0.0;
    int is_cabac = (c->profile == CU264_PROFILE_MAIN || c->profile == CU264_PROFILE_HIGH);
    if (is_idr) {
        c->frames_since_idr = 0;
        write_sps_pps(&bw, c);
        if (is_cabac) pack_iframe_cabac(&bw, c, qp);
        else pack_iframe(&bw, c, qp);
        c->idr_pic_id = (c->idr_pic_id + 1) & 0x7FFF;
    } else {
        if (is_cabac) pack_pframe_cabac(&bw, c, qp, c->frames_since_idr, &skip_pct);
        else pack_pframe(&bw, c, qp, c->frames_since_idr, &skip_pct);
    }

    double t_pack_done = cu264_mono_ms();
    if (deblock_async) g_cu264_cu.cuStreamSynchronize(c->stream);
    double t_end = cu264_mono_ms();

    swap_refs(c);
    c->frame_idx++;
    c->frames_since_idr++;

    double target_bytes = ((double)c->bitrate_kbps * 1000.0 / 8.0) / (double)c->fps;
    double frame_bytes = (double)bw.len;
    c->rc_total_bytes += frame_bytes;
    c->rc_wanted_bytes += target_bytes;

    if (!is_idr) {
        double qs = rc_qp2qs((double)qp);
        c->rc_cplx_sum = c->rc_cplx_sum * 0.94 + frame_bytes * qs;
        c->rc_wanted_sum = c->rc_wanted_sum * 0.94 + target_bytes;
        c->rc_p_qp_sum = c->rc_p_qp_sum * 0.90 + (double)qp;
        c->rc_p_norm = c->rc_p_norm * 0.90 + 1.0;
    } else if (c->rc_wanted_sum <= 0.0) {
        double qs = rc_qp2qs((double)(qp + 3));
        c->rc_cplx_sum = (frame_bytes * 0.25) * qs;
        c->rc_wanted_sum = target_bytes;
    }

    double abr_buf = 0.95 * target_bytes * (double)c->fps * fmax(1.0, sqrt((double)c->frame_idx / (double)c->fps));
    double overflow = 1.0 + (c->rc_total_bytes - c->rc_wanted_bytes) / abr_buf;
    if (overflow < 0.60) overflow = 0.60;
    if (overflow > 1.75) overflow = 1.75;

    double q_est = (c->rc_wanted_sum > 0.0) ? (c->rc_cplx_sum / c->rc_wanted_sum) : rc_qp2qs((double)c->cur_qp);
    if (q_est < 0.5) q_est = 0.5;
    int target_qp = (int)llround(rc_qs2qp(q_est * overflow));
    int max_step = (overflow > 1.25 || overflow < 0.75) ? 3 : ((overflow > 1.10 || overflow < 0.90) ? 2 : 1);
    int diff = target_qp - c->cur_qp;
    if (diff > max_step) diff = max_step;
    if (diff < -max_step) diff = -max_step;
    c->cur_qp += diff;
    if (c->cur_qp > 51) c->cur_qp = 51;
    if (c->cur_qp < 10) c->cur_qp = 10;

    if (out_buf) *out_buf = c->out_buf;
    if (out_stats) {
        double pack_ms = t_pack_done - t_pack_start;
        out_stats->gpu_ms = (t_end - t0) - pack_ms;
        out_stats->pack_ms = pack_ms;
        out_stats->qp = qp;
        out_stats->skip_pct = is_idr ? 0.0 : skip_pct;
        out_stats->intra_mbs = intra_mbs;
        out_stats->is_idr = is_idr;
        out_stats->bytes = bw.len;
    }
    return 0;
}

static int enc_submit_staged_frame(
    Cu264EncCtx *c, double t0, int force_idr,
    const uint8_t **out_buf, Cu264EncStats *out_stats
) {
    int w = c->width, ch = c->height >> 1;
    g_cu264_cu.cuMemcpyHtoDAsync_v2(c->d_src_y, c->h_src_y, (size_t)w * c->height, c->stream);
    g_cu264_cu.cuMemcpyHtoDAsync_v2(c->d_src_uv, c->h_src_uv, (size_t)w * ch, c->stream);
    return enc_submit_gpu_frame(c, c->d_src_y, c->d_src_uv, t0, force_idr, out_buf, out_stats);
}

static int enc_ctx_push(Cu264EncCtx *c) {
    if (g_cu264_cu.cuCtxPushCurrent_v2 && g_cu264_cu.cuCtxPopCurrent_v2) {
        return (g_cu264_cu.cuCtxPushCurrent_v2(c->cu_ctx) == 0) ? 0 : -1;
    }
    return (g_cu264_cu.cuCtxSetCurrent(c->cu_ctx) == 0) ? 0 : -1;
}

static void enc_ctx_pop(void) {
    if (g_cu264_cu.cuCtxPopCurrent_v2) {
        CUcontext popped = NULL;
        (void)g_cu264_cu.cuCtxPopCurrent_v2(&popped);
    }
}

static int enc_ensure_stage_tmp(Cu264EncCtx *c, size_t need_bytes) {
    if (c->d_stage_tmp && c->stage_tmp_cap >= need_bytes) return 0;
    if (c->d_stage_tmp) {
        g_cu264_cu.cuStreamSynchronize(c->stream);
        g_cu264_cu.cuMemFree_v2(c->d_stage_tmp);
        c->d_stage_tmp = 0;
        c->stage_tmp_cap = 0;
    }
    if (g_cu264_cu.cuMemAlloc_v2(&c->d_stage_tmp, need_bytes) != 0) return -1;
    c->stage_tmp_cap = need_bytes;
    return 0;
}

static int enc_launch_pad_nv12(Cu264EncCtx *c) {
    int orig_w = c->orig_w, orig_h = c->orig_h;
    int coded_w = c->width, coded_h = c->height;
    if (orig_w == coded_w && orig_h == coded_h) return 0;
    int cw = coded_w >> 1, ch = coded_h >> 1;
    void *args[6] = { &c->d_src_y, &c->d_src_uv, &orig_w, &orig_h, &coded_w, &coded_h };
    return (g_cu264_cu.cuLaunchKernel(
                c->fn_pad_nv12, (unsigned)((cw + 15) >> 4), (unsigned)((ch + 15) >> 4), 1,
                16, 16, 1, 0, c->stream, args, NULL) == 0) ? 0 : -1;
}

static int enc_copy_nv12_arrays_to_src(Cu264EncCtx *c, CUarray arr_y, CUarray arr_uv) {
    int orig_w = c->orig_w, orig_h = c->orig_h;
    size_t ow_c = (size_t)((orig_w + 1) >> 1);
    size_t oh_c = (size_t)((orig_h + 1) >> 1);

    Cu264CudaMemcpy2D cp_y;
    memset(&cp_y, 0, sizeof(cp_y));
    cp_y.srcMemoryType = CU264_MEMTYPE_ARRAY;
    cp_y.srcArray = arr_y;
    cp_y.dstMemoryType = CU264_MEMTYPE_DEVICE;
    cp_y.dstDevice = c->d_src_y;
    cp_y.dstPitch = (size_t)c->width;
    cp_y.WidthInBytes = (size_t)orig_w;
    cp_y.Height = (size_t)orig_h;
    if (g_cu264_cu.cuMemcpy2DAsync_v2(&cp_y, c->stream) != 0) return -1;

    Cu264CudaMemcpy2D cp_uv;
    memset(&cp_uv, 0, sizeof(cp_uv));
    cp_uv.srcMemoryType = CU264_MEMTYPE_ARRAY;
    cp_uv.srcArray = arr_uv;
    cp_uv.dstMemoryType = CU264_MEMTYPE_DEVICE;
    cp_uv.dstDevice = c->d_src_uv;
    cp_uv.dstPitch = (size_t)c->width;
    cp_uv.WidthInBytes = ow_c * 2u;
    cp_uv.Height = oh_c;
    if (g_cu264_cu.cuMemcpy2DAsync_v2(&cp_uv, c->stream) != 0) return -1;

    return enc_launch_pad_nv12(c);
}

static int enc_stage_from_ptrs(
    Cu264EncCtx *c,
    CUdeviceptr p0, CUdeviceptr p1, CUdeviceptr p2,
    int s0_in, int s1_in, int s2_in,
    int pix_fmt
) {
    int orig_w = c->orig_w, orig_h = c->orig_h;
    int coded_w = c->width, coded_h = c->height;
    int cw = coded_w >> 1, ch = coded_h >> 1;

    if (pix_fmt == CU264_FMT_NV12 || pix_fmt == CU264_FMT_YUV420P) {
        int is_i420 = (pix_fmt == CU264_FMT_YUV420P) ? 1 : 0;
        if (!p0 || !p1 || (is_i420 && !p2)) return -1;
        int s0 = (s0_in > 0) ? s0_in : orig_w;
        int s1 = (s1_in > 0) ? s1_in : (is_i420 ? ((orig_w + 1) >> 1) : s0);
        int s2 = (s2_in > 0) ? s2_in : s1;
        void *st_args[13] = {
            &p0, &p1, &p2, &c->d_src_y, &c->d_src_uv,
            &orig_w, &orig_h, &coded_w, &coded_h,
            &s0, &s1, &s2, &is_i420
        };
        return (g_cu264_cu.cuLaunchKernel(
                    c->fn_stage_yuv, (unsigned)((cw + 15) >> 4), (unsigned)((ch + 15) >> 4), 1,
                    16, 16, 1, 0, c->stream, st_args, NULL) == 0) ? 0 : -1;
    }

    if (pix_fmt == CU264_FMT_BGRA || pix_fmt == CU264_FMT_RGBA) {
        if (!p0) return -1;
        int is_rgba = (pix_fmt == CU264_FMT_RGBA) ? 1 : 0;
        int pitch = (s0_in > 0) ? s0_in : (orig_w * 4);
        void *rgb_args[9] = {
            &p0, &c->d_src_y, &c->d_src_uv,
            &orig_w, &orig_h, &coded_w, &coded_h,
            &pitch, &is_rgba
        };
        return (g_cu264_cu.cuLaunchKernel(
                    c->fn_stage_rgb, (unsigned)((cw + 15) >> 4), (unsigned)((ch + 15) >> 4), 1,
                    16, 16, 1, 0, c->stream, rgb_args, NULL) == 0) ? 0 : -1;
    }

    return -1;
}

static int enc_gfx_register(
    Cu264EncCtx *c, int kind, uint32_t id, int target, void *ptr, CUgraphicsResource *out_res
) {
    CUgraphicsResource res = NULL;
    CUresult rc = -1;
    if (kind == 0) {
        rc = g_cu264_cu.cuGraphicsGLRegisterImage(&res, id, (unsigned int)target, CU264_GRAPHICS_REGISTER_READ_ONLY);
    } else if (kind == 1) {
        rc = g_cu264_cu.cuGraphicsGLRegisterBuffer(&res, id, CU264_GRAPHICS_REGISTER_READ_ONLY);
    } else if (kind == 2 && g_cu264_cu.cuGraphicsD3D11RegisterResource) {
        rc = g_cu264_cu.cuGraphicsD3D11RegisterResource(&res, ptr, CU264_GRAPHICS_REGISTER_READ_ONLY);
    }
    if (rc != 0 || !res) return -1;

    int slot = -1;
    for (int i = 0; i < 64; i++) {
        if (!c->gfx_cache[i].used) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        slot = c->gfx_cache_next;
        c->gfx_cache_next = (c->gfx_cache_next + 1) & 63;
        if (c->gfx_cache[slot].used && c->gfx_cache[slot].res) {
            g_cu264_cu.cuGraphicsUnregisterResource(c->gfx_cache[slot].res);
        }
    }
    c->gfx_cache[slot].used = 1;
    c->gfx_cache[slot].kind = kind;
    c->gfx_cache[slot].id = id;
    c->gfx_cache[slot].target = target;
    c->gfx_cache[slot].ptr = ptr;
    c->gfx_cache[slot].res = res;
    *out_res = res;
    return 0;
}

static int enc_gfx_find_slot(const Cu264EncCtx *c, int kind, uint32_t id, int target, const void *ptr) {
    for (int i = 0; i < 64; i++) {
        if (!c->gfx_cache[i].used || c->gfx_cache[i].kind != kind) continue;
        if (kind == 0 && c->gfx_cache[i].id == id && c->gfx_cache[i].target == target) return i;
        if (kind == 1 && c->gfx_cache[i].id == id) return i;
        if (kind == 2 && c->gfx_cache[i].ptr == ptr) return i;
    }
    return -1;
}

static int enc_gfx_map_batch(
    Cu264EncCtx *c, int count, int kind,
    const uint32_t ids[3], const int targets[3], void *const ptrs[3],
    CUgraphicsResource out_res[3]
) {
    int slots[3] = {-1, -1, -1};
    int had_cached = 0;
    for (int i = 0; i < count; i++) {
        uint32_t id = ids ? ids[i] : 0u;
        int tgt = targets ? targets[i] : 0;
        void *ptr = ptrs ? ptrs[i] : NULL;
        int s = enc_gfx_find_slot(c, kind, id, tgt, ptr);
        if (s >= 0) {
            slots[i] = s;
            out_res[i] = c->gfx_cache[s].res;
            had_cached = 1;
        } else {
            if (enc_gfx_register(c, kind, id, tgt, ptr, &out_res[i]) != 0) return -1;
        }
    }
    if (g_cu264_cu.cuGraphicsMapResources((unsigned int)count, out_res, c->stream) == 0) return 0;
    if (!had_cached) return -1;

    /* Re-register invalidated handles once in case upstream recreated GL/D3D objects with the same ID */
    for (int i = 0; i < count; i++) {
        if (slots[i] >= 0 && c->gfx_cache[slots[i]].used) {
            g_cu264_cu.cuGraphicsUnregisterResource(c->gfx_cache[slots[i]].res);
            c->gfx_cache[slots[i]].used = 0;
            c->gfx_cache[slots[i]].res = NULL;
        }
        uint32_t id = ids ? ids[i] : 0u;
        int tgt = targets ? targets[i] : 0;
        void *ptr = ptrs ? ptrs[i] : NULL;
        if (enc_gfx_register(c, kind, id, tgt, ptr, &out_res[i]) != 0) return -1;
    }
    return (g_cu264_cu.cuGraphicsMapResources((unsigned int)count, out_res, c->stream) == 0) ? 0 : -1;
}

static int enc_fmt_plane_info(
    Cu264EncCtx *c, int pix_fmt,
    int *out_nplanes, size_t row_bytes[3], int rows[3]
) {
    int ow = c->orig_w, oh = c->orig_h;
    int ow_c = (ow + 1) >> 1;
    int oh_c = (oh + 1) >> 1;
    if (pix_fmt == CU264_FMT_NV12) {
        *out_nplanes = 2;
        row_bytes[0] = (size_t)ow;         rows[0] = oh;
        row_bytes[1] = (size_t)ow_c * 2u;  rows[1] = oh_c;
        row_bytes[2] = 0;                  rows[2] = 0;
        return 0;
    }
    if (pix_fmt == CU264_FMT_YUV420P) {
        *out_nplanes = 3;
        row_bytes[0] = (size_t)ow;   rows[0] = oh;
        row_bytes[1] = (size_t)ow_c; rows[1] = oh_c;
        row_bytes[2] = (size_t)ow_c; rows[2] = oh_c;
        return 0;
    }
    if (pix_fmt == CU264_FMT_BGRA || pix_fmt == CU264_FMT_RGBA) {
        *out_nplanes = 1;
        row_bytes[0] = (size_t)ow * 4u; rows[0] = oh;
        row_bytes[1] = 0;               rows[1] = 0;
        row_bytes[2] = 0;               rows[2] = 0;
        return 0;
    }
    return -1;
}

int cu264_enc_encode_device(
    void *enc,
    const Cu264DevInput *input,
    int force_idr,
    const uint8_t **out_buf,
    Cu264EncStats *out_stats
) {
    Cu264EncCtx *c = (Cu264EncCtx *)enc;
    if (!c || !input) return -1;
    if (input->pix_fmt != CU264_FMT_STAGED && !input->planes[0]) return -1;
    g_cu264_cu.cuCtxSetCurrent(c->cu_ctx);

    double t0 = cu264_mono_ms();
    if (input->cuda_stream) {
        CUstream ext_s = (CUstream)input->cuda_stream;
        if (g_cu264_cu.has_events && c->ev_ext_in && g_cu264_cu.cuStreamWaitEvent) {
            if (g_cu264_cu.cuEventRecord(c->ev_ext_in, ext_s) == 0) {
                g_cu264_cu.cuStreamWaitEvent(c->stream, c->ev_ext_in, 0);
            } else {
                g_cu264_cu.cuStreamSynchronize(ext_s);
            }
        } else {
            g_cu264_cu.cuStreamSynchronize(ext_s);
        }
    }

    if (input->pix_fmt == CU264_FMT_STAGED) {
        return enc_submit_gpu_frame(c, c->d_src_y, c->d_src_uv, t0, force_idr, out_buf, out_stats);
    }

    if (input->pix_fmt == CU264_FMT_NV12) {
        int s0 = (input->strides[0] > 0) ? input->strides[0] : c->orig_w;
        int s1 = (input->strides[1] > 0) ? input->strides[1] : s0;
        if (c->orig_w == c->width && c->orig_h == c->height && s0 == c->width && s1 == c->width) {
            if (!input->planes[1]) return -1;
            return enc_submit_gpu_frame(c, (CUdeviceptr)input->planes[0], (CUdeviceptr)input->planes[1],
                                        t0, force_idr, out_buf, out_stats);
        }
    }

    if (enc_stage_from_ptrs(
            c,
            (CUdeviceptr)input->planes[0],
            (CUdeviceptr)input->planes[1],
            (CUdeviceptr)input->planes[2],
            input->strides[0], input->strides[1], input->strides[2],
            input->pix_fmt) != 0) {
        return -1;
    }
    return enc_submit_gpu_frame(c, c->d_src_y, c->d_src_uv, t0, force_idr, out_buf, out_stats);
}

int cu264_enc_gl_available(void *enc) {
    Cu264EncCtx *c = (Cu264EncCtx *)enc;
    if (!c || !g_cu264_cu.ready || !g_cu264_cu.has_gl_interop) return 0;
    if (!g_cu264_cu.cuGLGetDevices_v2) return 1;
    unsigned int cnt = 0;
    CUdevice devs[16];
    if (g_cu264_cu.cuGLGetDevices_v2(&cnt, devs, 16u, CU264_GL_DEVICE_LIST_ALL) != 0 || cnt == 0) {
        return 0;
    }
    for (unsigned int i = 0; i < cnt && i < 16u; i++) {
        if (devs[i] == c->cu_dev) return 1;
    }
    return 0;
}

int cu264_enc_stage_gl_textures(
    void *enc,
    const uint32_t tex_ids[3],
    const int targets[3],
    int pix_fmt
) {
    Cu264EncCtx *c = (Cu264EncCtx *)enc;
    if (!c || !tex_ids || !g_cu264_cu.ready || !g_cu264_cu.has_gl_interop) return -1;

    int nplanes = 0;
    size_t row_bytes[3] = {0, 0, 0};
    int rows[3] = {0, 0, 0};
    if (enc_fmt_plane_info(c, pix_fmt, &nplanes, row_bytes, rows) != 0) return -1;

    int tgts[3];
    for (int i = 0; i < nplanes; i++) {
        if (tex_ids[i] == 0u) return -1;
        tgts[i] = (targets && targets[i] != 0) ? targets[i] : CU264_GL_TARGET_2D;
    }

    if (enc_ctx_push(c) != 0) return -1;

    CUgraphicsResource res[3] = {NULL, NULL, NULL};
    if (enc_gfx_map_batch(c, nplanes, 0, tex_ids, tgts, NULL, res) != 0) {
        enc_ctx_pop();
        return -1;
    }

    int rc = -1;
    CUarray arr[3] = {NULL, NULL, NULL};
    for (int i = 0; i < nplanes; i++) {
        if (g_cu264_cu.cuGraphicsSubResourceGetMappedArray(&arr[i], res[i], 0u, 0u) != 0 || !arr[i]) {
            goto unmap;
        }
    }

    if (pix_fmt == CU264_FMT_NV12) {
        rc = enc_copy_nv12_arrays_to_src(c, arr[0], arr[1]);
    } else if (pix_fmt == CU264_FMT_YUV420P) {
        size_t sz0 = row_bytes[0] * (size_t)rows[0];
        size_t off1 = (sz0 + 255u) & ~(size_t)255u;
        size_t sz1 = row_bytes[1] * (size_t)rows[1];
        size_t off2 = (off1 + sz1 + 255u) & ~(size_t)255u;
        size_t sz2 = row_bytes[2] * (size_t)rows[2];
        size_t total = off2 + sz2;
        if (enc_ensure_stage_tmp(c, total) != 0) goto unmap;
        size_t offs[3];
        offs[0] = 0;
        offs[1] = off1;
        offs[2] = off2;
        for (int i = 0; i < 3; i++) {
            Cu264CudaMemcpy2D cp;
            memset(&cp, 0, sizeof(cp));
            cp.srcMemoryType = CU264_MEMTYPE_ARRAY;
            cp.srcArray = arr[i];
            cp.dstMemoryType = CU264_MEMTYPE_DEVICE;
            cp.dstDevice = c->d_stage_tmp + (CUdeviceptr)offs[i];
            cp.dstPitch = row_bytes[i];
            cp.WidthInBytes = row_bytes[i];
            cp.Height = (size_t)rows[i];
            if (g_cu264_cu.cuMemcpy2DAsync_v2(&cp, c->stream) != 0) goto unmap;
        }
        rc = enc_stage_from_ptrs(
            c, c->d_stage_tmp, c->d_stage_tmp + (CUdeviceptr)off1, c->d_stage_tmp + (CUdeviceptr)off2,
            (int)row_bytes[0], (int)row_bytes[1], (int)row_bytes[2], CU264_FMT_YUV420P);
    } else {
        size_t total = row_bytes[0] * (size_t)rows[0];
        if (enc_ensure_stage_tmp(c, total) != 0) goto unmap;
        Cu264CudaMemcpy2D cp;
        memset(&cp, 0, sizeof(cp));
        cp.srcMemoryType = CU264_MEMTYPE_ARRAY;
        cp.srcArray = arr[0];
        cp.dstMemoryType = CU264_MEMTYPE_DEVICE;
        cp.dstDevice = c->d_stage_tmp;
        cp.dstPitch = row_bytes[0];
        cp.WidthInBytes = row_bytes[0];
        cp.Height = (size_t)rows[0];
        if (g_cu264_cu.cuMemcpy2DAsync_v2(&cp, c->stream) != 0) goto unmap;
        rc = enc_stage_from_ptrs(c, c->d_stage_tmp, 0, 0, (int)row_bytes[0], 0, 0, pix_fmt);
    }

unmap:
    (void)g_cu264_cu.cuGraphicsUnmapResources((unsigned int)nplanes, res, c->stream);
    enc_ctx_pop();
    return rc;
}

int cu264_enc_encode_gl_textures(
    void *enc,
    const uint32_t tex_ids[3],
    const int targets[3],
    int pix_fmt,
    int force_idr,
    const uint8_t **out_buf,
    Cu264EncStats *out_stats
) {
    if (cu264_enc_stage_gl_textures(enc, tex_ids, targets, pix_fmt) != 0) return -1;
    Cu264DevInput dev;
    memset(&dev, 0, sizeof(dev));
    dev.pix_fmt = CU264_FMT_STAGED;
    return cu264_enc_encode_device(enc, &dev, force_idr, out_buf, out_stats);
}

int cu264_enc_stage_gl_buffer(
    void *enc,
    uint32_t buffer_id,
    const size_t plane_offsets[3],
    const int plane_strides[3],
    int pix_fmt
) {
    Cu264EncCtx *c = (Cu264EncCtx *)enc;
    if (!c || buffer_id == 0u || !g_cu264_cu.ready || !g_cu264_cu.has_gl_interop) return -1;

    int nplanes = 0;
    size_t row_bytes[3] = {0, 0, 0};
    int rows[3] = {0, 0, 0};
    if (enc_fmt_plane_info(c, pix_fmt, &nplanes, row_bytes, rows) != 0) return -1;

    if (enc_ctx_push(c) != 0) return -1;

    uint32_t ids[3] = {buffer_id, 0u, 0u};
    int tgts[3] = {0, 0, 0};
    CUgraphicsResource res[3] = {NULL, NULL, NULL};
    if (enc_gfx_map_batch(c, 1, 1, ids, tgts, NULL, res) != 0) {
        enc_ctx_pop();
        return -1;
    }

    int rc = -1;
    CUdeviceptr base = 0;
    size_t mapped_sz = 0;
    if (g_cu264_cu.cuGraphicsResourceGetMappedPointer_v2(&base, &mapped_sz, res[0]) != 0 || !base) {
        goto unmap;
    }

    int strides[3] = {0, 0, 0};
    CUdeviceptr ptrs[3] = {0, 0, 0};
    size_t cur_off = 0;
    for (int i = 0; i < nplanes; i++) {
        size_t off = plane_offsets ? plane_offsets[i] : cur_off;
        int st = (plane_strides && plane_strides[i] > 0)
               ? plane_strides[i]
               : ((i == 1 && pix_fmt == CU264_FMT_NV12) ? strides[0] : (int)row_bytes[i]);
        if ((size_t)st < row_bytes[i]) goto unmap;
        size_t span = (rows[i] > 0) ? ((size_t)(rows[i] - 1) * (size_t)st + row_bytes[i]) : 0u;
        if (off > mapped_sz || span > mapped_sz - off) goto unmap;
        ptrs[i] = base + (CUdeviceptr)off;
        strides[i] = st;
        cur_off = off + (size_t)rows[i] * (size_t)st;
    }

    rc = enc_stage_from_ptrs(c, ptrs[0], ptrs[1], ptrs[2], strides[0], strides[1], strides[2], pix_fmt);

unmap:
    (void)g_cu264_cu.cuGraphicsUnmapResources(1u, res, c->stream);
    enc_ctx_pop();
    return rc;
}

int cu264_enc_stage_dmabuf(
    void *enc,
    const int fds[3],
    const size_t plane_offsets[3],
    const int plane_strides[3],
    const size_t plane_sizes[3],
    int pix_fmt
) {
#ifdef _WIN32
    (void)enc; (void)fds; (void)plane_offsets; (void)plane_strides; (void)plane_sizes; (void)pix_fmt;
    return -1;
#else
    Cu264EncCtx *c = (Cu264EncCtx *)enc;
    if (!c || !fds || !g_cu264_cu.ready || !g_cu264_cu.has_ext_mem) return -1;

    int nplanes = 0;
    size_t row_bytes[3] = {0, 0, 0};
    int rows[3] = {0, 0, 0};
    if (enc_fmt_plane_info(c, pix_fmt, &nplanes, row_bytes, rows) != 0) return -1;

    int strides[3] = {0, 0, 0};
    int uniq_fd[3] = {-1, -1, -1};
    size_t uniq_sz[3] = {0, 0, 0};
    int plane_uniq[3] = {0, 0, 0};
    int n_uniq = 0;

    for (int i = 0; i < nplanes; i++) {
        if (fds[i] < 0) return -1;
        size_t off = plane_offsets ? plane_offsets[i] : 0u;
        int st = (plane_strides && plane_strides[i] > 0)
               ? plane_strides[i]
               : ((i == 1 && pix_fmt == CU264_FMT_NV12) ? strides[0] : (int)row_bytes[i]);
        if ((size_t)st < row_bytes[i]) return -1;
        size_t span = (rows[i] > 0) ? ((size_t)(rows[i] - 1) * (size_t)st + row_bytes[i]) : 0u;
        size_t declared = (plane_sizes && plane_sizes[i] > off + span) ? plane_sizes[i] : (off + span);
        strides[i] = st;

        int u = -1;
        for (int j = 0; j < n_uniq; j++) {
            if (uniq_fd[j] == fds[i]) {
                u = j;
                break;
            }
        }
        if (u < 0) {
            u = n_uniq++;
            uniq_fd[u] = fds[i];
            uniq_sz[u] = declared;
        } else if (declared > uniq_sz[u]) {
            uniq_sz[u] = declared;
        }
        plane_uniq[i] = u;
    }

    if (enc_ctx_push(c) != 0) return -1;

    CUexternalMemory ext[3] = {NULL, NULL, NULL};
    CUdeviceptr base[3] = {0, 0, 0};
    int rc = -1;

    for (int u = 0; u < n_uniq; u++) {
        int dup_fd = dup(uniq_fd[u]);
        if (dup_fd < 0) goto cleanup;

        Cu264CudaExtMemHandleDesc hdesc;
        memset(&hdesc, 0, sizeof(hdesc));
        hdesc.type = CU264_EXTMEM_HANDLE_DMABUF_FD;
        hdesc.handle.fd = dup_fd;
        hdesc.size = (unsigned long long)uniq_sz[u];
        if (g_cu264_cu.cuImportExternalMemory(&ext[u], &hdesc) != 0 || !ext[u]) {
            close(dup_fd);
            ext[u] = NULL;
            goto cleanup;
        }

        Cu264CudaExtMemBufDesc bdesc;
        memset(&bdesc, 0, sizeof(bdesc));
        bdesc.offset = 0;
        bdesc.size = (unsigned long long)uniq_sz[u];
        if (g_cu264_cu.cuExternalMemoryGetMappedBuffer(&base[u], ext[u], &bdesc) != 0 || !base[u]) {
            base[u] = 0;
            goto cleanup;
        }
    }

    CUdeviceptr ptrs[3] = {0, 0, 0};
    for (int i = 0; i < nplanes; i++) {
        size_t off = plane_offsets ? plane_offsets[i] : 0u;
        ptrs[i] = base[plane_uniq[i]] + (CUdeviceptr)off;
    }

    if (enc_stage_from_ptrs(c, ptrs[0], ptrs[1], ptrs[2], strides[0], strides[1], strides[2], pix_fmt) == 0) {
        if (g_cu264_cu.cuStreamSynchronize(c->stream) == 0) rc = 0;
    }

cleanup:
    for (int u = 0; u < n_uniq; u++) {
        if (base[u]) g_cu264_cu.cuMemFree_v2(base[u]);
        if (ext[u]) g_cu264_cu.cuDestroyExternalMemory(ext[u]);
    }
    enc_ctx_pop();
    return rc;
#endif
}

int cu264_enc_device_luid(void *enc, uint8_t luid_out[8], uint32_t *node_mask_out) {
    Cu264EncCtx *c = (Cu264EncCtx *)enc;
    if (!c || !luid_out || !g_cu264_cu.ready || !g_cu264_cu.cuDeviceGetLuid) return -1;
    char luid[8] = {0};
    unsigned int mask = 0;
    if (g_cu264_cu.cuDeviceGetLuid(luid, &mask, c->cu_dev) != 0) return -1;
    memcpy(luid_out, luid, 8);
    if (node_mask_out) *node_mask_out = (uint32_t)mask;
    return 0;
}

int cu264_enc_stage_d3d11_resource(void *enc, void *d3d11_resource, int pix_fmt) {
#ifndef _WIN32
    (void)enc; (void)d3d11_resource; (void)pix_fmt;
    return -1;
#else
    Cu264EncCtx *c = (Cu264EncCtx *)enc;
    if (!c || !d3d11_resource || pix_fmt != CU264_FMT_NV12 ||
        !g_cu264_cu.ready || !g_cu264_cu.cuGraphicsD3D11RegisterResource ||
        !g_cu264_cu.cuGraphicsMapResources || !g_cu264_cu.cuGraphicsUnmapResources ||
        !g_cu264_cu.cuGraphicsSubResourceGetMappedArray || !g_cu264_cu.cuArrayGetPlane ||
        !g_cu264_cu.cuMemcpy2DAsync_v2 || !g_cu264_cu.cuGraphicsUnregisterResource) {
        return -1;
    }
    if (enc_ctx_push(c) != 0) return -1;

    void *ptrs[3] = {d3d11_resource, NULL, NULL};
    CUgraphicsResource res[3] = {NULL, NULL, NULL};
    if (enc_gfx_map_batch(c, 1, 2, NULL, NULL, ptrs, res) != 0) {
        enc_ctx_pop();
        return -1;
    }

    int rc = -1;
    CUarray root = NULL, arr_y = NULL, arr_uv = NULL;
    if (g_cu264_cu.cuGraphicsSubResourceGetMappedArray(&root, res[0], 0u, 0u) == 0 && root &&
        g_cu264_cu.cuArrayGetPlane(&arr_y, root, 0u) == 0 && arr_y &&
        g_cu264_cu.cuArrayGetPlane(&arr_uv, root, 1u) == 0 && arr_uv) {
        if (enc_copy_nv12_arrays_to_src(c, arr_y, arr_uv) == 0 &&
            g_cu264_cu.cuStreamSynchronize(c->stream) == 0) {
            rc = 0;
        }
    }
    (void)g_cu264_cu.cuGraphicsUnmapResources(1u, res, c->stream);
    enc_ctx_pop();
    return rc;
#endif
}

int cu264_enc_stage_d3d11_handle(void *enc, uint64_t handle_val, int is_nt_handle, int pix_fmt) {
#ifndef _WIN32
    (void)enc; (void)handle_val; (void)is_nt_handle; (void)pix_fmt;
    return -1;
#else
    Cu264EncCtx *c = (Cu264EncCtx *)enc;
    if (!c || !handle_val || pix_fmt != CU264_FMT_NV12 ||
        !g_cu264_cu.ready || !g_cu264_cu.has_ext_mipmap) {
        return -1;
    }
    if (enc_ctx_push(c) != 0) return -1;

    int slot = -1;
    for (int i = 0; i < 32; i++) {
        if (c->d3d_ext_cache[i].used &&
            c->d3d_ext_cache[i].handle_val == handle_val &&
            c->d3d_ext_cache[i].is_nt == (is_nt_handle ? 1 : 0)) {
            slot = i;
            break;
        }
    }

    if (slot < 0) {
        Cu264CudaExtMemHandleDesc hdesc;
        memset(&hdesc, 0, sizeof(hdesc));
        hdesc.type = is_nt_handle ? CU264_EXTMEM_HANDLE_D3D11_RES : CU264_EXTMEM_HANDLE_D3D11_KMT;
        hdesc.handle.win32.handle = (void *)(uintptr_t)handle_val;
        hdesc.size = (unsigned long long)((size_t)c->orig_w * (size_t)c->orig_h * 3u / 2u);
        hdesc.flags = CU264_EXTMEM_DEDICATED;

        CUexternalMemory ext_mem = NULL;
        CUmipmappedArray mipmap = NULL;
        CUarray root = NULL, arr_y = NULL, arr_uv = NULL;
        if (g_cu264_cu.cuImportExternalMemory(&ext_mem, &hdesc) != 0 || !ext_mem) {
            enc_ctx_pop();
            return -1;
        }

        Cu264CudaExtMemMipmapDesc mdesc;
        memset(&mdesc, 0, sizeof(mdesc));
        mdesc.offset = 0;
        mdesc.arrayDesc.Width = (size_t)c->orig_w;
        mdesc.arrayDesc.Height = (size_t)c->orig_h;
        mdesc.arrayDesc.Depth = 1u;
        mdesc.arrayDesc.Format = CU264_AD_FORMAT_NV12;
        mdesc.arrayDesc.NumChannels = 1u;
        mdesc.numLevels = 1u;

        if (g_cu264_cu.cuExternalMemoryGetMappedMipmappedArray(&mipmap, ext_mem, &mdesc) != 0 || !mipmap ||
            g_cu264_cu.cuMipmappedArrayGetLevel(&root, mipmap, 0u) != 0 || !root ||
            g_cu264_cu.cuArrayGetPlane(&arr_y, root, 0u) != 0 || !arr_y ||
            g_cu264_cu.cuArrayGetPlane(&arr_uv, root, 1u) != 0 || !arr_uv) {
            if (mipmap) g_cu264_cu.cuMipmappedArrayDestroy(mipmap);
            g_cu264_cu.cuDestroyExternalMemory(ext_mem);
            enc_ctx_pop();
            return -1;
        }

        for (int i = 0; i < 32; i++) {
            if (!c->d3d_ext_cache[i].used) {
                slot = i;
                break;
            }
        }
        if (slot < 0) {
            slot = c->d3d_ext_next;
            c->d3d_ext_next = (c->d3d_ext_next + 1) & 31;
            if (c->d3d_ext_cache[slot].used) {
                g_cu264_cu.cuStreamSynchronize(c->stream);
                if (c->d3d_ext_cache[slot].mipmap) {
                    g_cu264_cu.cuMipmappedArrayDestroy(c->d3d_ext_cache[slot].mipmap);
                }
                if (c->d3d_ext_cache[slot].ext_mem) {
                    g_cu264_cu.cuDestroyExternalMemory(c->d3d_ext_cache[slot].ext_mem);
                }
            }
        }
        c->d3d_ext_cache[slot].used = 1;
        c->d3d_ext_cache[slot].handle_val = handle_val;
        c->d3d_ext_cache[slot].is_nt = is_nt_handle ? 1 : 0;
        c->d3d_ext_cache[slot].ext_mem = ext_mem;
        c->d3d_ext_cache[slot].mipmap = mipmap;
        c->d3d_ext_cache[slot].arr_y = arr_y;
        c->d3d_ext_cache[slot].arr_uv = arr_uv;
    }

    int rc = -1;
    if (enc_copy_nv12_arrays_to_src(c, c->d3d_ext_cache[slot].arr_y, c->d3d_ext_cache[slot].arr_uv) == 0 &&
        g_cu264_cu.cuStreamSynchronize(c->stream) == 0) {
        rc = 0;
    }
    enc_ctx_pop();
    return rc;
#endif
}

int cu264_enc_encode_nv12(
    void *enc,
    const uint8_t *y_plane, int y_stride,
    const uint8_t *uv_plane, int uv_stride,
    int force_idr,
    const uint8_t **out_buf,
    Cu264EncStats *out_stats
) {
    Cu264EncCtx *c = (Cu264EncCtx *)enc;
    if (!c || !y_plane || !uv_plane) return -1;
    g_cu264_cu.cuCtxSetCurrent(c->cu_ctx);

    double t0 = cu264_mono_ms();
    stage_luma_padded(c, y_plane, y_stride);

    int w = c->width, h = c->height;
    int cw_bytes = c->orig_w;
    int ch_rows = (c->orig_h + 1) >> 1;
    int ch = h >> 1;
    if (cw_bytes == w && uv_stride == w) {
        memcpy(c->h_src_uv, uv_plane, (size_t)w * ch_rows);
    } else {
        for (int y = 0; y < ch_rows; y++) {
            memcpy(c->h_src_uv + (size_t)y * w, uv_plane + (size_t)y * uv_stride, (size_t)cw_bytes);
            if (w > cw_bytes) {
                uint8_t lu = c->h_src_uv[(size_t)y * w + cw_bytes - 2];
                uint8_t lv = c->h_src_uv[(size_t)y * w + cw_bytes - 1];
                for (int x = cw_bytes; x < w; x += 2) {
                    c->h_src_uv[(size_t)y * w + x + 0] = lu;
                    c->h_src_uv[(size_t)y * w + x + 1] = lv;
                }
            }
        }
    }
    for (int y = ch_rows; y < ch; y++) {
        memcpy(c->h_src_uv + (size_t)y * w, c->h_src_uv + (size_t)(ch_rows - 1) * w, (size_t)w);
    }

    return enc_submit_staged_frame(c, t0, force_idr, out_buf, out_stats);
}

int cu264_enc_encode_yuv420p(
    void *enc,
    const uint8_t *y_plane, int y_stride,
    const uint8_t *u_plane, int u_stride,
    const uint8_t *v_plane, int v_stride,
    int force_idr,
    const uint8_t **out_buf,
    Cu264EncStats *out_stats
) {
    Cu264EncCtx *c = (Cu264EncCtx *)enc;
    if (!c || !y_plane || !u_plane || !v_plane) return -1;
    g_cu264_cu.cuCtxSetCurrent(c->cu_ctx);

    double t0 = cu264_mono_ms();
    stage_luma_padded(c, y_plane, y_stride);

    int w = c->width, h = c->height;
    int cw_c = (c->orig_w + 1) >> 1;
    int ch_rows = (c->orig_h + 1) >> 1;
    int ch = h >> 1;
    for (int y = 0; y < ch_rows; y++) {
        const uint8_t *ur = u_plane + (size_t)y * u_stride;
        const uint8_t *vr = v_plane + (size_t)y * v_stride;
        uint8_t *uv = c->h_src_uv + (size_t)y * w;
        int x = 0;
        for (; x + 4 <= cw_c; x += 4) {
            uv[2 * x + 0] = ur[x + 0]; uv[2 * x + 1] = vr[x + 0];
            uv[2 * x + 2] = ur[x + 1]; uv[2 * x + 3] = vr[x + 1];
            uv[2 * x + 4] = ur[x + 2]; uv[2 * x + 5] = vr[x + 2];
            uv[2 * x + 6] = ur[x + 3]; uv[2 * x + 7] = vr[x + 3];
        }
        for (; x < cw_c; x++) {
            uv[2 * x + 0] = ur[x];
            uv[2 * x + 1] = vr[x];
        }
        uint8_t lu = ur[cw_c - 1], lv = vr[cw_c - 1];
        for (int px = cw_c * 2; px < w; px += 2) {
            uv[px + 0] = lu;
            uv[px + 1] = lv;
        }
    }
    for (int y = ch_rows; y < ch; y++) {
        memcpy(c->h_src_uv + (size_t)y * w, c->h_src_uv + (size_t)(ch_rows - 1) * w, (size_t)w);
    }

    return enc_submit_staged_frame(c, t0, force_idr, out_buf, out_stats);
}

void cu264_enc_destroy(void *enc) {
    Cu264EncCtx *c = (Cu264EncCtx *)enc;
    if (!c) return;
    if (c->cu_ctx && g_cu264_cu.ready) {
        g_cu264_cu.cuCtxSetCurrent(c->cu_ctx);
        if (c->stream) g_cu264_cu.cuStreamSynchronize(c->stream);
        if (c->d2h_stream) g_cu264_cu.cuStreamSynchronize(c->d2h_stream);
    }
    free(c->out_buf);
    free(c->nz_y);
    free(c->nz_u);
    free(c->nz_v);
    free(c->mvs);
    free(c->mb_is_intra);
    free(c->i4_top);
    free(c->cabac_mb_skip);
    free(c->cabac_mb_kind);
    free(c->cabac_chroma_mode);
    free(c->cabac_cbp);
    free(c->cabac_mvd);
    free(c->cabac_t8x8);
    if (g_cu264_cu.ready) {
        for (int i = 0; i < 64; i++) {
            if (c->gfx_cache[i].used && c->gfx_cache[i].res && g_cu264_cu.cuGraphicsUnregisterResource) {
                g_cu264_cu.cuGraphicsUnregisterResource(c->gfx_cache[i].res);
            }
        }
        for (int i = 0; i < 32; i++) {
            if (c->d3d_ext_cache[i].used) {
                if (c->d3d_ext_cache[i].mipmap && g_cu264_cu.cuMipmappedArrayDestroy) {
                    g_cu264_cu.cuMipmappedArrayDestroy(c->d3d_ext_cache[i].mipmap);
                }
                if (c->d3d_ext_cache[i].ext_mem && g_cu264_cu.cuDestroyExternalMemory) {
                    g_cu264_cu.cuDestroyExternalMemory(c->d3d_ext_cache[i].ext_mem);
                }
            }
        }
        destroy_enc_graphs(c);
        if (c->d_stage_tmp) g_cu264_cu.cuMemFree_v2(c->d_stage_tmp);
        if (c->h_src_y) g_cu264_cu.cuMemFreeHost(c->h_src_y);
        if (c->h_src_uv) g_cu264_cu.cuMemFreeHost(c->h_src_uv);
        if (c->h_meta) g_cu264_cu.cuMemFreeHost(c->h_meta);
        if (c->h_nz_blocks) g_cu264_cu.cuMemFreeHost(c->h_nz_blocks);
        if (c->d_src_y) g_cu264_cu.cuMemFree_v2(c->d_src_y);
        if (c->d_src_uv) g_cu264_cu.cuMemFree_v2(c->d_src_uv);
        if (c->d_ref_y) g_cu264_cu.cuMemFree_v2(c->d_ref_y);
        if (c->d_ref_u) g_cu264_cu.cuMemFree_v2(c->d_ref_u);
        if (c->d_ref_v) g_cu264_cu.cuMemFree_v2(c->d_ref_v);
        if (c->d_rec_y) g_cu264_cu.cuMemFree_v2(c->d_rec_y);
        if (c->d_rec_u) g_cu264_cu.cuMemFree_v2(c->d_rec_u);
        if (c->d_rec_v) g_cu264_cu.cuMemFree_v2(c->d_rec_v);
        if (c->d_meta) g_cu264_cu.cuMemFree_v2(c->d_meta);
        if (c->d_prev_meta) g_cu264_cu.cuMemFree_v2(c->d_prev_meta);
        if (c->d_eff_qp) g_cu264_cu.cuMemFree_v2(c->d_eff_qp);
        if (c->d_nz_blocks) g_cu264_cu.cuMemFree_v2(c->d_nz_blocks);
        if (c->d_scalar) g_cu264_cu.cuMemFree_v2(c->d_scalar);
        if (c->d_wave_state) g_cu264_cu.cuMemFree_v2(c->d_wave_state);
        if (c->ev_ext_in && g_cu264_cu.has_events) g_cu264_cu.cuEventDestroy_v2(c->ev_ext_in);
        if (c->ev_enc_done && g_cu264_cu.has_events) g_cu264_cu.cuEventDestroy_v2(c->ev_enc_done);
        if (c->d2h_stream) g_cu264_cu.cuStreamDestroy_v2(c->d2h_stream);
        if (c->stream) g_cu264_cu.cuStreamDestroy_v2(c->stream);
        if (c->cu_mod) g_cu264_cu.cuModuleUnload(c->cu_mod);
        if (c->cu_ctx) cu264_ctx_release(c->cu_dev, c->cu_ctx, c->cu_is_primary);
    }
    free(c);
}
