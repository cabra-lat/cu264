/*
 * cu264 CUDA H.264 Constrained Baseline Decoder v1
 * Parses Annex-B NAL/SPS/PPS/Slices/CAVLC on CPU & reconstructs on CUDA GPU
 * Supports: I_4x4, I_16x16, I_PCM, P_Skip, P_16x16/16x8/8x16/8x8/8x4/4x8/4x4,
 *           6-tap qpel MC, multi-ref DPB (up to 16), ITU-T in-loop deblocking.
 * Copyright (C) 2026 cabra-lat
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cu264.h"
#include "cu264_cuda.h"
#include "cu264_tables.h"
#include "cu264_cabac.h"

/* ── Fast RBSP BitReader ── */
typedef struct {
    const uint8_t *data;
    int bit_pos;
    int rbsp_bits;
    int rbsp_len;
} Cu264BitReader;

static int compute_rbsp_bits(const uint8_t *rbsp, int rbsp_len) {
    int i = rbsp_len - 1;
    while (i >= 0 && rbsp[i] == 0) i--;
    if (i < 0) return 0;
    uint8_t b = rbsp[i];
    int tz = cu264_ctz32((unsigned)b); // 0..7 from LSB
    return i * 8 + (7 - tz);
}

static inline void br_init(Cu264BitReader *br, const uint8_t *rbsp, int rbsp_len) {
    br->data = rbsp;
    br->bit_pos = 0;
    br->rbsp_bits = compute_rbsp_bits(rbsp, rbsp_len);
    br->rbsp_len = rbsp_len;
}

static inline int br_more_rbsp_data(const Cu264BitReader *br) {
    return br->bit_pos < br->rbsp_bits;
}

static inline uint32_t br_peek_bits(const Cu264BitReader *br, int n) {
    if (n <= 0) return 0;
    uint32_t val = 0;
    int pos = br->bit_pos;
    int maxb = br->rbsp_bits + 8; // safely allow reading up to byte end
    for (int i = 0; i < n; i++) {
        int bpos = pos + i;
        int bit = 0;
        if (bpos < maxb) {
            bit = (br->data[bpos >> 3] >> (7 - (bpos & 7))) & 1;
        }
        val = (val << 1) | (uint32_t)bit;
    }
    return val;
}

static inline uint32_t br_get_bits(Cu264BitReader *br, int n) {
    uint32_t v = br_peek_bits(br, n);
    br->bit_pos += n;
    return v;
}

static inline uint32_t br_get_ue(Cu264BitReader *br) {
    int lz = 0;
    while (lz < 32 && br_get_bits(br, 1) == 0) lz++;
    if (lz == 0) return 0;
    uint32_t suf = br_get_bits(br, lz);
    return ((1u << lz) - 1u) + suf;
}

static inline int br_get_se(Cu264BitReader *br) {
    uint32_t u = br_get_ue(br);
    if (u == 0) return 0;
    return (u & 1u) ? (int)((u + 1u) >> 1) : -(int)(u >> 1);
}

static inline uint32_t br_get_te(Cu264BitReader *br, int range) {
    if (range <= 0) return 0;
    if (range == 1) return 1u - br_get_bits(br, 1);
    return br_get_ue(br);
}

/* ── CAVLC Lookup Tables (Exact Match against cu264_tables.h) ── */
typedef struct {
    int ready;
    // Fast decode for prefix length <= 16 via sorted entry list
} CavlcLut;

static int vlc_match_coeff_token(Cu264BitReader *br, int vlc_idx, int *out_tc, int *out_t1) {
    if (vlc_idx < 0) {
        for (int tc = 0; tc <= 4; tc++) {
            for (int t1 = 0; t1 <= 3 && t1 <= tc; t1++) {
                Cu264Vlc v = g_chroma_dc_ct_vlc[tc][t1];
                if (v.len > 0 && br_peek_bits(br, v.len) == v.code) {
                    br->bit_pos += v.len;
                    *out_tc = tc;
                    *out_t1 = t1;
                    return 0;
                }
            }
        }
        return -1;
    }
    if (vlc_idx >= 3) {
        uint32_t code = br_get_bits(br, 6);
        if (code == 3) {
            *out_tc = 0;
            *out_t1 = 0;
        } else {
            *out_tc = (int)(code >> 2) + 1;
            *out_t1 = (int)(code & 3u);
        }
        return 0;
    }
    uint32_t p16 = br_peek_bits(br, 16);
    for (int tc = 0; tc <= 16; tc++) {
        for (int t1 = 0; t1 <= 3 && t1 <= tc; t1++) {
            Cu264Vlc v = g_coeff_token_vlc[vlc_idx][tc][t1];
            if (v.len > 0 && ((p16 >> (16 - v.len)) == v.code)) {
                br->bit_pos += v.len;
                *out_tc = tc;
                *out_t1 = t1;
                return 0;
            }
        }
    }
    return -1;
}

static int vlc_decode_total_zeros(Cu264BitReader *br, int tc, int max_coeff) {
    if (tc >= max_coeff) return 0;
    uint32_t p16 = br_peek_bits(br, 16);
    int max_tz = max_coeff - tc;
    if (max_coeff <= 4) {
        for (int tz = 0; tz <= max_tz; tz++) {
            Cu264Vlc v = g_chroma_dc_tz_vlc[tc - 1][tz];
            if (v.len > 0 && ((p16 >> (16 - v.len)) == v.code)) {
                br->bit_pos += v.len;
                return tz;
            }
        }
    } else {
        for (int tz = 0; tz <= max_tz; tz++) {
            Cu264Vlc v = g_total_zeros_vlc[tc - 1][tz];
            if (v.len > 0 && ((p16 >> (16 - v.len)) == v.code)) {
                br->bit_pos += v.len;
                return tz;
            }
        }
    }
    return -1;
}

static int vlc_decode_run_before(Cu264BitReader *br, int zeros_left) {
    int zl_idx = (zeros_left > 7 ? 7 : zeros_left) - 1;
    int max_rb = (zeros_left < 14) ? zeros_left : 14;
    uint32_t p16 = br_peek_bits(br, 16);
    for (int rb = 0; rb <= max_rb; rb++) {
        Cu264Vlc v = g_run_before_vlc[zl_idx][rb];
        if (v.len > 0 && ((p16 >> (16 - v.len)) == v.code)) {
            br->bit_pos += v.len;
            return rb;
        }
    }
    return -1;
}

static int decode_cavlc_block(Cu264BitReader *br, int16_t *out_blk, int start, int max_coeff, int nC) {
    int vlc_idx;
    if (nC < 0) vlc_idx = -1;
    else if (nC < 2) vlc_idx = 0;
    else if (nC < 4) vlc_idx = 1;
    else if (nC < 8) vlc_idx = 2;
    else vlc_idx = 3;

    int tc = 0, t1 = 0;
    if (vlc_match_coeff_token(br, vlc_idx, &tc, &t1) < 0) return -1;
    if (tc == 0) {
        for (int i = 0; i < max_coeff; i++) out_blk[start + i] = 0;
        return 0;
    }
    if (tc > max_coeff) return -1;

    int16_t levels[16];
    for (int i = 0; i < t1; i++) {
        uint32_t sign = br_get_bits(br, 1);
        levels[i] = sign ? -1 : 1;
    }

    int suffix_len = (tc > 10 && t1 < 3) ? 1 : 0;
    for (int i = t1; i < tc; i++) {
        int level_prefix = 0;
        while (level_prefix < 32 && br_get_bits(br, 1) == 0) level_prefix++;
        int level_suffix_size = suffix_len;
        if (level_prefix == 14 && suffix_len == 0) level_suffix_size = 4;
        else if (level_prefix >= 15) level_suffix_size = level_prefix - 3;

        int level_suffix = (level_suffix_size > 0) ? (int)br_get_bits(br, level_suffix_size) : 0;
        int lp_clamped = (level_prefix < 15) ? level_prefix : 15;
        int level_code = (lp_clamped << suffix_len) + level_suffix;
        if (level_prefix >= 15 && suffix_len == 0) level_code += 15;
        if (level_prefix >= 16) level_code += (1 << (level_prefix - 3)) - 4096;
        if (i == t1 && t1 < 3) level_code += 2;

        int lev = (level_code & 1) == 0 ? ((level_code + 2) >> 1) : -((level_code + 1) >> 1);
        levels[i] = (int16_t)lev;

        if (suffix_len == 0) suffix_len = 1;
        int av = lev < 0 ? -lev : lev;
        if (av > (3 << (suffix_len - 1)) && suffix_len < 6) suffix_len++;
    }

    int zeros_left = 0;
    if (tc < max_coeff) {
        zeros_left = vlc_decode_total_zeros(br, tc, max_coeff);
        if (zeros_left < 0) return -1;
    }

    int run[16] = {0};
    for (int i = 0; i < tc - 1; i++) {
        if (zeros_left > 0) {
            int rb = vlc_decode_run_before(br, zeros_left);
            if (rb < 0) return -1;
            run[i] = rb;
            zeros_left -= rb;
        } else {
            run[i] = 0;
        }
    }
    run[tc - 1] = zeros_left;

    for (int i = 0; i < max_coeff; i++) out_blk[start + i] = 0;
    int coeff_num = -1;
    for (int i = tc - 1; i >= 0; i--) {
        coeff_num += run[i] + 1;
        if (coeff_num < 0 || coeff_num >= max_coeff) return -1;
        out_blk[start + coeff_num] = levels[i];
    }
    return tc;
}

/* ── Parameter Sets & DPB Structures ── */
#define CU264_MAX_DPB_SLOTS 20

typedef struct {
    int valid;
    int profile_idc;
    int constraint_flags;
    int log2_max_frame_num_minus4;
    int poc_type;
    int log2_max_poc_lsb_minus4;
    int delta_pic_order_always_zero;
    int offset_for_non_ref_pic;
    int offset_for_top_to_bottom;
    int num_ref_in_cycle;
    int expected_cycle_delta;
    int offset_for_ref_frame[256];
    int max_num_ref_frames;
    int direct_8x8_inference;
    int vui_has_reorder;
    int max_num_reorder_frames;
    int mb_w, mb_h;
    int crop_l, crop_r, crop_t, crop_b;
    int seq_scaling_matrix_present;
    uint8_t scaling4[6][16];
    uint8_t scaling8[2][64];
} DecSps;

typedef struct {
    int valid;
    int sps_id;
    int entropy_coding_mode;
    int bottom_field_poc_present;
    int num_slice_groups_minus1;
    int num_ref_idx_l0_default_active_minus1;
    int num_ref_idx_l1_default_active_minus1;
    int weighted_pred_flag;
    int weighted_bipred_idc;
    int pic_init_qp_minus26;
    int chroma_qp_index_offset;
    int second_chroma_qp_index_offset;
    int deblocking_control_present;
    int constrained_intra_pred;
    int redundant_pic_cnt_present;
    int transform_8x8_mode;
    int pic_scaling_matrix_present;
    uint8_t scaling4[6][16];
    uint8_t scaling8[2][64];
} DecPps;

typedef struct {
    int16_t  mvx[16];
    int16_t  mvy[16];
    int32_t  ref_poc[16];
    uint64_t ref_pic_id[16];
    uint8_t  flags[16]; /* 0x80=intra, 0x01=inter valid, 0x02=refIdxCol==0 */
} DecColMb;

typedef struct {
    int occupied;
    int is_ref;
    int needs_output;
    int is_idr;
    int frame_num;
    int frame_num_wrap;
    int pic_num;
    int poc;
    int64_t poc_epoch;
    int is_long_term;
    int long_term_pic_num;
    int64_t decode_order;
    CUdeviceptr d_y, d_u, d_v;
    DecColMb *col_mbs;
    CUgraphExec intra_graph;
    int intra_valid;
    int intra_cqp_off;
    CUgraphExec deblock_graph;
    int db_valid;
    int db_alpha_off, db_beta_off, db_cqp_off;
} DecDpbSlot;

typedef struct {
    int initialized;
    int coded_w, coded_h, mb_w, mb_h, num_mbs;
    int out_w, out_h, crop_l, crop_t;
    int max_dpb_slots;

    DecSps sps[32];
    DecPps pps[256];

    CUdevice   cu_dev;
    CUcontext  cu_ctx;
    int        cu_is_primary;
    CUmodule   cu_mod;
    CUstream   stream;
    CUstream   cap_stream;
    CUfunction fn_dec_inter;
    CUfunction fn_dec_intra;
    CUfunction fn_dec_intra_persist;
    CUfunction fn_deblock;
    CUfunction fn_deblock_persist;
    CUfunction fn_pack_nv12;
    CUfunction fn_stage_yuv;
    int        persist_grid_intra;
    int        persist_grid_deblock;

    DecDpbSlot dpb[CU264_MAX_DPB_SLOTS];
    int cur_slot;
    int output_slot;
    int64_t pic_seq;
    int prev_ref_frame_num;

    int prev_poc_msb, prev_poc_lsb;
    int prev_frame_num_offset, prev_poc_frame_num;
    int prev_mmco5;
    int64_t poc_epoch;
    int cur_poc;
    int cur_is_idr;
    int cur_frame_num;
    int max_reorder;
    int pic_saw_b;
    const DecSps *slice_sps;
    int slice_direct_spatial;
    int slice_num_ref_l0;
    int slice_num_ref_l1;
    int slice_ref_l0[16];
    int slice_ref_l1[16];

    CUdeviceptr d_dpb_ptrs;
    CUdeviceptr d_meta;
    CUdeviceptr d_nz_blocks;
    CUdeviceptr d_pcm_buf;
    CUdeviceptr d_nv12_out;
    CUdeviceptr d_wave_state;

    Cu264DecMbMeta *h_meta;
    int16_t *h_nz_blocks;
    uint8_t *h_pcm_buf;
    int pcm_cap_mbs;

    uint8_t *nz_y, *nz_u, *nz_v;
    uint16_t *mb_slice_id;
    uint16_t cur_slice_id;
    uint8_t *mb_skip;
    uint8_t *mb_direct;
    uint16_t *mb_cbp;
    uint8_t (*mb_mvd)[2][2];

    uint8_t *h_out_y, *h_out_u, *h_out_v, *h_out_nv12;
    uint8_t *rbsp_tmp;
    int rbsp_cap;
    int pic_has_started;
} Cu264DecCtx;

static inline int raster_to_z_c(int bx4, int by4) {
    return ((by4 & 2) << 2) | ((bx4 & 2) << 1) | ((by4 & 1) << 1) | (bx4 & 1);
}

static inline int same_slice(const Cu264DecCtx *d, int a, int b) {
    return d->mb_slice_id[a] == d->mb_slice_id[b] && d->mb_slice_id[a] != 0;
}

static inline int16_t median3_s(int16_t a, int16_t b, int16_t c) {
    if (a > b) { int16_t t = a; a = b; b = t; }
    if (b > c) { b = c; if (a > b) b = a; }
    return b;
}

static int calc_nc_dec(
    const Cu264DecCtx *d, const uint8_t *nz, int stride, int gx, int gy,
    int mb_x, int mb_y, int sub_shift
) {
    int mb_idx = mb_y * d->mb_w + mb_x;
    int mb_a_x = (gx - 1) >> sub_shift;
    int mb_b_y = (gy - 1) >> sub_shift;

    int has_a = (gx > 0) && (mb_a_x == mb_x || same_slice(d, mb_idx, mb_y * d->mb_w + mb_a_x));
    int has_b = (gy > 0) && (mb_b_y == mb_y || same_slice(d, mb_idx, mb_b_y * d->mb_w + mb_x));

    if (has_a && has_b) {
        return ((int)nz[gy * stride + gx - 1] + (int)nz[(gy - 1) * stride + gx] + 1) >> 1;
    }
    if (has_a) return (int)nz[gy * stride + gx - 1];
    if (has_b) return (int)nz[(gy - 1) * stride + gx];
    return 0;
}

static int get_i4_mpm(const Cu264DecCtx *d, int mb_x, int mb_y, int bx4, int by4, int cip) {
    int cur = mb_y * d->mb_w + mb_x;
    int mode_a = -1, mode_b = -1;

    if (bx4 > 0) {
        int b_a = raster_to_z_c(bx4 - 1, by4);
        mode_a = (int)d->h_meta[cur].intra4x4_modes[b_a];
    } else if (mb_x > 0 && same_slice(d, cur, cur - 1)) {
        const Cu264DecMbMeta *ma = &d->h_meta[cur - 1];
        if (ma->mb_kind == 2) mode_a = (int)ma->intra4x4_modes[raster_to_z_c(3, by4)];
        else if (ma->mb_kind == 1 || ma->mb_kind == 3 || !cip) mode_a = 2;
    }

    if (by4 > 0) {
        int b_b = raster_to_z_c(bx4, by4 - 1);
        mode_b = (int)d->h_meta[cur].intra4x4_modes[b_b];
    } else if (mb_y > 0 && same_slice(d, cur, cur - d->mb_w)) {
        const Cu264DecMbMeta *mb = &d->h_meta[cur - d->mb_w];
        if (mb->mb_kind == 2) mode_b = (int)mb->intra4x4_modes[raster_to_z_c(bx4, 3)];
        else if (mb->mb_kind == 1 || mb->mb_kind == 3 || !cip) mode_b = 2;
    }

    if (mode_a < 0 || mode_b < 0) return 2;
    return (mode_a < mode_b) ? mode_a : mode_b;
}

static inline void dec_meta_init_mb(Cu264DecMbMeta *m, uint8_t cip) {
    memset(m, 0, sizeof(*m));
    m->constrained_intra = cip;
    memset(m->ref_idx, -1, 16);
    memset(m->ref_idx1, -1, 16);
    memset(m->ref_dpb, 0xFF, 16);
    memset(m->ref_dpb1, 0xFF, 16);
}

static void get_mv_neighbor(
    const Cu264DecCtx *d, int cur_mb, int mb_x, int mb_y, int list, int bx4, int by4,
    int *out_avail, int8_t *out_ref, int16_t *out_mvx, int16_t *out_mvy, int *out_skip_or_dir
) {
    int n_mb_x = mb_x, n_mb_y = mb_y;
    int n_bx = bx4, n_by = by4;
    if (n_bx < 0) { n_mb_x--; n_bx += 4; }
    else if (n_bx >= 4) { n_mb_x++; n_bx -= 4; }
    if (n_by < 0) { n_mb_y--; n_by += 4; }
    else if (n_by >= 4) { n_mb_y++; n_by -= 4; }

    if (n_mb_x < 0 || n_mb_x >= d->mb_w || n_mb_y < 0 || n_mb_y >= d->mb_h) {
        *out_avail = 0; *out_ref = -1; *out_mvx = 0; *out_mvy = 0;
        if (out_skip_or_dir) *out_skip_or_dir = 0;
        return;
    }
    int n_mb = n_mb_y * d->mb_w + n_mb_x;
    if (!same_slice(d, cur_mb, n_mb)) {
        *out_avail = 0; *out_ref = -1; *out_mvx = 0; *out_mvy = 0;
        if (out_skip_or_dir) *out_skip_or_dir = 0;
        return;
    }
    int z = raster_to_z_c(n_bx, n_by);
    const Cu264DecMbMeta *nm = &d->h_meta[n_mb];
    *out_avail = 1;
    if (out_skip_or_dir) {
        int n_q = ((n_by >> 1) << 1) | (n_bx >> 1);
        *out_skip_or_dir = (d->mb_skip[n_mb] || ((d->mb_direct[n_mb] >> n_q) & 1u)) ? 1 : 0;
    }
    if (nm->mb_kind != 0) {
        *out_ref = -1; *out_mvx = 0; *out_mvy = 0;
    } else if (list == 0) {
        *out_ref = nm->ref_idx[z];
        *out_mvx = nm->mvx[z];
        *out_mvy = nm->mvy[z];
    } else {
        *out_ref = nm->ref_idx1[z];
        *out_mvx = nm->mvx1[z];
        *out_mvy = nm->mvy1[z];
    }
}

static void predict_mv_dec(
    const Cu264DecCtx *d, int mb_x, int mb_y, int list,
    int x0, int y0, int pw, int ph, int cur_ref,
    int16_t *pmvx, int16_t *pmvy,
    int16_t *out_skipx, int16_t *out_skipy
) {
    int cur = mb_y * d->mb_w + mb_x;
    int bx4 = x0 >> 2;
    int by4 = y0 >> 2;
    int tr_bx4 = (x0 + pw) >> 2;
    int tr_by4 = by4 - 1;

    int av_a = 0, av_b = 0, av_c = 0;
    int8_t rf_a = -1, rf_b = -1, rf_c = -1;
    int16_t ax = 0, ay = 0, bx = 0, by = 0, cx = 0, cy = 0;

    get_mv_neighbor(d, cur, mb_x, mb_y, list, bx4 - 1, by4, &av_a, &rf_a, &ax, &ay, NULL);
    get_mv_neighbor(d, cur, mb_x, mb_y, list, bx4, by4 - 1, &av_b, &rf_b, &bx, &by, NULL);

    int c_possible = 1;
    if (tr_by4 >= 0) {
        if (tr_bx4 >= 4 || raster_to_z_c(tr_bx4, tr_by4) > raster_to_z_c(bx4, by4)) {
            c_possible = 0;
        }
    }
    if (c_possible) {
        get_mv_neighbor(d, cur, mb_x, mb_y, list, tr_bx4, tr_by4, &av_c, &rf_c, &cx, &cy, NULL);
    }
    if (!av_c) {
        get_mv_neighbor(d, cur, mb_x, mb_y, list, bx4 - 1, by4 - 1, &av_c, &rf_c, &cx, &cy, NULL);
    }

    int used_dir = 0;
    if (pw == 16 && ph == 8) {
        if (y0 == 0 && av_b && rf_b == cur_ref) { *pmvx = bx; *pmvy = by; used_dir = 1; }
        else if (y0 == 8 && av_a && rf_a == cur_ref) { *pmvx = ax; *pmvy = ay; used_dir = 1; }
    } else if (pw == 8 && ph == 16) {
        if (x0 == 0 && av_a && rf_a == cur_ref) { *pmvx = ax; *pmvy = ay; used_dir = 1; }
        else if (x0 == 8 && av_c && rf_c == cur_ref) { *pmvx = cx; *pmvy = cy; used_dir = 1; }
    }

    if (!used_dir) {
        if (av_a && !av_b && !av_c) {
            *pmvx = ax; *pmvy = ay;
        } else if (!av_a && !av_b && !av_c) {
            *pmvx = 0; *pmvy = 0;
        } else {
            int m_cnt = (av_a && rf_a == cur_ref) + (av_b && rf_b == cur_ref) + (av_c && rf_c == cur_ref);
            if (m_cnt == 1) {
                if (av_a && rf_a == cur_ref) { *pmvx = ax; *pmvy = ay; }
                else if (av_b && rf_b == cur_ref) { *pmvx = bx; *pmvy = by; }
                else { *pmvx = cx; *pmvy = cy; }
            } else {
                *pmvx = median3_s(ax, bx, cx);
                *pmvy = median3_s(ay, by, cy);
            }
        }
    }

    if (out_skipx && out_skipy) {
        if (!av_a || !av_b || (rf_a == 0 && ax == 0 && ay == 0) || (rf_b == 0 && bx == 0 && by == 0)) {
            *out_skipx = 0; *out_skipy = 0;
        } else {
            *out_skipx = *pmvx; *out_skipy = *pmvy;
        }
    }
}

/* ── Decode-side Memory Allocation & DPB Management ── */
static void free_picture_buffers(Cu264DecCtx *d) {
    if (g_cu264_cu.ready && d->cu_ctx) {
        g_cu264_cu.cuCtxSetCurrent(d->cu_ctx);
        for (int i = 0; i < CU264_MAX_DPB_SLOTS; i++) {
            if (d->dpb[i].intra_graph && g_cu264_cu.cuGraphExecDestroy) {
                g_cu264_cu.cuGraphExecDestroy(d->dpb[i].intra_graph);
            }
            if (d->dpb[i].deblock_graph && g_cu264_cu.cuGraphExecDestroy) {
                g_cu264_cu.cuGraphExecDestroy(d->dpb[i].deblock_graph);
            }
            if (d->dpb[i].d_y) g_cu264_cu.cuMemFree_v2(d->dpb[i].d_y);
            if (d->dpb[i].d_u) g_cu264_cu.cuMemFree_v2(d->dpb[i].d_u);
            if (d->dpb[i].d_v) g_cu264_cu.cuMemFree_v2(d->dpb[i].d_v);
            free(d->dpb[i].col_mbs);
            memset(&d->dpb[i], 0, sizeof(DecDpbSlot));
        }
        if (d->d_meta) g_cu264_cu.cuMemFree_v2(d->d_meta);
        if (d->d_nz_blocks) g_cu264_cu.cuMemFree_v2(d->d_nz_blocks);
        if (d->d_pcm_buf) g_cu264_cu.cuMemFree_v2(d->d_pcm_buf);
        if (d->d_nv12_out) g_cu264_cu.cuMemFree_v2(d->d_nv12_out);
        if (d->d_wave_state) g_cu264_cu.cuMemFree_v2(d->d_wave_state);
        if (d->h_meta) g_cu264_cu.cuMemFreeHost(d->h_meta);
        if (d->h_nz_blocks) g_cu264_cu.cuMemFreeHost(d->h_nz_blocks);
        if (d->h_pcm_buf) g_cu264_cu.cuMemFreeHost(d->h_pcm_buf);
        if (d->h_out_y) g_cu264_cu.cuMemFreeHost(d->h_out_y);
        if (d->h_out_u) g_cu264_cu.cuMemFreeHost(d->h_out_u);
        if (d->h_out_v) g_cu264_cu.cuMemFreeHost(d->h_out_v);
        if (d->h_out_nv12) g_cu264_cu.cuMemFreeHost(d->h_out_nv12);
    } else {
        for (int i = 0; i < CU264_MAX_DPB_SLOTS; i++) {
            free(d->dpb[i].col_mbs);
            d->dpb[i].col_mbs = NULL;
        }
    }
    d->d_meta = d->d_nz_blocks = d->d_pcm_buf = d->d_nv12_out = d->d_wave_state = 0;
    d->persist_grid_intra = d->persist_grid_deblock = 0;
    d->h_meta = NULL; d->h_nz_blocks = NULL; d->h_pcm_buf = NULL;
    d->h_out_y = d->h_out_u = d->h_out_v = d->h_out_nv12 = NULL;
    free(d->nz_y); free(d->nz_u); free(d->nz_v); free(d->mb_slice_id);
    free(d->mb_skip); free(d->mb_direct); free(d->mb_cbp); free(d->mb_mvd);
    d->nz_y = d->nz_u = d->nz_v = NULL;
    d->mb_slice_id = NULL;
    d->mb_skip = NULL; d->mb_direct = NULL; d->mb_cbp = NULL; d->mb_mvd = NULL;
    d->initialized = 0;
}

static int ensure_picture_buffers(Cu264DecCtx *d, const DecSps *sps) {
    int cw = sps->mb_w * 16;
    int ch = sps->mb_h * 16;
    int req_reorder = sps->vui_has_reorder ? sps->max_num_reorder_frames
                    : ((sps->profile_idc == 66 || (sps->constraint_flags & 0x40) || sps->poc_type == 2) ? 0
                       : (sps->max_num_ref_frames > 0 ? sps->max_num_ref_frames : 2));
    int nslots = sps->max_num_ref_frames + req_reorder + 2;
    if (nslots < 4) nslots = 4;
    if (nslots > CU264_MAX_DPB_SLOTS) nslots = CU264_MAX_DPB_SLOTS;

    int ow = cw - 2 * (sps->crop_l + sps->crop_r);
    int oh = ch - 2 * (sps->crop_t + sps->crop_b);
    if (ow <= 0 || oh <= 0) { ow = cw; oh = ch; }

    if (d->initialized && d->coded_w == cw && d->coded_h == ch && nslots <= d->max_dpb_slots) {
        d->out_w = ow; d->out_h = oh;
        d->crop_l = 2 * sps->crop_l; d->crop_t = 2 * sps->crop_t;
        return 0;
    }

    free_picture_buffers(d);
    g_cu264_cu.cuCtxSetCurrent(d->cu_ctx);

    d->coded_w = cw; d->coded_h = ch;
    d->mb_w = sps->mb_w; d->mb_h = sps->mb_h;
    d->num_mbs = sps->mb_w * sps->mb_h;
    d->out_w = ow; d->out_h = oh;
    d->crop_l = 2 * sps->crop_l; d->crop_t = 2 * sps->crop_t;
    d->max_dpb_slots = nslots;

    size_t y_sz = (size_t)cw * ch;
    size_t c_sz = (size_t)(cw >> 1) * (ch >> 1);
    size_t meta_sz = (size_t)d->num_mbs * sizeof(Cu264DecMbMeta);
    size_t nz_sz = (size_t)d->num_mbs * 27u * 16u * sizeof(int16_t);
    d->pcm_cap_mbs = d->num_mbs < 64 ? d->num_mbs : 64;

    for (int i = 0; i < nslots; i++) {
        if (g_cu264_cu.cuMemAlloc_v2(&d->dpb[i].d_y, y_sz) != 0) return -1;
        if (g_cu264_cu.cuMemAlloc_v2(&d->dpb[i].d_u, c_sz) != 0) return -1;
        if (g_cu264_cu.cuMemAlloc_v2(&d->dpb[i].d_v, c_sz) != 0) return -1;
        d->dpb[i].col_mbs = (DecColMb *)calloc((size_t)d->num_mbs, sizeof(DecColMb));
        if (!d->dpb[i].col_mbs) return -1;
        g_cu264_cu.cuMemsetD8Async(d->dpb[i].d_y, 128, y_sz, d->stream);
        g_cu264_cu.cuMemsetD8Async(d->dpb[i].d_u, 128, c_sz, d->stream);
        g_cu264_cu.cuMemsetD8Async(d->dpb[i].d_v, 128, c_sz, d->stream);
    }

    if (g_cu264_cu.cuMemAlloc_v2(&d->d_meta, meta_sz) != 0) return -1;
    if (g_cu264_cu.cuMemAlloc_v2(&d->d_nz_blocks, nz_sz) != 0) return -1;
    if (g_cu264_cu.cuMemAlloc_v2(&d->d_pcm_buf, (size_t)d->pcm_cap_mbs * 384u) != 0) return -1;
    if (g_cu264_cu.cuMemAlloc_v2(&d->d_nv12_out, (size_t)ow * oh * 3u / 2u) != 0) return -1;
    if (g_cu264_cu.cuMemAlloc_v2(&d->d_wave_state, (size_t)(1 + d->mb_h) * sizeof(uint32_t)) != 0) return -1;
    d->persist_grid_intra = cu264_compute_persistent_grid(d->cu_dev, d->fn_dec_intra_persist, d->mb_h);
    d->persist_grid_deblock = cu264_compute_persistent_grid(d->cu_dev, d->fn_deblock_persist, d->mb_h);

    if (g_cu264_cu.cuMemAllocHost_v2((void **)&d->h_meta, meta_sz) != 0) return -1;
    if (g_cu264_cu.cuMemAllocHost_v2((void **)&d->h_nz_blocks, nz_sz) != 0) return -1;
    if (g_cu264_cu.cuMemAllocHost_v2((void **)&d->h_pcm_buf, (size_t)d->pcm_cap_mbs * 384u) != 0) return -1;
    if (g_cu264_cu.cuMemAllocHost_v2((void **)&d->h_out_y, y_sz) != 0) return -1;
    if (g_cu264_cu.cuMemAllocHost_v2((void **)&d->h_out_u, c_sz) != 0) return -1;
    if (g_cu264_cu.cuMemAllocHost_v2((void **)&d->h_out_v, c_sz) != 0) return -1;
    if (g_cu264_cu.cuMemAllocHost_v2((void **)&d->h_out_nv12, (size_t)ow * oh * 3u / 2u) != 0) return -1;

    d->nz_y = (uint8_t *)calloc((size_t)d->num_mbs * 16u, 1);
    d->nz_u = (uint8_t *)calloc((size_t)d->num_mbs * 4u, 1);
    d->nz_v = (uint8_t *)calloc((size_t)d->num_mbs * 4u, 1);
    d->mb_slice_id = (uint16_t *)calloc((size_t)d->num_mbs, sizeof(uint16_t));
    d->mb_skip = (uint8_t *)calloc((size_t)d->num_mbs, 1);
    d->mb_direct = (uint8_t *)calloc((size_t)d->num_mbs, 1);
    d->mb_cbp = (uint16_t *)calloc((size_t)d->num_mbs, sizeof(uint16_t));
    d->mb_mvd = (uint8_t (*)[2][2])calloc((size_t)d->num_mbs * 16u, 4u);
    if (!d->nz_y || !d->nz_u || !d->nz_v || !d->mb_slice_id ||
        !d->mb_skip || !d->mb_direct || !d->mb_cbp || !d->mb_mvd) return -1;

    d->cur_slot = 0;
    d->initialized = 1;
    return 0;
}

static const uint8_t g_def4_intra_raster[16] = {
     6, 13, 20, 28, 13, 20, 28, 32, 20, 28, 32, 37, 28, 32, 37, 42
};
static const uint8_t g_def4_inter_raster[16] = {
    10, 14, 20, 24, 14, 20, 24, 27, 20, 24, 27, 30, 24, 27, 30, 34
};
static const uint8_t g_def8_intra_raster[64] = {
     6, 10, 13, 16, 18, 23, 25, 27,
    10, 11, 16, 18, 23, 25, 27, 29,
    13, 16, 18, 23, 25, 27, 29, 31,
    16, 18, 23, 25, 27, 29, 31, 33,
    18, 23, 25, 27, 29, 31, 33, 36,
    23, 25, 27, 29, 31, 33, 36, 38,
    25, 27, 29, 31, 33, 36, 38, 40,
    27, 29, 31, 33, 36, 38, 40, 42
};
static const uint8_t g_def8_inter_raster[64] = {
     9, 13, 15, 17, 19, 21, 22, 24,
    13, 13, 17, 19, 21, 22, 24, 25,
    15, 17, 19, 21, 22, 24, 25, 27,
    17, 19, 21, 22, 24, 25, 27, 28,
    19, 21, 22, 24, 25, 27, 28, 30,
    21, 22, 24, 25, 27, 28, 30, 32,
    22, 24, 25, 27, 28, 30, 32, 33,
    24, 25, 27, 28, 30, 32, 33, 35
};
static const uint8_t g_zig4_raster[16] = {
    0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15
};
static const uint8_t g_zig8_raster[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

static void parse_scaling_list(
    Cu264BitReader *br, uint8_t *dst_raster, const uint8_t *fallback,
    const uint8_t *def_matrix, const uint8_t *zig, int sz
) {
    if (!br_get_bits(br, 1)) {
        memcpy(dst_raster, fallback, (size_t)sz);
        return;
    }
    int last_s = 8, next_s = 8, use_def = 0;
    for (int j = 0; j < sz; j++) {
        if (next_s != 0) {
            int delta = br_get_se(br);
            next_s = (last_s + delta + 256) & 255;
            if (j == 0 && next_s == 0) {
                use_def = 1;
                break;
            }
        }
        uint8_t val = (uint8_t)((next_s == 0) ? last_s : next_s);
        dst_raster[zig[j]] = val;
        last_s = (int)val;
    }
    if (use_def) memcpy(dst_raster, def_matrix, (size_t)sz);
}

static void skip_hrd_parameters(Cu264BitReader *br) {
    uint32_t cpb_cnt = br_get_ue(br);
    (void)br_get_bits(br, 4);
    (void)br_get_bits(br, 4);
    for (uint32_t i = 0; i <= cpb_cnt && i < 32u; i++) {
        (void)br_get_ue(br);
        (void)br_get_ue(br);
        (void)br_get_bits(br, 1);
    }
    (void)br_get_bits(br, 20);
}

static int parse_sps(Cu264DecCtx *d, Cu264BitReader *br) {
    int profile_idc = (int)br_get_bits(br, 8);
    int constraint_flags = (int)br_get_bits(br, 8);
    (void)br_get_bits(br, 8); // level_idc
    uint32_t sps_id = br_get_ue(br);
    if (sps_id >= 32) return -1;

    DecSps *s = &d->sps[sps_id];
    memset(s, 0, sizeof(*s));
    s->profile_idc = profile_idc;
    s->constraint_flags = constraint_flags;
    memset(s->scaling4, 16, sizeof(s->scaling4));
    memset(s->scaling8, 16, sizeof(s->scaling8));

    // Handle High-profile syntax (4:2:0 8-bit)
    if (profile_idc == 100 || profile_idc == 110 || profile_idc == 122 || profile_idc == 244 ||
        profile_idc == 44  || profile_idc == 83  || profile_idc == 86  || profile_idc == 118 ||
        profile_idc == 128 || profile_idc == 138 || profile_idc == 139 || profile_idc == 134) {
        int chroma = (int)br_get_ue(br);
        if (chroma != 1) return -1;
        if (br_get_ue(br) != 0 || br_get_ue(br) != 0) return -1; // 8-bit only
        (void)br_get_bits(br, 1); // qpprime_y_zero_transform_bypass_flag
        s->seq_scaling_matrix_present = (int)br_get_bits(br, 1);
        if (s->seq_scaling_matrix_present) {
            for (int i = 0; i < 6; i++) {
                const uint8_t *fb = (i == 0) ? g_def4_intra_raster
                                  : ((i == 3) ? g_def4_inter_raster : s->scaling4[i - 1]);
                const uint8_t *def = (i < 3) ? g_def4_intra_raster : g_def4_inter_raster;
                parse_scaling_list(br, s->scaling4[i], fb, def, g_zig4_raster, 16);
            }
            for (int i = 0; i < 2; i++) {
                const uint8_t *def = (i == 0) ? g_def8_intra_raster : g_def8_inter_raster;
                parse_scaling_list(br, s->scaling8[i], def, def, g_zig8_raster, 64);
            }
        }
    }

    s->log2_max_frame_num_minus4 = (int)br_get_ue(br);
    s->poc_type = (int)br_get_ue(br);
    if (s->poc_type == 0) {
        s->log2_max_poc_lsb_minus4 = (int)br_get_ue(br);
    } else if (s->poc_type == 1) {
        s->delta_pic_order_always_zero = (int)br_get_bits(br, 1);
        s->offset_for_non_ref_pic = br_get_se(br);
        s->offset_for_top_to_bottom = br_get_se(br);
        int n = (int)br_get_ue(br);
        if (n < 0 || n > 255) return -1;
        s->num_ref_in_cycle = n;
        int sum = 0;
        for (int i = 0; i < n; i++) {
            s->offset_for_ref_frame[i] = br_get_se(br);
            sum += s->offset_for_ref_frame[i];
        }
        s->expected_cycle_delta = sum;
    }
    s->max_num_ref_frames = (int)br_get_ue(br);
    if (s->max_num_ref_frames > 16) s->max_num_ref_frames = 16;
    (void)br_get_bits(br, 1); // gaps_in_frame_num_value_allowed_flag
    s->mb_w = (int)br_get_ue(br) + 1;
    s->mb_h = (int)br_get_ue(br) + 1;
    int frame_mbs_only = (int)br_get_bits(br, 1);
    if (!frame_mbs_only) return -1;
    s->direct_8x8_inference = (int)br_get_bits(br, 1);
    if (br_get_bits(br, 1)) {
        s->crop_l = (int)br_get_ue(br);
        s->crop_r = (int)br_get_ue(br);
        s->crop_t = (int)br_get_ue(br);
        s->crop_b = (int)br_get_ue(br);
    }
    if (br_get_bits(br, 1)) { // vui_parameters_present_flag
        if (br_get_bits(br, 1)) { // aspect_ratio_info_present_flag
            if (br_get_bits(br, 8) == 255u) (void)br_get_bits(br, 32);
        }
        if (br_get_bits(br, 1)) (void)br_get_bits(br, 1); // overscan
        if (br_get_bits(br, 1)) { // video_signal_type
            (void)br_get_bits(br, 4);
            if (br_get_bits(br, 1)) (void)br_get_bits(br, 24);
        }
        if (br_get_bits(br, 1)) { (void)br_get_ue(br); (void)br_get_ue(br); }
        if (br_get_bits(br, 1)) { (void)br_get_bits(br, 32); (void)br_get_bits(br, 32); (void)br_get_bits(br, 1); }
        int nal_hrd = (int)br_get_bits(br, 1);
        if (nal_hrd) skip_hrd_parameters(br);
        int vcl_hrd = (int)br_get_bits(br, 1);
        if (vcl_hrd) skip_hrd_parameters(br);
        if (nal_hrd || vcl_hrd) (void)br_get_bits(br, 1);
        (void)br_get_bits(br, 1); // pic_struct_present_flag
        if (br_get_bits(br, 1)) { // bitstream_restriction_flag
            (void)br_get_bits(br, 1);
            (void)br_get_ue(br); (void)br_get_ue(br); (void)br_get_ue(br); (void)br_get_ue(br);
            int reorder = (int)br_get_ue(br);
            if (reorder < 0) reorder = 0;
            if (reorder > 16) reorder = 16;
            s->vui_has_reorder = 1;
            s->max_num_reorder_frames = reorder;
            (void)br_get_ue(br);
        }
    }
    s->valid = 1;
    return 0;
}

static int parse_pps(Cu264DecCtx *d, Cu264BitReader *br) {
    uint32_t pps_id = br_get_ue(br);
    if (pps_id >= 256) return -1;
    uint32_t sps_id = br_get_ue(br);
    if (sps_id >= 32 || !d->sps[sps_id].valid) return -1;

    const DecSps *sps = &d->sps[sps_id];
    DecPps *p = &d->pps[pps_id];
    memset(p, 0, sizeof(*p));
    p->sps_id = (int)sps_id;
    p->entropy_coding_mode = (int)br_get_bits(br, 1);
    p->bottom_field_poc_present = (int)br_get_bits(br, 1);
    p->num_slice_groups_minus1 = (int)br_get_ue(br);
    if (p->num_slice_groups_minus1 != 0) return -1;
    p->num_ref_idx_l0_default_active_minus1 = (int)br_get_ue(br);
    p->num_ref_idx_l1_default_active_minus1 = (int)br_get_ue(br);
    p->weighted_pred_flag = (int)br_get_bits(br, 1);
    p->weighted_bipred_idc = (int)br_get_bits(br, 2);
    p->pic_init_qp_minus26 = br_get_se(br);
    (void)br_get_se(br); // pic_init_qs_minus26
    p->chroma_qp_index_offset = br_get_se(br);
    p->second_chroma_qp_index_offset = p->chroma_qp_index_offset;
    p->deblocking_control_present = (int)br_get_bits(br, 1);
    p->constrained_intra_pred = (int)br_get_bits(br, 1);
    p->redundant_pic_cnt_present = (int)br_get_bits(br, 1);
    memcpy(p->scaling4, sps->scaling4, sizeof(p->scaling4));
    memcpy(p->scaling8, sps->scaling8, sizeof(p->scaling8));
    if (br_more_rbsp_data(br)) {
        p->transform_8x8_mode = (int)br_get_bits(br, 1);
        p->pic_scaling_matrix_present = (int)br_get_bits(br, 1);
        if (p->pic_scaling_matrix_present) {
            for (int i = 0; i < 6; i++) {
                const uint8_t *fb = (i == 0) ? (sps->seq_scaling_matrix_present ? sps->scaling4[0] : g_def4_intra_raster)
                                  : ((i == 3) ? (sps->seq_scaling_matrix_present ? sps->scaling4[3] : g_def4_inter_raster)
                                              : p->scaling4[i - 1]);
                const uint8_t *def = (i < 3) ? g_def4_intra_raster : g_def4_inter_raster;
                parse_scaling_list(br, p->scaling4[i], fb, def, g_zig4_raster, 16);
            }
            if (p->transform_8x8_mode) {
                for (int i = 0; i < 2; i++) {
                    const uint8_t *def = (i == 0) ? g_def8_intra_raster : g_def8_inter_raster;
                    const uint8_t *fb = sps->seq_scaling_matrix_present ? sps->scaling8[i] : def;
                    parse_scaling_list(br, p->scaling8[i], fb, def, g_zig8_raster, 64);
                }
            }
        }
        p->second_chroma_qp_index_offset = br_get_se(br);
    }
    p->valid = 1;
    return 0;
}

static int find_free_dpb_slot(Cu264DecCtx *d) {
    for (int i = 0; i < d->max_dpb_slots; i++) {
        if (!d->dpb[i].occupied) return i;
    }
    for (int i = 0; i < d->max_dpb_slots; i++) {
        if (!d->dpb[i].is_ref && !d->dpb[i].needs_output) return i;
    }
    int best = -1;
    for (int i = 0; i < d->max_dpb_slots; i++) {
        if (!d->dpb[i].needs_output && (best < 0 || d->dpb[i].decode_order < d->dpb[best].decode_order)) {
            best = i;
        }
    }
    if (best < 0) {
        best = 0;
        for (int i = 1; i < d->max_dpb_slots; i++) {
            if (d->dpb[i].decode_order < d->dpb[best].decode_order) best = i;
        }
    }
    d->dpb[best].is_ref = 0;
    d->dpb[best].needs_output = 0;
    d->dpb[best].occupied = 0;
    return best;
}

static void update_ref_pic_nums(Cu264DecCtx *d, int cur_frame_num, int max_fn) {
    for (int i = 0; i < d->max_dpb_slots; i++) {
        if (i == d->cur_slot || !d->dpb[i].occupied || !d->dpb[i].is_ref) continue;
        int fn = d->dpb[i].frame_num;
        d->dpb[i].frame_num_wrap = (fn > cur_frame_num) ? (fn - max_fn) : fn;
        d->dpb[i].pic_num = d->dpb[i].frame_num_wrap;
    }
}

static int build_default_ref_list_l0(Cu264DecCtx *d, int cur_frame_num, int max_fn, int out_slots[16]) {
    update_ref_pic_nums(d, cur_frame_num, max_fn);
    int cands[16], n = 0;
    for (int i = 0; i < d->max_dpb_slots && n < 16; i++) {
        if (i == d->cur_slot || !d->dpb[i].occupied || !d->dpb[i].is_ref) continue;
        cands[n++] = i;
    }
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            if (d->dpb[cands[j]].pic_num > d->dpb[cands[i]].pic_num) {
                int t = cands[i]; cands[i] = cands[j]; cands[j] = t;
            }
        }
    }
    for (int i = 0; i < n; i++) out_slots[i] = cands[i];
    return n;
}

static int build_default_ref_lists_b(
    Cu264DecCtx *d, int cur_frame_num, int max_fn, int cur_poc, int out_l0[16], int out_l1[16]
) {
    update_ref_pic_nums(d, cur_frame_num, max_fn);
    int past[16], np = 0, fut[16], nf = 0, lt[16], nlt = 0;
    for (int i = 0; i < d->max_dpb_slots; i++) {
        if (i == d->cur_slot || !d->dpb[i].occupied || !d->dpb[i].is_ref) continue;
        if (d->dpb[i].is_long_term) {
            if (nlt < 16) lt[nlt++] = i;
        } else if (d->dpb[i].poc <= cur_poc) {
            if (np < 16) past[np++] = i;
        } else {
            if (nf < 16) fut[nf++] = i;
        }
    }
    /* Sort past descending by poc, future ascending by poc, lt ascending by long_term_pic_num */
    for (int i = 0; i < np; i++) {
        for (int j = i + 1; j < np; j++) {
            if (d->dpb[past[j]].poc > d->dpb[past[i]].poc) {
                int t = past[i]; past[i] = past[j]; past[j] = t;
            }
        }
    }
    for (int i = 0; i < nf; i++) {
        for (int j = i + 1; j < nf; j++) {
            if (d->dpb[fut[j]].poc < d->dpb[fut[i]].poc) {
                int t = fut[i]; fut[i] = fut[j]; fut[j] = t;
            }
        }
    }
    for (int i = 0; i < nlt; i++) {
        for (int j = i + 1; j < nlt; j++) {
            if (d->dpb[lt[j]].long_term_pic_num < d->dpb[lt[i]].long_term_pic_num) {
                int t = lt[i]; lt[i] = lt[j]; lt[j] = t;
            }
        }
    }

    int n0 = 0, n1 = 0;
    for (int i = 0; i < np && n0 < 16; i++) out_l0[n0++] = past[i];
    for (int i = 0; i < nf && n0 < 16; i++) out_l0[n0++] = fut[i];
    for (int i = 0; i < nlt && n0 < 16; i++) out_l0[n0++] = lt[i];

    for (int i = 0; i < nf && n1 < 16; i++) out_l1[n1++] = fut[i];
    for (int i = 0; i < np && n1 < 16; i++) out_l1[n1++] = past[i];
    for (int i = 0; i < nlt && n1 < 16; i++) out_l1[n1++] = lt[i];

    if (n0 >= 2 && n0 == n1 && memcmp(out_l0, out_l1, (size_t)n0 * sizeof(int)) == 0) {
        int t = out_l1[0]; out_l1[0] = out_l1[1]; out_l1[1] = t;
    }
    return n0;
}

static int parse_residual_cavlc_i16(
    Cu264DecCtx *d, Cu264BitReader *br, int mb_x, int mb_y,
    int cbp_luma, int cbp_chroma, int16_t *nz_dst, uint32_t *out_mask, uint16_t *out_lnz
) {
    int sy_stride = d->mb_w * 4;
    int sc_stride = d->mb_w * 2;
    uint32_t mask = 0;
    uint16_t lnz = 0;
    int slots = 0;

    // 1. Luma DC (bit 24)
    int16_t dc_y[16];
    int nc_dc = calc_nc_dec(d, d->nz_y, sy_stride, mb_x * 4, mb_y * 4, mb_x, mb_y, 2);
    int tc_dc = decode_cavlc_block(br, dc_y, 0, 16, nc_dc);
    if (tc_dc < 0) return -1;
    if (tc_dc > 0) {
        mask |= (1u << 24);
        memcpy(&nz_dst[slots * 16], dc_y, sizeof(dc_y));
        slots++;
    }

    // 2. Luma AC (bits 0..15)
    int16_t ac_y[16][16];
    if (cbp_luma) {
        for (int b = 0; b < 16; b++) {
            int bx4 = ((b & 1) | ((b & 4) >> 1));
            int by4 = (((b & 2) >> 1) | ((b & 8) >> 2));
            int gx = mb_x * 4 + bx4, gy = mb_y * 4 + by4;
            int nc = calc_nc_dec(d, d->nz_y, sy_stride, gx, gy, mb_x, mb_y, 2);
            ac_y[b][0] = 0;
            int tc = decode_cavlc_block(br, ac_y[b], 1, 15, nc);
            if (tc < 0) return -1;
            d->nz_y[gy * sy_stride + gx] = (uint8_t)tc;
            if (tc > 0) {
                mask |= (1u << b);
                lnz |= (uint16_t)(1u << b);
                memcpy(&nz_dst[slots * 16], ac_y[b], 32);
                slots++;
            }
        }
    } else {
        for (int b = 0; b < 16; b++) {
            int bx4 = ((b & 1) | ((b & 4) >> 1));
            int by4 = (((b & 2) >> 1) | ((b & 8) >> 2));
            d->nz_y[(mb_y * 4 + by4) * sy_stride + (mb_x * 4 + bx4)] = 0;
        }
    }

    // 3. Chroma DC (bits 25, 26)
    if (cbp_chroma >= 1) {
        int16_t cdc[2][16];
        for (int ci = 0; ci < 2; ci++) {
            memset(cdc[ci], 0, 32);
            int tc = decode_cavlc_block(br, cdc[ci], 0, 4, -1);
            if (tc < 0) return -1;
            if (tc > 0) {
                mask |= (1u << (25 + ci));
                memcpy(&nz_dst[slots * 16], cdc[ci], 32);
                slots++;
            }
        }
    }

    // 4. Chroma AC (bits 16..23)
    if (cbp_chroma == 2) {
        for (int b = 0; b < 4; b++) {
            int gx = mb_x * 2 + (b & 1), gy = mb_y * 2 + (b >> 1);
            int nc = calc_nc_dec(d, d->nz_u, sc_stride, gx, gy, mb_x, mb_y, 1);
            int16_t blk[16] = {0};
            int tc = decode_cavlc_block(br, blk, 1, 15, nc);
            if (tc < 0) return -1;
            d->nz_u[gy * sc_stride + gx] = (uint8_t)tc;
            if (tc > 0) {
                mask |= (1u << (16 + b));
                memcpy(&nz_dst[slots * 16], blk, 32);
                slots++;
            }
        }
        for (int b = 0; b < 4; b++) {
            int gx = mb_x * 2 + (b & 1), gy = mb_y * 2 + (b >> 1);
            int nc = calc_nc_dec(d, d->nz_v, sc_stride, gx, gy, mb_x, mb_y, 1);
            int16_t blk[16] = {0};
            int tc = decode_cavlc_block(br, blk, 1, 15, nc);
            if (tc < 0) return -1;
            d->nz_v[gy * sc_stride + gx] = (uint8_t)tc;
            if (tc > 0) {
                mask |= (1u << (20 + b));
                memcpy(&nz_dst[slots * 16], blk, 32);
                slots++;
            }
        }
    } else {
        for (int b = 0; b < 4; b++) {
            int gx = mb_x * 2 + (b & 1), gy = mb_y * 2 + (b >> 1);
            d->nz_u[gy * sc_stride + gx] = 0;
            d->nz_v[gy * sc_stride + gx] = 0;
        }
    }

    *out_mask = mask;
    *out_lnz = lnz;
    return slots;
}

static int parse_residual_cavlc_chroma(
    Cu264DecCtx *d, Cu264BitReader *br, int mb_x, int mb_y,
    int cbp_chroma, int16_t *nz_dst, uint32_t *inout_mask, int slots
) {
    int sc_stride = d->mb_w * 2;
    uint32_t mask = *inout_mask;

    if (cbp_chroma >= 1) {
        int16_t cdc[2][16];
        for (int ci = 0; ci < 2; ci++) {
            memset(cdc[ci], 0, 32);
            int tc = decode_cavlc_block(br, cdc[ci], 0, 4, -1);
            if (tc < 0) return -1;
            if (tc > 0) {
                mask |= (1u << (25 + ci));
                memcpy(&nz_dst[slots * 16], cdc[ci], 32);
                slots++;
            }
        }
    }

    if (cbp_chroma == 2) {
        for (int b = 0; b < 4; b++) {
            int gx = mb_x * 2 + (b & 1), gy = mb_y * 2 + (b >> 1);
            int nc = calc_nc_dec(d, d->nz_u, sc_stride, gx, gy, mb_x, mb_y, 1);
            int16_t blk[16] = {0};
            int tc = decode_cavlc_block(br, blk, 1, 15, nc);
            if (tc < 0) return -1;
            d->nz_u[gy * sc_stride + gx] = (uint8_t)tc;
            if (tc > 0) {
                mask |= (1u << (16 + b));
                memcpy(&nz_dst[slots * 16], blk, 32);
                slots++;
            }
        }
        for (int b = 0; b < 4; b++) {
            int gx = mb_x * 2 + (b & 1), gy = mb_y * 2 + (b >> 1);
            int nc = calc_nc_dec(d, d->nz_v, sc_stride, gx, gy, mb_x, mb_y, 1);
            int16_t blk[16] = {0};
            int tc = decode_cavlc_block(br, blk, 1, 15, nc);
            if (tc < 0) return -1;
            d->nz_v[gy * sc_stride + gx] = (uint8_t)tc;
            if (tc > 0) {
                mask |= (1u << (20 + b));
                memcpy(&nz_dst[slots * 16], blk, 32);
                slots++;
            }
        }
    } else {
        for (int b = 0; b < 4; b++) {
            int gx = mb_x * 2 + (b & 1), gy = mb_y * 2 + (b >> 1);
            d->nz_u[gy * sc_stride + gx] = 0;
            d->nz_v[gy * sc_stride + gx] = 0;
        }
    }

    *inout_mask = mask;
    return slots;
}

static int parse_residual_cavlc_4x4(
    Cu264DecCtx *d, Cu264BitReader *br, int mb_x, int mb_y,
    int cbp_luma, int cbp_chroma, int16_t *nz_dst, uint32_t *out_mask, uint16_t *out_lnz
) {
    int sy_stride = d->mb_w * 4;
    uint32_t mask = 0;
    uint16_t lnz = 0;
    int slots = 0;

    for (int b = 0; b < 16; b++) {
        int q = b >> 2;
        int bx4 = ((b & 1) | ((b & 4) >> 1));
        int by4 = (((b & 2) >> 1) | ((b & 8) >> 2));
        int gx = mb_x * 4 + bx4, gy = mb_y * 4 + by4;
        if ((cbp_luma >> q) & 1) {
            int nc = calc_nc_dec(d, d->nz_y, sy_stride, gx, gy, mb_x, mb_y, 2);
            int16_t blk[16];
            int tc = decode_cavlc_block(br, blk, 0, 16, nc);
            if (tc < 0) return -1;
            d->nz_y[gy * sy_stride + gx] = (uint8_t)tc;
            if (tc > 0) {
                mask |= (1u << b);
                lnz |= (uint16_t)(1u << b);
                memcpy(&nz_dst[slots * 16], blk, 32);
                slots++;
            }
        } else {
            d->nz_y[gy * sy_stride + gx] = 0;
        }
    }

    slots = parse_residual_cavlc_chroma(d, br, mb_x, mb_y, cbp_chroma, nz_dst, &mask, slots);
    if (slots < 0) return -1;
    *out_mask = mask;
    *out_lnz = lnz;
    return slots;
}

static int parse_residual_cavlc_8x8(
    Cu264DecCtx *d, Cu264BitReader *br, int mb_x, int mb_y,
    int cbp_luma, int cbp_chroma, int16_t *nz_dst, uint32_t *out_mask, uint16_t *out_lnz
) {
    int sy_stride = d->mb_w * 4;
    uint32_t mask = 0;
    uint16_t lnz = 0;
    int slots = 0;

    for (int q = 0; q < 4; q++) {
        int qx = q & 1, qy = q >> 1;
        if ((cbp_luma >> q) & 1) {
            int16_t blk64[64];
            memset(blk64, 0, sizeof(blk64));
            int has_any = 0;
            for (int i4 = 0; i4 < 4; i4++) {
                int bx4 = qx * 2 + (i4 & 1), by4 = qy * 2 + (i4 >> 1);
                int gx = mb_x * 4 + bx4, gy = mb_y * 4 + by4;
                int nc = calc_nc_dec(d, d->nz_y, sy_stride, gx, gy, mb_x, mb_y, 2);
                int16_t sub[16];
                int tc = decode_cavlc_block(br, sub, 0, 16, nc);
                if (tc < 0) return -1;
                d->nz_y[gy * sy_stride + gx] = (uint8_t)tc;
                if (tc > 0) {
                    has_any = 1;
                    for (int k = 0; k < 16; k++) blk64[4 * k + i4] = sub[k];
                }
            }
            if (has_any) {
                mask |= (1u << q);
                lnz |= (uint16_t)(0xFu << (q * 4));
                memcpy(&nz_dst[slots * 16], blk64, sizeof(blk64));
                slots += 4;
            }
        } else {
            for (int i4 = 0; i4 < 4; i4++) {
                int gx = mb_x * 4 + qx * 2 + (i4 & 1), gy = mb_y * 4 + qy * 2 + (i4 >> 1);
                d->nz_y[gy * sy_stride + gx] = 0;
            }
        }
    }

    slots = parse_residual_cavlc_chroma(d, br, mb_x, mb_y, cbp_chroma, nz_dst, &mask, slots);
    if (slots < 0) return -1;
    *out_mask = mask;
    *out_lnz = lnz;
    return slots;
}

static void zero_mb_nz(Cu264DecCtx *d, int mb_x, int mb_y, uint8_t val) {
    int sy_stride = d->mb_w * 4;
    int sc_stride = d->mb_w * 2;
    for (int y = 0; y < 4; y++) {
        memset(&d->nz_y[(mb_y * 4 + y) * sy_stride + mb_x * 4], val, 4);
    }
    for (int y = 0; y < 2; y++) {
        memset(&d->nz_u[(mb_y * 2 + y) * sc_stride + mb_x * 2], val, 2);
        memset(&d->nz_v[(mb_y * 2 + y) * sc_stride + mb_x * 2], val, 2);
    }
}

static void zero_mb_mvd(Cu264DecCtx *d, int mb_x, int mb_y) {
    int stride4 = d->mb_w * 4;
    for (int py = 0; py < 4; py++) {
        memset(&d->mb_mvd[(mb_y * 4 + py) * stride4 + mb_x * 4][0][0], 0, 4u * 4u);
    }
}

static int cabac_dec_cbf_ctx_grid(
    const Cu264DecCtx *d, const uint8_t *nz, int stride,
    int gx, int gy, int mb_x, int mb_y, int sub_shift, int cur_is_intra
) {
    int mb_idx = mb_y * d->mb_w + mb_x;
    int mb_a_x = (gx - 1) >> sub_shift;
    int mb_b_y = (gy - 1) >> sub_shift;
    int av_a = (gx > 0) && (mb_a_x == mb_x || same_slice(d, mb_idx, mb_y * d->mb_w + mb_a_x));
    int av_b = (gy > 0) && (mb_b_y == mb_y || same_slice(d, mb_idx, mb_b_y * d->mb_w + mb_x));
    int nz_a = av_a ? (int)nz[gy * stride + gx - 1] : 0;
    int nz_b = av_b ? (int)nz[(gy - 1) * stride + gx] : 0;
    int ta = av_a ? (nz_a > 0) : (cur_is_intra ? 1 : 0);
    int tb = av_b ? (nz_b > 0) : (cur_is_intra ? 1 : 0);
    return ta + 2 * tb;
}

static int cabac_dec_coeff_levels(
    Cu264CabacDec *cab, uint8_t *state, int abs_base, int is_cdc,
    const int *sig_idx, int coeff_cnt, int start, int16_t *out_blk
) {
    int node_ctx = 0;
    for (int c = coeff_cnt - 1; c >= 0; c--) {
        int pos = start + sig_idx[c];
        int av;
        if (!cabac_dec_bin(cab, &state[abs_base + g_cabac_abs_eq1_ctx[node_ctx]])) {
            av = 1;
            node_ctx = g_cabac_abs_next[0][node_ctx];
        } else {
            int gt1_ctx = abs_base + g_cabac_abs_gt1_ctx[is_cdc][node_ctx];
            av = 2;
            while (av < 15 && cabac_dec_bin(cab, &state[gt1_ctx])) av++;
            node_ctx = g_cabac_abs_next[1][node_ctx];
            if (av >= 15) {
                int k = 0;
                while (k < 23 && cabac_dec_bypass(cab)) k++;
                if (k >= 23) return -1;
                int suf = 1;
                while (k-- > 0) suf = (suf << 1) | cabac_dec_bypass(cab);
                av = suf + 14;
            }
        }
        int sign = cabac_dec_bypass(cab);
        out_blk[pos] = (int16_t)(sign ? -av : av);
    }
    return 0;
}

static int cabac_dec_residual_block(
    Cu264CabacDec *cab, uint8_t *state,
    int16_t *out_blk, int start, int max_coeff,
    int cat, int cbf_ctx, uint8_t *out_nz
) {
    memset(out_blk, 0, 16u * sizeof(int16_t));
    if (!cabac_dec_bin(cab, &state[g_cabac_cbf_base[cat] + cbf_ctx])) {
        if (out_nz) *out_nz = 0;
        return 0;
    }
    int sig_idx[16];
    int coeff_cnt = 0;
    int sig_base = g_cabac_sig_base[cat];
    int last_base = g_cabac_last_base[cat];
    int i = 0;
    for (; i < max_coeff - 1; i++) {
        if (cabac_dec_bin(cab, &state[sig_base + i])) {
            sig_idx[coeff_cnt++] = i;
            if (cabac_dec_bin(cab, &state[last_base + i])) break;
        }
    }
    if (i == max_coeff - 1) sig_idx[coeff_cnt++] = i;
    if (coeff_cnt <= 0 || coeff_cnt > max_coeff) return -1;

    if (cabac_dec_coeff_levels(
            cab, state, (int)g_cabac_abs_base[cat],
            (cat == CU264_CABAC_CAT_CHROMA_DC) ? 1 : 0, sig_idx, coeff_cnt, start, out_blk) < 0) {
        return -1;
    }
    if (out_nz) *out_nz = (uint8_t)coeff_cnt;
    return 1;
}

static int cabac_dec_residual_block_8x8(Cu264CabacDec *cab, uint8_t *state, int16_t out_blk[64]) {
    memset(out_blk, 0, 64u * sizeof(int16_t));
    int sig_idx[64];
    int coeff_cnt = 0;
    int i = 0;
    for (; i < 63; i++) {
        if (cabac_dec_bin(cab, &state[402 + g_cabac_sig8_ctx[i]])) {
            sig_idx[coeff_cnt++] = i;
            if (cabac_dec_bin(cab, &state[417 + g_cabac_last8_ctx[i]])) break;
        }
    }
    if (i == 63) sig_idx[coeff_cnt++] = 63;
    if (coeff_cnt <= 0 || coeff_cnt > 64) return -1;
    if (cabac_dec_coeff_levels(cab, state, 426, 0, sig_idx, coeff_cnt, 0, out_blk) < 0) return -1;
    return coeff_cnt;
}

static int cabac_dec_chroma_residual(
    Cu264DecCtx *d, Cu264CabacDec *cab, uint8_t *state,
    int mx, int my, int cbp_chroma, int cur_is_intra,
    int16_t *nz_dst, uint32_t *inout_mask, int slots, uint16_t *inout_cbp
) {
    int mb_idx = my * d->mb_w + mx;
    int sc_stride = d->mb_w * 2;
    uint16_t def_cbp = cur_is_intra ? 0x1CFu : 0x00Fu;
    uint16_t left_cbp = (mx > 0 && same_slice(d, mb_idx, mb_idx - 1)) ? d->mb_cbp[mb_idx - 1] : def_cbp;
    uint16_t top_cbp = (my > 0 && same_slice(d, mb_idx, mb_idx - d->mb_w)) ? d->mb_cbp[mb_idx - d->mb_w] : def_cbp;

    if (cbp_chroma >= 1) {
        for (int ci = 0; ci < 2; ci++) {
            int cbf_ctx = (((int)left_cbp >> (6 + ci)) & 1) + 2 * (((int)top_cbp >> (6 + ci)) & 1);
            int16_t blk[16];
            uint8_t dummy_nz = 0;
            int has_nz = cabac_dec_residual_block(
                cab, state, blk, 0, 4, CU264_CABAC_CAT_CHROMA_DC, cbf_ctx, &dummy_nz
            );
            if (has_nz < 0) return -1;
            if (has_nz) {
                *inout_cbp |= (uint16_t)(1u << (6 + ci));
                *inout_mask |= (1u << (25 + ci));
                memcpy(&nz_dst[slots * 16], blk, 32);
                slots++;
            }
        }
    }

    if (cbp_chroma == 2) {
        uint8_t *nz_planes[2] = { d->nz_u, d->nz_v };
        for (int pl = 0; pl < 2; pl++) {
            uint8_t *nz = nz_planes[pl];
            int mask_base = 16 + pl * 4;
            for (int b = 0; b < 4; b++) {
                int gx = mx * 2 + (b & 1), gy = my * 2 + (b >> 1);
                int cbf_ctx = cabac_dec_cbf_ctx_grid(d, nz, sc_stride, gx, gy, mx, my, 1, cur_is_intra);
                int16_t blk[16];
                uint8_t nz_cnt = 0;
                int has_nz = cabac_dec_residual_block(
                    cab, state, blk, 1, 15, CU264_CABAC_CAT_CHROMA_AC, cbf_ctx, &nz_cnt
                );
                if (has_nz < 0) return -1;
                nz[gy * sc_stride + gx] = nz_cnt;
                if (has_nz) {
                    *inout_mask |= (1u << (mask_base + b));
                    memcpy(&nz_dst[slots * 16], blk, 32);
                    slots++;
                }
            }
        }
    } else {
        for (int b = 0; b < 4; b++) {
            int gx = mx * 2 + (b & 1), gy = my * 2 + (b >> 1);
            d->nz_u[gy * sc_stride + gx] = 0;
            d->nz_v[gy * sc_stride + gx] = 0;
        }
    }
    return slots;
}

static int cabac_dec_4x4_residual(
    Cu264DecCtx *d, Cu264CabacDec *cab, uint8_t *state,
    int mx, int my, int cbp_luma, int cbp_chroma, int cur_is_intra,
    int16_t *nz_dst, uint32_t *out_mask, uint16_t *out_lnz, uint16_t *inout_cbp
) {
    int sy_stride = d->mb_w * 4;
    uint32_t mask = 0;
    uint16_t lnz = 0;
    int slots = 0;

    for (int b = 0; b < 16; b++) {
        int q = b >> 2;
        int bx4 = ((b & 1) | ((b & 4) >> 1));
        int by4 = (((b & 2) >> 1) | ((b & 8) >> 2));
        int gx = mx * 4 + bx4, gy = my * 4 + by4;
        if ((cbp_luma >> q) & 1) {
            int cbf_ctx = cabac_dec_cbf_ctx_grid(d, d->nz_y, sy_stride, gx, gy, mx, my, 2, cur_is_intra);
            int16_t blk[16];
            uint8_t nz_cnt = 0;
            int has_nz = cabac_dec_residual_block(
                cab, state, blk, 0, 16, CU264_CABAC_CAT_LUMA_4X4, cbf_ctx, &nz_cnt
            );
            if (has_nz < 0) return -1;
            d->nz_y[gy * sy_stride + gx] = nz_cnt;
            if (has_nz) {
                mask |= (1u << b);
                lnz |= (uint16_t)(1u << b);
                memcpy(&nz_dst[slots * 16], blk, 32);
                slots++;
            }
        } else {
            d->nz_y[gy * sy_stride + gx] = 0;
        }
    }

    slots = cabac_dec_chroma_residual(
        d, cab, state, mx, my, cbp_chroma, cur_is_intra, nz_dst, &mask, slots, inout_cbp
    );
    if (slots < 0) return -1;
    *out_mask = mask;
    *out_lnz = lnz;
    return slots;
}

static int cabac_dec_8x8_residual(
    Cu264DecCtx *d, Cu264CabacDec *cab, uint8_t *state,
    int mx, int my, int cbp_luma, int cbp_chroma, int cur_is_intra,
    int16_t *nz_dst, uint32_t *out_mask, uint16_t *out_lnz, uint16_t *inout_cbp
) {
    int sy_stride = d->mb_w * 4;
    uint32_t mask = 0;
    uint16_t lnz = 0;
    int slots = 0;

    for (int q = 0; q < 4; q++) {
        int qx = q & 1, qy = q >> 1;
        if ((cbp_luma >> q) & 1) {
            int16_t blk64[64];
            int cnt = cabac_dec_residual_block_8x8(cab, state, blk64);
            if (cnt < 0) return -1;
            for (int sy = 0; sy < 2; sy++) {
                for (int sx = 0; sx < 2; sx++) {
                    d->nz_y[(my * 4 + qy * 2 + sy) * sy_stride + (mx * 4 + qx * 2 + sx)] = 1;
                }
            }
            mask |= (1u << q);
            lnz |= (uint16_t)(0xFu << (q * 4));
            memcpy(&nz_dst[slots * 16], blk64, sizeof(blk64));
            slots += 4;
        } else {
            for (int sy = 0; sy < 2; sy++) {
                for (int sx = 0; sx < 2; sx++) {
                    d->nz_y[(my * 4 + qy * 2 + sy) * sy_stride + (mx * 4 + qx * 2 + sx)] = 0;
                }
            }
        }
    }

    slots = cabac_dec_chroma_residual(
        d, cab, state, mx, my, cbp_chroma, cur_is_intra, nz_dst, &mask, slots, inout_cbp
    );
    if (slots < 0) return -1;
    *out_mask = mask;
    *out_lnz = lnz;
    return slots;
}

static int cabac_dec_t8x8_flag(Cu264CabacDec *cab, uint8_t *state, const Cu264DecCtx *d, int mx, int my) {
    int mb_idx = my * d->mb_w + mx;
    int ctx = 0;
    if (mx > 0 && same_slice(d, mb_idx, mb_idx - 1) && d->h_meta[mb_idx - 1].transform_8x8) ctx++;
    if (my > 0 && same_slice(d, mb_idx, mb_idx - d->mb_w) && d->h_meta[mb_idx - d->mb_w].transform_8x8) ctx++;
    return cabac_dec_bin(cab, &state[399 + ctx]);
}

static int cabac_dec_i16_residual(
    Cu264DecCtx *d, Cu264CabacDec *cab, uint8_t *state,
    int mx, int my, int cbp_luma, int cbp_chroma,
    int16_t *nz_dst, uint32_t *out_mask, uint16_t *out_lnz, uint16_t *inout_cbp
) {
    int mb_idx = my * d->mb_w + mx;
    int sy_stride = d->mb_w * 4;
    uint32_t mask = 0;
    uint16_t lnz = 0;
    int slots = 0;

    int av_a = (mx > 0 && same_slice(d, mb_idx, mb_idx - 1));
    int av_b = (my > 0 && same_slice(d, mb_idx, mb_idx - d->mb_w));
    int dc_a = av_a ? ((d->mb_cbp[mb_idx - 1] >> 8) & 1) : 1;
    int dc_b = av_b ? ((d->mb_cbp[mb_idx - d->mb_w] >> 8) & 1) : 1;

    int16_t dc_y[16];
    uint8_t dummy_dc = 0;
    int has_dc = cabac_dec_residual_block(
        cab, state, dc_y, 0, 16, CU264_CABAC_CAT_I16_DC, dc_a + 2 * dc_b, &dummy_dc
    );
    if (has_dc < 0) return -1;
    if (has_dc) {
        *inout_cbp |= 0x100u;
        mask |= (1u << 24);
        memcpy(&nz_dst[slots * 16], dc_y, 32);
        slots++;
    }

    if (cbp_luma) {
        for (int b = 0; b < 16; b++) {
            int bx4 = ((b & 1) | ((b & 4) >> 1));
            int by4 = (((b & 2) >> 1) | ((b & 8) >> 2));
            int gx = mx * 4 + bx4, gy = my * 4 + by4;
            int cbf_ctx = cabac_dec_cbf_ctx_grid(d, d->nz_y, sy_stride, gx, gy, mx, my, 2, 1);
            int16_t ac_blk[16];
            uint8_t nz_cnt = 0;
            int has_nz = cabac_dec_residual_block(
                cab, state, ac_blk, 1, 15, CU264_CABAC_CAT_I16_AC, cbf_ctx, &nz_cnt
            );
            if (has_nz < 0) return -1;
            d->nz_y[gy * sy_stride + gx] = nz_cnt;
            if (has_nz) {
                mask |= (1u << b);
                lnz |= (uint16_t)(1u << b);
                memcpy(&nz_dst[slots * 16], ac_blk, 32);
                slots++;
            }
        }
    } else {
        for (int b = 0; b < 16; b++) {
            int bx4 = ((b & 1) | ((b & 4) >> 1));
            int by4 = (((b & 2) >> 1) | ((b & 8) >> 2));
            d->nz_y[(my * 4 + by4) * sy_stride + (mx * 4 + bx4)] = 0;
        }
    }

    slots = cabac_dec_chroma_residual(
        d, cab, state, mx, my, cbp_chroma, 1, nz_dst, &mask, slots, inout_cbp
    );
    if (slots < 0) return -1;
    *out_mask = mask;
    *out_lnz = lnz;
    return slots;
}

static int cabac_dec_intra_mb_type(
    Cu264CabacDec *cab, uint8_t *state, const Cu264DecCtx *d, int mx, int my, int ctx_base
) {
    int mb_idx = my * d->mb_w + mx;
    int is_i_slice = (ctx_base == 3) ? 1 : 0;
    uint8_t *st = &state[ctx_base];
    if (is_i_slice) {
        int ctx = 0;
        if (mx > 0 && same_slice(d, mb_idx, mb_idx - 1)) {
            uint8_t k = d->h_meta[mb_idx - 1].mb_kind;
            if (k == 1 || k == 3) ctx++;
        }
        if (my > 0 && same_slice(d, mb_idx, mb_idx - d->mb_w)) {
            uint8_t k = d->h_meta[mb_idx - d->mb_w].mb_kind;
            if (k == 1 || k == 3) ctx++;
        }
        if (!cabac_dec_bin(cab, &st[ctx])) return 0; /* I_4x4 */
        st += 2;
    } else {
        if (!cabac_dec_bin(cab, st)) return 0; /* I_4x4 */
    }
    if (cabac_dec_terminate(cab)) return 25; /* I_PCM */
    int mb_type = 1;
    mb_type += 12 * cabac_dec_bin(cab, &st[1]);
    if (cabac_dec_bin(cab, &st[2])) {
        mb_type += 4 + 4 * cabac_dec_bin(cab, &st[2 + is_i_slice]);
    }
    mb_type += 2 * cabac_dec_bin(cab, &st[3 + is_i_slice]);
    mb_type += 1 * cabac_dec_bin(cab, &st[3 + 2 * is_i_slice]);
    return mb_type;
}

static int cabac_dec_chroma_mode(Cu264CabacDec *cab, uint8_t *state, const Cu264DecCtx *d, int mx, int my) {
    int mb_idx = my * d->mb_w + mx;
    int ctx = 0;
    if (mx > 0 && same_slice(d, mb_idx, mb_idx - 1) &&
        d->h_meta[mb_idx - 1].mb_kind != 0 && d->h_meta[mb_idx - 1].chroma_mode != 0) ctx++;
    if (my > 0 && same_slice(d, mb_idx, mb_idx - d->mb_w) &&
        d->h_meta[mb_idx - d->mb_w].mb_kind != 0 && d->h_meta[mb_idx - d->mb_w].chroma_mode != 0) ctx++;

    if (!cabac_dec_bin(cab, &state[64 + ctx])) return 0;
    if (!cabac_dec_bin(cab, &state[67])) return 1;
    if (!cabac_dec_bin(cab, &state[67])) return 2;
    return 3;
}

static int cabac_dec_cbp(Cu264CabacDec *cab, uint8_t *state, const Cu264DecCtx *d, int mx, int my, int cur_is_intra) {
    int mb_idx = my * d->mb_w + mx;
    uint16_t def_cbp = cur_is_intra ? 0x1CFu : 0x00Fu;
    uint16_t left_cbp = (mx > 0 && same_slice(d, mb_idx, mb_idx - 1)) ? d->mb_cbp[mb_idx - 1] : def_cbp;
    uint16_t top_cbp = (my > 0 && same_slice(d, mb_idx, mb_idx - d->mb_w)) ? d->mb_cbp[mb_idx - d->mb_w] : def_cbp;

    int cbp = 0;
    int ctx = (!(left_cbp & 0x02u)) + 2 * (!(top_cbp & 0x04u));
    cbp += cabac_dec_bin(cab, &state[73 + ctx]);
    ctx = (!(cbp & 0x01)) + 2 * (!(top_cbp & 0x08u));
    cbp += cabac_dec_bin(cab, &state[73 + ctx]) << 1;
    ctx = (!(left_cbp & 0x08u)) + 2 * (!(cbp & 0x01));
    cbp += cabac_dec_bin(cab, &state[73 + ctx]) << 2;
    ctx = (!(cbp & 0x04)) + 2 * (!(cbp & 0x02));
    cbp += cabac_dec_bin(cab, &state[73 + ctx]) << 3;

    int la = (left_cbp >> 4) & 3;
    int tb = (top_cbp >> 4) & 3;
    ctx = (la > 0) + 2 * (tb > 0);
    if (cabac_dec_bin(cab, &state[77 + ctx])) {
        ctx = 4 + (la == 2) + 2 * (tb == 2);
        cbp |= (1 + cabac_dec_bin(cab, &state[77 + ctx])) << 4;
    }
    return cbp;
}

static int cabac_dec_qp_delta(Cu264CabacDec *cab, uint8_t *state, int *cur_qp, int *prev_dqp) {
    if (!cabac_dec_bin(cab, &state[60 + (*prev_dqp != 0)])) {
        *prev_dqp = 0;
        return 0;
    }
    int val = 1, ctx = 2;
    while (cabac_dec_bin(cab, &state[60 + ctx])) {
        ctx = 3;
        val++;
        if (val > 102) return -1;
    }
    int dqp = (val & 1) ? ((val + 1) >> 1) : -((val + 1) >> 1);
    *prev_dqp = dqp;
    *cur_qp = (*cur_qp + dqp + 52) % 52;
    return 0;
}

static int cabac_dec_ref_idx(
    const Cu264DecCtx *d, Cu264CabacDec *cab, uint8_t *state,
    int list, int mx, int my, int bx4, int by4, int num_ref_active
) {
    if (num_ref_active <= 1) return 0;
    int cur = my * d->mb_w + mx;
    int av_a = 0, av_b = 0, sk_a = 0, sk_b = 0;
    int8_t rf_a = -1, rf_b = -1;
    int16_t dummy_x = 0, dummy_y = 0;
    get_mv_neighbor(d, cur, mx, my, list, bx4 - 1, by4, &av_a, &rf_a, &dummy_x, &dummy_y, &sk_a);
    get_mv_neighbor(d, cur, mx, my, list, bx4, by4 - 1, &av_b, &rf_b, &dummy_x, &dummy_y, &sk_b);
    int ctx = ((av_a && !sk_a && rf_a > 0) ? 1 : 0) + ((av_b && !sk_b && rf_b > 0) ? 2 : 0);
    int r = 0;
    while (cabac_dec_bin(cab, &state[54 + ctx])) {
        r++;
        ctx = (ctx >> 2) + 4;
        if (r >= num_ref_active) return -1;
    }
    return r;
}

static int cabac_dec_mvd_comp(Cu264CabacDec *cab, uint8_t *state, int ctxbase, int amvd, uint8_t *out_abs) {
    int ctx0 = (amvd >= 3) + (amvd > 32);
    if (!cabac_dec_bin(cab, &state[ctxbase + ctx0])) {
        *out_abs = 0;
        return 0;
    }
    int mvd = 1, bctx = ctxbase + 3;
    while (mvd < 9 && cabac_dec_bin(cab, &state[bctx])) {
        if (mvd < 4) bctx++;
        mvd++;
    }
    if (mvd >= 9) {
        int k = 3;
        while (cabac_dec_bypass(cab)) {
            mvd += 1 << k;
            k++;
            if (k > 24) return 0x7FFFFFFF;
        }
        while (k-- > 0) mvd += cabac_dec_bypass(cab) << k;
        *out_abs = (uint8_t)(mvd < 70 ? mvd : 70);
    } else {
        *out_abs = (uint8_t)mvd;
    }
    return cabac_dec_bypass(cab) ? -mvd : mvd;
}

static int cabac_dec_mvd_part(
    Cu264DecCtx *d, Cu264CabacDec *cab, uint8_t *state,
    int list, int mx, int my, int bx4, int by4, int bw4, int bh4, int *out_dx, int *out_dy
) {
    int cur = my * d->mb_w + mx;
    int stride4 = d->mb_w * 4;
    int gx = mx * 4 + bx4, gy = my * 4 + by4;
    int av_a = (bx4 > 0) || (mx > 0 && same_slice(d, cur, cur - 1));
    int av_b = (by4 > 0) || (my > 0 && same_slice(d, cur, cur - d->mb_w));
    int amvd_x = (av_a ? (int)d->mb_mvd[gy * stride4 + gx - 1][list][0] : 0) +
                 (av_b ? (int)d->mb_mvd[(gy - 1) * stride4 + gx][list][0] : 0);
    int amvd_y = (av_a ? (int)d->mb_mvd[gy * stride4 + gx - 1][list][1] : 0) +
                 (av_b ? (int)d->mb_mvd[(gy - 1) * stride4 + gx][list][1] : 0);
    uint8_t cx = 0, cy = 0;
    int dx = cabac_dec_mvd_comp(cab, state, 40, amvd_x, &cx);
    int dy = cabac_dec_mvd_comp(cab, state, 47, amvd_y, &cy);
    if (dx == 0x7FFFFFFF || dy == 0x7FFFFFFF) return -1;
    for (int py = 0; py < bh4; py++) {
        for (int px = 0; px < bw4; px++) {
            int idx = (gy + py) * stride4 + (gx + px);
            d->mb_mvd[idx][list][0] = cx;
            d->mb_mvd[idx][list][1] = cy;
        }
    }
    *out_dx = dx;
    *out_dy = dy;
    return 0;
}

typedef struct {
    uint8_t shape; /* 0=direct, 1=16x16, 2=16x8, 3=8x16 */
    uint8_t dir0;  /* bit0=L0, bit1=L1 */
    uint8_t dir1;
} BPartDesc;

static const BPartDesc g_b_mb_desc[22] = {
    {0, 0, 0}, /* 0: B_Direct_16x16 */
    {1, 1, 0}, /* 1: B_L0_16x16 */
    {1, 2, 0}, /* 2: B_L1_16x16 */
    {1, 3, 0}, /* 3: B_Bi_16x16 */
    {2, 1, 1}, /* 4: B_L0_L0_16x8 */
    {3, 1, 1}, /* 5: B_L0_L0_8x16 */
    {2, 2, 2}, /* 6: B_L1_L1_16x8 */
    {3, 2, 2}, /* 7: B_L1_L1_8x16 */
    {2, 1, 2}, /* 8: B_L0_L1_16x8 */
    {3, 1, 2}, /* 9: B_L0_L1_8x16 */
    {2, 2, 1}, /* 10: B_L1_L0_16x8 */
    {3, 2, 1}, /* 11: B_L1_L0_8x16 */
    {2, 1, 3}, /* 12: B_L0_Bi_16x8 */
    {3, 1, 3}, /* 13: B_L0_Bi_8x16 */
    {2, 2, 3}, /* 14: B_L1_Bi_16x8 */
    {3, 2, 3}, /* 15: B_L1_Bi_8x16 */
    {2, 3, 1}, /* 16: B_Bi_L0_16x8 */
    {3, 3, 1}, /* 17: B_Bi_L0_8x16 */
    {2, 3, 2}, /* 18: B_Bi_L1_16x8 */
    {3, 3, 2}, /* 19: B_Bi_L1_8x16 */
    {2, 3, 3}, /* 20: B_Bi_Bi_16x8 */
    {3, 3, 3}, /* 21: B_Bi_Bi_8x16 */
};

typedef struct {
    uint8_t split; /* 0=8x8, 1=8x4, 2=4x8, 3=4x4 */
    uint8_t dir;   /* bit0=L0, bit1=L1 */
    uint8_t nsub;
    uint8_t sw, sh;
} BSubDesc;

static const BSubDesc g_b_sub_desc[13] = {
    {0, 0, 1, 8, 8}, /* 0: B_Direct_8x8 */
    {0, 1, 1, 8, 8}, /* 1: B_L0_8x8 */
    {0, 2, 1, 8, 8}, /* 2: B_L1_8x8 */
    {0, 3, 1, 8, 8}, /* 3: B_Bi_8x8 */
    {1, 1, 2, 8, 4}, /* 4: B_L0_8x4 */
    {2, 1, 2, 4, 8}, /* 5: B_L0_4x8 */
    {1, 2, 2, 8, 4}, /* 6: B_L1_8x4 */
    {2, 2, 2, 4, 8}, /* 7: B_L1_4x8 */
    {1, 3, 2, 8, 4}, /* 8: B_Bi_8x4 */
    {2, 3, 2, 4, 8}, /* 9: B_Bi_4x8 */
    {3, 1, 4, 4, 4}, /* 10: B_L0_4x4 */
    {3, 2, 4, 4, 4}, /* 11: B_L1_4x4 */
    {3, 3, 4, 4, 4}, /* 12: B_Bi_4x4 */
};

static inline int dec_sar(int v, int s) {
    return (v >= 0) ? (v >> s) : -((-v + (1 << s) - 1) >> s);
}

static inline int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static int min_pos_ref3(int a, int b, int c) {
    int r = -1;
    if (a >= 0 && (r < 0 || a < r)) r = a;
    if (b >= 0 && (r < 0 || b < r)) r = b;
    if (c >= 0 && (r < 0 || c < r)) r = c;
    return r;
}

static void derive_b_direct_spatial_base(
    const Cu264DecCtx *d, int mx, int my,
    int *out_r0, int16_t *out_mv0x, int16_t *out_mv0y,
    int *out_r1, int16_t *out_mv1x, int16_t *out_mv1y,
    int *out_zero_flag
) {
    int cur = my * d->mb_w + mx;
    int r0 = -1, r1 = -1;
    int16_t mv0x = 0, mv0y = 0, mv1x = 0, mv1y = 0;

    for (int list = 0; list < 2; list++) {
        int av_a = 0, av_b = 0, av_c = 0;
        int8_t rf_a = -1, rf_b = -1, rf_c = -1;
        int16_t dx = 0, dy = 0;
        get_mv_neighbor(d, cur, mx, my, list, -1, 0, &av_a, &rf_a, &dx, &dy, NULL);
        get_mv_neighbor(d, cur, mx, my, list, 0, -1, &av_b, &rf_b, &dx, &dy, NULL);
        get_mv_neighbor(d, cur, mx, my, list, 4, -1, &av_c, &rf_c, &dx, &dy, NULL);
        if (!av_c) get_mv_neighbor(d, cur, mx, my, list, -1, -1, &av_c, &rf_c, &dx, &dy, NULL);
        int mr = min_pos_ref3(rf_a, rf_b, rf_c);
        if (list == 0) r0 = mr;
        else r1 = mr;
    }
    int zf = (r0 < 0 && r1 < 0) ? 1 : 0;
    if (zf) {
        r0 = 0; r1 = 0;
    } else {
        if (r0 >= 0) predict_mv_dec(d, mx, my, 0, 0, 0, 16, 16, r0, &mv0x, &mv0y, NULL, NULL);
        if (r1 >= 0) predict_mv_dec(d, mx, my, 1, 0, 0, 16, 16, r1, &mv1x, &mv1y, NULL, NULL);
    }
    *out_r0 = r0; *out_mv0x = mv0x; *out_mv0y = mv0y;
    *out_r1 = r1; *out_mv1x = mv1x; *out_mv1y = mv1y;
    *out_zero_flag = zf;
}

static void derive_b_direct_region(
    const Cu264DecCtx *d, int mx, int my,
    int bx0, int by0, int bw4, int bh4,
    int s_r0, int16_t s_mv0x, int16_t s_mv0y,
    int s_r1, int16_t s_mv1x, int16_t s_mv1y,
    int s_zero, Cu264DecMbMeta *m
) {
    int mb_idx = my * d->mb_w + mx;
    const DecDpbSlot *col = &d->dpb[d->slice_ref_l1[0]];
    const DecColMb *cm = col->col_mbs ? &col->col_mbs[mb_idx] : NULL;
    int inf8 = d->slice_sps ? d->slice_sps->direct_8x8_inference : 1;

    for (int py = 0; py < bh4; py++) {
        for (int px = 0; px < bw4; px++) {
            int bx4 = bx0 + px, by4 = by0 + py;
            int z = raster_to_z_c(bx4, by4);
            int col_bx4 = inf8 ? ((bx4 >> 1) * 3) : bx4;
            int col_by4 = inf8 ? ((by4 >> 1) * 3) : by4;
            int col_z = raster_to_z_c(col_bx4, col_by4);

            if (d->slice_direct_spatial) {
                int col_zero = 0;
                if (!s_zero && !col->is_long_term && cm && !(cm->flags[col_z] & 0x80u)) {
                    if ((cm->flags[col_z] & 0x02u) &&
                        cm->mvx[col_z] >= -1 && cm->mvx[col_z] <= 1 &&
                        cm->mvy[col_z] >= -1 && cm->mvy[col_z] <= 1) {
                        col_zero = 1;
                    }
                }
                if (s_r0 >= 0) {
                    m->ref_idx[z] = (int8_t)s_r0;
                    if (col_zero && s_r0 == 0) { m->mvx[z] = 0; m->mvy[z] = 0; }
                    else { m->mvx[z] = s_mv0x; m->mvy[z] = s_mv0y; }
                } else {
                    m->ref_idx[z] = -1; m->mvx[z] = 0; m->mvy[z] = 0;
                }
                if (s_r1 >= 0) {
                    m->ref_idx1[z] = (int8_t)s_r1;
                    if (col_zero && s_r1 == 0) { m->mvx1[z] = 0; m->mvy1[z] = 0; }
                    else { m->mvx1[z] = s_mv1x; m->mvy1[z] = s_mv1y; }
                } else {
                    m->ref_idx1[z] = -1; m->mvx1[z] = 0; m->mvy1[z] = 0;
                }
            } else {
                if (!cm || (cm->flags[col_z] & 0x80u)) {
                    m->ref_idx[z] = 0;  m->mvx[z] = 0;  m->mvy[z] = 0;
                    m->ref_idx1[z] = 0; m->mvx1[z] = 0; m->mvy1[z] = 0;
                } else {
                    int r0 = 0;
                    for (int i = 0; i < d->slice_num_ref_l0 && i < 16; i++) {
                        int s = d->slice_ref_l0[i];
                        if ((uint64_t)d->dpb[s].decode_order == cm->ref_pic_id[col_z]) {
                            r0 = i; break;
                        }
                    }
                    const DecDpbSlot *pic0 = &d->dpb[d->slice_ref_l0[r0]];
                    int td = clamp_i(col->poc - pic0->poc, -128, 127);
                    m->ref_idx[z] = (int8_t)r0;
                    m->ref_idx1[z] = 0;
                    if (pic0->is_long_term || col->is_long_term || td == 0) {
                        m->mvx[z] = cm->mvx[col_z];
                        m->mvy[z] = cm->mvy[col_z];
                        m->mvx1[z] = 0;
                        m->mvy1[z] = 0;
                    } else {
                        int tb = clamp_i(d->cur_poc - pic0->poc, -128, 127);
                        int tx = (16384 + ((td < 0 ? -td : td) >> 1)) / td;
                        int dist = clamp_i(dec_sar(tb * tx + 32, 6), -1024, 1023);
                        int16_t mx0 = (int16_t)dec_sar(dist * (int)cm->mvx[col_z] + 128, 8);
                        int16_t my0 = (int16_t)dec_sar(dist * (int)cm->mvy[col_z] + 128, 8);
                        m->mvx[z] = mx0;
                        m->mvy[z] = my0;
                        m->mvx1[z] = (int16_t)(mx0 - cm->mvx[col_z]);
                        m->mvy1[z] = (int16_t)(my0 - cm->mvy[col_z]);
                    }
                }
            }
        }
    }
}

static int cabac_dec_b_mb_type(
    Cu264CabacDec *cab, uint8_t *state, const Cu264DecCtx *d, int mx, int my, int *out_is_intra
) {
    int mb_idx = my * d->mb_w + mx;
    int ctx0 = ((mx > 0 && same_slice(d, mb_idx, mb_idx - 1) && !(d->mb_direct[mb_idx - 1] & 0x10u)) ? 1 : 0) +
               ((my > 0 && same_slice(d, mb_idx, mb_idx - d->mb_w) && !(d->mb_direct[mb_idx - d->mb_w] & 0x10u)) ? 1 : 0);
    *out_is_intra = 0;
    if (!cabac_dec_bin(cab, &state[27 + ctx0])) return 0; /* B_Direct_16x16 */
    if (!cabac_dec_bin(cab, &state[30])) {
        return 1 + cabac_dec_bin(cab, &state[32]); /* 1: B_L0_16x16, 2: B_L1_16x16 */
    }
    if (!cabac_dec_bin(cab, &state[31])) {
        int b = cabac_dec_bin(cab, &state[32]) << 2;
        b |= cabac_dec_bin(cab, &state[32]) << 1;
        b |= cabac_dec_bin(cab, &state[32]);
        return 3 + b; /* 3..10 */
    }
    int b3 = cabac_dec_bin(cab, &state[32]);
    int b4 = cabac_dec_bin(cab, &state[32]);
    int b5 = cabac_dec_bin(cab, &state[32]);
    if (b3 == 0) {
        int b6 = cabac_dec_bin(cab, &state[32]);
        return 12 + ((b4 << 2) | (b5 << 1) | b6); /* 12..19 */
    }
    int p3 = (b3 << 2) | (b4 << 1) | b5;
    if (p3 == 4) return 20 + cabac_dec_bin(cab, &state[32]);
    if (p3 == 5) {
        *out_is_intra = 1;
        return cabac_dec_intra_mb_type(cab, state, d, mx, my, 32);
    }
    if (p3 == 6) return 11; /* B_L1_L0_8x16 */
    return 22;              /* B_8x8 */
}

static int cabac_dec_b_sub_mb_type(Cu264CabacDec *cab, uint8_t *state) {
    if (!cabac_dec_bin(cab, &state[36])) return 0; /* B_Direct_8x8 */
    if (!cabac_dec_bin(cab, &state[37])) {
        return 1 + cabac_dec_bin(cab, &state[39]); /* 1: B_L0_8x8, 2: B_L1_8x8 */
    }
    if (!cabac_dec_bin(cab, &state[38])) {
        int b3 = cabac_dec_bin(cab, &state[39]);
        int b4 = cabac_dec_bin(cab, &state[39]);
        return 3 + ((b3 << 1) | b4); /* 3..6 */
    }
    if (!cabac_dec_bin(cab, &state[39])) {
        int b4 = cabac_dec_bin(cab, &state[39]);
        int b5 = cabac_dec_bin(cab, &state[39]);
        return 7 + ((b4 << 1) | b5); /* 7..10 */
    }
    return 11 + cabac_dec_bin(cab, &state[39]); /* 11..12 */
}

static int dec_read_ref(
    const Cu264DecCtx *d, Cu264BitReader *br, Cu264CabacDec *cab, uint8_t *state, int is_cabac,
    int list, int mx, int my, int bx4, int by4, int nref
) {
    if (is_cabac) return cabac_dec_ref_idx(d, cab, state, list, mx, my, bx4, by4, nref);
    return (nref > 1) ? (int)br_get_te(br, nref - 1) : 0;
}

static int dec_read_mvd(
    Cu264DecCtx *d, Cu264BitReader *br, Cu264CabacDec *cab, uint8_t *state, int is_cabac,
    int list, int mx, int my, int bx4, int by4, int bw4, int bh4, int *out_dx, int *out_dy
) {
    if (is_cabac) return cabac_dec_mvd_part(d, cab, state, list, mx, my, bx4, by4, bw4, bh4, out_dx, out_dy);
    *out_dx = br_get_se(br);
    *out_dy = br_get_se(br);
    return 0;
}

static int parse_b_mb_motion(
    Cu264DecCtx *d, Cu264BitReader *br, Cu264CabacDec *cab, uint8_t *state, int is_cabac,
    int mx, int my, uint32_t raw_mb_type, Cu264DecMbMeta *m, int *out_no_sub_lt8x8
) {
    m->mb_kind = 0;
    zero_mb_mvd(d, mx, my);
    int num_ref[2] = { d->slice_num_ref_l0, d->slice_num_ref_l1 };
    int inf8 = d->slice_sps ? d->slice_sps->direct_8x8_inference : 1;

    if (raw_mb_type == 0) {
        int s_r0 = -1, s_r1 = -1, s_zero = 0;
        int16_t mv0x = 0, mv0y = 0, mv1x = 0, mv1y = 0;
        if (d->slice_direct_spatial) {
            derive_b_direct_spatial_base(d, mx, my, &s_r0, &mv0x, &mv0y, &s_r1, &mv1x, &mv1y, &s_zero);
        }
        derive_b_direct_region(d, mx, my, 0, 0, 4, 4, s_r0, mv0x, mv0y, s_r1, mv1x, mv1y, s_zero, m);
        *out_no_sub_lt8x8 = inf8;
        return 0;
    }

    if (raw_mb_type <= 21u) {
        BPartDesc desc = g_b_mb_desc[raw_mb_type];
        int npart = (desc.shape == 1) ? 1 : 2;
        int pw = (desc.shape == 3) ? 8 : 16;
        int ph = (desc.shape == 2) ? 8 : 16;
        uint8_t pdir[2] = { desc.dir0, desc.dir1 };
        int ridx[2][2] = {{0}};

        for (int list = 0; list < 2; list++) {
            for (int p = 0; p < npart; p++) {
                if (!(pdir[p] & (1u << list))) continue;
                int x0 = (desc.shape == 3) ? (p * 8) : 0;
                int y0 = (desc.shape == 2) ? (p * 8) : 0;
                int r = dec_read_ref(d, br, cab, state, is_cabac, list, mx, my, x0 >> 2, y0 >> 2, num_ref[list]);
                if (r < 0) return -1;
                ridx[list][p] = r;
                for (int py = 0; py < (ph >> 2); py++) {
                    for (int px = 0; px < (pw >> 2); px++) {
                        int b = raster_to_z_c((x0 >> 2) + px, (y0 >> 2) + py);
                        if (list == 0) m->ref_idx[b] = (int8_t)r;
                        else m->ref_idx1[b] = (int8_t)r;
                    }
                }
            }
        }
        for (int list = 0; list < 2; list++) {
            for (int p = 0; p < npart; p++) {
                if (!(pdir[p] & (1u << list))) continue;
                int x0 = (desc.shape == 3) ? (p * 8) : 0;
                int y0 = (desc.shape == 2) ? (p * 8) : 0;
                int dx = 0, dy = 0;
                if (dec_read_mvd(d, br, cab, state, is_cabac, list, mx, my, x0 >> 2, y0 >> 2, pw >> 2, ph >> 2, &dx, &dy) < 0) {
                    return -1;
                }
                int16_t pmvx = 0, pmvy = 0;
                predict_mv_dec(d, mx, my, list, x0, y0, pw, ph, ridx[list][p], &pmvx, &pmvy, NULL, NULL);
                int16_t mvx = (int16_t)(pmvx + dx), mvy = (int16_t)(pmvy + dy);
                for (int py = 0; py < (ph >> 2); py++) {
                    for (int px = 0; px < (pw >> 2); px++) {
                        int b = raster_to_z_c((x0 >> 2) + px, (y0 >> 2) + py);
                        if (list == 0) { m->mvx[b] = mvx; m->mvy[b] = mvy; }
                        else { m->mvx1[b] = mvx; m->mvy1[b] = mvy; }
                    }
                }
            }
        }
        *out_no_sub_lt8x8 = 1;
        return 0;
    }

    if (raw_mb_type == 22u) {
        int sub_type[4], has_direct = 0;
        uint8_t qmask = 0;
        *out_no_sub_lt8x8 = 1;
        for (int q = 0; q < 4; q++) {
            sub_type[q] = is_cabac ? cabac_dec_b_sub_mb_type(cab, state) : (int)br_get_ue(br);
            if (sub_type[q] < 0 || sub_type[q] > 12) return -1;
            if (sub_type[q] == 0) {
                has_direct = 1;
                qmask |= (uint8_t)(1u << q);
                if (!inf8) *out_no_sub_lt8x8 = 0;
            } else if (sub_type[q] > 3) {
                *out_no_sub_lt8x8 = 0;
            }
        }
        d->mb_direct[my * d->mb_w + mx] = qmask;
        if (has_direct) {
            int s_r0 = -1, s_r1 = -1, s_zero = 0;
            int16_t mv0x = 0, mv0y = 0, mv1x = 0, mv1y = 0;
            if (d->slice_direct_spatial) {
                derive_b_direct_spatial_base(d, mx, my, &s_r0, &mv0x, &mv0y, &s_r1, &mv1x, &mv1y, &s_zero);
            }
            for (int q = 0; q < 4; q++) {
                if (sub_type[q] == 0) {
                    derive_b_direct_region(
                        d, mx, my, (q & 1) * 2, (q >> 1) * 2, 2, 2,
                        s_r0, mv0x, mv0y, s_r1, mv1x, mv1y, s_zero, m
                    );
                }
            }
        }
        int ridx[2][4] = {{0}};
        for (int list = 0; list < 2; list++) {
            for (int q = 0; q < 4; q++) {
                int st = sub_type[q];
                if (st == 0 || !(g_b_sub_desc[st].dir & (1u << list))) continue;
                int bx4 = (q & 1) * 2, by4 = (q >> 1) * 2;
                int r = dec_read_ref(d, br, cab, state, is_cabac, list, mx, my, bx4, by4, num_ref[list]);
                if (r < 0) return -1;
                ridx[list][q] = r;
                for (int py = 0; py < 2; py++) {
                    for (int px = 0; px < 2; px++) {
                        int b = raster_to_z_c(bx4 + px, by4 + py);
                        if (list == 0) m->ref_idx[b] = (int8_t)r;
                        else m->ref_idx1[b] = (int8_t)r;
                    }
                }
            }
        }
        for (int list = 0; list < 2; list++) {
            for (int q = 0; q < 4; q++) {
                int st = sub_type[q];
                if (st == 0 || !(g_b_sub_desc[st].dir & (1u << list))) continue;
                BSubDesc sd = g_b_sub_desc[st];
                int qx0 = (q & 1) * 8, qy0 = (q >> 1) * 8;
                for (int sp = 0; sp < (int)sd.nsub; sp++) {
                    int sx0 = qx0 + ((sd.split == 2 || sd.split == 3) ? ((sp & 1) * 4) : 0);
                    int sy0 = qy0 + ((sd.split == 1) ? (sp * 4) : ((sd.split == 3) ? ((sp >> 1) * 4) : 0));
                    int dx = 0, dy = 0;
                    if (dec_read_mvd(d, br, cab, state, is_cabac, list, mx, my,
                                     sx0 >> 2, sy0 >> 2, sd.sw >> 2, sd.sh >> 2, &dx, &dy) < 0) {
                        return -1;
                    }
                    int16_t pmvx = 0, pmvy = 0;
                    predict_mv_dec(d, mx, my, list, sx0, sy0, sd.sw, sd.sh, ridx[list][q], &pmvx, &pmvy, NULL, NULL);
                    int16_t mvx = (int16_t)(pmvx + dx), mvy = (int16_t)(pmvy + dy);
                    for (int py = 0; py < (sd.sh >> 2); py++) {
                        for (int px = 0; px < (sd.sw >> 2); px++) {
                            int b = raster_to_z_c((sx0 >> 2) + px, (sy0 >> 2) + py);
                            if (list == 0) { m->mvx[b] = mvx; m->mvy[b] = mvy; }
                            else { m->mvx1[b] = mvx; m->mvy1[b] = mvy; }
                        }
                    }
                }
            }
        }
        return 0;
    }
    return -1;
}

static int parse_slice_mbs_cabac(
    Cu264DecCtx *d, Cu264BitReader *br, const DecPps *pps,
    int slice_type, int cabac_init_idc, int first_mb, int num_ref_l0_active,
    int cur_qp, uint32_t *out_nz_slots, int *out_pcm_mbs, int *out_intra_cnt
) {
    while (br->bit_pos & 7) {
        if (br_get_bits(br, 1) != 1) return -1; /* cabac_alignment_one_bit */
    }
    Cu264CabacDec cab;
    if (cabac_dec_init(&cab, br->data, br->rbsp_len, br->bit_pos) < 0) return -1;

    uint8_t state[436];
    cu264_cabac_init_states_hp(state, (slice_type == 2), cabac_init_idc, cur_qp);

    int mb_idx = first_mb;
    uint32_t total_nz_slots = *out_nz_slots;
    int total_pcm_mbs = *out_pcm_mbs;
    int intra_mb_cnt = *out_intra_cnt;
    int max_nz_cap = d->num_mbs * 27;
    int prev_dqp = 0;

    while (mb_idx < d->num_mbs) {
        int mx = mb_idx % d->mb_w, my = mb_idx / d->mb_w;
        d->mb_slice_id[mb_idx] = d->cur_slice_id;
        Cu264DecMbMeta *m = &d->h_meta[mb_idx];
        dec_meta_init_mb(m, (uint8_t)pps->constrained_intra_pred);

        if (slice_type == 0 || slice_type == 1) {
            int skip_base = (slice_type == 1) ? 24 : 11;
            int skip_ctx = ((mx > 0 && same_slice(d, mb_idx, mb_idx - 1) && !d->mb_skip[mb_idx - 1]) ? 1 : 0) +
                           ((my > 0 && same_slice(d, mb_idx, mb_idx - d->mb_w) && !d->mb_skip[mb_idx - d->mb_w]) ? 1 : 0);
            if (cabac_dec_bin(&cab, &state[skip_base + skip_ctx])) {
                m->mb_kind = 0;
                m->qp = (uint8_t)cur_qp;
                if (slice_type == 1) {
                    int s_r0 = -1, s_r1 = -1, s_zero = 0;
                    int16_t mv0x = 0, mv0y = 0, mv1x = 0, mv1y = 0;
                    if (d->slice_direct_spatial) {
                        derive_b_direct_spatial_base(d, mx, my, &s_r0, &mv0x, &mv0y, &s_r1, &mv1x, &mv1y, &s_zero);
                    }
                    derive_b_direct_region(d, mx, my, 0, 0, 4, 4, s_r0, mv0x, mv0y, s_r1, mv1x, mv1y, s_zero, m);
                } else {
                    int16_t pmvx, pmvy, skx, sky;
                    predict_mv_dec(d, mx, my, 0, 0, 0, 16, 16, 0, &pmvx, &pmvy, &skx, &sky);
                    for (int b = 0; b < 16; b++) {
                        m->mvx[b] = skx; m->mvy[b] = sky; m->ref_idx[b] = 0;
                    }
                }
                zero_mb_nz(d, mx, my, 0);
                zero_mb_mvd(d, mx, my);
                d->mb_skip[mb_idx] = 1;
                d->mb_direct[mb_idx] = (slice_type == 1) ? 0x1Fu : 0u;
                d->mb_cbp[mb_idx] = 0;
                prev_dqp = 0;
                int eos = cabac_dec_terminate(&cab);
                if (cab.err) return -1;
                mb_idx++;
                if (eos) break;
                continue;
            }
        }
        d->mb_skip[mb_idx] = 0;

        int is_intra_mb = 0;
        uint32_t raw_mb_type = 0;
        if (slice_type == 2) {
            is_intra_mb = 1;
            raw_mb_type = (uint32_t)cabac_dec_intra_mb_type(&cab, state, d, mx, my, 3);
        } else if (slice_type == 1) {
            raw_mb_type = (uint32_t)cabac_dec_b_mb_type(&cab, state, d, mx, my, &is_intra_mb);
        } else if (!cabac_dec_bin(&cab, &state[14])) {
            if (!cabac_dec_bin(&cab, &state[15])) {
                raw_mb_type = 3u * (uint32_t)cabac_dec_bin(&cab, &state[16]);
            } else {
                raw_mb_type = 2u - (uint32_t)cabac_dec_bin(&cab, &state[17]);
            }
        } else {
            is_intra_mb = 1;
            raw_mb_type = (uint32_t)cabac_dec_intra_mb_type(&cab, state, d, mx, my, 17);
        }
        d->mb_direct[mb_idx] = (!is_intra_mb && slice_type == 1 && raw_mb_type == 0) ? 0x1Fu : 0u;

        if (is_intra_mb) {
            intra_mb_cnt++;
            zero_mb_mvd(d, mx, my);
            if (raw_mb_type == 25) {
                int byte_pos = (cab.bit_pos + 7) >> 3;
                if (byte_pos + 384 > cab.rbsp_len || total_pcm_mbs >= d->pcm_cap_mbs) return -1;
                memcpy(&d->h_pcm_buf[(size_t)total_pcm_mbs * 384u], cab.rbsp + byte_pos, 384u);
                m->mb_kind = 3;
                m->qp = 0;
                m->coeff_offset = (uint32_t)total_pcm_mbs;
                total_pcm_mbs++;
                zero_mb_nz(d, mx, my, 16);
                d->mb_cbp[mb_idx] = 0x1EFu;
                prev_dqp = 0;
                if (cabac_dec_init(&cab, cab.rbsp, cab.rbsp_len, (byte_pos + 384) * 8) < 0) return -1;
                int eos = cabac_dec_terminate(&cab);
                if (cab.err) return -1;
                mb_idx++;
                if (eos) break;
                continue;
            } else if (raw_mb_type == 0) {
                m->mb_kind = 2;
                int t8 = pps->transform_8x8_mode ? cabac_dec_t8x8_flag(&cab, state, d, mx, my) : 0;
                m->transform_8x8 = (uint8_t)t8;
                if (t8) {
                    for (int q = 0; q < 4; q++) {
                        int bx8 = q & 1, by8 = q >> 1;
                        int mpm = get_i4_mpm(d, mx, my, bx8 * 2, by8 * 2, pps->constrained_intra_pred);
                        int mode8;
                        if (cabac_dec_bin(&cab, &state[68])) {
                            mode8 = mpm;
                        } else {
                            int rem = cabac_dec_bin(&cab, &state[69]);
                            rem += 2 * cabac_dec_bin(&cab, &state[69]);
                            rem += 4 * cabac_dec_bin(&cab, &state[69]);
                            mode8 = (rem < mpm) ? rem : (rem + 1);
                        }
                        for (int sy = 0; sy < 2; sy++) {
                            for (int sx = 0; sx < 2; sx++) {
                                m->intra4x4_modes[raster_to_z_c(bx8 * 2 + sx, by8 * 2 + sy)] = (uint8_t)mode8;
                            }
                        }
                    }
                } else {
                    for (int b = 0; b < 16; b++) {
                        int bx4 = ((b & 1) | ((b & 4) >> 1));
                        int by4 = (((b & 2) >> 1) | ((b & 8) >> 2));
                        int mpm = get_i4_mpm(d, mx, my, bx4, by4, pps->constrained_intra_pred);
                        if (cabac_dec_bin(&cab, &state[68])) {
                            m->intra4x4_modes[b] = (uint8_t)mpm;
                        } else {
                            int rem = cabac_dec_bin(&cab, &state[69]);
                            rem += 2 * cabac_dec_bin(&cab, &state[69]);
                            rem += 4 * cabac_dec_bin(&cab, &state[69]);
                            m->intra4x4_modes[b] = (uint8_t)(rem < mpm ? rem : (rem + 1));
                        }
                    }
                }
                m->chroma_mode = (uint8_t)cabac_dec_chroma_mode(&cab, state, d, mx, my);
                int cbp = cabac_dec_cbp(&cab, state, d, mx, my, 1);
                int cbp_luma = cbp & 15, cbp_chroma = (cbp >> 4) & 3;
                uint16_t cab_cbp = (uint16_t)cbp;
                if (cbp > 0) {
                    if (cabac_dec_qp_delta(&cab, state, &cur_qp, &prev_dqp) < 0) return -1;
                    m->qp = (uint8_t)cur_qp;
                    m->coeff_offset = total_nz_slots;
                    int used = t8
                        ? cabac_dec_8x8_residual(
                            d, &cab, state, mx, my, cbp_luma, cbp_chroma, 1,
                            &d->h_nz_blocks[total_nz_slots * 16u], &m->block_mask, &m->luma_nz_mask, &cab_cbp)
                        : cabac_dec_4x4_residual(
                            d, &cab, state, mx, my, cbp_luma, cbp_chroma, 1,
                            &d->h_nz_blocks[total_nz_slots * 16u], &m->block_mask, &m->luma_nz_mask, &cab_cbp);
                    if (used < 0 || (int)total_nz_slots + used > max_nz_cap) return -1;
                    total_nz_slots += (uint32_t)used;
                } else {
                    prev_dqp = 0;
                    m->qp = (uint8_t)cur_qp;
                    zero_mb_nz(d, mx, my, 0);
                }
                d->mb_cbp[mb_idx] = cab_cbp;
            } else {
                uint32_t im = raw_mb_type - 1u;
                m->mb_kind = 1;
                m->pred_mode = (uint8_t)(im & 3u);
                int cbp_chroma = (int)((im >> 2) % 3u);
                int cbp_luma = (im >= 12u) ? 15 : 0;
                m->chroma_mode = (uint8_t)cabac_dec_chroma_mode(&cab, state, d, mx, my);
                if (cabac_dec_qp_delta(&cab, state, &cur_qp, &prev_dqp) < 0) return -1;
                m->qp = (uint8_t)cur_qp;

                uint16_t cab_cbp = (uint16_t)((cbp_chroma << 4) | cbp_luma);
                m->coeff_offset = total_nz_slots;
                int used = cabac_dec_i16_residual(
                    d, &cab, state, mx, my, cbp_luma, cbp_chroma,
                    &d->h_nz_blocks[total_nz_slots * 16u], &m->block_mask, &m->luma_nz_mask, &cab_cbp
                );
                if (used < 0 || (int)total_nz_slots + used > max_nz_cap) return -1;
                total_nz_slots += (uint32_t)used;
                d->mb_cbp[mb_idx] = cab_cbp;
            }
        } else {
            m->mb_kind = 0;
            int no_sub_lt8x8 = 1;
            if (slice_type == 1) {
                if (parse_b_mb_motion(d, br, &cab, state, 1, mx, my, raw_mb_type, m, &no_sub_lt8x8) < 0) {
                    return -1;
                }
            } else if (raw_mb_type == 0) {
                int ridx = cabac_dec_ref_idx(d, &cab, state, 0, mx, my, 0, 0, num_ref_l0_active);
                if (ridx < 0) return -1;
                int dx = 0, dy = 0;
                if (cabac_dec_mvd_part(d, &cab, state, 0, mx, my, 0, 0, 4, 4, &dx, &dy) < 0) return -1;
                int16_t pmvx, pmvy;
                predict_mv_dec(d, mx, my, 0, 0, 0, 16, 16, ridx, &pmvx, &pmvy, NULL, NULL);
                int16_t mvx = (int16_t)(pmvx + dx), mvy = (int16_t)(pmvy + dy);
                for (int b = 0; b < 16; b++) {
                    m->ref_idx[b] = (int8_t)ridx; m->mvx[b] = mvx; m->mvy[b] = mvy;
                }
            } else if (raw_mb_type == 1) {
                int r0 = cabac_dec_ref_idx(d, &cab, state, 0, mx, my, 0, 0, num_ref_l0_active);
                if (r0 < 0) return -1;
                for (int qy = 0; qy < 2; qy++) for (int qx = 0; qx < 4; qx++) {
                    m->ref_idx[raster_to_z_c(qx, qy)] = (int8_t)r0;
                }
                int r1 = cabac_dec_ref_idx(d, &cab, state, 0, mx, my, 0, 2, num_ref_l0_active);
                if (r1 < 0) return -1;
                for (int qy = 2; qy < 4; qy++) for (int qx = 0; qx < 4; qx++) {
                    m->ref_idx[raster_to_z_c(qx, qy)] = (int8_t)r1;
                }
                int d0x = 0, d0y = 0, d1x = 0, d1y = 0;
                if (cabac_dec_mvd_part(d, &cab, state, 0, mx, my, 0, 0, 4, 2, &d0x, &d0y) < 0) return -1;
                int16_t pmvx, pmvy;
                predict_mv_dec(d, mx, my, 0, 0, 0, 16, 8, r0, &pmvx, &pmvy, NULL, NULL);
                int16_t mv0x = (int16_t)(pmvx + d0x), mv0y = (int16_t)(pmvy + d0y);
                for (int qy = 0; qy < 2; qy++) for (int qx = 0; qx < 4; qx++) {
                    int b = raster_to_z_c(qx, qy);
                    m->mvx[b] = mv0x; m->mvy[b] = mv0y;
                }
                if (cabac_dec_mvd_part(d, &cab, state, 0, mx, my, 0, 2, 4, 2, &d1x, &d1y) < 0) return -1;
                predict_mv_dec(d, mx, my, 0, 0, 8, 16, 8, r1, &pmvx, &pmvy, NULL, NULL);
                int16_t mv1x = (int16_t)(pmvx + d1x), mv1y = (int16_t)(pmvy + d1y);
                for (int qy = 2; qy < 4; qy++) for (int qx = 0; qx < 4; qx++) {
                    int b = raster_to_z_c(qx, qy);
                    m->mvx[b] = mv1x; m->mvy[b] = mv1y;
                }
            } else if (raw_mb_type == 2) {
                int r0 = cabac_dec_ref_idx(d, &cab, state, 0, mx, my, 0, 0, num_ref_l0_active);
                if (r0 < 0) return -1;
                for (int qy = 0; qy < 4; qy++) for (int qx = 0; qx < 2; qx++) {
                    m->ref_idx[raster_to_z_c(qx, qy)] = (int8_t)r0;
                }
                int r1 = cabac_dec_ref_idx(d, &cab, state, 0, mx, my, 2, 0, num_ref_l0_active);
                if (r1 < 0) return -1;
                for (int qy = 0; qy < 4; qy++) for (int qx = 2; qx < 4; qx++) {
                    m->ref_idx[raster_to_z_c(qx, qy)] = (int8_t)r1;
                }
                int d0x = 0, d0y = 0, d1x = 0, d1y = 0;
                if (cabac_dec_mvd_part(d, &cab, state, 0, mx, my, 0, 0, 2, 4, &d0x, &d0y) < 0) return -1;
                int16_t pmvx, pmvy;
                predict_mv_dec(d, mx, my, 0, 0, 0, 8, 16, r0, &pmvx, &pmvy, NULL, NULL);
                int16_t mv0x = (int16_t)(pmvx + d0x), mv0y = (int16_t)(pmvy + d0y);
                for (int qy = 0; qy < 4; qy++) for (int qx = 0; qx < 2; qx++) {
                    int b = raster_to_z_c(qx, qy);
                    m->mvx[b] = mv0x; m->mvy[b] = mv0y;
                }
                if (cabac_dec_mvd_part(d, &cab, state, 0, mx, my, 2, 0, 2, 4, &d1x, &d1y) < 0) return -1;
                predict_mv_dec(d, mx, my, 0, 8, 0, 8, 16, r1, &pmvx, &pmvy, NULL, NULL);
                int16_t mv1x = (int16_t)(pmvx + d1x), mv1y = (int16_t)(pmvy + d1y);
                for (int qy = 0; qy < 4; qy++) for (int qx = 2; qx < 4; qx++) {
                    int b = raster_to_z_c(qx, qy);
                    m->mvx[b] = mv1x; m->mvy[b] = mv1y;
                }
            } else { /* P_8x8 */
                int sub_type[4], ridx[4];
                for (int q = 0; q < 4; q++) {
                    if (cabac_dec_bin(&cab, &state[21])) sub_type[q] = 0;
                    else if (!cabac_dec_bin(&cab, &state[22])) sub_type[q] = 1;
                    else sub_type[q] = cabac_dec_bin(&cab, &state[23]) ? 2 : 3;
                    if (sub_type[q] != 0) no_sub_lt8x8 = 0;
                }
                for (int q = 0; q < 4; q++) {
                    int bx4 = (q & 1) * 2, by4 = (q >> 1) * 2;
                    ridx[q] = cabac_dec_ref_idx(d, &cab, state, 0, mx, my, bx4, by4, num_ref_l0_active);
                    if (ridx[q] < 0) return -1;
                    for (int py = 0; py < 2; py++) for (int px = 0; px < 2; px++) {
                        m->ref_idx[raster_to_z_c(bx4 + px, by4 + py)] = (int8_t)ridx[q];
                    }
                }
                for (int q = 0; q < 4; q++) {
                    int qx0 = (q & 1) * 8, qy0 = (q >> 1) * 8;
                    int st = sub_type[q];
                    int nsub = (st == 0) ? 1 : ((st == 3) ? 4 : 2);
                    int sw = (st == 0 || st == 1) ? 8 : 4;
                    int sh = (st == 0 || st == 2) ? 8 : 4;
                    for (int sp = 0; sp < nsub; sp++) {
                        int sx0 = qx0 + ((st == 2 || st == 3) ? ((sp & 1) * 4) : 0);
                        int sy0 = qy0 + ((st == 1) ? (sp * 4) : ((st == 3) ? ((sp >> 1) * 4) : 0));
                        int dx = 0, dy = 0;
                        if (cabac_dec_mvd_part(d, &cab, state, 0, mx, my, sx0 >> 2, sy0 >> 2, sw >> 2, sh >> 2, &dx, &dy) < 0) {
                            return -1;
                        }
                        int16_t pmvx, pmvy;
                        predict_mv_dec(d, mx, my, 0, sx0, sy0, sw, sh, ridx[q], &pmvx, &pmvy, NULL, NULL);
                        int16_t mvx = (int16_t)(pmvx + dx), mvy = (int16_t)(pmvy + dy);
                        for (int py = 0; py < (sh >> 2); py++) {
                            for (int px = 0; px < (sw >> 2); px++) {
                                int b = raster_to_z_c((sx0 >> 2) + px, (sy0 >> 2) + py);
                                m->mvx[b] = mvx; m->mvy[b] = mvy;
                            }
                        }
                    }
                }
            }

            int cbp = cabac_dec_cbp(&cab, state, d, mx, my, 0);
            int cbp_luma = cbp & 15, cbp_chroma = (cbp >> 4) & 3;
            uint16_t cab_cbp = (uint16_t)cbp;
            int t8 = (cbp_luma != 0 && no_sub_lt8x8 && pps->transform_8x8_mode)
                   ? cabac_dec_t8x8_flag(&cab, state, d, mx, my)
                   : 0;
            m->transform_8x8 = (uint8_t)t8;
            if (cbp > 0) {
                if (cabac_dec_qp_delta(&cab, state, &cur_qp, &prev_dqp) < 0) return -1;
                m->qp = (uint8_t)cur_qp;
                m->coeff_offset = total_nz_slots;
                int used = t8
                    ? cabac_dec_8x8_residual(
                        d, &cab, state, mx, my, cbp_luma, cbp_chroma, 0,
                        &d->h_nz_blocks[total_nz_slots * 16u], &m->block_mask, &m->luma_nz_mask, &cab_cbp)
                    : cabac_dec_4x4_residual(
                        d, &cab, state, mx, my, cbp_luma, cbp_chroma, 0,
                        &d->h_nz_blocks[total_nz_slots * 16u], &m->block_mask, &m->luma_nz_mask, &cab_cbp);
                if (used < 0 || (int)total_nz_slots + used > max_nz_cap) return -1;
                total_nz_slots += (uint32_t)used;
            } else {
                prev_dqp = 0;
                m->qp = (uint8_t)cur_qp;
                zero_mb_nz(d, mx, my, 0);
            }
            d->mb_cbp[mb_idx] = cab_cbp;
        }

        int eos = cabac_dec_terminate(&cab);
        if (cab.err) return -1;
        mb_idx++;
        if (eos) break;
    }

    *out_nz_slots = total_nz_slots;
    *out_pcm_mbs = total_pcm_mbs;
    *out_intra_cnt = intra_mb_cnt;
    return 0;
}

static int parse_pred_weight_list(
    Cu264BitReader *br, int n_active, int luma_ident, int chroma_ident,
    int16_t lw[16], int16_t lo[16], int16_t cw[16][2], int16_t co[16][2], int *non_ident
) {
    for (int i = 0; i < 16; i++) {
        lw[i] = (int16_t)luma_ident;
        lo[i] = 0;
        cw[i][0] = cw[i][1] = (int16_t)chroma_ident;
        co[i][0] = co[i][1] = 0;
    }
    for (int i = 0; i < n_active && i < 16; i++) {
        if (br_get_bits(br, 1)) {
            int w = br_get_se(br);
            int o = br_get_se(br);
            lw[i] = (int16_t)w;
            lo[i] = (int16_t)o;
            if (w != luma_ident || o != 0) *non_ident = 1;
        }
        if (br_get_bits(br, 1)) {
            for (int c = 0; c < 2; c++) {
                int w = br_get_se(br);
                int o = br_get_se(br);
                cw[i][c] = (int16_t)w;
                co[i][c] = (int16_t)o;
                if (w != chroma_ident || o != 0) *non_ident = 1;
            }
        }
    }
    return 0;
}

static int parse_pred_weight_table(
    Cu264BitReader *br, int slice_type, int num_ref_l0_active, int num_ref_l1_active, Cu264DecDpbPtrs *ptrs
) {
    uint32_t luma_denom = br_get_ue(br);
    uint32_t chroma_denom = br_get_ue(br);
    if (luma_denom > 7u || chroma_denom > 7u) return -1;
    int luma_ident = 1 << luma_denom;
    int chroma_ident = 1 << chroma_denom;
    int non_identity = 0;
    parse_pred_weight_list(
        br, num_ref_l0_active, luma_ident, chroma_ident,
        ptrs->luma_w[0], ptrs->luma_o[0], ptrs->chroma_w[0], ptrs->chroma_o[0], &non_identity
    );
    if (slice_type == 1) {
        parse_pred_weight_list(
            br, num_ref_l1_active, luma_ident, chroma_ident,
            ptrs->luma_w[1], ptrs->luma_o[1], ptrs->chroma_w[1], ptrs->chroma_o[1], &non_identity
        );
    }
    ptrs->luma_denom = (int32_t)luma_denom;
    ptrs->chroma_denom = (int32_t)chroma_denom;
    ptrs->weighted_flag = non_identity ? 1 : 0;
    return 0;
}

static void parse_ref_pic_list_modification(
    Cu264DecCtx *d, Cu264BitReader *br, int frame_num, int max_fn, int ref_list[16]
) {
    if (!br_get_bits(br, 1)) return;
    int pic_num_lx_pred = frame_num;
    int ref_idx_lx = 0;
    while (1) {
        uint32_t idc = br_get_ue(br);
        if (idc == 3) break;
        if (idc == 0 || idc == 1) {
            int abs_diff = (int)br_get_ue(br) + 1;
            int pic_num_no_wrap;
            if (idc == 0) {
                pic_num_no_wrap = pic_num_lx_pred - abs_diff;
                if (pic_num_no_wrap < 0) pic_num_no_wrap += max_fn;
            } else {
                pic_num_no_wrap = pic_num_lx_pred + abs_diff;
                if (pic_num_no_wrap >= max_fn) pic_num_no_wrap -= max_fn;
            }
            pic_num_lx_pred = pic_num_no_wrap;
            int target_pic = (pic_num_no_wrap > frame_num) ? (pic_num_no_wrap - max_fn) : pic_num_no_wrap;

            int found = -1;
            for (int s = 0; s < d->max_dpb_slots; s++) {
                if (s != d->cur_slot && d->dpb[s].occupied && d->dpb[s].is_ref &&
                    !d->dpb[s].is_long_term && d->dpb[s].pic_num == target_pic) {
                    found = s; break;
                }
            }
            if (found >= 0 && ref_idx_lx < 16) {
                int old_pos = 15;
                for (int k = ref_idx_lx; k < 16; k++) {
                    if (ref_list[k] == found) { old_pos = k; break; }
                }
                for (int k = old_pos; k > ref_idx_lx; k--) ref_list[k] = ref_list[k - 1];
                ref_list[ref_idx_lx++] = found;
            }
        } else if (idc == 2) {
            int lt_num = (int)br_get_ue(br);
            int found = -1;
            for (int s = 0; s < d->max_dpb_slots; s++) {
                if (s != d->cur_slot && d->dpb[s].occupied && d->dpb[s].is_ref &&
                    d->dpb[s].is_long_term && d->dpb[s].long_term_pic_num == lt_num) {
                    found = s; break;
                }
            }
            if (found >= 0 && ref_idx_lx < 16) {
                int old_pos = 15;
                for (int k = ref_idx_lx; k < 16; k++) {
                    if (ref_list[k] == found) { old_pos = k; break; }
                }
                for (int k = old_pos; k > ref_idx_lx; k--) ref_list[k] = ref_list[k - 1];
                ref_list[ref_idx_lx++] = found;
            }
        }
    }
}

static int compute_slice_poc(
    Cu264DecCtx *d, const DecSps *sps, int is_idr, int nal_ref_idc,
    int frame_num, int max_fn, int poc_lsb, int delta_poc0, int *out_fn_offset
) {
    *out_fn_offset = 0;
    if (sps->poc_type == 0) {
        if (is_idr) return poc_lsb;
        int max_poc_lsb = 1 << (sps->log2_max_poc_lsb_minus4 + 4);
        int msb = d->prev_poc_msb;
        if (poc_lsb < d->prev_poc_lsb && (d->prev_poc_lsb - poc_lsb) >= (max_poc_lsb >> 1)) {
            msb = d->prev_poc_msb + max_poc_lsb;
        } else if (poc_lsb > d->prev_poc_lsb && (poc_lsb - d->prev_poc_lsb) > (max_poc_lsb >> 1)) {
            msb = d->prev_poc_msb - max_poc_lsb;
        }
        return msb + poc_lsb;
    }
    if (sps->poc_type == 1) {
        int fn_off = is_idr ? 0 : (d->prev_frame_num_offset + (frame_num < d->prev_poc_frame_num ? max_fn : 0));
        *out_fn_offset = fn_off;
        int abs_fn = (sps->num_ref_in_cycle > 0) ? (fn_off + frame_num) : 0;
        if (nal_ref_idc == 0 && abs_fn > 0) abs_fn--;
        int expected_poc = 0;
        if (abs_fn > 0 && sps->num_ref_in_cycle > 0) {
            int cycle_cnt = (abs_fn - 1) / sps->num_ref_in_cycle;
            int idx_in_cycle = (abs_fn - 1) % sps->num_ref_in_cycle;
            expected_poc = cycle_cnt * sps->expected_cycle_delta;
            for (int i = 0; i <= idx_in_cycle; i++) expected_poc += sps->offset_for_ref_frame[i];
        }
        if (nal_ref_idc == 0) expected_poc += sps->offset_for_non_ref_pic;
        return expected_poc + delta_poc0;
    }
    /* poc_type == 2 */
    int fn_off = is_idr ? 0 : (d->prev_frame_num_offset + (frame_num < d->prev_poc_frame_num ? max_fn : 0));
    *out_fn_offset = fn_off;
    if (is_idr) return 0;
    int temp = 2 * (fn_off + frame_num);
    return (nal_ref_idc == 0) ? (temp - 1) : temp;
}

static int emit_dpb_slot(
    Cu264DecCtx *d, int slot_idx, int copy_to_host, int *out_is_idr, int *out_frame_num
) {
    DecDpbSlot *sl = &d->dpb[slot_idx];
    CUdeviceptr rec_y = sl->d_y, rec_u = sl->d_u, rec_v = sl->d_v;
    int cw_out = d->out_w >> 1, ch_out = d->out_h >> 1;
    int cstride = d->coded_w >> 1;
    CUdeviceptr src_y_crop = rec_y + (size_t)d->crop_t * d->coded_w + d->crop_l;
    CUdeviceptr src_u_crop = rec_u + (size_t)(d->crop_t >> 1) * cstride + (d->crop_l >> 1);
    CUdeviceptr src_v_crop = rec_v + (size_t)(d->crop_t >> 1) * cstride + (d->crop_l >> 1);
    CUdeviceptr dst_uv = d->d_nv12_out + (size_t)d->out_w * d->out_h;

    if (copy_to_host) {
        size_t y_sz = (size_t)d->coded_w * d->coded_h;
        size_t c_sz = (size_t)(d->coded_w >> 1) * (d->coded_h >> 1);
        g_cu264_cu.cuMemcpyDtoHAsync_v2(d->h_out_y, rec_y, y_sz, d->stream);
        g_cu264_cu.cuMemcpyDtoHAsync_v2(d->h_out_u, rec_u, c_sz, d->stream);
        g_cu264_cu.cuMemcpyDtoHAsync_v2(d->h_out_v, rec_v, c_sz, d->stream);

        void *pack_args[6] = { &src_u_crop, &src_v_crop, &dst_uv, &cw_out, &ch_out, &cstride };
        g_cu264_cu.cuLaunchKernel(
            d->fn_pack_nv12,
            (unsigned)((cw_out + 15) >> 4), (unsigned)((ch_out + 15) >> 4), 1,
            16, 16, 1, 0, d->stream, pack_args, NULL
        );
        g_cu264_cu.cuMemcpyDtoHAsync_v2(
            d->h_out_nv12 + (size_t)d->out_w * d->out_h, dst_uv, (size_t)d->out_w * ch_out, d->stream
        );
        g_cu264_cu.cuStreamSynchronize(d->stream);

        for (int y = 0; y < d->out_h; y++) {
            memcpy(
                d->h_out_nv12 + (size_t)y * d->out_w,
                d->h_out_y + (size_t)(d->crop_t + y) * d->coded_w + d->crop_l,
                (size_t)d->out_w
            );
        }
    } else {
        int is_i420 = 1;
        int ow = d->out_w, oh = d->out_h, ys = d->coded_w;
        void *st_args[13] = {
            &src_y_crop, &src_u_crop, &src_v_crop, &d->d_nv12_out, &dst_uv,
            &ow, &oh, &ow, &oh, &ys, &cstride, &cstride, &is_i420
        };
        g_cu264_cu.cuLaunchKernel(
            d->fn_stage_yuv,
            (unsigned)((cw_out + 15) >> 4), (unsigned)((ch_out + 15) >> 4), 1,
            16, 16, 1, 0, d->stream, st_args, NULL
        );
        g_cu264_cu.cuStreamSynchronize(d->stream);
    }

    d->output_slot = slot_idx;
    sl->needs_output = 0;
    if (!sl->is_ref) sl->occupied = 0;
    *out_is_idr = sl->is_idr;
    *out_frame_num = sl->frame_num;
    return 1;
}

static int find_min_poc_output_slot(const Cu264DecCtx *d) {
    int best = -1;
    for (int i = 0; i < d->max_dpb_slots; i++) {
        if (!d->dpb[i].occupied || !d->dpb[i].needs_output) continue;
        if (best < 0 ||
            d->dpb[i].poc_epoch < d->dpb[best].poc_epoch ||
            (d->dpb[i].poc_epoch == d->dpb[best].poc_epoch &&
             (d->dpb[i].poc < d->dpb[best].poc ||
              (d->dpb[i].poc == d->dpb[best].poc && d->dpb[i].decode_order < d->dpb[best].decode_order)))) {
            best = i;
        }
    }
    return best;
}

static int parse_and_launch_slice(
    Cu264DecCtx *d, Cu264BitReader *br, int nal_ref_idc, int nal_type, int copy_to_host,
    int *out_is_idr, int *out_frame_num, double *out_parse_ms, double *out_gpu_ms
) {
    double t0 = cu264_mono_ms();
    int first_mb = (int)br_get_ue(br);
    int slice_type_raw = (int)br_get_ue(br);
    int slice_type = slice_type_raw % 5; /* 0=P, 1=B, 2=I */
    if (slice_type != 2 && slice_type != 0 && slice_type != 1) return -1;

    uint32_t pps_id = br_get_ue(br);
    if (pps_id >= 256 || !d->pps[pps_id].valid) return -1;
    const DecPps *pps = &d->pps[pps_id];
    const DecSps *sps = &d->sps[pps->sps_id];
    if (!sps->valid) return -1;

    int is_idr = (nal_type == 5);
    if (ensure_picture_buffers(d, sps) < 0) return -1;

    int fn_bits = sps->log2_max_frame_num_minus4 + 4;
    int max_fn = 1 << fn_bits;
    int frame_num = (int)br_get_bits(br, fn_bits);
    if (is_idr) (void)br_get_ue(br); // idr_pic_id

    int poc_lsb = 0, delta_poc0 = 0;
    if (sps->poc_type == 0) {
        poc_lsb = (int)br_get_bits(br, sps->log2_max_poc_lsb_minus4 + 4);
        if (pps->bottom_field_poc_present) (void)br_get_se(br);
    } else if (sps->poc_type == 1 && !sps->delta_pic_order_always_zero) {
        delta_poc0 = br_get_se(br);
        if (pps->bottom_field_poc_present) (void)br_get_se(br);
    }
    if (pps->redundant_pic_cnt_present) (void)br_get_ue(br);

    int direct_spatial = 1;
    if (slice_type == 1) {
        direct_spatial = (int)br_get_bits(br, 1);
    }

    int num_ref_l0_active = pps->num_ref_idx_l0_default_active_minus1 + 1;
    int num_ref_l1_active = pps->num_ref_idx_l1_default_active_minus1 + 1;
    if (slice_type == 0 || slice_type == 1) {
        if (br_get_bits(br, 1)) {
            num_ref_l0_active = (int)br_get_ue(br) + 1;
            if (slice_type == 1) num_ref_l1_active = (int)br_get_ue(br) + 1;
        }
    }
    if (num_ref_l0_active > 16) num_ref_l0_active = 16;
    if (num_ref_l1_active > 16) num_ref_l1_active = 16;

    // Pick destination DPB slot on first slice of picture (first_mb == 0)
    int is_new_pic = (!d->pic_has_started || first_mb == 0);
    int cur_fn_offset = 0;
    int cur_poc = d->cur_poc;
    if (is_new_pic) {
        if (is_idr) {
            if (d->pic_seq > 0) d->poc_epoch++;
            for (int i = 0; i < d->max_dpb_slots; i++) {
                d->dpb[i].is_ref = 0;
                d->dpb[i].is_long_term = 0;
                if (!d->dpb[i].needs_output) d->dpb[i].occupied = 0;
            }
            d->prev_ref_frame_num = 0;
            d->prev_poc_msb = 0;
            d->prev_poc_lsb = 0;
            d->prev_frame_num_offset = 0;
            d->prev_poc_frame_num = 0;
        }
        cur_poc = compute_slice_poc(d, sps, is_idr, nal_ref_idc, frame_num, max_fn, poc_lsb, delta_poc0, &cur_fn_offset);
        d->cur_poc = cur_poc;
        d->cur_is_idr = is_idr;
        d->cur_frame_num = frame_num;
        d->cur_slot = find_free_dpb_slot(d);
        d->dpb[d->cur_slot].occupied = 0;
        d->dpb[d->cur_slot].is_ref = 0;
        d->dpb[d->cur_slot].needs_output = 0;
        memset(d->nz_y, 0, (size_t)d->num_mbs * 16u);
        memset(d->nz_u, 0, (size_t)d->num_mbs * 4u);
        memset(d->nz_v, 0, (size_t)d->num_mbs * 4u);
        memset(d->mb_slice_id, 0, (size_t)d->num_mbs * sizeof(uint16_t));
        memset(d->mb_skip, 0, (size_t)d->num_mbs);
        memset(d->mb_direct, 0, (size_t)d->num_mbs);
        memset(d->mb_cbp, 0, (size_t)d->num_mbs * sizeof(uint16_t));
        memset(d->mb_mvd, 0, (size_t)d->num_mbs * 16u * 4u);
        d->cur_slice_id = 0;
        d->pic_has_started = 1;
    }
    d->cur_slice_id++;

    // Reference list setup + reordering
    int ref_list_l0[16] = {0};
    int ref_list_l1[16] = {0};
    if (slice_type == 0) {
        int def_cnt = build_default_ref_list_l0(d, frame_num, max_fn, ref_list_l0);
        if (def_cnt == 0) return -1;
        for (int i = def_cnt; i < 16; i++) ref_list_l0[i] = ref_list_l0[0];
        parse_ref_pic_list_modification(d, br, frame_num, max_fn, ref_list_l0);
    } else if (slice_type == 1) {
        int def_cnt = build_default_ref_lists_b(d, frame_num, max_fn, cur_poc, ref_list_l0, ref_list_l1);
        if (def_cnt == 0) return -1;
        for (int i = def_cnt; i < 16; i++) {
            ref_list_l0[i] = ref_list_l0[0];
            ref_list_l1[i] = ref_list_l1[0];
        }
        parse_ref_pic_list_modification(d, br, frame_num, max_fn, ref_list_l0);
        parse_ref_pic_list_modification(d, br, frame_num, max_fn, ref_list_l1);
    }

    d->slice_sps = sps;
    d->slice_direct_spatial = direct_spatial;
    d->slice_num_ref_l0 = num_ref_l0_active;
    d->slice_num_ref_l1 = num_ref_l1_active;
    memcpy(d->slice_ref_l0, ref_list_l0, sizeof(ref_list_l0));
    memcpy(d->slice_ref_l1, ref_list_l1, sizeof(ref_list_l1));

    Cu264DecDpbPtrs host_ptrs;
    memset(&host_ptrs, 0, sizeof(host_ptrs));
    if ((slice_type == 0 && pps->weighted_pred_flag) ||
        (slice_type == 1 && pps->weighted_bipred_idc == 1)) {
        if (parse_pred_weight_table(br, slice_type, num_ref_l0_active, num_ref_l1_active, &host_ptrs) < 0) {
            return -1;
        }
    } else if (slice_type == 1 && pps->weighted_bipred_idc == 2) {
        host_ptrs.weighted_flag = 2;
        for (int i = 0; i < 16; i++) {
            const DecDpbSlot *p0 = &d->dpb[ref_list_l0[i]];
            for (int j = 0; j < 16; j++) {
                const DecDpbSlot *p1 = &d->dpb[ref_list_l1[j]];
                int w1 = 32;
                int td = clamp_i(p1->poc - p0->poc, -128, 127);
                if (td != 0 && !p0->is_long_term && !p1->is_long_term) {
                    int tb = clamp_i(cur_poc - p0->poc, -128, 127);
                    int tx = (16384 + ((td < 0 ? -td : td) >> 1)) / td;
                    int dist = clamp_i(dec_sar(tb * tx + 32, 6), -1024, 1023);
                    int wc = dist >> 2;
                    if (wc >= -64 && wc <= 128) w1 = wc;
                }
                host_ptrs.b_w1[i][j] = (int16_t)w1;
            }
        }
    }

    // Decoded reference picture marking (parse before slice_qp_delta!)
    int clear_refs_after = 0;
    int mark_lt_after = 0;
    int mark_lt_idx = 0;
    if (is_idr) {
        int no_output_prior = (int)br_get_bits(br, 1);
        int lt_flag = (int)br_get_bits(br, 1);
        if (no_output_prior) {
            for (int i = 0; i < d->max_dpb_slots; i++) {
                if (i != d->cur_slot) {
                    d->dpb[i].occupied = 0;
                    d->dpb[i].is_ref = 0;
                    d->dpb[i].needs_output = 0;
                }
            }
        }
        if (lt_flag) {
            mark_lt_after = 1;
            mark_lt_idx = 0;
        }
    } else if (nal_ref_idc != 0) {
        if (br_get_bits(br, 1)) { // adaptive_ref_pic_marking_mode_flag
            while (1) {
                uint32_t mmco = br_get_ue(br);
                if (mmco == 0) break;
                if (mmco == 1) {
                    int diff = (int)br_get_ue(br) + 1;
                    int target = frame_num - diff;
                    if (target < 0) target += max_fn;
                    int pnum = (target > frame_num) ? (target - max_fn) : target;
                    for (int s = 0; s < d->max_dpb_slots; s++) {
                        if (d->dpb[s].occupied && !d->dpb[s].is_long_term && d->dpb[s].pic_num == pnum) {
                            d->dpb[s].is_ref = 0;
                            if (!d->dpb[s].needs_output) d->dpb[s].occupied = 0;
                        }
                    }
                } else if (mmco == 2) {
                    int lt = (int)br_get_ue(br);
                    for (int s = 0; s < d->max_dpb_slots; s++) {
                        if (d->dpb[s].occupied && d->dpb[s].is_long_term && d->dpb[s].long_term_pic_num == lt) {
                            d->dpb[s].is_ref = 0;
                            d->dpb[s].is_long_term = 0;
                            if (!d->dpb[s].needs_output) d->dpb[s].occupied = 0;
                        }
                    }
                } else if (mmco == 3) {
                    int diff = (int)br_get_ue(br) + 1;
                    int lt = (int)br_get_ue(br);
                    int target = frame_num - diff;
                    if (target < 0) target += max_fn;
                    int pnum = (target > frame_num) ? (target - max_fn) : target;
                    for (int s = 0; s < d->max_dpb_slots; s++) {
                        if (d->dpb[s].occupied && d->dpb[s].is_long_term && d->dpb[s].long_term_pic_num == lt) {
                            d->dpb[s].is_ref = 0;
                            d->dpb[s].is_long_term = 0;
                            if (!d->dpb[s].needs_output) d->dpb[s].occupied = 0;
                        }
                    }
                    for (int s = 0; s < d->max_dpb_slots; s++) {
                        if (d->dpb[s].occupied && d->dpb[s].is_ref && !d->dpb[s].is_long_term && d->dpb[s].pic_num == pnum) {
                            d->dpb[s].is_long_term = 1;
                            d->dpb[s].long_term_pic_num = lt;
                        }
                    }
                } else if (mmco == 4) {
                    int max_lt_plus1 = (int)br_get_ue(br);
                    for (int s = 0; s < d->max_dpb_slots; s++) {
                        if (d->dpb[s].occupied && d->dpb[s].is_long_term && d->dpb[s].long_term_pic_num >= max_lt_plus1) {
                            d->dpb[s].is_ref = 0;
                            d->dpb[s].is_long_term = 0;
                            if (!d->dpb[s].needs_output) d->dpb[s].occupied = 0;
                        }
                    }
                } else if (mmco == 5) {
                    clear_refs_after = 1;
                } else if (mmco == 6) {
                    mark_lt_after = 1;
                    mark_lt_idx = (int)br_get_ue(br);
                }
            }
        }
    }

    int cabac_init_idc = 0;
    if (pps->entropy_coding_mode && slice_type != 2) {
        cabac_init_idc = (int)br_get_ue(br);
        if (cabac_init_idc > 2) return -1;
    }

    int cur_qp = 26 + pps->pic_init_qp_minus26 + br_get_se(br);
    int disable_deblock = 0, alpha_off = 0, beta_off = 0;
    if (pps->deblocking_control_present) {
        disable_deblock = (int)br_get_ue(br);
        if (disable_deblock != 1) {
            alpha_off = 2 * br_get_se(br);
            beta_off  = 2 * br_get_se(br);
        }
    }

    // Parse all MBs in slice
    int mb_idx = first_mb;
    uint32_t total_nz_slots = 0;
    int total_pcm_mbs = 0;
    int intra_mb_cnt = 0;
    int max_nz_cap = d->num_mbs * 27;

    if (pps->entropy_coding_mode) {
        if (parse_slice_mbs_cabac(
                d, br, pps, slice_type, cabac_init_idc, first_mb, num_ref_l0_active,
                cur_qp, &total_nz_slots, &total_pcm_mbs, &intra_mb_cnt) < 0) {
            return -1;
        }
    } else while (mb_idx < d->num_mbs) {
        if (slice_type == 0 || slice_type == 1) {
            int skip_run = (int)br_get_ue(br);
            for (int k = 0; k < skip_run && mb_idx < d->num_mbs; k++) {
                int mx = mb_idx % d->mb_w, my = mb_idx / d->mb_w;
                d->mb_slice_id[mb_idx] = d->cur_slice_id;
                Cu264DecMbMeta *m = &d->h_meta[mb_idx];
                dec_meta_init_mb(m, (uint8_t)pps->constrained_intra_pred);
                m->mb_kind = 0;
                m->qp = (uint8_t)cur_qp;
                if (slice_type == 1) {
                    int s_r0 = -1, s_r1 = -1, s_zero = 0;
                    int16_t mv0x = 0, mv0y = 0, mv1x = 0, mv1y = 0;
                    if (d->slice_direct_spatial) {
                        derive_b_direct_spatial_base(d, mx, my, &s_r0, &mv0x, &mv0y, &s_r1, &mv1x, &mv1y, &s_zero);
                    }
                    derive_b_direct_region(d, mx, my, 0, 0, 4, 4, s_r0, mv0x, mv0y, s_r1, mv1x, mv1y, s_zero, m);
                    d->mb_direct[mb_idx] = 0x1Fu;
                } else {
                    int16_t pmvx, pmvy, skx, sky;
                    predict_mv_dec(d, mx, my, 0, 0, 0, 16, 16, 0, &pmvx, &pmvy, &skx, &sky);
                    for (int b = 0; b < 16; b++) {
                        m->mvx[b] = skx; m->mvy[b] = sky; m->ref_idx[b] = 0;
                    }
                    d->mb_direct[mb_idx] = 0;
                }
                d->mb_skip[mb_idx] = 1;
                zero_mb_nz(d, mx, my, 0);
                mb_idx++;
            }
            if (mb_idx >= d->num_mbs || !br_more_rbsp_data(br)) break;
        }

        int mx = mb_idx % d->mb_w, my = mb_idx / d->mb_w;
        d->mb_slice_id[mb_idx] = d->cur_slice_id;
        Cu264DecMbMeta *m = &d->h_meta[mb_idx];
        dec_meta_init_mb(m, (uint8_t)pps->constrained_intra_pred);
        d->mb_skip[mb_idx] = 0;

        uint32_t raw_mb_type = br_get_ue(br);
        int intra_offset = (slice_type == 2) ? 0 : ((slice_type == 1) ? 23 : 5);
        int is_intra_mb = (slice_type == 2) || (raw_mb_type >= (uint32_t)intra_offset);
        d->mb_direct[mb_idx] = (!is_intra_mb && slice_type == 1 && raw_mb_type == 0) ? 0x1Fu : 0u;

        if (is_intra_mb) {
            intra_mb_cnt++;
            uint32_t itype = raw_mb_type - (uint32_t)intra_offset;
            if (itype == 25) {
                while ((br->bit_pos & 7) != 0) (void)br_get_bits(br, 1);
                if (total_pcm_mbs >= d->pcm_cap_mbs) return -1;
                uint8_t *dst_pcm = &d->h_pcm_buf[(size_t)total_pcm_mbs * 384u];
                for (int i = 0; i < 384; i++) dst_pcm[i] = (uint8_t)br_get_bits(br, 8);
                m->mb_kind = 3;
                m->qp = 0;
                m->coeff_offset = (uint32_t)total_pcm_mbs;
                total_pcm_mbs++;
                zero_mb_nz(d, mx, my, 16);
                mb_idx++;
                if (slice_type == 2 && !br_more_rbsp_data(br)) break;
                continue;
            } else if (itype == 0) {
                m->mb_kind = 2;
                int t8 = pps->transform_8x8_mode ? (int)br_get_bits(br, 1) : 0;
                m->transform_8x8 = (uint8_t)t8;
                if (t8) {
                    for (int q = 0; q < 4; q++) {
                        int bx8 = q & 1, by8 = q >> 1;
                        int mpm = get_i4_mpm(d, mx, my, bx8 * 2, by8 * 2, pps->constrained_intra_pred);
                        int mode8;
                        if (br_get_bits(br, 1)) {
                            mode8 = mpm;
                        } else {
                            int rem = (int)br_get_bits(br, 3);
                            mode8 = (rem < mpm) ? rem : (rem + 1);
                        }
                        for (int sy = 0; sy < 2; sy++) {
                            for (int sx = 0; sx < 2; sx++) {
                                m->intra4x4_modes[raster_to_z_c(bx8 * 2 + sx, by8 * 2 + sy)] = (uint8_t)mode8;
                            }
                        }
                    }
                } else {
                    for (int b = 0; b < 16; b++) {
                        int bx4 = ((b & 1) | ((b & 4) >> 1));
                        int by4 = (((b & 2) >> 1) | ((b & 8) >> 2));
                        int mpm = get_i4_mpm(d, mx, my, bx4, by4, pps->constrained_intra_pred);
                        if (br_get_bits(br, 1)) {
                            m->intra4x4_modes[b] = (uint8_t)mpm;
                        } else {
                            int rem = (int)br_get_bits(br, 3);
                            m->intra4x4_modes[b] = (uint8_t)(rem < mpm ? rem : (rem + 1));
                        }
                    }
                }
                m->chroma_mode = (uint8_t)br_get_ue(br);
                uint32_t cbp_code = br_get_ue(br);
                if (cbp_code >= 48) return -1;
                int cbp = g_cbp_intra[cbp_code];
                int cbp_luma = cbp & 15, cbp_chroma = (cbp >> 4) & 3;
                if (cbp > 0) cur_qp = (cur_qp + br_get_se(br) + 52) % 52;
                m->qp = (uint8_t)cur_qp;

                m->coeff_offset = total_nz_slots;
                int used = t8
                    ? parse_residual_cavlc_8x8(
                        d, br, mx, my, cbp_luma, cbp_chroma,
                        &d->h_nz_blocks[total_nz_slots * 16u], &m->block_mask, &m->luma_nz_mask)
                    : parse_residual_cavlc_4x4(
                        d, br, mx, my, cbp_luma, cbp_chroma,
                        &d->h_nz_blocks[total_nz_slots * 16u], &m->block_mask, &m->luma_nz_mask);
                if (used < 0 || (int)total_nz_slots + used > max_nz_cap) return -1;
                total_nz_slots += (uint32_t)used;
            } else if (itype <= 24) {
                uint32_t im = itype - 1u;
                m->mb_kind = 1;
                m->pred_mode = (uint8_t)(im & 3u);
                int cbp_chroma = (int)((im >> 2) % 3u);
                int cbp_luma = (im >= 12u) ? 15 : 0;
                m->chroma_mode = (uint8_t)br_get_ue(br);
                cur_qp = (cur_qp + br_get_se(br) + 52) % 52;
                m->qp = (uint8_t)cur_qp;

                m->coeff_offset = total_nz_slots;
                int used = parse_residual_cavlc_i16(
                    d, br, mx, my, cbp_luma, cbp_chroma,
                    &d->h_nz_blocks[total_nz_slots * 16u], &m->block_mask, &m->luma_nz_mask
                );
                if (used < 0 || (int)total_nz_slots + used > max_nz_cap) return -1;
                total_nz_slots += (uint32_t)used;
            } else {
                return -1;
            }
        } else {
            m->mb_kind = 0;
            int no_sub_lt8x8 = 1;
            if (slice_type == 1) {
                if (parse_b_mb_motion(d, br, NULL, NULL, 0, mx, my, raw_mb_type, m, &no_sub_lt8x8) < 0) {
                    return -1;
                }
            } else if (raw_mb_type == 0) {
                int ridx = (num_ref_l0_active > 1) ? (int)br_get_te(br, num_ref_l0_active - 1) : 0;
                int mvd_x = br_get_se(br), mvd_y = br_get_se(br);
                int16_t pmvx, pmvy;
                predict_mv_dec(d, mx, my, 0, 0, 0, 16, 16, ridx, &pmvx, &pmvy, NULL, NULL);
                int16_t mvx = (int16_t)(pmvx + mvd_x), mvy = (int16_t)(pmvy + mvd_y);
                for (int b = 0; b < 16; b++) {
                    m->ref_idx[b] = (int8_t)ridx; m->mvx[b] = mvx; m->mvy[b] = mvy;
                }
            } else if (raw_mb_type == 1) {
                int r0 = (num_ref_l0_active > 1) ? (int)br_get_te(br, num_ref_l0_active - 1) : 0;
                int r1 = (num_ref_l0_active > 1) ? (int)br_get_te(br, num_ref_l0_active - 1) : 0;
                int d0x = br_get_se(br), d0y = br_get_se(br);
                int16_t pmvx, pmvy;
                predict_mv_dec(d, mx, my, 0, 0, 0, 16, 8, r0, &pmvx, &pmvy, NULL, NULL);
                int16_t mv0x = (int16_t)(pmvx + d0x), mv0y = (int16_t)(pmvy + d0y);
                for (int qy = 0; qy < 2; qy++) for (int qx = 0; qx < 4; qx++) {
                    int b = raster_to_z_c(qx, qy);
                    m->ref_idx[b] = (int8_t)r0; m->mvx[b] = mv0x; m->mvy[b] = mv0y;
                }
                int d1x = br_get_se(br), d1y = br_get_se(br);
                predict_mv_dec(d, mx, my, 0, 0, 8, 16, 8, r1, &pmvx, &pmvy, NULL, NULL);
                int16_t mv1x = (int16_t)(pmvx + d1x), mv1y = (int16_t)(pmvy + d1y);
                for (int qy = 2; qy < 4; qy++) for (int qx = 0; qx < 4; qx++) {
                    int b = raster_to_z_c(qx, qy);
                    m->ref_idx[b] = (int8_t)r1; m->mvx[b] = mv1x; m->mvy[b] = mv1y;
                }
            } else if (raw_mb_type == 2) {
                int r0 = (num_ref_l0_active > 1) ? (int)br_get_te(br, num_ref_l0_active - 1) : 0;
                int r1 = (num_ref_l0_active > 1) ? (int)br_get_te(br, num_ref_l0_active - 1) : 0;
                int d0x = br_get_se(br), d0y = br_get_se(br);
                int16_t pmvx, pmvy;
                predict_mv_dec(d, mx, my, 0, 0, 0, 8, 16, r0, &pmvx, &pmvy, NULL, NULL);
                int16_t mv0x = (int16_t)(pmvx + d0x), mv0y = (int16_t)(pmvy + d0y);
                for (int qy = 0; qy < 4; qy++) for (int qx = 0; qx < 2; qx++) {
                    int b = raster_to_z_c(qx, qy);
                    m->ref_idx[b] = (int8_t)r0; m->mvx[b] = mv0x; m->mvy[b] = mv0y;
                }
                int d1x = br_get_se(br), d1y = br_get_se(br);
                predict_mv_dec(d, mx, my, 0, 8, 0, 8, 16, r1, &pmvx, &pmvy, NULL, NULL);
                int16_t mv1x = (int16_t)(pmvx + d1x), mv1y = (int16_t)(pmvy + d1y);
                for (int qy = 0; qy < 4; qy++) for (int qx = 2; qx < 4; qx++) {
                    int b = raster_to_z_c(qx, qy);
                    m->ref_idx[b] = (int8_t)r1; m->mvx[b] = mv1x; m->mvy[b] = mv1y;
                }
            } else if (raw_mb_type == 3 || raw_mb_type == 4) {
                int sub_type[4], ridx[4];
                for (int q = 0; q < 4; q++) {
                    sub_type[q] = (int)br_get_ue(br);
                    if (sub_type[q] > 3) return -1;
                    if (sub_type[q] != 0) no_sub_lt8x8 = 0;
                }
                for (int q = 0; q < 4; q++) {
                    if (raw_mb_type == 4 || num_ref_l0_active <= 1) ridx[q] = 0;
                    else ridx[q] = (int)br_get_te(br, num_ref_l0_active - 1);
                }
                for (int q = 0; q < 4; q++) {
                    int qx0 = (q & 1) * 8, qy0 = (q >> 1) * 8;
                    int st = sub_type[q];
                    int nsub = (st == 0) ? 1 : ((st == 3) ? 4 : 2);
                    int sw = (st == 0 || st == 1) ? 8 : 4;
                    int sh = (st == 0 || st == 2) ? 8 : 4;
                    for (int sp = 0; sp < nsub; sp++) {
                        int sx0 = qx0 + ((st == 2 || st == 3) ? ((sp & 1) * 4) : 0);
                        int sy0 = qy0 + ((st == 1) ? (sp * 4) : ((st == 3) ? ((sp >> 1) * 4) : 0));
                        int dx = br_get_se(br), dy = br_get_se(br);
                        int16_t pmvx, pmvy;
                        predict_mv_dec(d, mx, my, 0, sx0, sy0, sw, sh, ridx[q], &pmvx, &pmvy, NULL, NULL);
                        int16_t mvx = (int16_t)(pmvx + dx), mvy = (int16_t)(pmvy + dy);
                        for (int py = 0; py < (sh >> 2); py++) {
                            for (int px = 0; px < (sw >> 2); px++) {
                                int b = raster_to_z_c((sx0 >> 2) + px, (sy0 >> 2) + py);
                                m->ref_idx[b] = (int8_t)ridx[q];
                                m->mvx[b] = mvx; m->mvy[b] = mvy;
                            }
                        }
                    }
                }
            } else {
                return -1;
            }

            uint32_t cbp_code = br_get_ue(br);
            if (cbp_code >= 48) return -1;
            int cbp = g_cbp_inter[cbp_code];
            int cbp_luma = cbp & 15, cbp_chroma = (cbp >> 4) & 3;
            int t8 = (cbp_luma != 0 && no_sub_lt8x8 && pps->transform_8x8_mode) ? (int)br_get_bits(br, 1) : 0;
            m->transform_8x8 = (uint8_t)t8;
            if (cbp > 0) cur_qp = (cur_qp + br_get_se(br) + 52) % 52;
            m->qp = (uint8_t)cur_qp;

            if (cbp > 0) {
                m->coeff_offset = total_nz_slots;
                int used = t8
                    ? parse_residual_cavlc_8x8(
                        d, br, mx, my, cbp_luma, cbp_chroma,
                        &d->h_nz_blocks[total_nz_slots * 16u], &m->block_mask, &m->luma_nz_mask)
                    : parse_residual_cavlc_4x4(
                        d, br, mx, my, cbp_luma, cbp_chroma,
                        &d->h_nz_blocks[total_nz_slots * 16u], &m->block_mask, &m->luma_nz_mask);
                if (used < 0 || (int)total_nz_slots + used > max_nz_cap) return -1;
                total_nz_slots += (uint32_t)used;
            } else {
                zero_mb_nz(d, mx, my, 0);
            }
        }

        mb_idx++;
        if (slice_type == 2 && !br_more_rbsp_data(br)) break;
        if (slice_type != 2 && mb_idx < d->num_mbs && !br_more_rbsp_data(br)) break;
    }

    double t_parse_end = cu264_mono_ms();

    for (int i = first_mb; i < d->num_mbs; i++) {
        if (d->mb_slice_id[i] != d->cur_slice_id) continue;
        Cu264DecMbMeta *m = &d->h_meta[i];
        if (m->mb_kind == 0) {
            for (int b = 0; b < 16; b++) {
                int r0 = m->ref_idx[b];
                int r1 = m->ref_idx1[b];
                m->ref_dpb[b]  = (r0 >= 0 && r0 < 16) ? (uint8_t)ref_list_l0[r0] : 0xFFu;
                m->ref_dpb1[b] = (r1 >= 0 && r1 < 16) ? (uint8_t)ref_list_l1[r1] : 0xFFu;
            }
        } else {
            memset(m->ref_dpb, 0xFF, 16);
            memset(m->ref_dpb1, 0xFF, 16);
        }
    }

    // Wait until full picture is parsed (supports multi-slice or single-slice full picture)
    g_cu264_cu.cuCtxSetCurrent(d->cu_ctx);

    for (int i = 0; i < 16; i++) {
        int s0 = ref_list_l0[i], s1 = ref_list_l1[i];
        host_ptrs.y[i]  = (uint64_t)d->dpb[s0].d_y;
        host_ptrs.u[i]  = (uint64_t)d->dpb[s0].d_u;
        host_ptrs.v[i]  = (uint64_t)d->dpb[s0].d_v;
        host_ptrs.y1[i] = (uint64_t)d->dpb[s1].d_y;
        host_ptrs.u1[i] = (uint64_t)d->dpb[s1].d_u;
        host_ptrs.v1[i] = (uint64_t)d->dpb[s1].d_v;
    }
    host_ptrs.second_chroma_qp_off = pps->second_chroma_qp_index_offset;
    memcpy(host_ptrs.s4, pps->scaling4, sizeof(host_ptrs.s4));
    memcpy(host_ptrs.s8, pps->scaling8, sizeof(host_ptrs.s8));
    g_cu264_cu.cuMemcpyHtoDAsync_v2(d->d_dpb_ptrs, &host_ptrs, sizeof(host_ptrs), d->stream);
    g_cu264_cu.cuMemcpyHtoDAsync_v2(d->d_meta, d->h_meta, (size_t)d->num_mbs * sizeof(Cu264DecMbMeta), d->stream);
    if (total_nz_slots > 0) {
        g_cu264_cu.cuMemcpyHtoDAsync_v2(d->d_nz_blocks, d->h_nz_blocks, (size_t)total_nz_slots * 16u * sizeof(int16_t), d->stream);
    }
    if (total_pcm_mbs > 0) {
        g_cu264_cu.cuMemcpyHtoDAsync_v2(d->d_pcm_buf, d->h_pcm_buf, (size_t)total_pcm_mbs * 384u, d->stream);
    }

    int w = d->coded_w, h = d->coded_h, mb_w = d->mb_w, mb_h = d->mb_h;
    int cqp_off = pps->chroma_qp_index_offset;
    CUdeviceptr rec_y = d->dpb[d->cur_slot].d_y;
    CUdeviceptr rec_u = d->dpb[d->cur_slot].d_u;
    CUdeviceptr rec_v = d->dpb[d->cur_slot].d_v;

    if (slice_type == 0 || slice_type == 1) {
        void *inter_args10[10] = {
            &d->d_dpb_ptrs, &rec_y, &rec_u, &rec_v,
            &d->d_meta, &d->d_nz_blocks, &w, &h, &mb_w, &cqp_off
        };
        g_cu264_cu.cuLaunchKernel(d->fn_dec_inter, (unsigned)d->num_mbs, 1, 1, 32, 1, 1, 0, d->stream, inter_args10, NULL);
    }

    if (intra_mb_cnt > 0) {
        if (d->persist_grid_intra > 0 && d->d_wave_state) {
            int k = d->persist_grid_intra;
            cu264_reset_wave_state(d->d_wave_state, k, mb_h, d->stream);
            void *intra_args[12] = {
                &rec_y, &rec_u, &rec_v,
                &d->d_meta, &d->d_nz_blocks, &d->d_pcm_buf,
                &w, &mb_w, &mb_h, &cqp_off, &d->d_dpb_ptrs, &d->d_wave_state
            };
            g_cu264_cu.cuLaunchKernel(d->fn_dec_intra_persist, (unsigned)k, 1, 1, 32, 1, 1, 0, d->stream, intra_args, NULL);
        } else {
            DecDpbSlot *slot = &d->dpb[d->cur_slot];
            int use_graph = 0;
            if (g_cu264_cu.has_graphs && d->cap_stream) {
                if (!slot->intra_valid || slot->intra_cqp_off != cqp_off) {
                    if (slot->intra_graph) {
                        g_cu264_cu.cuGraphExecDestroy(slot->intra_graph);
                        slot->intra_graph = NULL;
                        slot->intra_valid = 0;
                    }
                    CUgraph g = NULL;
                    if (g_cu264_cu.cuStreamBeginCapture_v2(d->cap_stream, CU264_STREAM_CAPTURE_THREAD_LOCAL) == 0) {
                        int max_intra_step = (mb_w - 1) + 2 * (mb_h - 1);
                        for (int step = 0; step <= max_intra_step; step++) {
                            int y_min = step - (mb_w - 1);
                            int min_my = (y_min > 0) ? ((y_min + 1) >> 1) : 0;
                            int max_my = (step >> 1);
                            if (max_my >= mb_h) max_my = mb_h - 1;
                            int cnt = max_my - min_my + 1;
                            if (cnt <= 0) continue;
                            void *intra_args[12] = {
                                &rec_y, &rec_u, &rec_v,
                                &d->d_meta, &d->d_nz_blocks, &d->d_pcm_buf,
                                &w, &mb_w, &mb_h, &step, &cqp_off, &d->d_dpb_ptrs
                            };
                            g_cu264_cu.cuLaunchKernel(d->fn_dec_intra, (unsigned)cnt, 1, 1, 32, 1, 1, 0, d->cap_stream, intra_args, NULL);
                        }
                        if (g_cu264_cu.cuStreamEndCapture(d->cap_stream, &g) == 0 && g) {
                            if (g_cu264_cu.cuGraphInstantiate_v2(&slot->intra_graph, g, NULL, NULL, 0) == 0 && slot->intra_graph) {
                                slot->intra_valid = 1;
                                slot->intra_cqp_off = cqp_off;
                            }
                            g_cu264_cu.cuGraphDestroy(g);
                        }
                    }
                }
                if (slot->intra_valid && slot->intra_graph) {
                    g_cu264_cu.cuGraphLaunch(slot->intra_graph, d->stream);
                    use_graph = 1;
                }
            }
            if (!use_graph) {
                int max_intra_step = (mb_w - 1) + 2 * (mb_h - 1);
                for (int step = 0; step <= max_intra_step; step++) {
                    int y_min = step - (mb_w - 1);
                    int min_my = (y_min > 0) ? ((y_min + 1) >> 1) : 0;
                    int max_my = (step >> 1);
                    if (max_my >= mb_h) max_my = mb_h - 1;
                    int cnt = max_my - min_my + 1;
                    if (cnt <= 0) continue;
                    void *intra_args[12] = {
                        &rec_y, &rec_u, &rec_v,
                        &d->d_meta, &d->d_nz_blocks, &d->d_pcm_buf,
                        &w, &mb_w, &mb_h, &step, &cqp_off, &d->d_dpb_ptrs
                    };
                    g_cu264_cu.cuLaunchKernel(d->fn_dec_intra, (unsigned)cnt, 1, 1, 32, 1, 1, 0, d->stream, intra_args, NULL);
                }
            }
        }
    }

    if (disable_deblock != 1) {
        if (d->persist_grid_deblock > 0 && d->d_wave_state) {
            int k = d->persist_grid_deblock;
            cu264_reset_wave_state(d->d_wave_state, k, mb_h, d->stream);
            void *db_args[12] = {
                &rec_y, &rec_u, &rec_v, &d->d_meta,
                &w, &mb_w, &mb_h, &alpha_off, &beta_off, &cqp_off, &d->d_dpb_ptrs, &d->d_wave_state
            };
            g_cu264_cu.cuLaunchKernel(d->fn_deblock_persist, (unsigned)k, 1, 1, 32, 1, 1, 0, d->stream, db_args, NULL);
        } else {
            DecDpbSlot *slot = &d->dpb[d->cur_slot];
            int use_graph = 0;
            if (g_cu264_cu.has_graphs && d->cap_stream) {
                if (!slot->db_valid || slot->db_alpha_off != alpha_off ||
                    slot->db_beta_off != beta_off || slot->db_cqp_off != cqp_off) {
                    if (slot->deblock_graph) {
                        g_cu264_cu.cuGraphExecDestroy(slot->deblock_graph);
                        slot->deblock_graph = NULL;
                        slot->db_valid = 0;
                    }
                    CUgraph gd = NULL;
                    if (g_cu264_cu.cuStreamBeginCapture_v2(d->cap_stream, CU264_STREAM_CAPTURE_THREAD_LOCAL) == 0) {
                        int max_step = (mb_w - 1) + 2 * (mb_h - 1);
                        for (int step = 0; step <= max_step; step++) {
                            int y_min = step - (mb_w - 1);
                            int min_my = (y_min > 0) ? ((y_min + 1) >> 1) : 0;
                            int max_my = (step >> 1);
                            if (max_my >= mb_h) max_my = mb_h - 1;
                            int cnt = max_my - min_my + 1;
                            if (cnt <= 0) continue;
                            void *db_args[12] = {
                                &rec_y, &rec_u, &rec_v, &d->d_meta,
                                &w, &mb_w, &mb_h, &step, &alpha_off, &beta_off, &cqp_off, &d->d_dpb_ptrs
                            };
                            g_cu264_cu.cuLaunchKernel(d->fn_deblock, (unsigned)cnt, 1, 1, 32, 1, 1, 0, d->cap_stream, db_args, NULL);
                        }
                        if (g_cu264_cu.cuStreamEndCapture(d->cap_stream, &gd) == 0 && gd) {
                            if (g_cu264_cu.cuGraphInstantiate_v2(&slot->deblock_graph, gd, NULL, NULL, 0) == 0 && slot->deblock_graph) {
                                slot->db_valid = 1;
                                slot->db_alpha_off = alpha_off;
                                slot->db_beta_off = beta_off;
                                slot->db_cqp_off = cqp_off;
                            }
                            g_cu264_cu.cuGraphDestroy(gd);
                        }
                    }
                }
                if (slot->db_valid && slot->deblock_graph) {
                    g_cu264_cu.cuGraphLaunch(slot->deblock_graph, d->stream);
                    use_graph = 1;
                }
            }
            if (!use_graph) {
                int max_step = (mb_w - 1) + 2 * (mb_h - 1);
                for (int step = 0; step <= max_step; step++) {
                    int y_min = step - (mb_w - 1);
                    int min_my = (y_min > 0) ? ((y_min + 1) >> 1) : 0;
                    int max_my = (step >> 1);
                    if (max_my >= mb_h) max_my = mb_h - 1;
                    int cnt = max_my - min_my + 1;
                    if (cnt <= 0) continue;
                    void *db_args[12] = {
                        &rec_y, &rec_u, &rec_v, &d->d_meta,
                        &w, &mb_w, &mb_h, &step, &alpha_off, &beta_off, &cqp_off, &d->d_dpb_ptrs
                    };
                    g_cu264_cu.cuLaunchKernel(d->fn_deblock, (unsigned)cnt, 1, 1, 32, 1, 1, 0, d->stream, db_args, NULL);
                }
            }
        }
    }

    // Update DPB reference state for this completed picture
    DecDpbSlot *cur_sl = &d->dpb[d->cur_slot];
    d->pic_seq++;
    cur_sl->occupied = 1;
    cur_sl->needs_output = 1;
    cur_sl->is_idr = is_idr;
    cur_sl->frame_num = frame_num;
    cur_sl->decode_order = d->pic_seq;
    cur_sl->is_ref = (nal_ref_idc != 0 || is_idr) ? 1 : 0;

    if (sps->poc_type == 1 || sps->poc_type == 2) {
        d->prev_frame_num_offset = cur_fn_offset;
        d->prev_poc_frame_num = frame_num;
    }
    if (clear_refs_after) {
        for (int i = 0; i < d->max_dpb_slots; i++) {
            if (i != d->cur_slot) {
                d->dpb[i].is_ref = 0;
                d->dpb[i].is_long_term = 0;
                if (!d->dpb[i].needs_output) d->dpb[i].occupied = 0;
            }
        }
        d->poc_epoch++;
        cur_poc = 0;
        d->prev_poc_msb = 0;
        d->prev_poc_lsb = 0;
        d->prev_frame_num_offset = 0;
        d->prev_poc_frame_num = 0;
        d->prev_ref_frame_num = 0;
    } else if (cur_sl->is_ref) {
        if (sps->poc_type == 0) {
            d->prev_poc_lsb = poc_lsb;
            d->prev_poc_msb = cur_poc - poc_lsb;
        }
        d->prev_ref_frame_num = frame_num;
    }

    cur_sl->poc = cur_poc;
    cur_sl->poc_epoch = d->poc_epoch;
    if (mark_lt_after && cur_sl->is_ref) {
        cur_sl->is_long_term = 1;
        cur_sl->long_term_pic_num = mark_lt_idx;
    } else {
        cur_sl->is_long_term = 0;
    }

    if (cur_sl->is_ref && cur_sl->col_mbs) {
        for (int mb = 0; mb < d->num_mbs; mb++) {
            const Cu264DecMbMeta *m = &d->h_meta[mb];
            DecColMb *cm = &cur_sl->col_mbs[mb];
            if (m->mb_kind != 0) {
                memset(cm->flags, 0x80, 16);
                continue;
            }
            for (int b = 0; b < 16; b++) {
                if (m->ref_idx[b] >= 0 && m->ref_dpb[b] != 0xFFu) {
                    int rs = m->ref_dpb[b];
                    cm->mvx[b] = m->mvx[b];
                    cm->mvy[b] = m->mvy[b];
                    cm->ref_poc[b] = d->dpb[rs].poc;
                    cm->ref_pic_id[b] = (uint64_t)d->dpb[rs].decode_order;
                    cm->flags[b] = (uint8_t)(0x01u | (m->ref_idx[b] == 0 ? 0x02u : 0u));
                } else if (m->ref_idx1[b] >= 0 && m->ref_dpb1[b] != 0xFFu) {
                    int rs = m->ref_dpb1[b];
                    cm->mvx[b] = m->mvx1[b];
                    cm->mvy[b] = m->mvy1[b];
                    cm->ref_poc[b] = d->dpb[rs].poc;
                    cm->ref_pic_id[b] = (uint64_t)d->dpb[rs].decode_order;
                    cm->flags[b] = (uint8_t)(0x01u | (m->ref_idx1[b] == 0 ? 0x02u : 0u));
                } else {
                    cm->flags[b] = 0x80u;
                }
            }
        }
    }

    if (cur_sl->is_ref) {
        int ref_cnt = 0;
        for (int i = 0; i < d->max_dpb_slots; i++) if (d->dpb[i].is_ref) ref_cnt++;
        int keep = sps->max_num_ref_frames > 0 ? sps->max_num_ref_frames : 1;
        while (ref_cnt > keep) {
            int oldest = -1;
            for (int i = 0; i < d->max_dpb_slots; i++) {
                if (i == d->cur_slot || !d->dpb[i].is_ref) continue;
                if (oldest < 0 || d->dpb[i].decode_order < d->dpb[oldest].decode_order) oldest = i;
            }
            if (oldest < 0) break;
            d->dpb[oldest].is_ref = 0;
            if (!d->dpb[oldest].needs_output) d->dpb[oldest].occupied = 0;
            ref_cnt--;
        }
    }

    if (sps->vui_has_reorder) {
        d->max_reorder = sps->max_num_reorder_frames;
    } else if (sps->profile_idc == 66 || (sps->constraint_flags & 0x40) || sps->poc_type == 2) {
        d->max_reorder = 0;
    } else {
        int def_r = sps->max_num_ref_frames > 0 ? sps->max_num_ref_frames : 2;
        d->max_reorder = def_r > 16 ? 16 : def_r;
    }

    int pending_out = 0;
    for (int i = 0; i < d->max_dpb_slots; i++) {
        if (d->dpb[i].occupied && d->dpb[i].needs_output) pending_out++;
    }

    int produced = 0;
    if (pending_out > d->max_reorder) {
        int best = find_min_poc_output_slot(d);
        if (best >= 0) {
            emit_dpb_slot(d, best, copy_to_host, out_is_idr, out_frame_num);
            produced = 1;
        }
    } else {
        g_cu264_cu.cuStreamSynchronize(d->stream);
    }

    double t_gpu_end = cu264_mono_ms();
    *out_parse_ms = t_parse_end - t0;
    *out_gpu_ms = t_gpu_end - t_parse_end;
    d->pic_has_started = 0;
    return produced;
}

static void fill_out_frames(
    const Cu264DecCtx *d, int is_idr, int frame_num, double parse_ms, double gpu_ms,
    Cu264DecFrame *out_host, Cu264DecDevFrame *out_dev
) {
    if (out_host) {
        int cstride = d->coded_w >> 1;
        out_host->y = d->h_out_y + (size_t)d->crop_t * d->coded_w + d->crop_l;
        out_host->u = d->h_out_u + (size_t)(d->crop_t >> 1) * cstride + (d->crop_l >> 1);
        out_host->v = d->h_out_v + (size_t)(d->crop_t >> 1) * cstride + (d->crop_l >> 1);
        out_host->nv12 = d->h_out_nv12;
        out_host->width = d->out_w;
        out_host->height = d->out_h;
        out_host->y_stride = d->coded_w;
        out_host->uv_stride = cstride;
        out_host->frame_num = frame_num;
        out_host->is_idr = is_idr;
        out_host->parse_ms = parse_ms;
        out_host->gpu_ms = gpu_ms;
    }
    if (out_dev) {
        int cstride = d->coded_w >> 1;
        const DecDpbSlot *sl = &d->dpb[d->output_slot];
        out_dev->y = (uint64_t)(sl->d_y + (size_t)d->crop_t * d->coded_w + d->crop_l);
        out_dev->u = (uint64_t)(sl->d_u + (size_t)(d->crop_t >> 1) * cstride + (d->crop_l >> 1));
        out_dev->v = (uint64_t)(sl->d_v + (size_t)(d->crop_t >> 1) * cstride + (d->crop_l >> 1));
        out_dev->nv12 = (uint64_t)d->d_nv12_out;
        out_dev->width = d->out_w;
        out_dev->height = d->out_h;
        out_dev->y_stride = d->coded_w;
        out_dev->uv_stride = cstride;
        out_dev->nv12_stride = d->out_w;
        out_dev->frame_num = frame_num;
        out_dev->is_idr = is_idr;
        out_dev->parse_ms = parse_ms;
        out_dev->gpu_ms = gpu_ms;
    }
}

static int rbsp_unescape(Cu264DecCtx *d, const uint8_t *nal, int nal_len) {
    if (nal_len > d->rbsp_cap) {
        int ncap = nal_len * 2 + 1024;
        uint8_t *nb = (uint8_t *)realloc(d->rbsp_tmp, (size_t)ncap);
        if (!nb) return -1;
        d->rbsp_tmp = nb;
        d->rbsp_cap = ncap;
    }
    int out = 0, zeros = 0;
    for (int i = 0; i < nal_len; i++) {
        uint8_t b = nal[i];
        if (zeros >= 2 && b == 0x03) {
            zeros = 0;
            continue;
        }
        d->rbsp_tmp[out++] = b;
        zeros = (b == 0x00) ? (zeros + 1) : 0;
    }
    return out;
}

void *cu264_dec_create_device(int device_id) {
    CUdevice dev = 0;
    if (cu264_resolve_device(device_id, &dev) != 0) return NULL;
    Cu264DecCtx *d = (Cu264DecCtx *)calloc(1, sizeof(Cu264DecCtx));
    if (!d) return NULL;
    d->cu_dev = dev;
    if (cu264_ctx_acquire(d->cu_dev, &d->cu_ctx, &d->cu_is_primary) != 0) goto fail;
    if (g_cu264_cu.cuModuleLoadData(&d->cu_mod, cu264_get_ptx()) != 0) goto fail;
    if (g_cu264_cu.cuModuleGetFunction(&d->fn_dec_inter, d->cu_mod, "k_dec_inter_mb") != 0) goto fail;
    if (g_cu264_cu.cuModuleGetFunction(&d->fn_dec_intra, d->cu_mod, "k_dec_intra_diag") != 0) goto fail;
    if (g_cu264_cu.cuModuleGetFunction(&d->fn_dec_intra_persist, d->cu_mod, "k_dec_intra_persistent") != 0) goto fail;
    if (g_cu264_cu.cuModuleGetFunction(&d->fn_deblock, d->cu_mod, "k_deblock_dec_diag") != 0) goto fail;
    if (g_cu264_cu.cuModuleGetFunction(&d->fn_deblock_persist, d->cu_mod, "k_deblock_dec_persistent") != 0) goto fail;
    if (g_cu264_cu.cuModuleGetFunction(&d->fn_pack_nv12, d->cu_mod, "k_pack_nv12") != 0) goto fail;
    if (g_cu264_cu.cuModuleGetFunction(&d->fn_stage_yuv, d->cu_mod, "k_enc_stage_yuv") != 0) goto fail;
    if (g_cu264_cu.cuStreamCreate(&d->stream, 0) != 0) goto fail;
    if (g_cu264_cu.has_graphs) {
        if (g_cu264_cu.cuStreamCreate(&d->cap_stream, CU264_STREAM_NON_BLOCKING) != 0) d->cap_stream = NULL;
    }
    if (g_cu264_cu.cuMemAlloc_v2(&d->d_dpb_ptrs, sizeof(Cu264DecDpbPtrs)) != 0) goto fail;
    return d;

fail:
    cu264_dec_destroy(d);
    return NULL;
}

void *cu264_dec_create(void) {
    return cu264_dec_create_device(-1);
}

static int dec_decode_au_internal(
    void *dec, const uint8_t *annexb, int size, int copy_to_host,
    Cu264DecFrame *out_host, Cu264DecDevFrame *out_dev
) {
    Cu264DecCtx *d = (Cu264DecCtx *)dec;
    if (!d || !annexb || size <= 0) return -1;
    g_cu264_cu.cuCtxSetCurrent(d->cu_ctx);

    int produced = 0, is_idr = 0, frame_num = 0;
    double parse_ms = 0.0, gpu_ms = 0.0;

    int pos = 0;
    while (pos < size) {
        // Seek Annex-B start code
        int sc_len = 0;
        while (pos + 2 < size) {
            if (annexb[pos] == 0 && annexb[pos + 1] == 0 && annexb[pos + 2] == 1) {
                sc_len = 3; break;
            }
            if (pos + 3 < size && annexb[pos] == 0 && annexb[pos + 1] == 0 &&
                annexb[pos + 2] == 0 && annexb[pos + 3] == 1) {
                sc_len = 4; break;
            }
            pos++;
        }
        if (!sc_len) break;
        int nal_start = pos + sc_len;
        int nal_end = nal_start;
        while (nal_end + 2 < size) {
            if (annexb[nal_end] == 0 && annexb[nal_end + 1] == 0 &&
                (annexb[nal_end + 2] == 1 || (nal_end + 3 < size && annexb[nal_end + 2] == 0 && annexb[nal_end + 3] == 1))) {
                break;
            }
            nal_end++;
        }
        if (nal_end + 2 >= size) nal_end = size;
        pos = nal_end;

        if (nal_start >= nal_end) continue;
        uint8_t hdr = annexb[nal_start];
        int nal_ref_idc = (hdr >> 5) & 3;
        int nal_type = hdr & 0x1F;

        int rlen = rbsp_unescape(d, annexb + nal_start + 1, nal_end - nal_start - 1);
        if (rlen < 0) return -1;
        Cu264BitReader br;
        br_init(&br, d->rbsp_tmp, rlen);

        if (nal_type == 7) {
            if (parse_sps(d, &br) < 0) return -1;
        } else if (nal_type == 8) {
            if (parse_pps(d, &br) < 0) return -1;
        } else if (nal_type == 5 || nal_type == 1) {
            double pm = 0.0, gm = 0.0;
            int rc = parse_and_launch_slice(d, &br, nal_ref_idc, nal_type, copy_to_host, &is_idr, &frame_num, &pm, &gm);
            if (rc < 0) return -1;
            if (rc > 0) {
                produced = 1;
                parse_ms += pm;
                gpu_ms += gm;
            }
        }
    }

    if (produced) {
        fill_out_frames(d, is_idr, frame_num, parse_ms, gpu_ms, out_host, out_dev);
    }
    return produced;
}

static int dec_flush_internal(
    void *dec, int copy_to_host, Cu264DecFrame *out_host, Cu264DecDevFrame *out_dev
) {
    Cu264DecCtx *d = (Cu264DecCtx *)dec;
    if (!d) return -1;
    if (!d->initialized) return 0;
    g_cu264_cu.cuCtxSetCurrent(d->cu_ctx);

    int best = find_min_poc_output_slot(d);
    if (best < 0) return 0;

    double t0 = cu264_mono_ms();
    int is_idr = 0, frame_num = 0;
    emit_dpb_slot(d, best, copy_to_host, &is_idr, &frame_num);
    double t1 = cu264_mono_ms();
    fill_out_frames(d, is_idr, frame_num, 0.0, t1 - t0, out_host, out_dev);
    return 1;
}

int cu264_dec_decode_au(void *dec, const uint8_t *annexb, int size, Cu264DecFrame *out_frame) {
    return dec_decode_au_internal(dec, annexb, size, 1, out_frame, NULL);
}

int cu264_dec_decode_au_device(void *dec, const uint8_t *annexb, int size, Cu264DecDevFrame *out_frame) {
    return dec_decode_au_internal(dec, annexb, size, 0, NULL, out_frame);
}

int cu264_dec_flush(void *dec, Cu264DecFrame *out_frame) {
    return dec_flush_internal(dec, 1, out_frame, NULL);
}

int cu264_dec_flush_device(void *dec, Cu264DecDevFrame *out_frame) {
    return dec_flush_internal(dec, 0, NULL, out_frame);
}

void cu264_dec_destroy(void *dec) {
    Cu264DecCtx *d = (Cu264DecCtx *)dec;
    if (!d) return;
    if (d->cu_ctx && g_cu264_cu.ready) {
        g_cu264_cu.cuCtxSetCurrent(d->cu_ctx);
        if (d->stream) g_cu264_cu.cuStreamSynchronize(d->stream);
    }
    free_picture_buffers(d);
    free(d->rbsp_tmp);
    if (g_cu264_cu.ready) {
        if (d->d_dpb_ptrs) g_cu264_cu.cuMemFree_v2(d->d_dpb_ptrs);
        if (d->cap_stream) g_cu264_cu.cuStreamDestroy_v2(d->cap_stream);
        if (d->stream) g_cu264_cu.cuStreamDestroy_v2(d->stream);
        if (d->cu_mod) g_cu264_cu.cuModuleUnload(d->cu_mod);
        if (d->cu_ctx) cu264_ctx_release(d->cu_dev, d->cu_ctx, d->cu_is_primary);
    }
    free(d);
}
