/*
 * cu264 CUDA Kernels for H.264 Constrained Baseline Encoding & Decoding (sm_50+)
 *
 * Includes:
 *   - 6-tap Wiener Quarter-Pel / Half-Pel Luma MC + 1/8-pel Bilinear Chroma MC
 *   - Encoder v2: k_pframe_me (with half-pel & Intra MB heuristic), k_pframe_encode_mb,
 *                 k_iframe_diag (full or Intra-in-P), k_deblock_enc_diag
 *   - Decoder:    k_dec_inter_mb (multi-ref + up to 4x4 partitions), k_dec_intra_persistent / _diag
 *                 (I_16x16 V/H/DC/Plane, 9 I_4x4/I_8x8 modes, I_PCM, Chroma DC/H/V/Plane),
 *                 k_deblock_dec_persistent / _diag, k_pack_nv12
 *
 * Copyright (C) 2026 cabra-lat
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <stdint.h>

typedef struct {
    int16_t  mvx;
    int16_t  mvy;
    uint8_t  is_intra;
    uint8_t  mb_mode;
    uint8_t  chroma_mode;
    uint8_t  cbp_luma;
    uint8_t  cbp_chroma;
    uint8_t  qp;
    uint16_t luma_nz_mask;
    uint32_t block_mask;
    uint32_t coeff_offset;
    int16_t  mv1x;
    int16_t  mv1y;
    uint8_t  i4_modes[16];
    uint8_t  transform_8x8;
    uint8_t  pad[3];
} Cu264EncMbMeta;

typedef struct {
    uint8_t  mb_kind;           // 0=Inter, 1=I_16x16, 2=I_4x4, 3=I_PCM
    uint8_t  pred_mode;         // I_16x16 mode (0..3)
    uint8_t  chroma_mode;       // 0=DC, 1=H, 2=V, 3=Plane
    uint8_t  qp;                // Luma QP 0..51 (0 for I_PCM)
    uint8_t  constrained_intra;
    uint8_t  transform_8x8;
    uint16_t luma_nz_mask;
    uint8_t  intra4x4_modes[16];
    int16_t  mvx[16];
    int16_t  mvy[16];
    int16_t  mvx1[16];
    int16_t  mvy1[16];
    int8_t   ref_idx[16];
    int8_t   ref_idx1[16];
    uint8_t  ref_dpb[16];
    uint8_t  ref_dpb1[16];
    uint32_t block_mask;
    uint32_t coeff_offset;
} Cu264DecMbMeta;

typedef struct {
    uint64_t y[16];
    uint64_t u[16];
    uint64_t v[16];
    uint64_t y1[16];
    uint64_t u1[16];
    uint64_t v1[16];
    int16_t  luma_w[2][16];
    int16_t  luma_o[2][16];
    int16_t  chroma_w[2][16][2];
    int16_t  chroma_o[2][16][2];
    int16_t  b_w1[16][16];
    int32_t  weighted_flag;
    int32_t  luma_denom;
    int32_t  chroma_denom;
    int32_t  second_chroma_qp_off;
    uint8_t  s4[6][16];
    uint8_t  s8[2][64];
} Cu264DecDpbPtrs;

__constant__ int c_zig[16] = {
    0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15
};

__constant__ int c_zig8[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

__constant__ uint8_t c_inv_zig[16] = {
    0, 1, 5, 6, 2, 4, 7, 12, 3, 8, 11, 13, 9, 10, 14, 15
};

__constant__ uint8_t c_inv_zig8[64] = {
     0,  1,  5,  6, 14, 15, 27, 28,
     2,  4,  7, 13, 16, 26, 29, 42,
     3,  8, 12, 17, 25, 30, 41, 43,
     9, 11, 18, 24, 31, 40, 44, 53,
    10, 19, 23, 32, 39, 45, 52, 54,
    20, 22, 33, 38, 46, 51, 55, 60,
    21, 34, 37, 47, 50, 56, 59, 61,
    35, 36, 48, 49, 57, 58, 62, 63
};

__constant__ uint32_t c_i4_pred_lut[9][16] = {
    {0x04005,0x04006,0x04007,0x04008,0x04005,0x04006,0x04007,0x04008,0x04005,0x04006,0x04007,0x04008,0x04005,0x04006,0x04007,0x04008},
    {0x04003,0x04003,0x04003,0x04003,0x04002,0x04002,0x04002,0x04002,0x04001,0x04001,0x04001,0x04001,0x04000,0x04000,0x04000,0x04000},
    {0x0400d,0x0400d,0x0400d,0x0400d,0x0400d,0x0400d,0x0400d,0x0400d,0x0400d,0x0400d,0x0400d,0x0400d,0x0400d,0x0400d,0x0400d,0x0400d},
    {0x71765,0x71876,0x71987,0x71a98,0x71876,0x71987,0x71a98,0x71ba9,0x71987,0x71a98,0x71ba9,0x71cba,0x71a98,0x71ba9,0x71cba,0x590cb},
    {0x71543,0x71654,0x71765,0x71876,0x71432,0x71543,0x71654,0x71765,0x71321,0x71432,0x71543,0x71654,0x71210,0x71321,0x71432,0x71543},
    {0x52054,0x52065,0x52076,0x52087,0x71543,0x71654,0x71765,0x71876,0x71432,0x52054,0x52065,0x52076,0x71321,0x71543,0x71654,0x71765},
    {0x52034,0x71543,0x71654,0x71765,0x52023,0x71234,0x52034,0x71543,0x52012,0x71123,0x52023,0x71234,0x52001,0x71012,0x52012,0x71123},
    {0x52065,0x52076,0x52087,0x52098,0x71765,0x71876,0x71987,0x71a98,0x52076,0x52087,0x52098,0x520a9,0x71876,0x71987,0x71a98,0x71ba9},
    {0x52023,0x71123,0x52012,0x71012,0x52012,0x71012,0x52001,0x59001,0x52001,0x59001,0x04000,0x04000,0x04000,0x04000,0x04000,0x04000}
};

__constant__ int c_MF[6][3] = {
    {13107, 5243, 8066},
    {11916, 4660, 7490},
    {10082, 4194, 6554},
    { 9362, 3647, 5825},
    { 8192, 3355, 5243},
    { 7282, 2893, 4559}
};

__constant__ int c_V[6][3] = {
    {10, 16, 13},
    {11, 18, 14},
    {13, 20, 16},
    {14, 23, 18},
    {16, 25, 20},
    {18, 29, 23}
};

__constant__ int c_V8[6][6] = {
    {20, 18, 32, 19, 25, 24},
    {22, 19, 35, 21, 28, 26},
    {26, 23, 42, 24, 33, 31},
    {28, 25, 45, 26, 35, 33},
    {32, 28, 51, 30, 40, 38},
    {36, 32, 58, 34, 46, 43}
};

__constant__ int c_MF8[6][6] = {
    {13107, 11428, 5243, 12222, 8389, 7740},
    {11916, 10826, 4793, 11058, 7490, 7145},
    {10082,  8943, 3995,  9675, 6355, 5993},
    { 9362,  8228, 3728,  8931, 5992, 5629},
    { 8192,  7346, 3290,  7740, 5243, 4889},
    { 7282,  6428, 2893,  6830, 4559, 4320}
};

__constant__ int c_chroma_qp[52] = {
     0,  1,  2,  3,  4,  5,  6,  7,  8,  9,
    10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
    29, 30, 31, 32, 32, 33, 34, 34, 35, 35,
    36, 36, 37, 37, 37, 38, 38, 38, 39, 39,
    39, 39
};

__constant__ uint8_t c_alpha[52] = {
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     4,  4,  5,  6,  7,  8,  9, 10, 12, 13, 15, 17, 20, 22, 25, 28,
    32, 36, 40, 45, 50, 56, 63, 71, 80, 90,101,113,127,144,162,182,
    203,226,255,255
};

__constant__ uint8_t c_beta[52] = {
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     2,  2,  2,  3,  3,  3,  3,  4,  4,  4,  6,  6,  7,  7,  8,  8,
     9,  9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16,
    17, 17, 18, 18
};

__constant__ uint8_t c_tc0[52][3] = {
    {0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},
    {0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},
    {0,0,0},{0,0,1},{0,0,1},{0,0,1},{0,0,1},{0,1,1},{0,1,1},{1,1,1},
    {1,1,1},{1,1,1},{1,1,1},{1,1,2},{1,1,2},{1,1,2},{1,1,2},{1,2,3},
    {1,2,3},{2,2,3},{2,2,4},{2,3,4},{2,3,4},{3,3,5},{3,4,6},{3,4,6},
    {4,5,7},{4,5,8},{4,6,9},{5,7,10},{6,8,11},{6,8,13},{7,10,14},{8,11,16},
    {9,12,18},{10,13,20},{11,15,23},{13,17,25}
};

__device__ __forceinline__ int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ int iabs(int v) {
    return v < 0 ? -v : v;
}

__device__ __forceinline__ int floor_div4(int v) {
    return (v >= 0) ? (v >> 2) : -(((-v) + 3) >> 2);
}

__device__ __forceinline__ int floor_div8(int v) {
    return (v >= 0) ? (v >> 3) : -(((-v) + 7) >> 3);
}

__device__ __forceinline__ int pos_class(int rc) {
    int r = rc >> 2;
    int c = rc & 3;
    if ((r & 1) == 0 && (c & 1) == 0) return 0;
    if ((r & 1) == 1 && (c & 1) == 1) return 1;
    return 2;
}

__device__ __forceinline__ int pos_class8(int rc) {
    int r = (rc >> 3) & 3;
    int c = rc & 3;
    if ((r & 1) == 0 && (c & 1) == 0) {
        if (r == 0 && c == 0) return 0;
        if (r == 2 && c == 2) return 2;
        return 4;
    }
    if ((r & 1) == 1 && (c & 1) == 1) return 1;
    if (r == 0 || c == 0) return 3;
    return 5;
}

__device__ __forceinline__ int dequant4x4_coeff(int zval, int qp_mod, int qp_div, int rc, int weight) {
    int ls = c_V[qp_mod][pos_class(rc)] * weight;
    if (qp_div >= 4) return (zval * ls) << (qp_div - 4);
    return (zval * ls + (1 << (3 - qp_div))) >> (4 - qp_div);
}

__device__ __forceinline__ int dequant8x8_coeff(int zval, int qp_mod, int qp_div, int rc, int weight) {
    int ls = c_V8[qp_mod][pos_class8(rc)] * weight;
    if (qp_div >= 6) return (zval * ls) << (qp_div - 6);
    return (zval * ls + (1 << (5 - qp_div))) >> (6 - qp_div);
}

__device__ void fdct8_1d(const int x[8], int out[8], int stride) {
    int a0 = x[0] + x[7], a7 = x[0] - x[7];
    int a1 = x[1] + x[6], a6 = x[1] - x[6];
    int a2 = x[2] + x[5], a5 = x[2] - x[5];
    int a3 = x[3] + x[4], a4 = x[3] - x[4];
    int b0 = a0 + a3, b3 = a0 - a3;
    int b1 = a1 + a2, b2 = a1 - a2;
    out[0 * stride] = b0 + b1;
    out[4 * stride] = b0 - b1;
    out[2 * stride] = b2 + (b3 << 1);
    out[6 * stride] = b3 - (b2 << 1);
    out[1 * stride] = 12 * a7 + 10 * a6 +  6 * a5 +  3 * a4;
    out[3 * stride] = 10 * a7 -  3 * a6 - 12 * a5 -  6 * a4;
    out[5 * stride] =  6 * a7 - 12 * a6 +  3 * a5 + 10 * a4;
    out[7 * stride] =  3 * a7 -  6 * a6 + 10 * a5 - 12 * a4;
}

__device__ void idct8_1d(const int d[8], int out[8]) {
    int e0 = d[0] + d[4];
    int e2 = d[0] - d[4];
    int e4 = (d[2] >> 1) - d[6];
    int e6 = d[2] + (d[6] >> 1);
    int b0 = e0 + e6, b2 = e2 + e4, b4 = e2 - e4, b6 = e0 - e6;
    int a1 = -d[3] + d[5] - d[7] - (d[7] >> 1);
    int a3 =  d[1] + d[7] - d[3] - (d[3] >> 1);
    int a5 = -d[1] + d[7] + d[5] + (d[5] >> 1);
    int a7 =  d[3] + d[5] + d[1] + (d[1] >> 1);
    int b1 = a1 + (a7 >> 2);
    int b3 = a3 + (a5 >> 2);
    int b5 = (a3 >> 2) - a5;
    int b7 = a7 - (a1 >> 2);
    out[0] = b0 + b7; out[1] = b2 + b5; out[2] = b4 + b3; out[3] = b6 + b1;
    out[4] = b6 - b1; out[5] = b4 - b3; out[6] = b2 - b5; out[7] = b0 - b7;
}

__device__ __forceinline__ int quant8_coeff_dq(
    int val, int r, int c, int qp_mod, int qp_div, int is_intra, int *out_dq
) {
    int rc = (r << 3) | c;
    int pc = pos_class8(rc);
    int qb = 16 + qp_div + 3 * (r & 1) + 3 * (c & 1);
    uint64_t f = (1ULL << qb) / (is_intra ? 3ULL : 6ULL);
    int sgn = val < 0 ? -1 : 1;
    uint64_t aval = (uint64_t)(val < 0 ? -val : val);
    int lvl = (int)((aval * (uint64_t)c_MF8[qp_mod][pc] + f) >> qb);
    if (lvl > 2047) lvl = 2047;
    int qlvl = sgn * lvl;
    *out_dq = qlvl ? dequant8x8_coeff(qlvl, qp_mod, qp_div, rc, 16) : 0;
    return qlvl;
}

__device__ void idct8x8_add_clip(const int16_t *z, int qp_mod, int qp_div, const uint8_t *s8, const int pred[64], uint8_t *dst, int stride) {
    int d[64];
    #pragma unroll
    for (int k = 0; k < 64; k++) d[k] = 0;
    for (int k = 0; k < 64; k++) {
        int rc = c_zig8[k];
        if (z[k] != 0) d[rc] = dequant8x8_coeff((int)z[k], qp_mod, qp_div, rc, (int)s8[rc]);
    }
    int m[64];
    #pragma unroll
    for (int r = 0; r < 8; r++) idct8_1d(&d[r * 8], &m[r * 8]);
    #pragma unroll
    for (int c = 0; c < 8; c++) {
        int col[8] = {
            m[0 * 8 + c], m[1 * 8 + c], m[2 * 8 + c], m[3 * 8 + c],
            m[4 * 8 + c], m[5 * 8 + c], m[6 * 8 + c], m[7 * 8 + c]
        };
        int o[8];
        idct8_1d(col, o);
        for (int r = 0; r < 8; r++) {
            dst[r * stride + c] = (uint8_t)clampi(pred[r * 8 + c] + ((o[r] + 32) >> 6), 0, 255);
        }
    }
}

__device__ __forceinline__ void intra8_filter_borders(
    const int T[16], const int L[8], int TL,
    int have_l, int have_t, int have_tl,
    uint8_t TF[16], uint8_t LF[8], uint8_t d8[17]
) {
    int tlf = TL;
    if (have_tl) {
        if (have_t && have_l) tlf = (L[0] + 2 * TL + T[0] + 2) >> 2;
        else if (have_t)      tlf = (3 * TL + T[0] + 2) >> 2;
        else if (have_l)      tlf = (L[0] + 3 * TL + 2) >> 2;
    }
    if (have_t) {
        TF[0] = (uint8_t)(have_tl ? ((TL + 2 * T[0] + T[1] + 2) >> 2) : ((3 * T[0] + T[1] + 2) >> 2));
        for (int i = 1; i < 15; i++) TF[i] = (uint8_t)((T[i - 1] + 2 * T[i] + T[i + 1] + 2) >> 2);
        TF[15] = (uint8_t)((T[14] + 3 * T[15] + 2) >> 2);
    } else {
        for (int i = 0; i < 16; i++) TF[i] = 128;
    }
    if (have_l) {
        LF[0] = (uint8_t)(have_tl ? ((TL + 2 * L[0] + L[1] + 2) >> 2) : ((3 * L[0] + L[1] + 2) >> 2));
        for (int i = 1; i < 7; i++) LF[i] = (uint8_t)((L[i - 1] + 2 * L[i] + L[i + 1] + 2) >> 2);
        LF[7] = (uint8_t)((L[6] + 3 * L[7] + 2) >> 2);
    } else {
        for (int i = 0; i < 8; i++) LF[i] = 128;
    }
    for (int i = 0; i < 8; i++) {
        d8[i] = LF[7 - i];
        d8[9 + i] = TF[i];
    }
    d8[8] = (uint8_t)tlf;
}

__device__ int intra8_pred_sample(
    int mode, int x, int y,
    const uint8_t TF[16], const uint8_t LF[8], const uint8_t d8[17],
    int have_t, int have_l
) {
    if (mode == 0) return (int)TF[x];
    if (mode == 1) return (int)LF[y];
    if (mode == 2) {
        if (have_t && have_l) {
            int s = 0;
            for (int i = 0; i < 8; i++) s += (int)TF[i] + (int)LF[i];
            return (s + 8) >> 4;
        }
        if (have_t) {
            int s = 0;
            for (int i = 0; i < 8; i++) s += (int)TF[i];
            return (s + 4) >> 3;
        }
        if (have_l) {
            int s = 0;
            for (int i = 0; i < 8; i++) s += (int)LF[i];
            return (s + 4) >> 3;
        }
        return 128;
    }
    if (mode == 3) {
        if (x == 7 && y == 7) return ((int)TF[14] + 3 * (int)TF[15] + 2) >> 2;
        int s = x + y;
        return ((int)TF[s] + 2 * (int)TF[s + 1] + (int)TF[s + 2] + 2) >> 2;
    }
    if (mode == 4) {
        int idx = 8 + x - y;
        return ((int)d8[idx - 1] + 2 * (int)d8[idx] + (int)d8[idx + 1] + 2) >> 2;
    }
    if (mode == 5) {
        int zVR = 2 * x - y;
        if (zVR >= 0 && (zVR & 1) == 0) {
            int k = 8 + (zVR >> 1);
            return ((int)d8[k] + (int)d8[k + 1] + 1) >> 1;
        }
        if (zVR > 0) {
            int k = 9 + (zVR >> 1);
            return ((int)d8[k - 1] + 2 * (int)d8[k] + (int)d8[k + 1] + 2) >> 2;
        }
        return ((int)d8[8 + zVR] + 2 * (int)d8[8 + zVR + 1] + (int)d8[8 + zVR + 2] + 2) >> 2;
    }
    if (mode == 6) {
        int zHD = 2 * y - x;
        if (zHD >= 0 && (zHD & 1) == 0) {
            int k = 8 - (zHD >> 1);
            return ((int)d8[k] + (int)d8[k - 1] + 1) >> 1;
        }
        if (zHD > 0) {
            int k = 7 - (zHD >> 1);
            return ((int)d8[k + 1] + 2 * (int)d8[k] + (int)d8[k - 1] + 2) >> 2;
        }
        return ((int)d8[7 - zHD - 1] + 2 * (int)d8[7 - zHD] + (int)d8[7 - zHD + 1] + 2) >> 2;
    }
    if (mode == 7) {
        int k = x + (y >> 1);
        if ((y & 1) == 0) return ((int)TF[k] + (int)TF[k + 1] + 1) >> 1;
        return ((int)TF[k] + 2 * (int)TF[k + 1] + (int)TF[k + 2] + 2) >> 2;
    }
    int zHU = x + 2 * y;
    if (zHU > 13) return (int)LF[7];
    if (zHU == 13) return ((int)LF[6] + 3 * (int)LF[7] + 2) >> 2;
    if ((zHU & 1) == 0) return ((int)LF[zHU >> 1] + (int)LF[(zHU >> 1) + 1] + 1) >> 1;
    return ((int)LF[zHU >> 1] + 2 * (int)LF[(zHU >> 1) + 1] + (int)LF[(zHU >> 1) + 2] + 2) >> 2;
}

/* ── Exact ITU-T H.264 6-Tap Luma Quarter-Pel Interpolation ── */
__device__ __forceinline__ int ref_y_pix(const uint8_t *ref_y, int w, int h, int x, int y) {
    return (int)ref_y[clampi(y, 0, h - 1) * w + clampi(x, 0, w - 1)];
}

__device__ __forceinline__ int h6_global(const uint8_t *ref_y, int w, int h, int x, int y) {
    int cy = clampi(y, 0, h - 1);
    const uint8_t *row = &ref_y[cy * w];
    return (int)row[clampi(x - 2, 0, w - 1)]
         - 5 * (int)row[clampi(x - 1, 0, w - 1)]
         + 20 * (int)row[clampi(x,     0, w - 1)]
         + 20 * (int)row[clampi(x + 1, 0, w - 1)]
         - 5 * (int)row[clampi(x + 2, 0, w - 1)]
         + (int)row[clampi(x + 3, 0, w - 1)];
}

__device__ __forceinline__ int v6_global(const uint8_t *ref_y, int w, int h, int x, int y) {
    int cx = clampi(x, 0, w - 1);
    return (int)ref_y[clampi(y - 2, 0, h - 1) * w + cx]
         - 5 * (int)ref_y[clampi(y - 1, 0, h - 1) * w + cx]
         + 20 * (int)ref_y[clampi(y,     0, h - 1) * w + cx]
         + 20 * (int)ref_y[clampi(y + 1, 0, h - 1) * w + cx]
         - 5 * (int)ref_y[clampi(y + 2, 0, h - 1) * w + cx]
         + (int)ref_y[clampi(y + 3, 0, h - 1) * w + cx];
}

__device__ __forceinline__ int j_global(const uint8_t *ref_y, int w, int h, int x, int y) {
    int sum = h6_global(ref_y, w, h, x, y - 2)
            - 5 * h6_global(ref_y, w, h, x, y - 1)
            + 20 * h6_global(ref_y, w, h, x, y)
            + 20 * h6_global(ref_y, w, h, x, y + 1)
            - 5 * h6_global(ref_y, w, h, x, y + 2)
            + h6_global(ref_y, w, h, x, y + 3);
    return clampi((sum + 512) >> 10, 0, 255);
}

__device__ int mc_luma_qpel_sample(const uint8_t *ref_y, int w, int h, int qpx, int qpy) {
    int x = floor_div4(qpx);
    int y = floor_div4(qpy);
    int fx = qpx - x * 4;
    int fy = qpy - y * 4;
    if (fx == 0 && fy == 0) return ref_y_pix(ref_y, w, h, x, y);

    if (fy == 0) {
        int b = clampi((h6_global(ref_y, w, h, x, y) + 16) >> 5, 0, 255);
        if (fx == 2) return b;
        if (fx == 1) return (ref_y_pix(ref_y, w, h, x, y) + b + 1) >> 1;
        return (ref_y_pix(ref_y, w, h, x + 1, y) + b + 1) >> 1;
    }
    if (fx == 0) {
        int hv = clampi((v6_global(ref_y, w, h, x, y) + 16) >> 5, 0, 255);
        if (fy == 2) return hv;
        if (fy == 1) return (ref_y_pix(ref_y, w, h, x, y) + hv + 1) >> 1;
        return (ref_y_pix(ref_y, w, h, x, y + 1) + hv + 1) >> 1;
    }
    if (fx == 2 && fy == 2) {
        return j_global(ref_y, w, h, x, y);
    }
    if (fx == 2) {
        int b = clampi((h6_global(ref_y, w, h, x, y + (fy == 3 ? 1 : 0)) + 16) >> 5, 0, 255);
        int j = j_global(ref_y, w, h, x, y);
        return (b + j + 1) >> 1;
    }
    if (fy == 2) {
        int hv = clampi((v6_global(ref_y, w, h, x + (fx == 3 ? 1 : 0), y) + 16) >> 5, 0, 255);
        int j = j_global(ref_y, w, h, x, y);
        return (hv + j + 1) >> 1;
    }
    int bx = clampi((h6_global(ref_y, w, h, x, y + (fy == 3 ? 1 : 0)) + 16) >> 5, 0, 255);
    int hx = clampi((v6_global(ref_y, w, h, x + (fx == 3 ? 1 : 0), y) + 16) >> 5, 0, 255);
    return (bx + hx + 1) >> 1;
}

/* ── Shared-memory helpers for k_pframe_me & k_pframe_encode_mb ── */
#define ME_SREF_W 56
#define ME_SREF_W4 14

__device__ __forceinline__ int h6_shared(const uint8_t *s_ref, int rx, int ry) {
    const uint8_t *row = &s_ref[ry * ME_SREF_W];
    return (int)row[rx - 2] - 5 * (int)row[rx - 1] + 20 * (int)row[rx]
         + 20 * (int)row[rx + 1] - 5 * (int)row[rx + 2] + (int)row[rx + 3];
}

__device__ __forceinline__ unsigned sad4_acc(unsigned a, unsigned b, unsigned acc) {
    asm("vabsdiff4.u32.u32.u32.add %0, %1, %2, %3;" : "=r"(acc) : "r"(a), "r"(b), "r"(acc));
    return acc;
}

__device__ __forceinline__ unsigned shf_u32_r(unsigned w0, unsigned w1, int sh_bits) {
    unsigned r;
    asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(w0), "r"(w1), "r"(sh_bits));
    return r;
}

__device__ __forceinline__ void sad_row16_split_u32(
    const uint32_t *sp32, const uint32_t *rp32, int sh_bits, unsigned *hl, unsigned *hr
) {
    unsigned u0 = rp32[0], u1 = rp32[1], u2 = rp32[2], u3 = rp32[3], u4 = rp32[4];
    *hl = sad4_acc(sp32[0], shf_u32_r(u0, u1, sh_bits), *hl);
    *hl = sad4_acc(sp32[1], shf_u32_r(u1, u2, sh_bits), *hl);
    *hr = sad4_acc(sp32[2], shf_u32_r(u2, u3, sh_bits), *hr);
    *hr = sad4_acc(sp32[3], shf_u32_r(u3, u4, sh_bits), *hr);
}

__device__ __forceinline__ unsigned sad_row16_u32(
    const uint32_t *sp32, const uint32_t *rp32, int sh_bits, unsigned acc
) {
    unsigned u0 = rp32[0], u1 = rp32[1], u2 = rp32[2], u3 = rp32[3], u4 = rp32[4];
    acc = sad4_acc(sp32[0], shf_u32_r(u0, u1, sh_bits), acc);
    acc = sad4_acc(sp32[1], shf_u32_r(u1, u2, sh_bits), acc);
    acc = sad4_acc(sp32[2], shf_u32_r(u2, u3, sh_bits), acc);
    acc = sad4_acc(sp32[3], shf_u32_r(u3, u4, sh_bits), acc);
    return acc;
}

__device__ __forceinline__ unsigned sad_row8_u32(
    const uint32_t *sp32, const uint32_t *rp32, int sh_bits, unsigned acc
) {
    unsigned u0 = rp32[0], u1 = rp32[1], u2 = rp32[2];
    acc = sad4_acc(sp32[0], shf_u32_r(u0, u1, sh_bits), acc);
    acc = sad4_acc(sp32[1], shf_u32_r(u1, u2, sh_bits), acc);
    return acc;
}

__device__ __forceinline__ int mc_luma_shared_fast(
    const uint8_t *s_ref, const int16_t *s_h6, int dx, int dy, int fx, int fy
) {
    const uint8_t *rp = &s_ref[(dy + 2) * 22 + dx];
    if (fy == 0) {
        int h = (int)rp[0] - 5 * (int)rp[1] + 20 * (int)rp[2]
              + 20 * (int)rp[3] - 5 * (int)rp[4] + (int)rp[5];
        int b = clampi((h + 16) >> 5, 0, 255);
        if (fx == 2) return b;
        int ip = (fx == 1) ? (int)rp[2] : (int)rp[3];
        return (ip + b + 1) >> 1;
    }
    if (fx == 0) {
        int rx = dx + 2;
        int v = (int)s_ref[(dy + 0) * 22 + rx] - 5 * (int)s_ref[(dy + 1) * 22 + rx]
              + 20 * (int)s_ref[(dy + 2) * 22 + rx] + 20 * (int)s_ref[(dy + 3) * 22 + rx]
              - 5 * (int)s_ref[(dy + 4) * 22 + rx] + (int)s_ref[(dy + 5) * 22 + rx];
        int hv = clampi((v + 16) >> 5, 0, 255);
        if (fy == 2) return hv;
        int ip = (fy == 1) ? (int)s_ref[(dy + 2) * 22 + rx] : (int)s_ref[(dy + 3) * 22 + rx];
        return (ip + hv + 1) >> 1;
    }
    if (fx == 2 && fy == 2) {
        int j = (int)s_h6[(dy + 0) * 16 + dx] - 5 * (int)s_h6[(dy + 1) * 16 + dx]
              + 20 * (int)s_h6[(dy + 2) * 16 + dx] + 20 * (int)s_h6[(dy + 3) * 16 + dx]
              - 5 * (int)s_h6[(dy + 4) * 16 + dx] + (int)s_h6[(dy + 5) * 16 + dx];
        return clampi((j + 512) >> 10, 0, 255);
    }
    if (fx == 2) {
        int b = clampi(((int)s_h6[(dy + (fy == 3 ? 1 : 0) + 2) * 16 + dx] + 16) >> 5, 0, 255);
        int j = (int)s_h6[(dy + 0) * 16 + dx] - 5 * (int)s_h6[(dy + 1) * 16 + dx]
              + 20 * (int)s_h6[(dy + 2) * 16 + dx] + 20 * (int)s_h6[(dy + 3) * 16 + dx]
              - 5 * (int)s_h6[(dy + 4) * 16 + dx] + (int)s_h6[(dy + 5) * 16 + dx];
        int jv = clampi((j + 512) >> 10, 0, 255);
        return (b + jv + 1) >> 1;
    }
    if (fy == 2) {
        int rx = dx + 2 + (fx == 3 ? 1 : 0);
        int v = (int)s_ref[(dy + 0) * 22 + rx] - 5 * (int)s_ref[(dy + 1) * 22 + rx]
              + 20 * (int)s_ref[(dy + 2) * 22 + rx] + 20 * (int)s_ref[(dy + 3) * 22 + rx]
              - 5 * (int)s_ref[(dy + 4) * 22 + rx] + (int)s_ref[(dy + 5) * 22 + rx];
        int hv = clampi((v + 16) >> 5, 0, 255);
        int j = (int)s_h6[(dy + 0) * 16 + dx] - 5 * (int)s_h6[(dy + 1) * 16 + dx]
              + 20 * (int)s_h6[(dy + 2) * 16 + dx] + 20 * (int)s_h6[(dy + 3) * 16 + dx]
              - 5 * (int)s_h6[(dy + 4) * 16 + dx] + (int)s_h6[(dy + 5) * 16 + dx];
        int jv = clampi((j + 512) >> 10, 0, 255);
        return (hv + jv + 1) >> 1;
    }
    int bx = clampi(((int)s_h6[(dy + (fy == 3 ? 1 : 0) + 2) * 16 + dx] + 16) >> 5, 0, 255);
    int rx = dx + 2 + (fx == 3 ? 1 : 0);
    int v = (int)s_ref[(dy + 0) * 22 + rx] - 5 * (int)s_ref[(dy + 1) * 22 + rx]
          + 20 * (int)s_ref[(dy + 2) * 22 + rx] + 20 * (int)s_ref[(dy + 3) * 22 + rx]
          - 5 * (int)s_ref[(dy + 4) * 22 + rx] + (int)s_ref[(dy + 5) * 22 + rx];
    int hx = clampi((v + 16) >> 5, 0, 255);
    return (bx + hx + 1) >> 1;
}

/* ── Integer Transforms (H.264 4x4 DCT, IDCT, 4x4 Hadamard) ── */
__device__ void forward_dct4x4(int x[16]) {
    int tmp[16];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        int a = x[r * 4 + 0], b = x[r * 4 + 1], c = x[r * 4 + 2], d = x[r * 4 + 3];
        int s0 = a + d, s1 = b + c, d0 = a - d, d1 = b - c;
        tmp[r * 4 + 0] = s0 + s1;
        tmp[r * 4 + 1] = 2 * d0 + d1;
        tmp[r * 4 + 2] = s0 - s1;
        tmp[r * 4 + 3] = d0 - 2 * d1;
    }
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        int a = tmp[0 + c], b = tmp[4 + c], c2 = tmp[8 + c], d = tmp[12 + c];
        int s0 = a + d, s1 = b + c2, d0 = a - d, d1 = b - c2;
        x[0 + c]  = s0 + s1;
        x[4 + c]  = 2 * d0 + d1;
        x[8 + c]  = s0 - s1;
        x[12 + c] = d0 - 2 * d1;
    }
}

__device__ __forceinline__ int fdct4x4_shfl(int tid, int val) {
    int c = tid & 3;
    int rev = __shfl_xor_sync(0xFFFFFFFFu, val, 3);
    int p = val + rev;
    int q = (c < 2) ? (val - rev) : (rev - val);
    int p2 = __shfl_xor_sync(0xFFFFFFFFu, p, 1);
    int q2 = __shfl_xor_sync(0xFFFFFFFFu, q, 1);
    int row = (c == 0) ? (p + p2)
            : (c == 1) ? (2 * q2 + q)
            : (c == 2) ? (p2 - p)
                       : (q - 2 * q2);
    int r = tid >> 2;
    rev = __shfl_xor_sync(0xFFFFFFFFu, row, 12);
    p = row + rev;
    q = (r < 2) ? (row - rev) : (rev - row);
    p2 = __shfl_xor_sync(0xFFFFFFFFu, p, 4);
    q2 = __shfl_xor_sync(0xFFFFFFFFu, q, 4);
    return (r == 0) ? (p + p2)
         : (r == 1) ? (2 * q2 + q)
         : (r == 2) ? (p2 - p)
                    : (q - 2 * q2);
}

__device__ __forceinline__ int idct4x4_shfl(int tid, int val) {
    int c = tid & 3;
    int p2 = __shfl_xor_sync(0xFFFFFFFFu, val, 2);
    int e = (c == 0) ? (val + p2)
          : (c == 2) ? (p2 - val)
          : (c == 1) ? ((val >> 1) - p2)
                     : (p2 + (val >> 1));
    int em = __shfl_xor_sync(0xFFFFFFFFu, e, 3);
    int row = (c == 0) ? (e + em)
            : (c == 1) ? (em + e)
            : (c == 2) ? (e - em)
                       : (em - e);
    int r = tid >> 2;
    p2 = __shfl_xor_sync(0xFFFFFFFFu, row, 8);
    e = (r == 0) ? (row + p2)
      : (r == 2) ? (p2 - row)
      : (r == 1) ? ((row >> 1) - p2)
                 : (p2 + (row >> 1));
    em = __shfl_xor_sync(0xFFFFFFFFu, e, 12);
    int res = (r == 0) ? (e + em)
            : (r == 1) ? (em + e)
            : (r == 2) ? (e - em)
                       : (em - e);
    return (res + 32) >> 6;
}

template <typename PredT>
__device__ __forceinline__ void inverse_dct4x4_add_clip(const int d[16], const PredT *pred, uint8_t *dst, int dst_stride) {
    int tmp[16];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        int d0 = d[r * 4 + 0], d1 = d[r * 4 + 1], d2 = d[r * 4 + 2], d3 = d[r * 4 + 3];
        int e0 = d0 + d2;
        int e1 = d0 - d2;
        int e2 = (d1 >> 1) - d3;
        int e3 = d1 + (d3 >> 1);
        tmp[r * 4 + 0] = e0 + e3;
        tmp[r * 4 + 1] = e1 + e2;
        tmp[r * 4 + 2] = e1 - e2;
        tmp[r * 4 + 3] = e0 - e3;
    }
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        int d0 = tmp[0 + c], d1 = tmp[4 + c], d2 = tmp[8 + c], d3 = tmp[12 + c];
        int e0 = d0 + d2;
        int e1 = d0 - d2;
        int e2 = (d1 >> 1) - d3;
        int e3 = d1 + (d3 >> 1);
        int x0 = (e0 + e3 + 32) >> 6;
        int x1 = (e1 + e2 + 32) >> 6;
        int x2 = (e1 - e2 + 32) >> 6;
        int x3 = (e0 - e3 + 32) >> 6;
        dst[0 * dst_stride + c] = (uint8_t)clampi(pred[0 * 4 + c] + x0, 0, 255);
        dst[1 * dst_stride + c] = (uint8_t)clampi(pred[1 * 4 + c] + x1, 0, 255);
        dst[2 * dst_stride + c] = (uint8_t)clampi(pred[2 * 4 + c] + x2, 0, 255);
        dst[3 * dst_stride + c] = (uint8_t)clampi(pred[3 * 4 + c] + x3, 0, 255);
    }
}

__device__ __forceinline__ void inverse_dct4x4_add_clip_u32(const int d[16], const uint8_t *pred, uint8_t *dst, int dst_stride) {
    int tmp[16];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        int d0 = d[r * 4 + 0], d1 = d[r * 4 + 1], d2 = d[r * 4 + 2], d3 = d[r * 4 + 3];
        int e0 = d0 + d2;
        int e1 = d0 - d2;
        int e2 = (d1 >> 1) - d3;
        int e3 = d1 + (d3 >> 1);
        tmp[r * 4 + 0] = e0 + e3;
        tmp[r * 4 + 1] = e1 + e2;
        tmp[r * 4 + 2] = e1 - e2;
        tmp[r * 4 + 3] = e0 - e3;
    }
    uint32_t row0 = 0, row1 = 0, row2 = 0, row3 = 0;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        int d0 = tmp[0 + c], d1 = tmp[4 + c], d2 = tmp[8 + c], d3 = tmp[12 + c];
        int e0 = d0 + d2;
        int e1 = d0 - d2;
        int e2 = (d1 >> 1) - d3;
        int e3 = d1 + (d3 >> 1);
        int sh = c * 8;
        row0 |= (uint32_t)clampi(pred[0 * 4 + c] + ((e0 + e3 + 32) >> 6), 0, 255) << sh;
        row1 |= (uint32_t)clampi(pred[1 * 4 + c] + ((e1 + e2 + 32) >> 6), 0, 255) << sh;
        row2 |= (uint32_t)clampi(pred[2 * 4 + c] + ((e1 - e2 + 32) >> 6), 0, 255) << sh;
        row3 |= (uint32_t)clampi(pred[3 * 4 + c] + ((e0 - e3 + 32) >> 6), 0, 255) << sh;
    }
    *(uint32_t *)&dst[0 * dst_stride] = row0;
    *(uint32_t *)&dst[1 * dst_stride] = row1;
    *(uint32_t *)&dst[2 * dst_stride] = row2;
    *(uint32_t *)&dst[3 * dst_stride] = row3;
}

__device__ void hadamard4x4_fwd(const int in[16], int out[16]) {
    int tmp[16];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        int a = in[r * 4 + 0], b = in[r * 4 + 1], c = in[r * 4 + 2], d = in[r * 4 + 3];
        int s0 = a + d, s1 = b + c, d0 = a - d, d1 = b - c;
        tmp[r * 4 + 0] = s0 + s1;
        tmp[r * 4 + 1] = d0 + d1;
        tmp[r * 4 + 2] = s0 - s1;
        tmp[r * 4 + 3] = d0 - d1;
    }
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        int a = tmp[0 + c], b = tmp[4 + c], c2 = tmp[8 + c], d = tmp[12 + c];
        int s0 = a + d, s1 = b + c2, d0 = a - d, d1 = b - c2;
        out[0 + c]  = (s0 + s1) >> 1;
        out[4 + c]  = (d0 + d1) >> 1;
        out[8 + c]  = (s0 - s1) >> 1;
        out[12 + c] = (d0 - d1) >> 1;
    }
}

__device__ void hadamard4x4_inv(const int in[16], int out[16]) {
    int tmp[16];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        int a = in[r * 4 + 0], b = in[r * 4 + 1], c = in[r * 4 + 2], d = in[r * 4 + 3];
        int s0 = a + c, s1 = b + d, d0 = a - c, d1 = b - d;
        tmp[r * 4 + 0] = s0 + s1;
        tmp[r * 4 + 1] = d0 + d1;
        tmp[r * 4 + 2] = d0 - d1;
        tmp[r * 4 + 3] = s0 - s1;
    }
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        int a = tmp[0 + c], b = tmp[4 + c], c2 = tmp[8 + c], d = tmp[12 + c];
        int s0 = a + c2, s1 = b + d, d0 = a - c2, d1 = b - d;
        out[0 + c]  = s0 + s1;
        out[4 + c]  = d0 + d1;
        out[8 + c]  = d0 - d1;
        out[12 + c] = s0 - s1;
    }
}

__device__ __forceinline__ void split_chroma_mv(int mv, int *ip, int *fp) {
    int q = floor_div8(mv);
    *ip = q;
    *fp = mv - q * 8;
}

__device__ __forceinline__ int mv_bits(int q) {
    int v = 2 * (q < 0 ? -q : q) + 1;
    return 2 * (31 - __clz(v)) + 1;
}

template <typename T>
__device__ __forceinline__ int satd4x4(const T *x) {
    int t[16];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        int a = (int)x[r * 4 + 0], b = (int)x[r * 4 + 1], c = (int)x[r * 4 + 2], d = (int)x[r * 4 + 3];
        int s0 = a + d, s1 = b + c, d0 = a - d, d1 = b - c;
        t[r * 4 + 0] = s0 + s1;
        t[r * 4 + 1] = d0 + d1;
        t[r * 4 + 2] = s0 - s1;
        t[r * 4 + 3] = d0 - d1;
    }
    int sum = 0;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        int a = t[0 + c], b = t[4 + c], c2 = t[8 + c], d = t[12 + c];
        int s0 = a + d, s1 = b + c2, d0 = a - d, d1 = b - c2;
        sum += iabs(s0 + s1) + iabs(d0 + d1) + iabs(s0 - s1) + iabs(d0 - d1);
    }
    return (sum + 1) >> 1;
}

__device__ __forceinline__ int me_qpel_pix(
    const uint8_t *gp, const uint8_t *hp_b, const uint8_t *hp_h, const uint8_t *hp_j,
    int T, int x, int y, int ox, int oy, int fx, int fy
) {
    int tx = x + ox + 1;
    int ty = y + oy + 1;
    int tix = ty * T + tx;
    int g0 = (int)gp[ty * ME_SREF_W + tx];
    int b0 = (int)hp_b[tix];
    int h0 = (int)hp_h[tix];
    int j0 = (int)hp_j[tix];
    if (fy == 0) {
        if (fx == 0) return g0;
        if (fx == 1) return (g0 + b0 + 1) >> 1;
        if (fx == 2) return b0;
        return ((int)gp[ty * ME_SREF_W + tx + 1] + b0 + 1) >> 1;
    }
    if (fx == 0) {
        if (fy == 1) return (g0 + h0 + 1) >> 1;
        if (fy == 2) return h0;
        return ((int)gp[(ty + 1) * ME_SREF_W + tx] + h0 + 1) >> 1;
    }
    if (fx == 2) {
        if (fy == 2) return j0;
        if (fy == 1) return (b0 + j0 + 1) >> 1;
        return ((int)hp_b[tix + T] + j0 + 1) >> 1;
    }
    if (fy == 2) {
        if (fx == 1) return (h0 + j0 + 1) >> 1;
        return ((int)hp_h[tix + 1] + j0 + 1) >> 1;
    }
    int bb = (fy == 3) ? (int)hp_b[tix + T] : b0;
    int hh = (fx == 3) ? (int)hp_h[tix + 1] : h0;
    return (bb + hh + 1) >> 1;
}

/* ── Encoder Kernel 1: Motion Estimation + Half-Pel + P-Intra Selection ── */
__device__ __forceinline__ int me_median3(int a, int b, int c) {
    int mn = a < b ? a : b;
    int mx = a > b ? a : b;
    return c < mn ? mn : (c > mx ? mx : c);
}

__device__ __forceinline__ int me_mv_cost(
    int qpx, int qpy, int pmvx_q, int pmvy_q, int lam, int zero_bias, int prev_valid
) {
    int bx = mv_bits(qpx);
    int by = mv_bits(qpy);
    if (prev_valid) {
        int bxp = mv_bits(qpx - pmvx_q);
        int byp = mv_bits(qpy - pmvy_q);
        bx = (bxp < bx + 1) ? bxp : (bx + 1);
        by = (byp < by + 1) ? byp : (by + 1);
    }
    int cost = lam * (bx + by);
    if (qpx == 0 && qpy == 0) cost -= zero_bias;
    else if (prev_valid && qpx == pmvx_q && qpy == pmvy_q) cost -= lam;
    return cost;
}

__device__ __forceinline__ int me_split_mv0_cost(
    int qpx, int qpy, int pmvx_q, int pmvy_q, int lam, int prev_valid
) {
    int bx = mv_bits(qpx);
    int by = mv_bits(qpy);
    if (prev_valid) {
        int bxp = mv_bits(qpx - pmvx_q);
        int byp = mv_bits(qpy - pmvy_q);
        bx = (bxp < bx + 1) ? bxp : (bx + 1);
        by = (byp < by + 1) ? byp : (by + 1);
    }
    return lam * (bx + by);
}

__device__ __forceinline__ int me_split_mv1_cost(
    int qpx, int qpy, int mv0x, int mv0y, int pmvx_q, int pmvy_q, int lam, int prev_valid
) {
    int bx = mv_bits(qpx - mv0x), by = mv_bits(qpy - mv0y);
    int bx0 = mv_bits(qpx) + 2, by0 = mv_bits(qpy) + 2;
    if (bx0 < bx) bx = bx0;
    if (by0 < by) by = by0;
    if (prev_valid) {
        int bxp = mv_bits(qpx - pmvx_q) + 1;
        int byp = mv_bits(qpy - pmvy_q) + 1;
        if (bxp < bx) bx = bxp;
        if (byp < by) by = byp;
    }
    return lam * (bx + by);
}

__device__ __forceinline__ int me_qpel_sref54(const uint8_t *s_ref, int rx, int ry, int fx, int fy) {
    if (fx == 0 && fy == 0) return (int)s_ref[ry * ME_SREF_W + rx];
    int b = clampi((h6_shared(s_ref, rx, ry + (fy == 3 ? 1 : 0)) + 16) >> 5, 0, 255);
    int vx = rx + (fx == 3 ? 1 : 0);
    int v = (int)s_ref[(ry - 2) * ME_SREF_W + vx] - 5 * (int)s_ref[(ry - 1) * ME_SREF_W + vx]
          + 20 * (int)s_ref[ry * ME_SREF_W + vx] + 20 * (int)s_ref[(ry + 1) * ME_SREF_W + vx]
          - 5 * (int)s_ref[(ry + 2) * ME_SREF_W + vx] + (int)s_ref[(ry + 3) * ME_SREF_W + vx];
    int h = clampi((v + 16) >> 5, 0, 255);
    if (fy == 0) {
        int ip = (fx == 1) ? (int)s_ref[ry * ME_SREF_W + rx] : (int)s_ref[ry * ME_SREF_W + rx + 1];
        return (fx == 2) ? b : ((ip + b + 1) >> 1);
    }
    if (fx == 0) {
        int ip = (fy == 1) ? (int)s_ref[ry * ME_SREF_W + rx] : (int)s_ref[(ry + 1) * ME_SREF_W + rx];
        return (fy == 2) ? h : ((ip + h + 1) >> 1);
    }
    if (fx == 2 || fy == 2) {
        int j = h6_shared(s_ref, rx, ry - 2) - 5 * h6_shared(s_ref, rx, ry - 1)
              + 20 * h6_shared(s_ref, rx, ry) + 20 * h6_shared(s_ref, rx, ry + 1)
              - 5 * h6_shared(s_ref, rx, ry + 2) + h6_shared(s_ref, rx, ry + 3);
        int jv = clampi((j + 512) >> 10, 0, 255);
        return (fx == 2 && fy == 2) ? jv : (((fx == 2 ? b : h) + jv + 1) >> 1);
    }
    return (b + h + 1) >> 1;
}

extern "C" __global__ void k_pframe_me(
    const uint8_t * __restrict__ src_y,
    const uint8_t * __restrict__ ref_y,
    Cu264EncMbMeta * __restrict__ meta,
    const Cu264EncMbMeta * __restrict__ prev_meta,
    uint32_t * __restrict__ scalar_out, // [1]=frame_sad, [2]=intra_cnt
    int w, int h, int mb_w, int mb_h,
    int me_flags, int qp, int prev_valid
) {
    int mb_idx = blockIdx.x;
    if (mb_idx >= mb_w * mb_h) return;
    int mb_x = mb_idx % mb_w;
    int mb_y = mb_idx / mb_w;
    int base_x = mb_x * 16;
    int base_y = mb_y * 16;

    int enable_halfpel = (me_flags & 1);
    int enable_p_intra = (me_flags >> 1) & 1;
    int enable_split   = (me_flags >> 2) & 1;
    int qpel_mode      = (me_flags >> 3) & 3;
    int coarse_sub     = (me_flags >> 5) & 1;
    int fine_mode      = (me_flags >> 6) & 3;
    int fast_win       = (me_flags >> 8) & 1;
    int slow_rdo       = (me_flags >> 9) & 1;

    // 54x54 window (padded to stride ME_SREF_W=56 for 4-byte SIMD SAD) covers [-16,+15] + qpel/6-tap halo
    __shared__ union { uint8_t u8[54 * ME_SREF_W]; uint32_t u32[54 * ME_SREF_W4]; } s_ref_u;
    __shared__ union { uint8_t u8[16 * 16]; uint32_t u32[64]; } s_src_u;
#define s_ref (s_ref_u.u8)
#define s_src (s_src_u.u8)
    __shared__ int16_t s_h6[23 * 18];
    __shared__ uint8_t s_hp_b[18 * 18];
    __shared__ uint8_t s_hp_h[18 * 18];
    __shared__ uint8_t s_hp_j[18 * 18];
    __shared__ int s_cands[64], s_cand_dx[64], s_cand_dy[64];
    __shared__ int s_sub_t[64], s_sub_b[64], s_sub_l[64], s_sub_r[64];
    __shared__ int s_sub_dx[4], s_sub_dy[4];
    __shared__ int s_best_dx, s_best_dy, s_final_sad, s_int16_cost;
    __shared__ int s_pmvx_q, s_pmvy_q, s_win_x, s_win_y;
    __shared__ int s_part_mode, s_mv0x, s_mv0y, s_mv1x, s_mv1y, s_split_cost[2];
    __shared__ int s_satd16, s_inter_satd, s_split_cand;

    int tid = threadIdx.x; // 0..63
    int lam = (int)(0.6f * exp2f((float)(qp - 12) / 6.0f) + 0.5f);
    if (lam < 1) lam = 1;
    int zero_bias = lam * 2;

    if (tid == 0) {
        int px = 0, py = 0;
        if (prev_valid) {
            int col_x = prev_meta[mb_idx].is_intra ? 0 : (int)prev_meta[mb_idx].mvx;
            int col_y = prev_meta[mb_idx].is_intra ? 0 : (int)prev_meta[mb_idx].mvy;
            int avail_a = (mb_x > 0);
            int avail_b = (mb_y > 0);
            int avail_c_sp = (mb_y > 0 && mb_x + 1 < mb_w);
            int avail_d_sp = (mb_y > 0 && mb_x > 0);
            int idx_c = avail_c_sp ? (mb_idx - mb_w + 1) : (avail_d_sp ? (mb_idx - mb_w - 1) : -1);
            int avail_c = (avail_c_sp || avail_d_sp);
            int ref_a = (avail_a && !prev_meta[mb_idx - 1].is_intra);
            int ref_b = (avail_b && !prev_meta[mb_idx - mb_w].is_intra);
            int ref_c = (avail_c && !prev_meta[idx_c].is_intra);
            int ax = ref_a ? (int)prev_meta[mb_idx - 1].mvx : 0;
            int ay = ref_a ? (int)prev_meta[mb_idx - 1].mvy : 0;
            int bx = ref_b ? (int)prev_meta[mb_idx - mb_w].mvx : 0;
            int by = ref_b ? (int)prev_meta[mb_idx - mb_w].mvy : 0;
            int cx = ref_c ? (int)prev_meta[idx_c].mvx : 0;
            int cy = ref_c ? (int)prev_meta[idx_c].mvy : 0;
            int rcnt = ref_a + ref_b + ref_c;
            if (avail_a && !avail_b && !avail_c) {
                px = ax; py = ay;
            } else if (!avail_a && !avail_b && !avail_c) {
                px = col_x; py = col_y;
            } else if (rcnt == 1) {
                px = ref_a ? ax : (ref_b ? bx : cx);
                py = ref_a ? ay : (ref_b ? by : cy);
            } else if (rcnt > 1) {
                px = me_median3(ax, bx, cx);
                py = me_median3(ay, by, cy);
            } else {
                px = col_x; py = col_y;
            }
        }
        s_pmvx_q = px;
        s_pmvy_q = py;
        s_win_x = 0;
        s_win_y = 0;
    }

    if (fast_win) {
        for (unsigned idx = (unsigned)tid; idx < 47u * 47u; idx += 64u) {
            int ry = (int)(idx / 47u);
            int rx = (int)(idx - (unsigned)ry * 47u);
            int gy = clampi(base_y - 16 + ry, 0, h - 1);
            int gx = clampi(base_x - 16 + rx, 0, w - 1);
            s_ref[(ry + 3) * ME_SREF_W + (rx + 3)] = ref_y[gy * w + gx];
        }
    } else {
        for (unsigned idx = (unsigned)tid; idx < 54u * 54u; idx += 64u) {
            int ry = (int)(idx / 54u);
            int rx = (int)(idx - (unsigned)ry * 54u);
            int gy = clampi(base_y - 19 + ry, 0, h - 1);
            int gx = clampi(base_x - 19 + rx, 0, w - 1);
            s_ref[ry * ME_SREF_W + rx] = ref_y[gy * w + gx];
        }
    }
    int src_sum_loc = 0;
    {
        int sy = tid >> 2;
        int sx4 = (tid & 3) * 4;
        uint32_t sv4 = *(const uint32_t *)&src_y[(base_y + sy) * w + (base_x + sx4)];
        s_src_u.u32[tid] = sv4;
        if (enable_p_intra) src_sum_loc = (int)sad4_acc(sv4, 0u, 0u);
    }
    __syncthreads();

    int pmvx_q = s_pmvx_q;
    int pmvy_q = s_pmvy_q;
    int pmv_dx = clampi((pmvx_q + (pmvx_q >= 0 ? 2 : -2)) / 4, -44, 44);
    int pmv_dy = clampi((pmvy_q + (pmvy_q >= 0 ? 2 : -2)) / 4, -44, 44);

    // Parallel sum of s_src for Intra DC estimate
    int mb_mean = 128;
    if (enable_p_intra) {
        s_cands[tid] = src_sum_loc;
        __syncthreads();
        for (int off = 32; off > 0; off >>= 1) {
            if (tid < off) s_cands[tid] += s_cands[tid + off];
            __syncthreads();
        }
        mb_mean = (s_cands[0] + 128) >> 8;
    }

    // Zero MV (0,0) SAD + 16x8 / 8x16 partition sums
    int psum = 0;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int p = tid * 4 + k;
        int py = p >> 4;
        int px = p & 15;
        psum += iabs((int)s_src[p] - (int)s_ref[(19 + py) * ME_SREF_W + (19 + px)]);
    }
    {
        int v0 = psum;
        int v1 = ((tid & 2) == 0) ? psum : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v0 += __shfl_down_sync(0xFFFFFFFFu, v0, off);
            v1 += __shfl_down_sync(0xFFFFFFFFu, v1, off);
        }
        if ((tid & 31) == 0) {
            s_cand_dx[tid >> 5] = v0;
            s_cand_dy[tid >> 5] = v1;
        }
        __syncthreads();
    }
    int sad0_t = s_cand_dx[0];
    int sad0_b = s_cand_dx[1];
    int sad0_l = s_cand_dy[0] + s_cand_dy[1];
    int sad0 = sad0_t + sad0_b;
    int sad0_r = sad0 - sad0_l;
    int mc0 = me_mv_cost(0, 0, pmvx_q, pmvy_q, lam, zero_bias, prev_valid);
    int smc0 = enable_split ? me_split_mv0_cost(0, 0, pmvx_q, pmvy_q, lam, prev_valid) : 0;
    int cost0 = sad0 + mc0;

    if (sad0 == 0 && mc0 <= 0) {
        if (tid == 0) {
            meta[mb_idx].is_intra = 0;
            meta[mb_idx].mvx = 0;
            meta[mb_idx].mvy = 0;
            meta[mb_idx].mv1x = 0;
            meta[mb_idx].mv1y = 0;
            meta[mb_idx].mb_mode = 0;
            meta[mb_idx].chroma_mode = 0;
            meta[mb_idx].luma_nz_mask = 0;
        }
        return;
    }

    // Coarse stride-4 7x7 search on [-12, +12] + 15 extra slots
    {
        int dx = 0, dy = 0, run_cand = 1;
        if (tid < 49) {
            int iy = tid / 7;
            int ix = tid - iy * 7;
            dx = (ix - 3) * 4;
            dy = (iy - 3) * 4;
        } else {
            int slot = tid - 49; // 0..14
            if (slot == 0) { dx = 2; dy = 0; }
            else if (slot == 1) { dx = -2; dy = 0; }
            else if (slot == 2) { dx = 0; dy = 2; }
            else if (slot == 3) { dx = 0; dy = -2; }
            else if (!prev_valid) {
                run_cand = 0;
            } else {
                int tidx = mb_idx;
                if (slot == 4 || (slot >= 9 && slot <= 12)) {
                    dx = pmv_dx + ((slot == 9) ? 2 : ((slot == 10) ? -2 : 0));
                    dy = pmv_dy + ((slot == 11) ? 2 : ((slot == 12) ? -2 : 0));
                } else {
                    if (slot == 6 && mb_x > 0) tidx = mb_idx - 1;
                    else if (slot == 7 && mb_y > 0) tidx = mb_idx - mb_w;
                    else if (slot == 8 && mb_y > 0 && mb_x + 1 < mb_w) tidx = mb_idx - mb_w + 1;
                    else if (slot == 13 && mb_x + 1 < mb_w) tidx = mb_idx + 1;
                    else if (slot == 14 && mb_y + 1 < mb_h) tidx = mb_idx + mb_w;
                    int mx = prev_meta[tidx].is_intra ? 0 : (int)prev_meta[tidx].mvx;
                    int my = prev_meta[tidx].is_intra ? 0 : (int)prev_meta[tidx].mvy;
                    dx = (mx + (mx >= 0 ? 2 : -2)) / 4;
                    dy = (my + (my >= 0 ? 2 : -2)) / 4;
                }
                dx = clampi(dx, -44, 44);
                dy = clampi(dy, -44, 44);
            }
        }

        int cost = 0x7fffffff;
        int ct = 0x7fffffff, cb = 0x7fffffff, cl = 0x7fffffff, cr = 0x7fffffff;
        if (run_cand) {
            if (dx == 0 && dy == 0) {
                cost = cost0;
                if (enable_split) {
                    ct = sad0_t + smc0; cb = sad0_b + smc0;
                    cl = sad0_l + smc0; cr = sad0_r + smc0;
                }
            } else if (enable_split) {
                int sq0 = 0, sq1 = 0, sq2 = 0, sq3 = 0;
                int did = 0;
                if (dx >= -16 && dx <= 15 && dy >= -16 && dy <= 15) {
                    int rx0 = 19 + dx;
                    int ry0 = 19 + dy;
                    int sh_bits = (rx0 & 3) * 8;
                    const uint32_t *rp_base = &s_ref_u.u32[ry0 * ME_SREF_W4 + (rx0 >> 2)];
                    unsigned q0 = 0, q1 = 0, q2 = 0, q3 = 0;
                    if (coarse_sub) {
                        #pragma unroll
                        for (int y = 0; y < 8; y += 2) {
                            sad_row16_split_u32(&s_src_u.u32[y * 4], &rp_base[y * ME_SREF_W4], sh_bits, &q0, &q1);
                        }
                        #pragma unroll
                        for (int y = 8; y < 16; y += 2) {
                            sad_row16_split_u32(&s_src_u.u32[y * 4], &rp_base[y * ME_SREF_W4], sh_bits, &q2, &q3);
                        }
                        q0 <<= 1; q1 <<= 1; q2 <<= 1; q3 <<= 1;
                    } else {
                        #pragma unroll
                        for (int y = 0; y < 8; y++) {
                            sad_row16_split_u32(&s_src_u.u32[y * 4], &rp_base[y * ME_SREF_W4], sh_bits, &q0, &q1);
                        }
                        #pragma unroll
                        for (int y = 8; y < 16; y++) {
                            sad_row16_split_u32(&s_src_u.u32[y * 4], &rp_base[y * ME_SREF_W4], sh_bits, &q2, &q3);
                        }
                    }
                    sq0 = (int)q0; sq1 = (int)q1; sq2 = (int)q2; sq3 = (int)q3;
                    did = 1;
                } else if (tid == 53 || tid == 54) {
                    for (int y = 0; y < 16; y++) {
                        int gy = clampi(base_y + dy + y, 0, h - 1);
                        const uint8_t *rp = &ref_y[gy * w];
                        const uint8_t *sp = &s_src[y * 16];
                        int hl = 0, hr = 0;
                        #pragma unroll
                        for (int x = 0; x < 8; x++) hl += iabs((int)sp[x] - (int)rp[clampi(base_x + dx + x, 0, w - 1)]);
                        #pragma unroll
                        for (int x = 8; x < 16; x++) hr += iabs((int)sp[x] - (int)rp[clampi(base_x + dx + x, 0, w - 1)]);
                        if (y < 8) { sq0 += hl; sq1 += hr; }
                        else { sq2 += hl; sq3 += hr; }
                    }
                    did = 1;
                }
                if (did) {
                    int mvc = me_mv_cost(dx * 4, dy * 4, pmvx_q, pmvy_q, lam, zero_bias, prev_valid);
                    int smvc = me_split_mv0_cost(dx * 4, dy * 4, pmvx_q, pmvy_q, lam, prev_valid);
                    cost = (sq0 + sq1 + sq2 + sq3) + mvc;
                    ct = (sq0 + sq1) + smvc; cb = (sq2 + sq3) + smvc;
                    cl = (sq0 + sq2) + smvc; cr = (sq1 + sq3) + smvc;
                }
            } else {
                int sad = 0, did = 0;
                if (dx >= -16 && dx <= 15 && dy >= -16 && dy <= 15) {
                    int rx0 = 19 + dx;
                    int ry0 = 19 + dy;
                    int sh_bits = (rx0 & 3) * 8;
                    const uint32_t *rp_base = &s_ref_u.u32[ry0 * ME_SREF_W4 + (rx0 >> 2)];
                    unsigned usad = 0;
                    if (coarse_sub) {
                        #pragma unroll
                        for (int y = 0; y < 16; y += 2) {
                            usad = sad_row16_u32(&s_src_u.u32[y * 4], &rp_base[y * ME_SREF_W4], sh_bits, usad);
                        }
                        usad <<= 1;
                    } else {
                        #pragma unroll
                        for (int y = 0; y < 16; y++) {
                            usad = sad_row16_u32(&s_src_u.u32[y * 4], &rp_base[y * ME_SREF_W4], sh_bits, usad);
                        }
                    }
                    sad = (int)usad;
                    did = 1;
                } else if (tid == 53 || tid == 54) {
                    for (int y = 0; y < 16; y += (coarse_sub ? 2 : 1)) {
                        int gy = clampi(base_y + dy + y, 0, h - 1);
                        const uint8_t *rp = &ref_y[gy * w];
                        const uint8_t *sp = &s_src[y * 16];
                        #pragma unroll
                        for (int x = 0; x < 16; x++) sad += iabs((int)sp[x] - (int)rp[clampi(base_x + dx + x, 0, w - 1)]);
                    }
                    if (coarse_sub) sad <<= 1;
                    did = 1;
                }
                if (did) {
                    cost = sad + me_mv_cost(dx * 4, dy * 4, pmvx_q, pmvy_q, lam, zero_bias, prev_valid);
                }
            }
        }
        s_cands[tid] = cost;
        if (enable_split) {
            s_sub_t[tid] = ct; s_sub_b[tid] = cb;
            s_sub_l[tid] = cl; s_sub_r[tid] = cr;
        }
        s_cand_dx[tid] = dx;
        s_cand_dy[tid] = dy;
    }
    __syncthreads();

    if (tid == 0) {
        int best = cost0, cdx = 0, cdy = 0;
        if (enable_split) {
            int bt = sad0_t + smc0, cdx_t = 0, cdy_t = 0;
            int bb = sad0_b + smc0, cdx_b = 0, cdy_b = 0;
            int bl = sad0_l + smc0, cdx_l = 0, cdy_l = 0;
            int br = sad0_r + smc0, cdx_r = 0, cdy_r = 0;
            for (int i = 0; i < 64; i++) {
                int dx = s_cand_dx[i], dy = s_cand_dy[i];
                if (s_cands[i] < best) { best = s_cands[i]; cdx = dx; cdy = dy; }
                if (s_sub_t[i] < bt) { bt = s_sub_t[i]; cdx_t = dx; cdy_t = dy; }
                if (s_sub_b[i] < bb) { bb = s_sub_b[i]; cdx_b = dx; cdy_b = dy; }
                if (s_sub_l[i] < bl) { bl = s_sub_l[i]; cdx_l = dx; cdy_l = dy; }
                if (s_sub_r[i] < br) { br = s_sub_r[i]; cdx_r = dx; cdy_r = dy; }
            }
            int wx_n = 0, wy_n = 0;
            if (cdx < -16 || cdx > 15 || cdy < -16 || cdy > 15) {
                wx_n = clampi(cdx, -29, 29);
                wy_n = clampi(cdy, -29, 29);
            }
            s_win_x = wx_n;
            s_win_y = wy_n;
            s_sub_dx[0] = clampi(cdx_t, wx_n - 16, wx_n + 15); s_sub_dy[0] = clampi(cdy_t, wy_n - 16, wy_n + 15);
            s_sub_dx[1] = clampi(cdx_b, wx_n - 16, wx_n + 15); s_sub_dy[1] = clampi(cdy_b, wy_n - 16, wy_n + 15);
            s_sub_dx[2] = clampi(cdx_l, wx_n - 16, wx_n + 15); s_sub_dy[2] = clampi(cdy_l, wy_n - 16, wy_n + 15);
            s_sub_dx[3] = clampi(cdx_r, wx_n - 16, wx_n + 15); s_sub_dy[3] = clampi(cdy_r, wy_n - 16, wy_n + 15);
            int c16x8 = ((cdx_t != cdx_b || cdy_t != cdy_b) && (bt + bb + lam * 4 < best + 32));
            int c8x16 = ((cdx_l != cdx_r || cdy_l != cdy_r) && (bl + br + lam * 4 < best + 32));
            s_split_cand = (c16x8 || c8x16) ? 1 : 0;
        } else {
            for (int i = 0; i < 64; i++) {
                if (s_cands[i] < best) { best = s_cands[i]; cdx = s_cand_dx[i]; cdy = s_cand_dy[i]; }
            }
            int wx_n = 0, wy_n = 0;
            if (cdx < -16 || cdx > 15 || cdy < -16 || cdy > 15) {
                wx_n = clampi(cdx, -29, 29);
                wy_n = clampi(cdy, -29, 29);
            }
            s_win_x = wx_n;
            s_win_y = wy_n;
            s_split_cand = 0;
        }
        s_best_dx = cdx;
        s_best_dy = cdy;
        s_final_sad = best;
    }
    __syncthreads();

    int cdx = s_best_dx;
    int cdy = s_best_dy;
    int wx = s_win_x;
    int wy = s_win_y;
    if (wx != 0 || wy != 0) {
        if (fast_win) {
            for (unsigned idx = (unsigned)tid; idx < 47u * 47u; idx += 64u) {
                int ry = (int)(idx / 47u);
                int rx = (int)(idx - (unsigned)ry * 47u);
                int gy = clampi(base_y + wy - 16 + ry, 0, h - 1);
                int gx = clampi(base_x + wx - 16 + rx, 0, w - 1);
                s_ref[(ry + 3) * ME_SREF_W + (rx + 3)] = ref_y[gy * w + gx];
            }
        } else {
            for (unsigned idx = (unsigned)tid; idx < 54u * 54u; idx += 64u) {
                int ry = (int)(idx / 54u);
                int rx = (int)(idx - (unsigned)ry * 54u);
                int gy = clampi(base_y + wy - 19 + ry, 0, h - 1);
                int gx = clampi(base_x + wx - 19 + rx, 0, w - 1);
                s_ref[ry * ME_SREF_W + rx] = ref_y[gy * w + gx];
            }
        }
        __syncthreads();
    }

    // Fine stride-1 search: 7x7 (49) or 5x5 (25 in 1 warp)
    int fine_cnt = (fine_mode < 2) ? 25 : 49;
    if (tid < fine_cnt) {
        int side = (fine_mode < 2) ? 5 : 7;
        int rad  = (fine_mode < 2) ? 2 : 3;
        int iy = tid / side;
        int ix = tid - iy * side;
        int dx = clampi(cdx + (ix - rad), wx - 16, wx + 15);
        int dy = clampi(cdy + (iy - rad), wy - 16, wy + 15);
        int cost;
        if (dx == 0 && dy == 0) {
            cost = cost0;
        } else {
            int rx0 = 19 + (dx - wx);
            int ry0 = 19 + (dy - wy);
            int sh_bits = (rx0 & 3) * 8;
            const uint32_t *rp_base = &s_ref_u.u32[ry0 * ME_SREF_W4 + (rx0 >> 2)];
            unsigned usad = 0;
            if (fine_mode == 0) {
                #pragma unroll
                for (int y = 0; y < 16; y += 2) {
                    usad = sad_row16_u32(&s_src_u.u32[y * 4], &rp_base[y * ME_SREF_W4], sh_bits, usad);
                }
                usad <<= 1;
            } else {
                #pragma unroll
                for (int y = 0; y < 16; y++) {
                    usad = sad_row16_u32(&s_src_u.u32[y * 4], &rp_base[y * ME_SREF_W4], sh_bits, usad);
                }
            }
            cost = (int)usad + me_mv_cost(dx * 4, dy * 4, pmvx_q, pmvy_q, lam, zero_bias, prev_valid);
        }
        s_cands[tid] = cost;
        s_cand_dx[tid] = dx;
        s_cand_dy[tid] = dy;
    } else {
        s_cands[tid] = 0x7fffffff;
    }
    __syncthreads();

    if (tid == 0) {
        int f_sad = s_final_sad;
        int f_dx = cdx, f_dy = cdy;
        for (int i = 0; i < fine_cnt; i++) {
            if (s_cands[i] < f_sad) {
                f_sad = s_cands[i];
                f_dx = s_cand_dx[i];
                f_dy = s_cand_dy[i];
            }
        }
        s_best_dx = f_dx;
        s_best_dy = f_dy;
        s_final_sad = f_sad;
        s_int16_cost = f_sad;
    }
    __syncthreads();

    int qpx = s_best_dx * 4;
    int qpy = s_best_dy * 4;
    int int_dx = s_best_dx;
    int int_dy = s_best_dy;

    // 4. Optional 6-tap Half-Pel + Quarter-Pel refinement for 16x16
    int lane = tid & 31;
    int wid = tid >> 5;
    int need_satd16 = (enable_split || enable_p_intra);
    int mv16_cost = me_mv_cost(qpx, qpy, pmvx_q, pmvy_q, lam, zero_bias, prev_valid);
    int int_sad_raw = s_final_sad - mv16_cost;
    if (int_sad_raw > 0 && (enable_halfpel || need_satd16)) {
    const int T = 18;
    int rx0 = 19 + (int_dx - wx);
    int ry0 = 19 + (int_dy - wy);
    if (enable_halfpel) {
        for (int idx = tid; idx < 23 * T; idx += 64) {
            int row = idx / T;
            int ix = idx - row * T;
            s_h6[idx] = (int16_t)h6_shared(s_ref, (rx0 - 1) + ix, (ry0 - 3) + row);
        }
        __syncthreads();

        for (int idx = tid; idx < T * T; idx += 64) {
            int iy = idx / T;
            int ix = idx - iy * T;
            int rx = (rx0 - 1) + ix;
            int ry = (ry0 - 1) + iy;
            s_hp_b[idx] = (uint8_t)clampi(((int)s_h6[(iy + 2) * T + ix] + 16) >> 5, 0, 255);
            int hv = (int)s_ref[(ry - 2) * ME_SREF_W + rx] - 5 * (int)s_ref[(ry - 1) * ME_SREF_W + rx]
                   + 20 * (int)s_ref[ry * ME_SREF_W + rx] + 20 * (int)s_ref[(ry + 1) * ME_SREF_W + rx]
                   - 5 * (int)s_ref[(ry + 2) * ME_SREF_W + rx] + (int)s_ref[(ry + 3) * ME_SREF_W + rx];
            s_hp_h[idx] = (uint8_t)clampi((hv + 16) >> 5, 0, 255);
            int jv = (int)s_h6[iy * T + ix] - 5 * (int)s_h6[(iy + 1) * T + ix]
                   + 20 * (int)s_h6[(iy + 2) * T + ix] + 20 * (int)s_h6[(iy + 3) * T + ix]
                   - 5 * (int)s_h6[(iy + 4) * T + ix] + (int)s_h6[(iy + 5) * T + ix];
            s_hp_j[idx] = (uint8_t)clampi((jv + 512) >> 10, 0, 255);
        }
        __syncthreads();

        int acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int p = tid * 4 + k;
            int y = p >> 4;
            int x = p & 15;
            int sv = (int)s_src[p];
            int idx00 = y * T + x;
            int idx10 = idx00 + 1;
            int idx01 = idx00 + T;
            int idx11 = idx01 + 1;
            acc[0] += iabs(sv - (int)s_hp_j[idx00]);
            acc[1] += iabs(sv - (int)s_hp_h[idx10]);
            acc[2] += iabs(sv - (int)s_hp_j[idx10]);
            acc[3] += iabs(sv - (int)s_hp_b[idx01]);
            acc[4] += iabs(sv - (int)s_hp_b[idx11]);
            acc[5] += iabs(sv - (int)s_hp_j[idx01]);
            acc[6] += iabs(sv - (int)s_hp_h[idx11]);
            acc[7] += iabs(sv - (int)s_hp_j[idx11]);
        }

        #pragma unroll
        for (int c = 0; c < 8; c++) {
            int v = acc[c];
            v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
            if (lane == 0) s_cands[wid * 8 + c] = v;
        }
        __syncthreads();

        if (tid == 0) {
            static const int8_t hx_tbl[8] = { -2,  0,  2, -2,  2, -2,  0,  2 };
            static const int8_t hy_tbl[8] = { -2, -2, -2,  0,  0,  2,  2,  2 };
            int best_s = s_final_sad;
            int bqx = qpx, bqy = qpy;
            for (int c = 0; c < 8; c++) {
                int cand_qpx = qpx + (int)hx_tbl[c];
                int cand_qpy = qpy + (int)hy_tbl[c];
                int rqx = cand_qpx - wx * 4;
                int rqy = cand_qpy - wy * 4;
                if (rqx >= -64 && rqx <= 60 && rqy >= -64 && rqy <= 60) {
                    int sad = s_cands[c] + s_cands[8 + c]
                            + me_mv_cost(cand_qpx, cand_qpy, pmvx_q, pmvy_q, lam, zero_bias, prev_valid);
                    if (sad < best_s) {
                        best_s = sad; bqx = cand_qpx; bqy = cand_qpy;
                    }
                }
            }
            s_best_dx = bqx; s_best_dy = bqy; s_final_sad = best_s;
        }
        __syncthreads();
        qpx = s_best_dx; qpy = s_best_dy;

        // 4b. Quarter-pel refinement for 16x16
        if (qpel_mode > 0) {
            const uint8_t *gp = &s_ref[(ry0 - 1) * ME_SREF_W + (rx0 - 1)];
            int rel_x = qpx - int_dx * 4;
            int rel_y = qpy - int_dy * 4;
            int qacc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            static const int8_t qx_tbl[8] = { -1,  1,  0,  0, -1,  1, -1,  1 };
            static const int8_t qy_tbl[8] = {  0,  0, -1,  1, -1, -1,  1,  1 };
            int qcnt = (qpel_mode == 2) ? 8 : 4;
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int cx = rel_x + (int)qx_tbl[c];
                int cy = rel_y + (int)qy_tbl[c];
                int ox = cx >> 2, fx = cx & 3;
                int oy = cy >> 2, fy = cy & 3;
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    int p = tid * 4 + k;
                    int qv = me_qpel_pix(gp, s_hp_b, s_hp_h, s_hp_j, T, p & 15, p >> 4, ox, oy, fx, fy);
                    qacc[c] += iabs((int)s_src[p] - qv);
                }
            }
            if (qpel_mode == 2) {
                #pragma unroll
                for (int c = 4; c < 8; c++) {
                    int cx = rel_x + (int)qx_tbl[c];
                    int cy = rel_y + (int)qy_tbl[c];
                    int ox = cx >> 2, fx = cx & 3;
                    int oy = cy >> 2, fy = cy & 3;
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        int p = tid * 4 + k;
                        int qv = me_qpel_pix(gp, s_hp_b, s_hp_h, s_hp_j, T, p & 15, p >> 4, ox, oy, fx, fy);
                        qacc[c] += iabs((int)s_src[p] - qv);
                    }
                }
            }
            for (int c = 0; c < qcnt; c++) {
                int v = qacc[c];
                v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
                v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
                v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
                v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
                v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
                if (lane == 0) s_cands[16 + wid * 8 + c] = v;
            }
            __syncthreads();

            if (tid == 0) {
                int best_s = s_final_sad;
                int bqx = qpx, bqy = qpy;
                for (int c = 0; c < qcnt; c++) {
                    int cand_qpx = qpx + (int)qx_tbl[c];
                    int cand_qpy = qpy + (int)qy_tbl[c];
                    int rqx = cand_qpx - wx * 4;
                    int rqy = cand_qpy - wy * 4;
                    if (rqx >= -64 && rqx <= 60 && rqy >= -64 && rqy <= 60) {
                        int sad = s_cands[16 + c] + s_cands[24 + c]
                                + me_mv_cost(cand_qpx, cand_qpy, pmvx_q, pmvy_q, lam, zero_bias, prev_valid);
                        if (sad < best_s) {
                            best_s = sad; bqx = cand_qpx; bqy = cand_qpy;
                        }
                    }
                }
                s_best_dx = bqx; s_best_dy = bqy; s_final_sad = best_s;
            }
            __syncthreads();
            qpx = s_best_dx; qpy = s_best_dy;
        }
    }

    int best_16_cost = s_final_sad;
    mv16_cost = me_mv_cost(qpx, qpy, pmvx_q, pmvy_q, lam, zero_bias, prev_valid);
    if (need_satd16) {
        int blk_satd = 0;
        if (tid < 16) {
            int bx = (tid & 3) * 4;
            int by = (tid >> 2) * 4;
            int16_t *r16 = &s_h6[tid * 16];
            if (enable_halfpel && ((qpx & 3) != 0 || (qpy & 3) != 0)) {
                const uint8_t *gp = &s_ref[(ry0 - 1) * ME_SREF_W + (rx0 - 1)];
                int rel_x = qpx - int_dx * 4;
                int rel_y = qpy - int_dy * 4;
                int ox = rel_x >> 2, fx = rel_x & 3;
                int oy = rel_y >> 2, fy = rel_y & 3;
                #pragma unroll 1
                for (int r = 0; r < 4; r++) {
                    #pragma unroll 1
                    for (int c = 0; c < 4; c++) {
                        int p = me_qpel_pix(gp, s_hp_b, s_hp_h, s_hp_j, T, bx + c, by + r, ox, oy, fx, fy);
                        r16[r * 4 + c] = (int16_t)((int)s_src[(by + r) * 16 + (bx + c)] - p);
                    }
                }
            } else {
                int iy0 = 19 + (qpy >> 2) - wy;
                int ix0 = 19 + (qpx >> 2) - wx;
                #pragma unroll
                for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) {
                    r16[r * 4 + c] = (int16_t)((int)s_src[(by + r) * 16 + (bx + c)]
                                   - (int)s_ref[(iy0 + by + r) * ME_SREF_W + (ix0 + bx + c)]);
                }
            }
            blk_satd = satd4x4(r16);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            blk_satd += __shfl_xor_sync(0xFFFFFFFFu, blk_satd, off);
        }
        if (tid == 0) {
            s_satd16 = blk_satd;
            s_inter_satd = blk_satd;
            s_part_mode = 0;
            s_mv0x = qpx; s_mv0y = qpy;
            s_mv1x = qpx; s_mv1y = qpy;
        }
    } else if (tid == 0) {
        s_satd16 = 0;
        s_inter_satd = 0;
        s_part_mode = 0;
        s_mv0x = qpx; s_mv0y = qpy;
        s_mv1x = qpx; s_mv1y = qpy;
    }
    __syncthreads();

    // 4c. P_16x8 and P_8x16 sub-MB partitioning when 16x16 residual is worth splitting
    if (enable_split) {
    int split_thresh = slow_rdo ? ((lam * 28 > 448) ? (lam * 28) : 448) : ((lam * 40 > 640) ? (lam * 40) : 640);
    if ((s_split_cand && s_satd16 > 240) || (s_satd16 > split_thresh)) {
        for (int mode = 1; mode <= 2; mode++) {
            int pbase = (mode == 1) ? 0 : 2;
            int is_p1 = wid;
            int dx = int_dx, dy = int_dy;
            int my_c = 0x7fffffff, sad = 0;
            if (lane < 27) {
                if (lane == 0) {
                    dx = int_dx; dy = int_dy;
                } else if (lane == 1) {
                    dx = clampi(0, wx - 16, wx + 15);
                    dy = clampi(0, wy - 16, wy + 15);
                } else {
                    int lt = lane - 2;
                    int iy = lt / 5, ix = lt - iy * 5;
                    dx = clampi(s_sub_dx[pbase + is_p1] + (ix - 2), wx - 16, wx + 15);
                    dy = clampi(s_sub_dy[pbase + is_p1] + (iy - 2), wy - 16, wy + 15);
                }
                int y0 = (mode == 1 && is_p1) ? 8 : 0;
                int x0 = (mode == 2 && is_p1) ? 8 : 0;
                int pw = (mode == 1) ? 16 : 8;
                int rx_p = 19 + (dx - wx) + x0;
                int ry_p = 19 + (dy - wy) + y0;
                int sh_bits = (rx_p & 3) * 8;
                const uint32_t *rp_base = &s_ref_u.u32[ry_p * ME_SREF_W4 + (rx_p >> 2)];
                const uint32_t *sp_base = &s_src_u.u32[y0 * 4 + (x0 >> 2)];
                unsigned usad = 0;
                if (pw == 16) {
                    #pragma unroll
                    for (int r = 0; r < 8; r++) {
                        usad = sad_row16_u32(&sp_base[r * 4], &rp_base[r * ME_SREF_W4], sh_bits, usad);
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 16; r++) {
                        usad = sad_row8_u32(&sp_base[r * 4], &rp_base[r * ME_SREF_W4], sh_bits, usad);
                    }
                }
                sad = (int)usad;
                if (is_p1 == 0) {
                    my_c = sad + me_split_mv0_cost(dx * 4, dy * 4, pmvx_q, pmvy_q, lam, prev_valid);
                }
            }
            if (is_p1 == 0) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    int oc = __shfl_down_sync(0xFFFFFFFFu, my_c, off);
                    int ox = __shfl_down_sync(0xFFFFFFFFu, dx, off);
                    int oy = __shfl_down_sync(0xFFFFFFFFu, dy, off);
                    if (oc < my_c) { my_c = oc; dx = ox; dy = oy; }
                }
                if (lane == 0) {
                    s_sub_t[mode - 1] = dx;
                    s_sub_t[2 + mode - 1] = dy;
                    s_split_cost[0] = my_c;
                }
            }
            __syncthreads();
            if (is_p1 == 1) {
                int dx0 = s_sub_t[mode - 1], dy0 = s_sub_t[2 + mode - 1];
                if (lane < 27) {
                    my_c = sad + me_split_mv1_cost(dx * 4, dy * 4, dx0 * 4, dy0 * 4, pmvx_q, pmvy_q, lam, prev_valid);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    int oc = __shfl_down_sync(0xFFFFFFFFu, my_c, off);
                    int ox = __shfl_down_sync(0xFFFFFFFFu, dx, off);
                    int oy = __shfl_down_sync(0xFFFFFFFFu, dy, off);
                    if (oc < my_c) { my_c = oc; dx = ox; dy = oy; }
                }
                if (lane == 0) {
                    s_sub_b[mode - 1] = dx;
                    s_sub_b[2 + mode - 1] = dy;
                    s_sub_l[mode - 1] = s_split_cost[0] + my_c + lam * 4;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            int c1 = s_sub_l[0], c2 = s_sub_l[1];
            int cm = (c2 < c1) ? 2 : 1;
            int cc = (cm == 1) ? c1 : c2;
            int dx0 = s_sub_t[cm - 1], dy0 = s_sub_t[2 + cm - 1];
            int dx1 = s_sub_b[cm - 1], dy1 = s_sub_b[2 + cm - 1];
            int hp_gain = s_int16_cost - best_16_cost;
            if (hp_gain < 0) hp_gain = 0;
            int hp_margin = (hp_gain > 96 ? hp_gain : 96) + 32;
            if ((dx0 != dx1 || dy0 != dy1) && cc < s_int16_cost + 32 && cc < best_16_cost + hp_margin) {
                s_part_mode = cm;
                s_mv0x = dx0; s_mv0y = dy0;
                s_mv1x = dx1; s_mv1y = dy1;
                s_split_cost[0] = cc;
                s_split_cost[1] = 0;
            }
        }
        __syncthreads();

        int cand_part = s_part_mode;
        if (cand_part != 0) {
            if (enable_halfpel) {
                for (int half = 0; half < 2; half++) {
                    int pw = (cand_part == 1) ? 16 : 8;
                    int ph = (cand_part == 1) ? 8 : 16;
                    int x_off = (cand_part == 2 && half == 1) ? 8 : 0;
                    int y_off = (cand_part == 1 && half == 1) ? 8 : 0;
                    int hdx = (half == 0) ? s_mv0x : s_mv1x;
                    int hdy = (half == 0) ? s_mv0y : s_mv1y;
                    int hrx0 = 19 + (hdx - wx) + x_off;
                    int hry0 = 19 + (hdy - wy) + y_off;
                    int Tp = pw + 2;
                    int Hp = ph + 2;
                    int H6r = ph + 7;

                    for (int idx = tid; idx < H6r * Tp; idx += 64) {
                        int row = idx / Tp;
                        int ix = idx - row * Tp;
                        s_h6[idx] = (int16_t)h6_shared(s_ref, (hrx0 - 1) + ix, (hry0 - 3) + row);
                    }
                    __syncthreads();

                    for (int idx = tid; idx < Tp * Hp; idx += 64) {
                        int iy = idx / Tp;
                        int ix = idx - iy * Tp;
                        int rx = (hrx0 - 1) + ix;
                        int ry = (hry0 - 1) + iy;
                        s_hp_b[idx] = (uint8_t)clampi(((int)s_h6[(iy + 2) * Tp + ix] + 16) >> 5, 0, 255);
                        int hv = (int)s_ref[(ry - 2) * ME_SREF_W + rx] - 5 * (int)s_ref[(ry - 1) * ME_SREF_W + rx]
                               + 20 * (int)s_ref[ry * ME_SREF_W + rx] + 20 * (int)s_ref[(ry + 1) * ME_SREF_W + rx]
                               - 5 * (int)s_ref[(ry + 2) * ME_SREF_W + rx] + (int)s_ref[(ry + 3) * ME_SREF_W + rx];
                        s_hp_h[idx] = (uint8_t)clampi((hv + 16) >> 5, 0, 255);
                        int jv = (int)s_h6[iy * Tp + ix] - 5 * (int)s_h6[(iy + 1) * Tp + ix]
                               + 20 * (int)s_h6[(iy + 2) * Tp + ix] + 20 * (int)s_h6[(iy + 3) * Tp + ix]
                               - 5 * (int)s_h6[(iy + 4) * Tp + ix] + (int)s_h6[(iy + 5) * Tp + ix];
                        s_hp_j[idx] = (uint8_t)clampi((jv + 512) >> 10, 0, 255);
                    }
                    __syncthreads();

                    int acc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
                    #pragma unroll
                    for (int k = 0; k < 2; k++) {
                        int p = tid * 2 + k;
                        int lx = (pw == 16) ? (p & 15) : (p & 7);
                        int ly = (pw == 16) ? (p >> 4) : (p >> 3);
                        int sv = (int)s_src[(y_off + ly) * 16 + (x_off + lx)];
                        int idx00 = ly * Tp + lx;
                        int idx10 = idx00 + 1;
                        int idx01 = idx00 + Tp;
                        int idx11 = idx01 + 1;
                        acc[0] += iabs(sv - (int)s_hp_j[idx00]);
                        acc[1] += iabs(sv - (int)s_hp_h[idx10]);
                        acc[2] += iabs(sv - (int)s_hp_j[idx10]);
                        acc[3] += iabs(sv - (int)s_hp_b[idx01]);
                        acc[4] += iabs(sv - (int)s_hp_b[idx11]);
                        acc[5] += iabs(sv - (int)s_hp_j[idx01]);
                        acc[6] += iabs(sv - (int)s_hp_h[idx11]);
                        acc[7] += iabs(sv - (int)s_hp_j[idx11]);
                        acc[8] += iabs(sv - (int)s_ref[(hry0 + ly) * ME_SREF_W + (hrx0 + lx)]);
                    }
                    #pragma unroll
                    for (int c = 0; c < 9; c++) {
                        int v = acc[c];
                        v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
                        v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
                        v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
                        v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
                        v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
                        if (lane == 0) s_cands[wid * 9 + c] = v;
                    }
                    __syncthreads();

                    if (tid == 0) {
                        static const int8_t hx_tbl[8] = { -2,  0,  2, -2,  2, -2,  0,  2 };
                        static const int8_t hy_tbl[8] = { -2, -2, -2,  0,  0,  2,  2,  2 };
                        int bqx = hdx * 4, bqy = hdy * 4;
                        int mv0x_q = s_mv0x, mv0y_q = s_mv0y;
                        int best_s = s_cands[8] + s_cands[17]
                                   + (half ? me_split_mv1_cost(bqx, bqy, mv0x_q, mv0y_q, pmvx_q, pmvy_q, lam, prev_valid)
                                           : me_split_mv0_cost(bqx, bqy, pmvx_q, pmvy_q, lam, prev_valid));
                        int hqx = bqx, hqy = bqy;
                        for (int c = 0; c < 8; c++) {
                            int cand_qpx = hqx + (int)hx_tbl[c];
                            int cand_qpy = hqy + (int)hy_tbl[c];
                            int rqx = cand_qpx - wx * 4, rqy = cand_qpy - wy * 4;
                            if (rqx >= -64 && rqx <= 60 && rqy >= -64 && rqy <= 60) {
                                int mvc = half ? me_split_mv1_cost(cand_qpx, cand_qpy, mv0x_q, mv0y_q, pmvx_q, pmvy_q, lam, prev_valid)
                                               : me_split_mv0_cost(cand_qpx, cand_qpy, pmvx_q, pmvy_q, lam, prev_valid);
                                int sad = s_cands[c] + s_cands[9 + c] + mvc;
                                if (sad < best_s) { best_s = sad; bqx = cand_qpx; bqy = cand_qpy; }
                            }
                        }
                        s_best_dx = bqx; s_best_dy = bqy; s_sub_l[2 + half] = best_s;
                    }
                    __syncthreads();

                    int h_qpx = s_best_dx, h_qpy = s_best_dy;
                    if (qpel_mode > 0) {
                        const uint8_t *gp = &s_ref[(hry0 - 1) * ME_SREF_W + (hrx0 - 1)];
                        int rel_x = h_qpx - hdx * 4;
                        int rel_y = h_qpy - hdy * 4;
                        static const int8_t qx_tbl[8] = { -1,  1,  0,  0, -1,  1, -1,  1 };
                        static const int8_t qy_tbl[8] = {  0,  0, -1,  1, -1, -1,  1,  1 };
                        int qcnt = (qpel_mode == 2) ? 8 : 4;
                        for (int c = 0; c < qcnt; c++) {
                            int cx = rel_x + (int)qx_tbl[c];
                            int cy = rel_y + (int)qy_tbl[c];
                            int ox = cx >> 2, fx = cx & 3;
                            int oy = cy >> 2, fy = cy & 3;
                            int v = 0;
                            #pragma unroll
                            for (int k = 0; k < 2; k++) {
                                int p = tid * 2 + k;
                                int lx = (pw == 16) ? (p & 15) : (p & 7);
                                int ly = (pw == 16) ? (p >> 4) : (p >> 3);
                                int qv = me_qpel_pix(gp, s_hp_b, s_hp_h, s_hp_j, Tp, lx, ly, ox, oy, fx, fy);
                                v += iabs((int)s_src[(y_off + ly) * 16 + (x_off + lx)] - qv);
                            }
                            v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
                            v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
                            v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
                            v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
                            v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
                            if (lane == 0) s_cands[18 + wid * 8 + c] = v;
                        }
                        __syncthreads();

                        if (tid == 0) {
                            int best_s = s_sub_l[2 + half];
                            int bqx = h_qpx, bqy = h_qpy;
                            int mv0x_q = s_mv0x, mv0y_q = s_mv0y;
                            for (int c = 0; c < qcnt; c++) {
                                int cand_qpx = h_qpx + (int)qx_tbl[c];
                                int cand_qpy = h_qpy + (int)qy_tbl[c];
                                int rqx = cand_qpx - wx * 4, rqy = cand_qpy - wy * 4;
                                if (rqx >= -64 && rqx <= 60 && rqy >= -64 && rqy <= 60) {
                                    int mvc = half ? me_split_mv1_cost(cand_qpx, cand_qpy, mv0x_q, mv0y_q, pmvx_q, pmvy_q, lam, prev_valid)
                                                   : me_split_mv0_cost(cand_qpx, cand_qpy, pmvx_q, pmvy_q, lam, prev_valid);
                                    int sad = s_cands[18 + c] + s_cands[26 + c] + mvc;
                                    if (sad < best_s) { best_s = sad; bqx = cand_qpx; bqy = cand_qpy; }
                                }
                            }
                            if (half == 0) { s_mv0x = bqx; s_mv0y = bqy; s_split_cost[0] = best_s; }
                            else { s_mv1x = bqx; s_mv1y = bqy; s_split_cost[1] = best_s; }
                        }
                    } else if (tid == 0) {
                        if (half == 0) { s_mv0x = h_qpx; s_mv0y = h_qpy; s_split_cost[0] = s_sub_l[2 + half]; }
                        else { s_mv1x = h_qpx; s_mv1y = h_qpy; s_split_cost[1] = s_sub_l[2 + half]; }
                    }
                    __syncthreads();
                }
            } else if (tid == 0) {
                s_mv0x *= 4; s_mv0y *= 4;
                s_mv1x *= 4; s_mv1y *= 4;
            }

            if (tid == 0) {
                int split_tot = s_split_cost[0] + s_split_cost[1] + (enable_halfpel ? lam * 4 : 0);
                if (!((s_mv0x != s_mv1x || s_mv0y != s_mv1y) && split_tot < best_16_cost)) {
                    s_part_mode = 0;
                    s_mv0x = qpx; s_mv0y = qpy;
                    s_mv1x = qpx; s_mv1y = qpy;
                }
            }
            __syncthreads();

            if (s_part_mode != 0) {
                int bsatd = 0;
                if (tid < 16) {
                    int bx = (tid & 3) * 4;
                    int by = (tid >> 2) * 4;
                    int pm = s_part_mode;
                    int use_p1 = (pm == 1) ? (by >= 8) : (bx >= 8);
                    int lmvx = use_p1 ? s_mv1x : s_mv0x;
                    int lmvy = use_p1 ? s_mv1y : s_mv0y;
                    int imx = floor_div4(lmvx), fx = lmvx - imx * 4;
                    int imy = floor_div4(lmvy), fy = lmvy - imy * 4;
                    int ix0 = 19 + imx - wx + bx, iy0 = 19 + imy - wy + by;
                    int16_t *r16 = &s_h6[tid * 16];
                    #pragma unroll 1
                    for (int r = 0; r < 4; r++) {
                        #pragma unroll 1
                        for (int c = 0; c < 4; c++) {
                            int p = me_qpel_sref54(s_ref, ix0 + c, iy0 + r, fx, fy);
                            r16[r * 4 + c] = (int16_t)((int)s_src[(by + r) * 16 + (bx + c)] - p);
                        }
                    }
                    bsatd = satd4x4(r16);
                }
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    bsatd += __shfl_xor_sync(0xFFFFFFFFu, bsatd, off);
                }
                if (tid == 0) {
                    int mv0 = me_split_mv0_cost(s_mv0x, s_mv0y, pmvx_q, pmvy_q, lam, prev_valid);
                    int mv1 = me_split_mv1_cost(s_mv1x, s_mv1y, s_mv0x, s_mv0y, pmvx_q, pmvy_q, lam, prev_valid);
                    if ((bsatd + mv0 + mv1 + lam * 10) < (s_satd16 + mv16_cost)) {
                        s_inter_satd = bsatd;
                    } else {
                        s_part_mode = 0;
                        s_mv0x = qpx; s_mv0y = qpy;
                        s_mv1x = qpx; s_mv1y = qpy;
                    }
                }
                __syncthreads();
            }
        }
    }
    }
    } else {
        if (tid == 0) {
            s_satd16 = 0;
            s_inter_satd = 0;
            s_part_mode = 0;
            s_mv0x = qpx; s_mv0y = qpy;
            s_mv1x = qpx; s_mv1y = qpy;
        }
    }
    __syncthreads();

    int part_mode = s_part_mode;
    int out_mv0x = s_mv0x, out_mv0y = s_mv0y;
    int out_mv1x = s_mv1x, out_mv1y = s_mv1y;
    int inter_mv_cost = part_mode
        ? (me_split_mv0_cost(out_mv0x, out_mv0y, pmvx_q, pmvy_q, lam, prev_valid)
           + me_split_mv1_cost(out_mv1x, out_mv1y, out_mv0x, out_mv0y, pmvx_q, pmvy_q, lam, prev_valid)
           + lam * 10)
        : mv16_cost;
    int inter_cost = s_inter_satd + inter_mv_cost;
    int p_intra_bias = slow_rdo ? (14 * lam + 64) : (16 * lam + 96);
    int need_p_intra = (enable_p_intra && inter_cost > p_intra_bias);

    // 5. Intra-in-P decision using 2-warp parallel 4x4 Hadamard SATD (DC in warp 0, V + H in warp 1)
    if (need_p_intra) {
        int satd_a = 0, satd_b = 0;
        if (lane < 16) {
            int bx = (lane & 3) * 4;
            int by = (lane >> 2) * 4;
            int src_b[16], res[16];
            #pragma unroll
            for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++)
                src_b[r * 4 + c] = (int)s_src[(by + r) * 16 + (bx + c)];

            if (wid == 0) {
                #pragma unroll
                for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++)
                    res[r * 4 + c] = src_b[r * 4 + c] - mb_mean;
                satd_b = satd4x4(res);
            } else {
                if (mb_y > 0) {
                    int top4[4];
                    for (int c = 0; c < 4; c++) top4[c] = (int)src_y[(base_y - 1) * w + (base_x + bx + c)];
                    #pragma unroll
                    for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++)
                        res[r * 4 + c] = src_b[r * 4 + c] - top4[c];
                    satd_a = satd4x4(res);
                }
                if (mb_x > 0) {
                    int left4[4];
                    for (int r = 0; r < 4; r++) left4[r] = (int)src_y[(base_y + by + r) * w + (base_x - 1)];
                    #pragma unroll
                    for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++)
                        res[r * 4 + c] = src_b[r * 4 + c] - left4[r];
                    satd_b = satd4x4(res);
                }
            }
        }
        #pragma unroll
        for (int off = 1; off <= 8; off <<= 1) {
            satd_a += __shfl_xor_sync(0xFFFFFFFFu, satd_a, off);
            satd_b += __shfl_xor_sync(0xFFFFFFFFu, satd_b, off);
        }
        if (lane == 0) {
            s_cands[wid * 2 + 0] = satd_a;
            s_cands[wid * 2 + 1] = satd_b;
        }
        __syncthreads();
    }

    if (tid == 0) {
        int f_sad = s_final_sad < 0 ? 0 : s_final_sad;
        uint8_t pick_intra = 0;
        if (need_p_intra) {
            int intra_satd = s_cands[1];
            if (mb_y > 0 && s_cands[2] < intra_satd) intra_satd = s_cands[2];
            if (mb_x > 0 && s_cands[3] < intra_satd) intra_satd = s_cands[3];
            if ((intra_satd + p_intra_bias) < inter_cost) pick_intra = 1;
        }
        meta[mb_idx].is_intra = pick_intra;
        meta[mb_idx].mvx = pick_intra ? 0 : (int16_t)out_mv0x;
        meta[mb_idx].mvy = pick_intra ? 0 : (int16_t)out_mv0y;
        meta[mb_idx].mv1x = pick_intra ? 0 : (int16_t)out_mv1x;
        meta[mb_idx].mv1y = pick_intra ? 0 : (int16_t)out_mv1y;
        meta[mb_idx].mb_mode = pick_intra ? 0 : (uint8_t)part_mode;
        meta[mb_idx].chroma_mode = 0;
        meta[mb_idx].luma_nz_mask = 0;
        atomicAdd(&scalar_out[1], (uint32_t)f_sad);
        if (pick_intra) atomicAdd(&scalar_out[2], 1u);
    }
#undef s_ref
#undef s_src
}

/* Adaptive quantization (warp-wide, all 32 lanes must call). Returns the MB's luma QP:
 * frame QP + round(log2(1 + var16x16) - pivot), clamped. `scal` is the frame scalar block:
 * scal[5] = pivot (log2 variance x16, from the previous frame), scal[4] += this MB's log2 variance x16. */
#define CU264_AQ_MIN_OFF (-3)
#define CU264_AQ_MAX_OFF 4
__device__ __forceinline__ int aq_mb_qp(
    const uint8_t * __restrict__ src_y, int w, int mb_x, int mb_y, int tid, int qp, uint32_t *scal
) {
    int r = tid >> 1;
    const uint8_t *p = &src_y[(mb_y * 16 + r) * w + mb_x * 16 + (tid & 1) * 8];
    uint32_t w0 = *(const uint32_t *)p;
    uint32_t w1 = *(const uint32_t *)(p + 4);
    int s = (int)(sad4_acc(w0, 0u, 0u) + sad4_acc(w1, 0u, 0u));
    int ss = 0;
    #pragma unroll
    for (int sh = 0; sh < 32; sh += 8) {
        int a = (int)((w0 >> sh) & 0xFFu);
        int b = (int)((w1 >> sh) & 0xFFu);
        ss += a * a + b * b;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s  += __shfl_xor_sync(0xFFFFFFFFu, s, off);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    }
    float mean = (float)s * (1.0f / 256.0f);
    float var = (float)ss * (1.0f / 256.0f) - mean * mean;
    float l = log2f(1.0f + fmaxf(var, 0.0f));
    float pivot = (float)scal[5] * (1.0f / 16.0f);
    int off = (int)floorf((l - pivot) * 0.7f + 0.5f);
    off = clampi(off, CU264_AQ_MIN_OFF, CU264_AQ_MAX_OFF);
    if (tid == 0) atomicAdd(&scal[4], (uint32_t)(l * 16.0f + 0.5f));
    return clampi(qp + off, 10, 51);
}

__device__ __forceinline__ int enc_raster_to_z(int bx4, int by4) {
    return ((by4 & 2) << 2) | ((bx4 & 2) << 1) | ((by4 & 1) << 1) | (bx4 & 1);
}

__device__ __forceinline__ int decimate_score_n(const int16_t *z, int start, int n) {
    static const uint8_t ds_tbl[16] = {3, 2, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    int score = 0;
    int idx = n - 1;
    while (idx >= start && z[idx] == 0) idx--;
    while (idx >= start) {
        int v = (int)z[idx--];
        if (v < -1 || v > 1) return 9;
        int run = 0;
        while (idx >= start && z[idx] == 0) { idx--; run++; }
        if (run < 16) score += (int)ds_tbl[run];
    }
    return score;
}

__device__ __forceinline__ int decimate_score4(const int16_t *z, int start) {
    return decimate_score_n(z, start, 16);
}

__device__ __forceinline__ int decimate_score8(const int16_t *z) {
    return decimate_score_n(z, 0, 64);
}

__device__ __forceinline__ void pack_8x8_nz_blocks(
    int16_t * __restrict__ nz_blocks, uint32_t coeff_off, uint32_t mask,
    const int16_t *s_zz8, const int16_t s_zz[27][16], int tid
) {
    int luma_slots = 4 * __popc(mask & 0x0Fu);
    for (int q = 0; q < 4; q++) {
        if ((mask >> q) & 1u) {
            int rank = 4 * __popc(mask & ((1u << q) - 1u));
            uint32_t dst_idx = (coeff_off + (uint32_t)rank) * 16u;
            nz_blocks[dst_idx + tid]      = s_zz8[q * 64 + tid];
            nz_blocks[dst_idx + tid + 32] = s_zz8[q * 64 + tid + 32];
        }
    }
    static const uint8_t c_order_c[11] = { 2,3,4,5, 6,7,8,9, 99, 0,1 };
    if (tid >= 16 && tid < 27 && ((mask >> tid) & 1u)) {
        int my_ord = c_order_c[tid - 16];
        int rank = 0;
        for (int blk = 16; blk < 27; blk++) {
            if (((mask >> blk) & 1u) && c_order_c[blk - 16] < my_ord) rank++;
        }
        uint32_t dst_idx = (coeff_off + (uint32_t)(luma_slots + rank)) * 16u;
        #pragma unroll
        for (int k = 0; k < 16; k++) nz_blocks[dst_idx + k] = s_zz[tid][k];
    }
}

/* ── Encoder Kernel 2: Inter P-MB Encode (Supports Quarter-Pel MC) ── */
extern "C" __global__ void k_pframe_encode_mb(
    const uint8_t * __restrict__ src_y,
    const uint8_t * __restrict__ src_uv,
    const uint8_t * __restrict__ ref_y,
    const uint8_t * __restrict__ ref_u,
    const uint8_t * __restrict__ ref_v,
    uint8_t * __restrict__ recon_y,
    uint8_t * __restrict__ recon_u,
    uint8_t * __restrict__ recon_v,
    Cu264EncMbMeta * __restrict__ meta,
    int16_t * __restrict__ nz_blocks,
    uint32_t * __restrict__ nz_count,
    int w, int h, int mb_w, int qp
) {
    int mb_idx = blockIdx.x;
    if (meta[mb_idx].is_intra) return;

    int tid = threadIdx.x; // 0..31
    int mb_x = mb_idx % mb_w;
    int mb_y = mb_idx / mb_w;
    int cw = w >> 1, ch = h >> 1;

    __shared__ uint8_t s_luma_ref[21 * 22];
    __shared__ int16_t s_luma_h6[21 * 16];
    __shared__ uint8_t s_pred[24][16];
    __shared__ union { uint8_t u8[256]; uint32_t u32[64]; } s_rec4_u;
    __shared__ union { uint8_t u8[256]; uint32_t u32[64]; } s_rec8_u;
#define s_rec4 (s_rec4_u.u8)
#define s_rec8 (s_rec8_u.u8)
    __shared__ int     s_dct8[4][64];
    __shared__ int16_t s_zz8[4][64];
    __shared__ int     s_has_nz8[4];
    __shared__ uint8_t s_use_t8;
    __shared__ int s_chroma_dc[8];
    __shared__ int16_t s_zz[27][16];
    __shared__ uint32_t s_nz_mask;
    __shared__ uint32_t s_coeff_off;
    static const uint8_t zig16[16] = {
        0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15
    };

    int no_aq = (qp >> 8) & 1;
    int high_8x8 = (qp >> 9) & 1;
    qp &= 0xFF;
    int mv0x = (int)meta[mb_idx].mvx;
    int mv0y = (int)meta[mb_idx].mvy;
    int mv1x = (int)meta[mb_idx].mv1x;
    int mv1y = (int)meta[mb_idx].mv1y;
    int part = (int)meta[mb_idx].mb_mode;
    if (!no_aq) {
        qp = aq_mb_qp(src_y, w, mb_x, mb_y, tid, qp, nz_count);
    }
    if (tid == 0) meta[mb_idx].qp = (uint8_t)qp;
    int qpc = c_chroma_qp[clampi(qp, 0, 51)];

    int dq[16];
    int has_nz = 0;
    int sse4_loc = 0;
    int nz_c4_loc = 0;
    int qp_mod = qp % 6;
    int qp_div = qp / 6;
    int bx = ((tid & 1) | ((tid & 4) >> 1)) * 4;
    int by = (((tid & 2) >> 1) | ((tid & 8) >> 2)) * 4;
    int gx = mb_x * 16 + bx;
    int gy = mb_y * 16 + by;
    int is_cr = (tid >= 20) ? 1 : 0;
    int b = tid & 3;
    int cgx = mb_x * 8 + (b & 1) * 4;
    int cgy = mb_y * 8 + (b >> 1) * 4;
    int in_p1 = (part == 1) ? (by >= 8) : ((part == 2) ? (bx >= 8) : 0);

    for (int pass = 0; pass < (part ? 2 : 1); pass++) {
        int pmvx = (pass == 0) ? mv0x : mv1x;
        int pmvy = (pass == 0) ? mv0y : mv1y;
        int imvx = floor_div4(pmvx);
        int imvy = floor_div4(pmvy);
        int fx = pmvx - imvx * 4;
        int fy = pmvy - imvy * 4;
        int fast_int = (fx == 0 && fy == 0);
        int ix_mb = mb_x * 16 + imvx;
        int iy_mb = mb_y * 16 + imvy;

        if (!fast_int) {
            for (int idx = tid; idx < 21 * 21; idx += 32) {
                int ry = idx / 21;
                int rx = idx - ry * 21;
                int gy_r = clampi(iy_mb - 2 + ry, 0, h - 1);
                int gx_r = clampi(ix_mb - 2 + rx, 0, w - 1);
                s_luma_ref[ry * 22 + rx] = ref_y[gy_r * w + gx_r];
            }
            __syncthreads();
            if (fx != 0 && fy != 0) {
                for (int idx = tid; idx < 21 * 16; idx += 32) {
                    int ry = idx >> 4;
                    int dx = idx & 15;
                    const uint8_t *rp = &s_luma_ref[ry * 22 + dx];
                    int v = (int)rp[0] - 5 * (int)rp[1] + 20 * (int)rp[2]
                          + 20 * (int)rp[3] - 5 * (int)rp[4] + (int)rp[5];
                    s_luma_h6[idx] = (int16_t)v;
                }
                __syncthreads();
            }
        }

        if (tid < 16 && (part == 0 || in_p1 == pass)) {
            int in_bounds = fast_int && (ix_mb >= 0 && ix_mb + 16 <= w && iy_mb >= 0 && iy_mb + 16 <= h);
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                int dy = by + r;
                if (in_bounds) {
                    const uint8_t *rp = &ref_y[(iy_mb + dy) * w + (ix_mb + bx)];
                    #pragma unroll
                    for (int c = 0; c < 4; c++) s_pred[tid][r * 4 + c] = rp[c];
                } else {
                    int ry_i = clampi(iy_mb + dy, 0, h - 1);
                    #pragma unroll
                    for (int c = 0; c < 4; c++) {
                        int dx = bx + c;
                        int p = fast_int
                            ? (int)ref_y[ry_i * w + clampi(ix_mb + dx, 0, w - 1)]
                            : mc_luma_shared_fast(s_luma_ref, s_luma_h6, dx, dy, fx, fy);
                        s_pred[tid][r * 4 + c] = (uint8_t)p;
                    }
                }
            }
        }
        if (part != 0 && pass == 0) __syncthreads();
    }

    if (tid < 16) {
        int res[16];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            uint32_t s4 = *(const uint32_t *)&src_y[(gy + r) * w + gx];
            res[r * 4 + 0] = (int)(s4 & 0xFFu) - (int)s_pred[tid][r * 4 + 0];
            res[r * 4 + 1] = (int)((s4 >> 8) & 0xFFu) - (int)s_pred[tid][r * 4 + 1];
            res[r * 4 + 2] = (int)((s4 >> 16) & 0xFFu) - (int)s_pred[tid][r * 4 + 2];
            res[r * 4 + 3] = (int)(s4 >> 24) - (int)s_pred[tid][r * 4 + 3];
        }
        forward_dct4x4(res);

        int qbits = 15 + qp_div;
        int f = (1 << qbits) / 6;
        #pragma unroll
        for (int k = 0; k < 16; k++) {
            const int rc = zig16[k];
            int pc = pos_class(rc);
            int val = res[rc];
            int sgn = val < 0 ? -1 : 1;
            int aval = val < 0 ? -val : val;
            int lvl = (aval * c_MF[qp_mod][pc] + f) >> qbits;
            if (lvl > 2047) lvl = 2047;
            int qlvl = sgn * lvl;
            s_zz[tid][k] = (int16_t)qlvl;
            if (qlvl != 0) has_nz = 1;
            dq[rc] = (qlvl * c_V[qp_mod][pc]) << qp_div;
        }
        if (qp >= 14) {
            int ds = has_nz ? decimate_score4(s_zz[tid], 0) : 0;
            int q_ds = ds;
            q_ds += __shfl_xor_sync(0x0000FFFFu, q_ds, 1);
            q_ds += __shfl_xor_sync(0x0000FFFFu, q_ds, 2);
            int luma_ds = q_ds;
            luma_ds += __shfl_xor_sync(0x0000FFFFu, luma_ds, 4);
            luma_ds += __shfl_xor_sync(0x0000FFFFu, luma_ds, 8);
            if (has_nz && (q_ds < 4 || luma_ds < 6)) {
                has_nz = 0;
                #pragma unroll
                for (int k = 0; k < 16; k++) dq[k] = 0;
            }
        }
        if (high_8x8) {
            inverse_dct4x4_add_clip_u32(dq, s_pred[tid], &s_rec4[by * 16 + bx], 16);
            if (has_nz) {
                for (int k = 0; k < 16; k++) if (s_zz[tid][k] != 0) nz_c4_loc++;
            }
            for (int r = 0; r < 4; r++) {
                for (int c = 0; c < 4; c++) {
                    int diff = (int)src_y[(gy + r) * w + (gx + c)] - (int)s_rec4[(by + r) * 16 + (bx + c)];
                    sse4_loc += diff * diff;
                }
            }
        } else {
            inverse_dct4x4_add_clip_u32(dq, s_pred[tid], &recon_y[gy * w + gx], w);
        }
    } else if (tid < 24) {
        int ix, fx, iy, fy;
        int c_p1 = (part == 1) ? (b >= 2) : ((part == 2) ? (b & 1) : 0);
        split_chroma_mv(c_p1 ? mv1x : mv0x, &ix, &fx);
        split_chroma_mv(c_p1 ? mv1y : mv0y, &iy, &fy);
        int w00 = (8 - fx) * (8 - fy);
        int w10 = fx * (8 - fy);
        int w01 = (8 - fx) * fy;
        int w11 = fx * fy;

        const uint8_t *ref_c = is_cr ? ref_v : ref_u;
        int res[16];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            int sy = cgy + r;
            int ry0 = clampi(sy + iy, 0, ch - 1);
            int ry1 = clampi(sy + iy + 1, 0, ch - 1);
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int sx = cgx + c;
                int rx0 = clampi(sx + ix, 0, cw - 1);
                int rx1 = clampi(sx + ix + 1, 0, cw - 1);
                int p = (
                    w00 * (int)ref_c[ry0 * cw + rx0] +
                    w10 * (int)ref_c[ry0 * cw + rx1] +
                    w01 * (int)ref_c[ry1 * cw + rx0] +
                    w11 * (int)ref_c[ry1 * cw + rx1] + 32
                ) >> 6;
                s_pred[tid][r * 4 + c] = (uint8_t)p;
                res[r * 4 + c] = (int)src_uv[sy * w + sx * 2 + is_cr] - p;
            }
        }
        forward_dct4x4(res);
        s_chroma_dc[is_cr * 4 + b] = res[0];

        int qpc_mod = qpc % 6;
        int qpc_div = qpc / 6;
        int qbits = 15 + qpc_div;
        int f = (1 << qbits) / 6;
        dq[0] = 0;
        s_zz[tid][0] = 0;
        #pragma unroll
        for (int k = 1; k < 16; k++) {
            const int rc = zig16[k];
            int pc = pos_class(rc);
            int val = res[rc];
            int sgn = val < 0 ? -1 : 1;
            int aval = val < 0 ? -val : val;
            int lvl = (aval * c_MF[qpc_mod][pc] + f) >> qbits;
            if (lvl > 2047) lvl = 2047;
            int qlvl = sgn * lvl;
            s_zz[tid][k] = (int16_t)qlvl;
            if (qlvl != 0) has_nz = 1;
            dq[rc] = (qlvl * c_V[qpc_mod][pc]) << qpc_div;
        }
        if (qp >= 14) {
            int ds = has_nz ? decimate_score4(s_zz[tid], 1) : 0;
            int q_ds = ds;
            q_ds += __shfl_xor_sync(0x00FF0000u, q_ds, 1);
            q_ds += __shfl_xor_sync(0x00FF0000u, q_ds, 2);
            if (has_nz && q_ds < 7) {
                has_nz = 0;
                #pragma unroll
                for (int k = 0; k < 16; k++) dq[k] = 0;
            }
        }
    }
    __syncthreads();

    if (tid == 16 || tid == 20) {
        int c_idx = (tid == 20) ? 1 : 0;
        int off = c_idx * 4;
        int qpc_mod = qpc % 6;
        int qpc_div = qpc / 6;
        int d0 = s_chroma_dc[off + 0], d1 = s_chroma_dc[off + 1];
        int d2 = s_chroma_dc[off + 2], d3 = s_chroma_dc[off + 3];
        int h[4] = {d0 + d1 + d2 + d3, d0 - d1 + d2 - d3, d0 + d1 - d2 - d3, d0 - d1 - d2 + d3};
        int qdc[4];
        int qbits_dc = 16 + qpc_div;
        int f_dc = (1 << qbits_dc) / 6;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int v = h[i];
            int sgn = v < 0 ? -1 : 1;
            int av = v < 0 ? -v : v;
            int lvl = (av * c_MF[qpc_mod][0] + f_dc) >> qbits_dc;
            if (lvl > 2047) lvl = 2047;
            qdc[i] = sgn * lvl;
            s_zz[25 + c_idx][i] = (int16_t)qdc[i];
        }
        for (int i = 4; i < 16; i++) s_zz[25 + c_idx][i] = 0;
        int w0 = qdc[0] + qdc[1] + qdc[2] + qdc[3];
        int w1 = qdc[0] - qdc[1] + qdc[2] - qdc[3];
        int w2 = qdc[0] + qdc[1] - qdc[2] - qdc[3];
        int w3 = qdc[0] - qdc[1] - qdc[2] + qdc[3];
        int ls = 16 * c_V[qpc_mod][0];
        s_chroma_dc[off + 0] = ((w0 * ls) << qpc_div) >> 5;
        s_chroma_dc[off + 1] = ((w1 * ls) << qpc_div) >> 5;
        s_chroma_dc[off + 2] = ((w2 * ls) << qpc_div) >> 5;
        s_chroma_dc[off + 3] = ((w3 * ls) << qpc_div) >> 5;
    }
    __syncthreads();

    if (tid >= 16 && tid < 24) {
        dq[0] = s_chroma_dc[is_cr * 4 + b];
        uint8_t *dst_c = is_cr ? recon_v : recon_u;
        inverse_dct4x4_add_clip_u32(dq, s_pred[tid], &dst_c[cgy * cw + cgx], cw);
    }

    uint32_t ballot24 = __ballot_sync(0xFFFFFFFFu, (tid < 24) && has_nz);
    if (tid == 0) s_use_t8 = 0;

    if (high_8x8) {
        int q = tid >> 3;
        int lc = tid & 7;
        int bx8 = (q & 1) * 8;
        int by8 = (q >> 1) * 8;
        int x_line[8], dct_line[8];

        #pragma unroll
        for (int c = 0; c < 8; c++) {
            int b4 = enc_raster_to_z((bx8 + c) >> 2, (by8 + lc) >> 2);
            int sv = (int)src_y[(mb_y * 16 + by8 + lc) * w + (mb_x * 16 + bx8 + c)];
            int pv = (int)s_pred[b4][(lc & 3) * 4 + (c & 3)];
            x_line[c] = sv - pv;
        }
        fdct8_1d(x_line, &s_dct8[q][lc * 8], 1);
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 8; r++) x_line[r] = s_dct8[q][r * 8 + lc];
        fdct8_1d(x_line, dct_line, 1);
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int dq_v = 0;
            int ql = quant8_coeff_dq(dct_line[r], r, lc, qp_mod, qp_div, 0, &dq_v);
            s_zz8[q][c_inv_zig8[(r << 3) | lc]] = (int16_t)ql;
            s_dct8[q][(r << 3) | lc] = dq_v;
        }
        __syncthreads();

        if (tid < 4) {
            int qnz = 0;
            for (int k = 0; k < 64; k++) {
                if (s_zz8[tid][k] != 0) { qnz = 1; break; }
            }
            if (qp >= 14 && qnz && decimate_score8(s_zz8[tid]) < 4) {
                qnz = 0;
                for (int k = 0; k < 64; k++) s_zz8[tid][k] = 0;
            }
            s_has_nz8[tid] = qnz;
        }
        __syncthreads();

        if (s_has_nz8[q]) {
            idct8_1d(&s_dct8[q][lc * 8], dct_line);
            #pragma unroll
            for (int c = 0; c < 8; c++) s_dct8[q][lc * 8 + c] = dct_line[c];
        }
        __syncthreads();

        int sse8_loc = 0, nz_c8_loc = 0;
        if (s_has_nz8[q]) {
            #pragma unroll
            for (int r = 0; r < 8; r++) x_line[r] = s_dct8[q][r * 8 + lc];
            idct8_1d(x_line, dct_line);
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                int b4 = enc_raster_to_z((bx8 + lc) >> 2, (by8 + r) >> 2);
                int pv = (int)s_pred[b4][(r & 3) * 4 + (lc & 3)];
                int rec_v = clampi(pv + ((dct_line[r] + 32) >> 6), 0, 255);
                s_rec8[(by8 + r) * 16 + (bx8 + lc)] = (uint8_t)rec_v;
                int d = (int)src_y[(mb_y * 16 + by8 + r) * w + (mb_x * 16 + bx8 + lc)] - rec_v;
                sse8_loc += d * d;
            }
            for (int k = 0; k < 8; k++) {
                if (s_zz8[q][lc * 8 + k] != 0) nz_c8_loc++;
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                int b4 = enc_raster_to_z((bx8 + lc) >> 2, (by8 + r) >> 2);
                int rec_v = (int)s_pred[b4][(r & 3) * 4 + (lc & 3)];
                s_rec8[(by8 + r) * 16 + (bx8 + lc)] = (uint8_t)rec_v;
                int d = (int)src_y[(mb_y * 16 + by8 + r) * w + (mb_x * 16 + bx8 + lc)] - rec_v;
                sse8_loc += d * d;
            }
        }

        int tot_sse4 = sse4_loc, tot_nz4 = nz_c4_loc;
        int tot_sse8 = sse8_loc, tot_nz8 = nz_c8_loc;
        #pragma unroll
        for (int off = 1; off <= 16; off <<= 1) {
            tot_sse4 += __shfl_xor_sync(0xFFFFFFFFu, tot_sse4, off);
            tot_nz4  += __shfl_xor_sync(0xFFFFFFFFu, tot_nz4, off);
            tot_sse8 += __shfl_xor_sync(0xFFFFFFFFu, tot_sse8, off);
            tot_nz8  += __shfl_xor_sync(0xFFFFFFFFu, tot_nz8, off);
        }
        uint32_t cbp8 = ((uint32_t)(s_has_nz8[0] ? 1 : 0)) |
                        ((uint32_t)(s_has_nz8[1] ? 2 : 0)) |
                        ((uint32_t)(s_has_nz8[2] ? 4 : 0)) |
                        ((uint32_t)(s_has_nz8[3] ? 8 : 0));
        if (tid == 0) {
            float lam2 = 0.85f * exp2f((float)(qp - 12) / 3.0f);
            int act4 = __popc(ballot24 & 0xFFFFu);
            int cost4 = tot_sse4 + (int)(lam2 * (float)(3 * tot_nz4 + 2 * act4) + 0.5f);
            int cost8 = tot_sse8 + (int)(lam2 * (float)(3 * tot_nz8 + 1) + 0.5f);
            s_use_t8 = (cbp8 != 0 && cost8 <= cost4) ? 1u : 0u;
        }
        __syncthreads();

        const uint8_t *win_rec = s_use_t8 ? s_rec8 : s_rec4;
        int copy_y = tid >> 1;
        int copy_x = (tid & 1) * 8;
        *(uint32_t *)&recon_y[(mb_y * 16 + copy_y) * w + (mb_x * 16 + copy_x + 0)] = *(const uint32_t *)&win_rec[copy_y * 16 + copy_x + 0];
        *(uint32_t *)&recon_y[(mb_y * 16 + copy_y) * w + (mb_x * 16 + copy_x + 4)] = *(const uint32_t *)&win_rec[copy_y * 16 + copy_x + 4];
    }

    if (tid == 0) {
        int cb_dc_nz = (s_zz[25][0] | s_zz[25][1] | s_zz[25][2] | s_zz[25][3]) != 0;
        int cr_dc_nz = (s_zz[26][0] | s_zz[26][1] | s_zz[26][2] | s_zz[26][3]) != 0;
        uint32_t c_mask = (ballot24 & 0x00FF0000u) | (cb_dc_nz ? (1u << 25) : 0u) | (cr_dc_nz ? (1u << 26) : 0u);
        int any_c_ac = (ballot24 & 0x00FF0000u) != 0;
        int any_c_dc = cb_dc_nz || cr_dc_nz;
        uint8_t cbp_chroma = any_c_ac ? 2 : (any_c_dc ? 1 : 0);

        uint32_t mask, num_slots;
        uint8_t cbp_luma = 0;
        if (s_use_t8) {
            uint32_t luma8 = ((s_has_nz8[0] ? 1u : 0u) | (s_has_nz8[1] ? 2u : 0u) |
                              (s_has_nz8[2] ? 4u : 0u) | (s_has_nz8[3] ? 8u : 0u));
            cbp_luma = (uint8_t)luma8;
            mask = luma8 | c_mask;
            meta[mb_idx].luma_nz_mask = (uint16_t)(((luma8 & 1u) ? 0x000Fu : 0u) | ((luma8 & 2u) ? 0x00F0u : 0u) |
                                                   ((luma8 & 4u) ? 0x0F00u : 0u) | ((luma8 & 8u) ? 0xF000u : 0u));
            meta[mb_idx].transform_8x8 = 1;
            num_slots = 4u * (uint32_t)__popc(luma8) + (uint32_t)__popc(c_mask);
        } else {
            mask = (ballot24 & 0x0000FFFFu) | c_mask;
            for (int q = 0; q < 4; q++) {
                if ((mask >> (q * 4)) & 0xFu) cbp_luma |= (1u << q);
            }
            meta[mb_idx].luma_nz_mask = (uint16_t)(mask & 0xFFFFu);
            meta[mb_idx].transform_8x8 = 0;
            num_slots = (uint32_t)__popc(mask);
        }

        meta[mb_idx].cbp_luma = cbp_luma;
        meta[mb_idx].cbp_chroma = cbp_chroma;
        meta[mb_idx].block_mask = mask;

        uint32_t off = num_slots > 0 ? atomicAdd(nz_count, num_slots) : 0;
        meta[mb_idx].coeff_offset = off;
        s_nz_mask = mask;
        s_coeff_off = off;
    }
    __syncthreads();

    uint32_t mask = s_nz_mask;
    if (mask != 0) {
        if (s_use_t8) {
            pack_8x8_nz_blocks(nz_blocks, s_coeff_off, mask, &s_zz8[0][0], s_zz, tid);
        } else {
            static const uint8_t c_order[27] = {
                0,1,2,3, 4,5,6,7, 8,9,10,11, 12,13,14,15,
                18,19,20,21, 22,23,24,25, 26, 16, 17
            };
            if (tid < 27 && ((mask >> tid) & 1u)) {
                int my_ord = c_order[tid];
                int rank = 0;
                for (int blk = 0; blk < 27; blk++) {
                    if (((mask >> blk) & 1u) && c_order[blk] < my_ord) rank++;
                }
                uint32_t dst_idx = (s_coeff_off + (uint32_t)rank) * 16u;
                #pragma unroll
                for (int k = 0; k < 16; k++) nz_blocks[dst_idx + k] = s_zz[tid][k];
            }
        }
    }
#undef s_rec4
#undef s_rec8
}

/* ── Encoder Kernel 3: Wavefront Intra (Full Frame OR Intra-in-P; I_16x16 / I_4x4 / High I_8x8) ── */

__device__ __forceinline__ uint8_t ld_vol_u8(const uint8_t *p, int use_vol) {
    return use_vol ? *((const volatile uint8_t *)p) : *p;
}

template<int ALLOW_I4, int ALLOW_I8, int VOLATILE_NEIGH>
__device__ __forceinline__ void intra_mb_step(
    const uint8_t * __restrict__ src_y,
    const uint8_t * __restrict__ src_uv,
    uint8_t * __restrict__ recon_y,
    uint8_t * __restrict__ recon_u,
    uint8_t * __restrict__ recon_v,
    Cu264EncMbMeta * __restrict__ meta,
    int16_t * __restrict__ nz_blocks,
    uint32_t * __restrict__ nz_count,
    int w, int h, int mb_w, int mb_h, int mb_x, int mb_y, const uint32_t * __restrict__ d_qp
) {
    (void)h;
    (void)mb_h;
    int mb_idx = mb_y * mb_w + mb_x;

    static const uint8_t zig16[16] = {
        0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15
    };

    int qp = (int)(*d_qp);
    int tid = threadIdx.x;
    int cw = w >> 1;
    qp = aq_mb_qp(src_y, w, mb_x, mb_y, tid, qp, nz_count);
    int qpc = c_chroma_qp[clampi(qp, 0, 51)];

    __shared__ uint8_t s_top_y[16], s_left_y[16];
    __shared__ uint8_t s_top_u[8], s_left_u[8], s_top_v[8], s_left_v[8];
    __shared__ uint8_t s_src_y[16 * 16];
    __shared__ uint8_t s_i4_buf[(ALLOW_I4 || ALLOW_I8) ? 296 : 1]; // [0..255] rec_y, [256..271] modes, [272..279] tr_y, [280..293] D[14]
    __shared__ uint8_t s_i8_rec[ALLOW_I8 ? 256 : 1];
    __shared__ uint8_t s_i8_modes[ALLOW_I8 ? 16 : 1];
    __shared__ int16_t s_i8_zz[ALLOW_I8 ? 256 : 64];
    __shared__ int     s_i8_dct[ALLOW_I8 ? 64 : 8];
    __shared__ uint8_t s_i8_pred[ALLOW_I8 ? 64 : 8];
    __shared__ uint8_t s_i8_TF[ALLOW_I8 ? 16 : 16];
    __shared__ uint8_t s_i8_LF[ALLOW_I8 ? 8 : 8];
    __shared__ uint8_t s_i8_d8[ALLOW_I8 ? 17 : 17];
    __shared__ int s_y_dc[16];
    __shared__ int s_c_dc[8];
    __shared__ int s_dc_y, s_pl_y[3], s_best_i16, s_best_i8, s_p_mpm;
    __shared__ int s_u_dc[4], s_v_dc[4], s_pl_u[3], s_pl_v[3];
    __shared__ uint8_t s_ymode, s_cmode;
    __shared__ uint8_t s_tl_y, s_tl_u, s_tl_v;
    __shared__ int16_t s_zz[27][16];
    __shared__ uint32_t s_nz_mask, s_coeff_off, s_i4_mask, s_i8_mask;

    if (tid < 16) {
        s_top_y[tid]  = (mb_y > 0) ? ld_vol_u8(&recon_y[(mb_y * 16 - 1) * w + (mb_x * 16 + tid)], VOLATILE_NEIGH) : 128;
        s_left_y[tid] = (mb_x > 0) ? ld_vol_u8(&recon_y[(mb_y * 16 + tid) * w + (mb_x * 16 - 1)], VOLATILE_NEIGH) : 128;
    }
    if ((ALLOW_I4 || ALLOW_I8) && tid < (ALLOW_I8 ? 8 : 4)) {
        s_i4_buf[272 + tid] = (mb_y > 0 && mb_x + 1 < mb_w)
            ? ld_vol_u8(&recon_y[(mb_y * 16 - 1) * w + (mb_x * 16 + 16 + tid)], VOLATILE_NEIGH) : 128;
    }
    if (tid < 8) {
        s_top_u[tid]  = (mb_y > 0) ? ld_vol_u8(&recon_u[(mb_y * 8 - 1) * cw + (mb_x * 8 + tid)], VOLATILE_NEIGH) : 128;
        s_left_u[tid] = (mb_x > 0) ? ld_vol_u8(&recon_u[(mb_y * 8 + tid) * cw + (mb_x * 8 - 1)], VOLATILE_NEIGH) : 128;
        s_top_v[tid]  = (mb_y > 0) ? ld_vol_u8(&recon_v[(mb_y * 8 - 1) * cw + (mb_x * 8 + tid)], VOLATILE_NEIGH) : 128;
        s_left_v[tid] = (mb_x > 0) ? ld_vol_u8(&recon_v[(mb_y * 8 + tid) * cw + (mb_x * 8 - 1)], VOLATILE_NEIGH) : 128;
    }
    if (tid == 0) {
        int tl = (mb_x > 0 && mb_y > 0);
        s_tl_y = tl ? ld_vol_u8(&recon_y[(mb_y * 16 - 1) * w + (mb_x * 16 - 1)], VOLATILE_NEIGH) : 128;
        s_tl_u = tl ? ld_vol_u8(&recon_u[(mb_y * 8 - 1) * cw + (mb_x * 8 - 1)], VOLATILE_NEIGH) : 128;
        s_tl_v = tl ? ld_vol_u8(&recon_v[(mb_y * 8 - 1) * cw + (mb_x * 8 - 1)], VOLATILE_NEIGH) : 128;
        s_i4_mask = 0;
        s_i8_mask = 0;
    }
    __syncthreads();

    if (tid == 0) {
        int sum_t = 0, sum_l = 0;
        for (int i = 0; i < 16; i++) { sum_t += s_top_y[i]; sum_l += s_left_y[i]; }
        s_dc_y = (mb_x > 0 && mb_y > 0) ? ((sum_t + sum_l + 16) >> 5)
               : ((mb_y > 0) ? ((sum_t + 8) >> 4)
               : ((mb_x > 0) ? ((sum_l + 8) >> 4) : 128));
        if (mb_x > 0 && mb_y > 0) {
            int Hh = 0, Vv = 0;
            for (int k = 0; k < 8; k++) {
                int t0 = (k == 7) ? (int)s_tl_y : (int)s_top_y[6 - k];
                int l0 = (k == 7) ? (int)s_tl_y : (int)s_left_y[6 - k];
                Hh += (k + 1) * ((int)s_top_y[8 + k] - t0);
                Vv += (k + 1) * ((int)s_left_y[8 + k] - l0);
            }
            s_pl_y[0] = 16 * ((int)s_left_y[15] + (int)s_top_y[15]);
            s_pl_y[1] = (5 * Hh + 32) >> 6;
            s_pl_y[2] = (5 * Vv + 32) >> 6;

            int Hu = 0, Vu = 0, Hv = 0, Vv2 = 0;
            for (int k = 0; k < 4; k++) {
                int tu0 = (k == 3) ? (int)s_tl_u : (int)s_top_u[2 - k];
                int lu0 = (k == 3) ? (int)s_tl_u : (int)s_left_u[2 - k];
                int tv0 = (k == 3) ? (int)s_tl_v : (int)s_top_v[2 - k];
                int lv0 = (k == 3) ? (int)s_tl_v : (int)s_left_v[2 - k];
                Hu += (k + 1) * ((int)s_top_u[4 + k] - tu0);
                Vu += (k + 1) * ((int)s_left_u[4 + k] - lu0);
                Hv += (k + 1) * ((int)s_top_v[4 + k] - tv0);
                Vv2 += (k + 1) * ((int)s_left_v[4 + k] - lv0);
            }
            s_pl_u[0] = 16 * ((int)s_left_u[7] + (int)s_top_u[7]);
            s_pl_u[1] = (34 * Hu + 32) >> 6;
            s_pl_u[2] = (34 * Vu + 32) >> 6;
            s_pl_v[0] = 16 * ((int)s_left_v[7] + (int)s_top_v[7]);
            s_pl_v[1] = (34 * Hv + 32) >> 6;
            s_pl_v[2] = (34 * Vv2 + 32) >> 6;
        }
        for (int qy = 0; qy < 2; qy++) {
            for (int qx = 0; qx < 2; qx++) {
                int qi = qy * 2 + qx;
                int has_t = (mb_y > 0), has_l = (mb_x > 0);
                int use_t = has_t && (qi != 2 || !has_l);
                int use_l = has_l && (qi != 1 || !has_t);
                int su = 0, sv = 0;
                if (use_t && use_l) {
                    for (int i = 0; i < 4; i++) {
                        su += s_top_u[qx * 4 + i] + s_left_u[qy * 4 + i];
                        sv += s_top_v[qx * 4 + i] + s_left_v[qy * 4 + i];
                    }
                    s_u_dc[qi] = (su + 4) >> 3; s_v_dc[qi] = (sv + 4) >> 3;
                } else if (use_t) {
                    for (int i = 0; i < 4; i++) { su += s_top_u[qx * 4 + i]; sv += s_top_v[qx * 4 + i]; }
                    s_u_dc[qi] = (su + 2) >> 2; s_v_dc[qi] = (sv + 2) >> 2;
                } else if (use_l) {
                    for (int i = 0; i < 4; i++) { su += s_left_u[qy * 4 + i]; sv += s_left_v[qy * 4 + i]; }
                    s_u_dc[qi] = (su + 2) >> 2; s_v_dc[qi] = (sv + 2) >> 2;
                } else {
                    s_u_dc[qi] = 128; s_v_dc[qi] = 128;
                }
            }
        }
    }
    __syncthreads();

    int y_bx = ((tid & 1) | ((tid & 4) >> 1)) * 4;
    int y_by = (((tid & 2) >> 1) | ((tid & 8) >> 2)) * 4;
    int y_gx = mb_x * 16 + y_bx, y_gy = mb_y * 16 + y_by;
    int is_cr = (tid >= 20) ? 1 : 0;
    int cb = tid & 3;
    int c_bx = (cb & 1) * 4, c_by = (cb >> 1) * 4;
    int c_gx = mb_x * 8 + c_bx, c_gy = mb_y * 8 + c_by;

    int pred[16], res[16], dq[16];
    int s_dc_loc = 0, s_m1_loc = 0, s_m2_loc = 0, s_pl_loc = 0;
    if (tid < 16) {
        int dc = s_dc_y;
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int sv = (int)src_y[(y_gy + r) * w + (y_gx + c)];
                s_src_y[(y_by + r) * 16 + (y_bx + c)] = (uint8_t)sv;
                res[r * 4 + c] = sv - dc;
            }
        }
        s_dc_loc = satd4x4(res);
        if (mb_y > 0) {
            #pragma unroll
            for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++)
                res[r * 4 + c] = (int)s_src_y[(y_by + r) * 16 + (y_bx + c)] - (int)s_top_y[y_bx + c];
            s_m1_loc = satd4x4(res); // V (mode 0)
        }
        if (mb_x > 0) {
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                int lv = (int)s_left_y[y_by + r];
                for (int c = 0; c < 4; c++)
                    res[r * 4 + c] = (int)s_src_y[(y_by + r) * 16 + (y_bx + c)] - lv;
            }
            s_m2_loc = satd4x4(res); // H (mode 1)
        }
        if (mb_x > 0 && mb_y > 0) {
            int pa = s_pl_y[0], pb = s_pl_y[1], pc = s_pl_y[2];
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                int dy = y_by + r - 7;
                for (int c = 0; c < 4; c++) {
                    int pv = clampi((pa + pb * (y_bx + c - 7) + pc * dy + 16) >> 5, 0, 255);
                    res[r * 4 + c] = (int)s_src_y[(y_by + r) * 16 + (y_bx + c)] - pv;
                }
            }
            s_pl_loc = satd4x4(res); // Plane (mode 3)
        }
    } else if (tid < 24) {
        int dc = is_cr ? s_v_dc[cb] : s_u_dc[cb];
        const uint8_t *tl = is_cr ? s_left_v : s_left_u;
        const uint8_t *tt = is_cr ? s_top_v : s_top_u;
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int sv = (int)src_uv[(c_gy + r) * w + (c_gx + c) * 2 + is_cr];
                dq[r * 4 + c] = sv;
                res[r * 4 + c] = sv - dc;
            }
        }
        s_dc_loc = satd4x4(res); // Chroma DC (mode 0)
        if (mb_x > 0) {
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                int lv = (int)tl[c_by + r];
                for (int c = 0; c < 4; c++) res[r * 4 + c] = dq[r * 4 + c] - lv;
            }
            s_m1_loc = satd4x4(res); // Chroma H (mode 1)
        }
        if (mb_y > 0) {
            #pragma unroll
            for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++)
                res[r * 4 + c] = dq[r * 4 + c] - (int)tt[c_bx + c];
            s_m2_loc = satd4x4(res); // Chroma V (mode 2)
        }
        if (mb_x > 0 && mb_y > 0) {
            int pa = is_cr ? s_pl_v[0] : s_pl_u[0];
            int pb = is_cr ? s_pl_v[1] : s_pl_u[1];
            int pc = is_cr ? s_pl_v[2] : s_pl_u[2];
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                int dy = c_by + r - 3;
                for (int c = 0; c < 4; c++) {
                    int pv = clampi((pa + pb * (c_bx + c - 3) + pc * dy + 16) >> 5, 0, 255);
                    res[r * 4 + c] = dq[r * 4 + c] - pv;
                }
            }
            s_pl_loc = satd4x4(res); // Chroma Plane (mode 3)
        }
    }

    #pragma unroll
    for (int off = 1; off <= 8; off <<= 1) {
        s_dc_loc += __shfl_xor_sync(0xFFFFFFFFu, s_dc_loc, off);
        s_m1_loc += __shfl_xor_sync(0xFFFFFFFFu, s_m1_loc, off);
        s_m2_loc += __shfl_xor_sync(0xFFFFFFFFu, s_m2_loc, off);
        s_pl_loc += __shfl_xor_sync(0xFFFFFFFFu, s_pl_loc, off);
    }
    int c_dc = __shfl_sync(0xFFFFFFFFu, s_dc_loc, 16);
    int c_h  = __shfl_sync(0xFFFFFFFFu, s_m1_loc, 16);
    int c_v  = __shfl_sync(0xFFFFFFFFu, s_m2_loc, 16);
    int c_pl = __shfl_sync(0xFFFFFFFFu, s_pl_loc, 16);

    if (tid == 0) {
        uint8_t bm = 2;
        int best = s_dc_loc;
        if (mb_y > 0 && s_m1_loc < best) { best = s_m1_loc; bm = 0; }
        if (mb_x > 0 && s_m2_loc < best) { best = s_m2_loc; bm = 1; }
        if (mb_x > 0 && mb_y > 0 && s_pl_loc < best) { best = s_pl_loc; bm = 3; }
        s_ymode = bm;
        s_best_i16 = best;

        uint8_t cm = 0;
        int cbest = c_dc;
        if (mb_x > 0 && c_h < cbest) { cbest = c_h; cm = 1; }
        if (mb_y > 0 && c_v < cbest) { cbest = c_v; cm = 2; }
        if (mb_x > 0 && mb_y > 0 && c_pl < cbest) { cm = 3; }
        s_cmode = cm;
    }
    __syncthreads();

    int qp_mod = qp % 6, qp_div = qp / 6;
    int qpc_mod = qpc % 6, qpc_div = qpc / 6;
    int i4_won = 0;
    int i8_won = 0;
    int lam = (int)(0.6f * exp2f((float)(qp - 12) / 6.0f) + 0.5f);
    if (lam < 1) lam = 1;

    if (ALLOW_I8) {
        int best_i16 = s_best_i16;
        int i8_cost_accum = lam * 4;
        if (best_i16 > lam * 24) {
            int q = 0;
            for (; q < 4; q++) {
                int bx8 = q & 1, by8 = q >> 1;
                int bx = bx8 * 8, by = by8 * 8;
                int have_l = (bx8 > 0) ? 1 : (mb_x > 0);
                int have_t = (by8 > 0) ? 1 : (mb_y > 0);
                int have_tr = (by8 == 0) ? ((bx8 == 0) ? (mb_y > 0) : (mb_y > 0 && mb_x + 1 < mb_w)) : ((bx8 == 0) ? 1 : 0);
                int have_tl = (bx8 > 0 && by8 > 0) ? 1
                            : ((bx8 == 0 && by8 > 0) ? (mb_x > 0)
                            : ((bx8 > 0 && by8 == 0) ? (mb_y > 0)
                            : (mb_x > 0 && mb_y > 0)));
                if (tid == 0) {
                    int T[16], L[8], TL = 128;
                    if (have_t) {
                        for (int i = 0; i < 8; i++) {
                            T[i] = (by8 > 0) ? (int)s_i8_rec[ALLOW_I8 ? ((by - 1) * 16 + bx + i) : 0] : (int)s_top_y[bx + i];
                        }
                        if (have_tr) {
                            for (int i = 0; i < 8; i++) {
                                T[8 + i] = (by8 > 0)
                                    ? (int)s_i8_rec[ALLOW_I8 ? ((by - 1) * 16 + bx + 8 + i) : 0]
                                    : ((bx8 == 0) ? (int)s_top_y[bx + 8 + i] : (int)s_i4_buf[272 + i]);
                            }
                        } else {
                            for (int i = 8; i < 16; i++) T[i] = T[7];
                        }
                    } else {
                        for (int i = 0; i < 16; i++) T[i] = 128;
                    }
                    if (have_l) {
                        for (int i = 0; i < 8; i++) {
                            L[i] = (bx8 > 0) ? (int)s_i8_rec[ALLOW_I8 ? ((by + i) * 16 + (bx - 1)) : 0] : (int)s_left_y[by + i];
                        }
                    } else {
                        for (int i = 0; i < 8; i++) L[i] = 128;
                    }
                    if (have_tl) {
                        TL = (bx8 > 0 && by8 > 0) ? (int)s_i8_rec[ALLOW_I8 ? ((by - 1) * 16 + (bx - 1)) : 0]
                           : ((bx8 == 0 && by8 > 0) ? (int)s_left_y[by - 1]
                           : ((bx8 > 0 && by8 == 0) ? (int)s_top_y[bx - 1] : (int)s_tl_y));
                    }
                    intra8_filter_borders(T, L, TL, have_l, have_t, have_tl, s_i8_TF, s_i8_LF, s_i8_d8);

                    int mode_a = -1, mode_b = -1;
                    if (bx8 > 0) mode_a = (int)s_i8_modes[ALLOW_I8 ? enc_raster_to_z(1, by8 * 2) : 0];
                    else if (mb_x > 0) {
                        uint8_t is_ia = ld_vol_u8(&meta[mb_idx - 1].is_intra, VOLATILE_NEIGH);
                        mode_a = (is_ia == 2) ? (int)ld_vol_u8(&meta[mb_idx - 1].i4_modes[enc_raster_to_z(3, by8 * 2)], VOLATILE_NEIGH) : 2;
                    }
                    if (by8 > 0) mode_b = (int)s_i8_modes[ALLOW_I8 ? enc_raster_to_z(bx8 * 2, 1) : 0];
                    else if (mb_y > 0) {
                        uint8_t is_ib = ld_vol_u8(&meta[mb_idx - mb_w].is_intra, VOLATILE_NEIGH);
                        mode_b = (is_ib == 2) ? (int)ld_vol_u8(&meta[mb_idx - mb_w].i4_modes[enc_raster_to_z(bx8 * 2, 3)], VOLATILE_NEIGH) : 2;
                    }
                    s_p_mpm = (mode_a < 0 || mode_b < 0) ? 2 : (mode_a < mode_b ? mode_a : mode_b);
                }
                __syncwarp();

                int mpm = s_p_mpm;
                int avail = 0;
                if (tid < 9) {
                    if (tid == 0 || tid == 3 || tid == 7) avail = have_t;
                    else if (tid == 1 || tid == 8) avail = have_l;
                    else if (tid == 2) avail = 1;
                    else avail = (have_t && have_l);
                }
                int packed = 0x7fffffff;
                if (avail) {
                    int cost_m = (tid == mpm) ? lam : (4 * lam);
                    for (int sy = 0; sy < 8; sy += 4) {
                        for (int sx = 0; sx < 8; sx += 4) {
                            int sres[16];
                            #pragma unroll
                            for (int py = 0; py < 4; py++) {
                                #pragma unroll
                                for (int px = 0; px < 4; px++) {
                                    int pv = intra8_pred_sample(tid, sx + px, sy + py, s_i8_TF, s_i8_LF, s_i8_d8, have_t, have_l);
                                    sres[py * 4 + px] = (int)s_src_y[(by + sy + py) * 16 + (bx + sx + px)] - pv;
                                }
                            }
                            cost_m += satd4x4(sres);
                        }
                    }
                    packed = (cost_m << 4) | tid;
                }
                int p8 = __shfl_xor_sync(0xFFFFFFFFu, packed, 8); if (p8 < packed) packed = p8;
                int p4 = __shfl_xor_sync(0xFFFFFFFFu, packed, 4); if (p4 < packed) packed = p4;
                int p2 = __shfl_xor_sync(0xFFFFFFFFu, packed, 2); if (p2 < packed) packed = p2;
                int p1 = __shfl_xor_sync(0xFFFFFFFFu, packed, 1); if (p1 < packed) packed = p1;
                int best_p = __shfl_sync(0xFFFFFFFFu, packed, 0);
                int bm = best_p & 15;
                int bcost = best_p >> 4;
                i8_cost_accum += bcost;
                if (i8_cost_accum >= best_i16) break;

                int x_line[8], dct_line[8];
                if (tid < 8) {
                    #pragma unroll
                    for (int c = 0; c < 8; c++) {
                        int pv = intra8_pred_sample(bm, c, tid, s_i8_TF, s_i8_LF, s_i8_d8, have_t, have_l);
                        s_i8_pred[ALLOW_I8 ? (tid * 8 + c) : 0] = (uint8_t)pv;
                        x_line[c] = (int)s_src_y[(by + tid) * 16 + (bx + c)] - pv;
                    }
                    fdct8_1d(x_line, &s_i8_dct[ALLOW_I8 ? (tid * 8) : 0], 1);
                }
                __syncwarp();
                int col_nz = 0;
                if (tid < 8) {
                    #pragma unroll
                    for (int r = 0; r < 8; r++) x_line[r] = s_i8_dct[ALLOW_I8 ? (r * 8 + tid) : 0];
                    fdct8_1d(x_line, dct_line, 1);
                    #pragma unroll
                    for (int r = 0; r < 8; r++) {
                        int dq_v = 0;
                        int ql = quant8_coeff_dq(dct_line[r], r, tid, qp_mod, qp_div, 1, &dq_v);
                        s_i8_zz[ALLOW_I8 ? (q * 64 + c_inv_zig8[(r << 3) | tid]) : 0] = (int16_t)ql;
                        s_i8_dct[ALLOW_I8 ? ((r << 3) | tid) : 0] = dq_v;
                        if (ql != 0) col_nz = 1;
                    }
                }
                int nz8 = (__ballot_sync(0xFFFFFFFFu, (tid < 8) && col_nz) != 0);
                if (nz8) {
                    if (tid < 8) {
                        idct8_1d(&s_i8_dct[ALLOW_I8 ? (tid * 8) : 0], dct_line);
                        #pragma unroll
                        for (int c = 0; c < 8; c++) s_i8_dct[ALLOW_I8 ? (tid * 8 + c) : 0] = dct_line[c];
                    }
                    __syncwarp();
                    if (tid < 8) {
                        #pragma unroll
                        for (int r = 0; r < 8; r++) x_line[r] = s_i8_dct[ALLOW_I8 ? (r * 8 + tid) : 0];
                        idct8_1d(x_line, dct_line);
                        #pragma unroll
                        for (int r = 0; r < 8; r++) {
                            int pv = (int)s_i8_pred[ALLOW_I8 ? (r * 8 + tid) : 0];
                            s_i8_rec[ALLOW_I8 ? ((by + r) * 16 + (bx + tid)) : 0] =
                                (uint8_t)clampi(pv + ((dct_line[r] + 32) >> 6), 0, 255);
                        }
                    }
                } else if (tid < 8) {
                    #pragma unroll
                    for (int c = 0; c < 8; c++) {
                        s_i8_rec[ALLOW_I8 ? ((by + tid) * 16 + (bx + c)) : 0] = s_i8_pred[ALLOW_I8 ? (tid * 8 + c) : 0];
                    }
                }
                if (tid == 0) {
                    if (nz8) s_i8_mask |= (1u << q);
                    for (int sy = 0; sy < 2; sy++) {
                        for (int sx = 0; sx < 2; sx++) {
                            s_i8_modes[ALLOW_I8 ? enc_raster_to_z(bx8 * 2 + sx, by8 * 2 + sy) : 0] = (uint8_t)bm;
                        }
                    }
                }
                __syncwarp();
            }
            if (q == 4 && i8_cost_accum < best_i16) i8_won = 1;
        }
        if (tid == 0) s_best_i8 = i8_won ? i8_cost_accum : best_i16;
        __syncwarp();
    }

    if (ALLOW_I4) {
        uint8_t *s_rec_y = &s_i4_buf[0];
        uint8_t *s_i4_modes = &s_i4_buf[256];
        const uint8_t *s_tr_y = &s_i4_buf[272];
        uint8_t *s_D = &s_i4_buf[280]; // [0..3]=L[3..0], [4]=TL, [5..12]=T[0..7], [13]=DC
        int best_i16 = (ALLOW_I8 && i8_won) ? s_best_i8 : s_best_i16;
        int i4_cost_accum = lam * 12;

        if (best_i16 > lam * 28) {
            int b = 0;
            for (; b < 16; b++) {
                int bx4 = ((b & 1) | ((b & 4) >> 1));
                int by4 = (((b & 2) >> 1) | ((b & 8) >> 2));
                int bx = bx4 * 4, by = by4 * 4;
                int have_l = (bx4 > 0) ? 1 : (mb_x > 0);
                int have_t = (by4 > 0) ? 1 : (mb_y > 0);
                int have_tr;
                if (by4 == 0) {
                    have_tr = (bx4 < 3) ? (mb_y > 0) : (mb_y > 0 && mb_x + 1 < mb_w);
                } else if (bx4 == 3 || (bx4 == 1 && by4 == 1) || (bx4 == 1 && by4 == 3)) {
                    have_tr = 0;
                } else {
                    have_tr = 1;
                }
                int have_tl;
                if (bx4 > 0 && by4 > 0) have_tl = 1;
                else if (bx4 == 0 && by4 > 0) have_tl = (mb_x > 0);
                else if (bx4 > 0 && by4 == 0) have_tl = (mb_y > 0);
                else have_tl = (mb_x > 0 && mb_y > 0);

                if (tid < 4) {
                    s_D[5 + tid] = have_t
                        ? ((by4 > 0) ? s_rec_y[(by - 1) * 16 + bx + tid] : s_top_y[bx + tid]) : 128;
                    s_D[3 - tid] = have_l
                        ? ((bx4 > 0) ? s_rec_y[(by + tid) * 16 + (bx - 1)] : s_left_y[by + tid]) : 128;
                    if (have_t && have_tr) {
                        s_D[9 + tid] = (by4 > 0) ? s_rec_y[(by - 1) * 16 + bx + 4 + tid]
                                                 : ((bx4 < 3) ? s_top_y[bx + 4 + tid] : s_tr_y[tid]);
                    }
                }
                __syncwarp();
                if (tid == 0) {
                    if (!have_t || !have_tr) {
                        uint8_t fill_tr = have_t ? s_D[8] : 128;
                        s_D[9] = s_D[10] = s_D[11] = s_D[12] = fill_tr;
                    }
                    if (have_tl) {
                        s_D[4] = (bx4 > 0 && by4 > 0) ? s_rec_y[(by - 1) * 16 + (bx - 1)]
                               : ((bx4 == 0 && by4 > 0) ? s_left_y[by - 1]
                               : ((bx4 > 0 && by4 == 0) ? s_top_y[bx - 1] : s_tl_y));
                    } else {
                        s_D[4] = 128;
                    }
                    int st = (int)s_D[5] + s_D[6] + s_D[7] + s_D[8];
                    int sl = (int)s_D[0] + s_D[1] + s_D[2] + s_D[3];
                    s_D[13] = (uint8_t)((have_t && have_l) ? ((st + sl + 4) >> 3)
                                      : (have_t ? ((st + 2) >> 2)
                                      : (have_l ? ((sl + 2) >> 2) : 128)));

                    int mode_a = -1, mode_b = -1;
                    if (bx4 > 0) mode_a = (int)s_i4_modes[enc_raster_to_z(bx4 - 1, by4)];
                    else if (mb_x > 0) {
                        uint8_t is_ia = ld_vol_u8(&meta[mb_idx - 1].is_intra, VOLATILE_NEIGH);
                        mode_a = (is_ia == 2) ? (int)ld_vol_u8(&meta[mb_idx - 1].i4_modes[enc_raster_to_z(3, by4)], VOLATILE_NEIGH) : 2;
                    }
                    if (by4 > 0) mode_b = (int)s_i4_modes[enc_raster_to_z(bx4, by4 - 1)];
                    else if (mb_y > 0) {
                        uint8_t is_ib = ld_vol_u8(&meta[mb_idx - mb_w].is_intra, VOLATILE_NEIGH);
                        mode_b = (is_ib == 2) ? (int)ld_vol_u8(&meta[mb_idx - mb_w].i4_modes[enc_raster_to_z(bx4, 3)], VOLATILE_NEIGH) : 2;
                    }
                    s_p_mpm = (mode_a < 0 || mode_b < 0) ? 2 : (mode_a < mode_b ? mode_a : mode_b);
                }
                __syncwarp();

                int mpm = s_p_mpm;
                int avail = 0;
                if (tid < 9) {
                    if (tid == 0 || tid == 3 || tid == 7) avail = have_t;
                    else if (tid == 1 || tid == 8) avail = have_l;
                    else if (tid == 2) avail = 1;
                    else avail = (have_t && have_l);
                }
                int packed = 0x7fffffff;
                if (avail) {
                    #pragma unroll
                    for (int p = 0; p < 16; p++) {
                        uint32_t pk = c_i4_pred_lut[tid][p];
                        int pv = ((int)((pk >> 12) & 7u) * (int)s_D[pk & 15u]
                                + (int)((pk >> 15) & 3u) * (int)s_D[(pk >> 4) & 15u]
                                + (int)((pk >> 17) & 1u) * (int)s_D[(pk >> 8) & 15u]
                                + (int)((pk >> 18) & 1u) * 2) >> 2;
                        res[p] = (int)s_src_y[(by + (p >> 2)) * 16 + (bx + (p & 3))] - pv;
                    }
                    int cost_m = satd4x4(res) + ((tid == mpm) ? lam : (4 * lam));
                    packed = (cost_m << 4) | tid;
                }
                int p8 = __shfl_xor_sync(0xFFFFFFFFu, packed, 8); if (p8 < packed) packed = p8;
                int p4 = __shfl_xor_sync(0xFFFFFFFFu, packed, 4); if (p4 < packed) packed = p4;
                int p2 = __shfl_xor_sync(0xFFFFFFFFu, packed, 2); if (p2 < packed) packed = p2;
                int p1 = __shfl_xor_sync(0xFFFFFFFFu, packed, 1); if (p1 < packed) packed = p1;
                int best_p = __shfl_sync(0xFFFFFFFFu, packed, 0);
                int bm = best_p & 15;
                int bcost = best_p >> 4;
                i4_cost_accum += bcost;
                if (i4_cost_accum >= best_i16) break;

                int pr = tid >> 2, pc = tid & 3;
                int my_pred = 0, my_res = 0;
                if (tid < 16) {
                    uint32_t pk = c_i4_pred_lut[bm][tid];
                    my_pred = ((int)((pk >> 12) & 7u) * (int)s_D[pk & 15u]
                             + (int)((pk >> 15) & 3u) * (int)s_D[(pk >> 4) & 15u]
                             + (int)((pk >> 17) & 1u) * (int)s_D[(pk >> 8) & 15u]
                             + (int)((pk >> 18) & 1u) * 2) >> 2;
                    my_res = (int)s_src_y[(by + pr) * 16 + (bx + pc)] - my_pred;
                }
                int dct_c = fdct4x4_shfl(tid, my_res);
                int qlvl = 0, dq_c = 0;
                if (tid < 16) {
                    int pc_i = ((pr & 1) == 0 && (pc & 1) == 0) ? 0 : (((pr & 1) && (pc & 1)) ? 1 : 2);
                    int qbits = 15 + qp_div;
                    int f = (1 << qbits) / 3;
                    int sgn = dct_c < 0 ? -1 : 1;
                    int aval = dct_c < 0 ? -dct_c : dct_c;
                    int lvl = (aval * c_MF[qp_mod][pc_i] + f) >> qbits;
                    if (lvl > 2047) lvl = 2047;
                    qlvl = sgn * lvl;
                    s_zz[b][c_inv_zig[tid]] = (int16_t)qlvl;
                    dq_c = (qlvl * c_V[qp_mod][pc_i]) << qp_div;
                }
                int nz4 = (__ballot_sync(0xFFFFFFFFu, (tid < 16) && (qlvl != 0)) != 0);
                if (nz4) {
                    int diff_c = idct4x4_shfl(tid, dq_c);
                    if (tid < 16) my_pred = clampi(my_pred + diff_c, 0, 255);
                }
                if (tid < 16) s_rec_y[(by + pr) * 16 + (bx + pc)] = (uint8_t)my_pred;
                if (tid == 0) {
                    if (nz4) s_i4_mask |= (1u << b);
                    s_i4_modes[b] = (uint8_t)bm;
                }
                __syncwarp();
            }
            if (b == 16 && i4_cost_accum < best_i16) {
                i4_won = 1;
                i8_won = 0;
            }
        }
    }

    int keep_nxn = i4_won || i8_won;
    int has_nz = 0;
    if (tid < 16) {
        if (i4_won) {
            has_nz = (int)((s_i4_mask >> tid) & 1u);
        } else if (i8_won) {
            has_nz = 0;
        } else {
            int bm = (int)s_ymode;
            int dc = s_dc_y, pa = s_pl_y[0], pb = s_pl_y[1], pc = s_pl_y[2];
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                int lv = (int)s_left_y[y_by + r];
                int dy = y_by + r - 7;
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    int p = (bm == 0) ? (int)s_top_y[y_bx + c]
                          : (bm == 1) ? lv
                          : (bm == 3) ? clampi((pa + pb * (y_bx + c - 7) + pc * dy + 16) >> 5, 0, 255)
                          : dc;
                    pred[r * 4 + c] = p;
                    res[r * 4 + c] = (int)s_src_y[(y_by + r) * 16 + (y_bx + c)] - p;
                }
            }
            forward_dct4x4(res);
            s_y_dc[(y_by >> 2) * 4 + (y_bx >> 2)] = res[0];

            int qbits = 15 + qp_div;
            int f = (1 << qbits) / 3;
            dq[0] = 0;
            s_zz[tid][0] = 0;
            #pragma unroll
            for (int k = 1; k < 16; k++) {
                int rc = zig16[k];
                int pc_i = pos_class(rc);
                int val = res[rc];
                int sgn = val < 0 ? -1 : 1;
                int aval = val < 0 ? -val : val;
                int lvl = (aval * c_MF[qp_mod][pc_i] + f) >> qbits;
                if (lvl > 2047) lvl = 2047;
                int qlvl = sgn * lvl;
                s_zz[tid][k] = (int16_t)qlvl;
                if (qlvl != 0) has_nz = 1;
                dq[rc] = (qlvl * c_V[qp_mod][pc_i]) << qp_div;
            }
        }
    } else if (tid < 24) {
        int cm = (int)s_cmode;
        int dc = is_cr ? s_v_dc[cb] : s_u_dc[cb];
        const uint8_t *tl = is_cr ? s_left_v : s_left_u;
        const uint8_t *tt = is_cr ? s_top_v : s_top_u;
        int pa = is_cr ? s_pl_v[0] : s_pl_u[0];
        int pb = is_cr ? s_pl_v[1] : s_pl_u[1];
        int pc = is_cr ? s_pl_v[2] : s_pl_u[2];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            int lv = (int)tl[c_by + r];
            int dy = c_by + r - 3;
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int p = (cm == 1) ? lv
                      : (cm == 2) ? (int)tt[c_bx + c]
                      : (cm == 3) ? clampi((pa + pb * (c_bx + c - 3) + pc * dy + 16) >> 5, 0, 255)
                      : dc;
                int sv = (int)src_uv[(c_gy + r) * w + (c_gx + c) * 2 + is_cr];
                pred[r * 4 + c] = p;
                res[r * 4 + c] = sv - p;
            }
        }
        forward_dct4x4(res);
        s_c_dc[is_cr * 4 + cb] = res[0];

        int qbits = 15 + qpc_div;
        int f = (1 << qbits) / 3;
        dq[0] = 0;
        s_zz[tid][0] = 0;
        #pragma unroll
        for (int k = 1; k < 16; k++) {
            int rc = zig16[k];
            int pc_i = pos_class(rc);
            int val = res[rc];
            int sgn = val < 0 ? -1 : 1;
            int aval = val < 0 ? -val : val;
            int lvl = (aval * c_MF[qpc_mod][pc_i] + f) >> qbits;
            if (lvl > 2047) lvl = 2047;
            int qlvl = sgn * lvl;
            s_zz[tid][k] = (int16_t)qlvl;
            if (qlvl != 0) has_nz = 1;
            dq[rc] = (qlvl * c_V[qpc_mod][pc_i]) << qpc_div;
        }
    }

    if (qp >= 14) {
        int ds = ((tid < 16 && !keep_nxn && has_nz) || (tid >= 16 && tid < 24 && has_nz)) ? decimate_score4(s_zz[tid], 1) : 0;
        int q_ds = ds;
        q_ds += __shfl_xor_sync(0xFFFFFFFFu, q_ds, 1);
        q_ds += __shfl_xor_sync(0xFFFFFFFFu, q_ds, 2);
        int luma_ds = (tid < 16) ? q_ds : 0;
        luma_ds += __shfl_xor_sync(0xFFFFFFFFu, luma_ds, 4);
        luma_ds += __shfl_xor_sync(0xFFFFFFFFu, luma_ds, 8);
        if (!keep_nxn && tid < 16 && has_nz && luma_ds < 6) {
            has_nz = 0;
            #pragma unroll
            for (int k = 0; k < 16; k++) dq[k] = 0;
        } else if (tid >= 16 && tid < 24 && has_nz && q_ds < 7) {
            has_nz = 0;
            #pragma unroll
            for (int k = 0; k < 16; k++) dq[k] = 0;
        }
    }
    __syncthreads();

    if (tid == 0) {
        if (!keep_nxn) {
            int dc_h[16];
            hadamard4x4_fwd(s_y_dc, dc_h);
            int qdc[16];
            int qbits_dc = 16 + qp_div;
            int f_dc = (1 << qbits_dc) / 3;
            #pragma unroll
            for (int k = 0; k < 16; k++) {
                int rc = zig16[k];
                int val = dc_h[rc];
                int sgn = val < 0 ? -1 : 1;
                int aval = val < 0 ? -val : val;
                int lvl = (aval * c_MF[qp_mod][0] + f_dc) >> qbits_dc;
                if (lvl > 2047) lvl = 2047;
                int qlvl = sgn * lvl;
                s_zz[24][k] = (int16_t)qlvl;
                qdc[rc] = qlvl;
            }
            int w_h[16];
            hadamard4x4_inv(qdc, w_h);
            int ls = 16 * c_V[qp_mod][0];
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                if (qp_div >= 6) s_y_dc[i] = (w_h[i] * ls) << (qp_div - 6);
                else s_y_dc[i] = (w_h[i] * ls + (1 << (5 - qp_div))) >> (6 - qp_div);
            }
        }
    } else if (tid == 16 || tid == 20) {
        int c_idx = (tid == 20) ? 1 : 0;
        int off = c_idx * 4;
        int d0 = s_c_dc[off + 0], d1 = s_c_dc[off + 1];
        int d2 = s_c_dc[off + 2], d3 = s_c_dc[off + 3];
        int h[4] = {d0 + d1 + d2 + d3, d0 - d1 + d2 - d3, d0 + d1 - d2 - d3, d0 - d1 - d2 + d3};
        int qdc[4];
        int qbits_dc = 16 + qpc_div;
        int f_dc = (1 << qbits_dc) / 3;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int v = h[i];
            int sgn = v < 0 ? -1 : 1;
            int av = v < 0 ? -v : v;
            int lvl = (av * c_MF[qpc_mod][0] + f_dc) >> qbits_dc;
            if (lvl > 2047) lvl = 2047;
            qdc[i] = sgn * lvl;
            s_zz[25 + c_idx][i] = (int16_t)qdc[i];
        }
        for (int i = 4; i < 16; i++) s_zz[25 + c_idx][i] = 0;
        int w0 = qdc[0] + qdc[1] + qdc[2] + qdc[3];
        int w1 = qdc[0] - qdc[1] + qdc[2] - qdc[3];
        int w2 = qdc[0] + qdc[1] - qdc[2] - qdc[3];
        int w3 = qdc[0] - qdc[1] - qdc[2] + qdc[3];
        int ls = 16 * c_V[qpc_mod][0];
        s_c_dc[off + 0] = ((w0 * ls) << qpc_div) >> 5;
        s_c_dc[off + 1] = ((w1 * ls) << qpc_div) >> 5;
        s_c_dc[off + 2] = ((w2 * ls) << qpc_div) >> 5;
        s_c_dc[off + 3] = ((w3 * ls) << qpc_div) >> 5;
    }
    __syncthreads();

    if (ALLOW_I4 && i4_won) {
        const uint8_t *s_rec_y = &s_i4_buf[0];
        const uint8_t *s_i4_modes = &s_i4_buf[256];
        for (int idx = tid; idx < 256; idx += 32) {
            int r = idx >> 4, c = idx & 15;
            recon_y[(mb_y * 16 + r) * w + (mb_x * 16 + c)] = s_rec_y[idx];
        }
        if (tid < 16) meta[mb_idx].i4_modes[tid] = s_i4_modes[tid];
    } else if (ALLOW_I8 && i8_won) {
        for (int idx = tid; idx < 256; idx += 32) {
            int r = idx >> 4, c = idx & 15;
            recon_y[(mb_y * 16 + r) * w + (mb_x * 16 + c)] = s_i8_rec[ALLOW_I8 ? idx : 0];
        }
        if (tid < 16) meta[mb_idx].i4_modes[tid] = s_i8_modes[ALLOW_I8 ? tid : 0];
    } else if (tid < 16) {
        dq[0] = s_y_dc[(y_by >> 2) * 4 + (y_bx >> 2)];
        inverse_dct4x4_add_clip(dq, pred, &recon_y[y_gy * w + y_gx], w);
    }
    if (tid >= 16 && tid < 24) {
        dq[0] = s_c_dc[is_cr * 4 + cb];
        uint8_t *dst_c = is_cr ? recon_v : recon_u;
        inverse_dct4x4_add_clip(dq, pred, &dst_c[c_gy * cw + c_gx], cw);
    }

    uint32_t ballot24 = __ballot_sync(0xFFFFFFFFu, (tid < 24) && has_nz);
    if (tid == 0) {
        int cb_dc_nz = (s_zz[25][0] | s_zz[25][1] | s_zz[25][2] | s_zz[25][3]) != 0;
        int cr_dc_nz = (s_zz[26][0] | s_zz[26][1] | s_zz[26][2] | s_zz[26][3]) != 0;
        uint32_t c_mask = (ballot24 & 0x00FF0000u) | (cb_dc_nz ? (1u << 25) : 0u) | (cr_dc_nz ? (1u << 26) : 0u);
        int any_c_ac = (ballot24 & 0x00FF0000u) != 0;
        int any_c_dc = cb_dc_nz || cr_dc_nz;
        uint8_t cbp_chroma = any_c_ac ? 2 : (any_c_dc ? 1 : 0);

        uint32_t mask, num_slots;
        uint8_t cbp_luma;
        if (ALLOW_I8 && i8_won) {
            uint32_t luma8 = s_i8_mask & 0x0Fu;
            cbp_luma = (uint8_t)luma8;
            mask = luma8 | c_mask;
            meta[mb_idx].luma_nz_mask = (uint16_t)(((luma8 & 1u) ? 0x000Fu : 0u) | ((luma8 & 2u) ? 0x00F0u : 0u) |
                                                   ((luma8 & 4u) ? 0x0F00u : 0u) | ((luma8 & 8u) ? 0xF000u : 0u));
            meta[mb_idx].transform_8x8 = 1;
            num_slots = 4u * (uint32_t)__popc(luma8) + (uint32_t)__popc(c_mask);
        } else {
            mask = (ballot24 & 0x0000FFFFu) | c_mask;
            int y_dc_nz = 0;
            if (!i4_won) {
                for (int k = 0; k < 16; k++) if (s_zz[24][k] != 0) y_dc_nz = 1;
                if (y_dc_nz) mask |= (1u << 24);
            }
            cbp_luma = i4_won
                ? (uint8_t)(((mask & 0x000Fu) ? 1 : 0) | ((mask & 0x00F0u) ? 2 : 0) |
                            ((mask & 0x0F00u) ? 4 : 0) | ((mask & 0xF000u) ? 8 : 0))
                : ((mask & 0xFFFFu) ? 15 : 0);
            meta[mb_idx].luma_nz_mask = (uint16_t)(mask & 0xFFFFu);
            meta[mb_idx].transform_8x8 = 0;
            num_slots = (uint32_t)__popc(mask);
        }

        meta[mb_idx].mvx = 0;
        meta[mb_idx].mvy = 0;
        meta[mb_idx].is_intra = keep_nxn ? 2 : 1;
        meta[mb_idx].mb_mode = keep_nxn ? 0 : s_ymode;
        meta[mb_idx].qp = (uint8_t)qp;
        meta[mb_idx].chroma_mode = s_cmode;
        meta[mb_idx].cbp_luma = cbp_luma;
        meta[mb_idx].cbp_chroma = cbp_chroma;
        meta[mb_idx].block_mask = mask;

        uint32_t off = num_slots > 0 ? atomicAdd(nz_count, num_slots) : 0;
        meta[mb_idx].coeff_offset = off;
        s_nz_mask = mask;
        s_coeff_off = off;
    }
    __syncthreads();

    uint32_t mask = s_nz_mask;
    if (mask != 0) {
        if (ALLOW_I8 && i8_won) {
            pack_8x8_nz_blocks(nz_blocks, s_coeff_off, mask, s_i8_zz, s_zz, tid);
        } else {
            static const uint8_t c_order_i[27] = {
                1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,
                19,20,21,22, 23,24,25,26, 0,17,18
            };
            if (tid < 27 && ((mask >> tid) & 1u)) {
                int my_ord = c_order_i[tid];
                int rank = 0;
                for (int blk = 0; blk < 27; blk++) {
                    if (((mask >> blk) & 1u) && c_order_i[blk] < my_ord) rank++;
                }
                uint32_t dst_idx = (s_coeff_off + (uint32_t)rank) * 16u;
                #pragma unroll
                for (int k = 0; k < 16; k++) nz_blocks[dst_idx + k] = s_zz[tid][k];
            }
        }
    }
}

template<int ALLOW_I4, int ALLOW_I8, int CHECK_MARKED>
__device__ __forceinline__ void intra_mb_diag_launch(
    const uint8_t * __restrict__ src_y,
    const uint8_t * __restrict__ src_uv,
    uint8_t * __restrict__ recon_y,
    uint8_t * __restrict__ recon_u,
    uint8_t * __restrict__ recon_v,
    Cu264EncMbMeta * __restrict__ meta,
    int16_t * __restrict__ nz_blocks,
    uint32_t * __restrict__ nz_count,
    int w, int h, int mb_w, int mb_h, int wave_idx, const uint32_t * __restrict__ d_qp
) {
    int k_idx = blockIdx.x;
    int mb_x, mb_y;
    if (ALLOW_I4 || ALLOW_I8) {
        int y_min = wave_idx - (mb_w - 1);
        int min_my = (y_min > 0) ? ((y_min + 1) >> 1) : 0;
        mb_y = min_my + k_idx;
        mb_x = wave_idx - 2 * mb_y;
    } else {
        mb_x = wave_idx - k_idx;
        mb_y = k_idx;
        if (wave_idx >= mb_w) {
            mb_x = (mb_w - 1) - k_idx;
            mb_y = wave_idx - mb_x;
        }
    }
    if (mb_x < 0 || mb_x >= mb_w || mb_y < 0 || mb_y >= mb_h) return;
    if (CHECK_MARKED && !meta[mb_y * mb_w + mb_x].is_intra) return;
    intra_mb_step<ALLOW_I4, ALLOW_I8, 0>(src_y, src_uv, recon_y, recon_u, recon_v, meta, nz_blocks, nz_count, w, h, mb_w, mb_h, mb_x, mb_y, d_qp);
}

template<int ALLOW_I4, int ALLOW_I8, int CHECK_MARKED>
__device__ __forceinline__ void intra_mb_persistent_loop(
    const uint8_t * __restrict__ src_y,
    const uint8_t * __restrict__ src_uv,
    uint8_t * __restrict__ recon_y,
    uint8_t * __restrict__ recon_u,
    uint8_t * __restrict__ recon_v,
    Cu264EncMbMeta * __restrict__ meta,
    int16_t * __restrict__ nz_blocks,
    uint32_t * __restrict__ nz_count,
    int w, int h, int mb_w, int mb_h, const uint32_t * __restrict__ d_qp,
    uint32_t *wave_state
) {
    __shared__ int s_row;
    int tid = (int)threadIdx.x;
    uint32_t *row_next = &wave_state[0];
    uint32_t *row_prog = &wave_state[1];

    int mb_y = (int)blockIdx.x;
    while (mb_y < mb_h) {
        for (int mb_x = 0; mb_x < mb_w; mb_x++) {
            int mb_idx = mb_y * mb_w + mb_x;
            if (CHECK_MARKED && !meta[mb_idx].is_intra) {
                __syncthreads();
                if (tid == 0) atomicExch(&row_prog[mb_y], (uint32_t)(mb_x + 1));
                continue;
            }
            if (mb_y > 0) {
                if (tid == 0) {
                    int need = ((ALLOW_I4 || ALLOW_I8) && (mb_x + 1 < mb_w)) ? (mb_x + 2) : (mb_x + 1);
                    while ((int)atomicAdd(&row_prog[mb_y - 1], 0u) < need) {}
                }
                __syncthreads();
            }
            intra_mb_step<ALLOW_I4, ALLOW_I8, 1>(
                src_y, src_uv, recon_y, recon_u, recon_v,
                meta, nz_blocks, nz_count, w, h, mb_w, mb_h, mb_x, mb_y, d_qp
            );
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                atomicExch(&row_prog[mb_y], (uint32_t)(mb_x + 1));
            }
        }
        if (tid == 0) s_row = (int)atomicAdd(row_next, 1u);
        __syncthreads();
        mb_y = s_row;
    }
}

extern "C" __global__ void k_iframe_diag(
    const uint8_t * __restrict__ src_y,
    const uint8_t * __restrict__ src_uv,
    uint8_t * __restrict__ recon_y,
    uint8_t * __restrict__ recon_u,
    uint8_t * __restrict__ recon_v,
    Cu264EncMbMeta * __restrict__ meta,
    int16_t * __restrict__ nz_blocks,
    uint32_t * __restrict__ nz_count,
    int w, int h, int mb_w, int mb_h, int step, const uint32_t * __restrict__ d_qp
) {
    intra_mb_diag_launch<1, 0, 0>(src_y, src_uv, recon_y, recon_u, recon_v, meta, nz_blocks, nz_count, w, h, mb_w, mb_h, step, d_qp);
}

extern "C" __global__ void k_iframe_high_diag(
    const uint8_t * __restrict__ src_y,
    const uint8_t * __restrict__ src_uv,
    uint8_t * __restrict__ recon_y,
    uint8_t * __restrict__ recon_u,
    uint8_t * __restrict__ recon_v,
    Cu264EncMbMeta * __restrict__ meta,
    int16_t * __restrict__ nz_blocks,
    uint32_t * __restrict__ nz_count,
    int w, int h, int mb_w, int mb_h, int step, const uint32_t * __restrict__ d_qp
) {
    intra_mb_diag_launch<1, 1, 0>(src_y, src_uv, recon_y, recon_u, recon_v, meta, nz_blocks, nz_count, w, h, mb_w, mb_h, step, d_qp);
}

extern "C" __global__ void k_iframe_high_fast_diag(
    const uint8_t * __restrict__ src_y,
    const uint8_t * __restrict__ src_uv,
    uint8_t * __restrict__ recon_y,
    uint8_t * __restrict__ recon_u,
    uint8_t * __restrict__ recon_v,
    Cu264EncMbMeta * __restrict__ meta,
    int16_t * __restrict__ nz_blocks,
    uint32_t * __restrict__ nz_count,
    int w, int h, int mb_w, int mb_h, int step, const uint32_t * __restrict__ d_qp
) {
    intra_mb_diag_launch<0, 1, 0>(src_y, src_uv, recon_y, recon_u, recon_v, meta, nz_blocks, nz_count, w, h, mb_w, mb_h, step, d_qp);
}

extern "C" __global__ void k_p_intra_diag(
    const uint8_t * __restrict__ src_y,
    const uint8_t * __restrict__ src_uv,
    uint8_t * __restrict__ recon_y,
    uint8_t * __restrict__ recon_u,
    uint8_t * __restrict__ recon_v,
    Cu264EncMbMeta * __restrict__ meta,
    int16_t * __restrict__ nz_blocks,
    uint32_t * __restrict__ nz_count,
    int w, int h, int mb_w, int mb_h, int diag, const uint32_t * __restrict__ d_qp
) {
    intra_mb_diag_launch<0, 0, 1>(src_y, src_uv, recon_y, recon_u, recon_v, meta, nz_blocks, nz_count, w, h, mb_w, mb_h, diag, d_qp);
}

extern "C" __global__ void k_p_intra_high_diag(
    const uint8_t * __restrict__ src_y,
    const uint8_t * __restrict__ src_uv,
    uint8_t * __restrict__ recon_y,
    uint8_t * __restrict__ recon_u,
    uint8_t * __restrict__ recon_v,
    Cu264EncMbMeta * __restrict__ meta,
    int16_t * __restrict__ nz_blocks,
    uint32_t * __restrict__ nz_count,
    int w, int h, int mb_w, int mb_h, int step, const uint32_t * __restrict__ d_qp
) {
    intra_mb_diag_launch<0, 1, 1>(src_y, src_uv, recon_y, recon_u, recon_v, meta, nz_blocks, nz_count, w, h, mb_w, mb_h, step, d_qp);
}

extern "C" __global__ void k_iframe_persistent(
    const uint8_t * __restrict__ src_y,
    const uint8_t * __restrict__ src_uv,
    uint8_t * __restrict__ recon_y,
    uint8_t * __restrict__ recon_u,
    uint8_t * __restrict__ recon_v,
    Cu264EncMbMeta * __restrict__ meta,
    int16_t * __restrict__ nz_blocks,
    uint32_t * __restrict__ nz_count,
    int w, int h, int mb_w, int mb_h, const uint32_t * __restrict__ d_qp,
    uint32_t * __restrict__ wave_state
) {
    intra_mb_persistent_loop<1, 0, 0>(src_y, src_uv, recon_y, recon_u, recon_v, meta, nz_blocks, nz_count, w, h, mb_w, mb_h, d_qp, wave_state);
}

extern "C" __global__ void k_iframe_high_persistent(
    const uint8_t * __restrict__ src_y,
    const uint8_t * __restrict__ src_uv,
    uint8_t * __restrict__ recon_y,
    uint8_t * __restrict__ recon_u,
    uint8_t * __restrict__ recon_v,
    Cu264EncMbMeta * __restrict__ meta,
    int16_t * __restrict__ nz_blocks,
    uint32_t * __restrict__ nz_count,
    int w, int h, int mb_w, int mb_h, const uint32_t * __restrict__ d_qp,
    uint32_t * __restrict__ wave_state
) {
    intra_mb_persistent_loop<1, 1, 0>(src_y, src_uv, recon_y, recon_u, recon_v, meta, nz_blocks, nz_count, w, h, mb_w, mb_h, d_qp, wave_state);
}

extern "C" __global__ void k_iframe_high_fast_persistent(
    const uint8_t * __restrict__ src_y,
    const uint8_t * __restrict__ src_uv,
    uint8_t * __restrict__ recon_y,
    uint8_t * __restrict__ recon_u,
    uint8_t * __restrict__ recon_v,
    Cu264EncMbMeta * __restrict__ meta,
    int16_t * __restrict__ nz_blocks,
    uint32_t * __restrict__ nz_count,
    int w, int h, int mb_w, int mb_h, const uint32_t * __restrict__ d_qp,
    uint32_t * __restrict__ wave_state
) {
    intra_mb_persistent_loop<0, 1, 0>(src_y, src_uv, recon_y, recon_u, recon_v, meta, nz_blocks, nz_count, w, h, mb_w, mb_h, d_qp, wave_state);
}

extern "C" __global__ void k_iframe_i16_persistent(
    const uint8_t * __restrict__ src_y,
    const uint8_t * __restrict__ src_uv,
    uint8_t * __restrict__ recon_y,
    uint8_t * __restrict__ recon_u,
    uint8_t * __restrict__ recon_v,
    Cu264EncMbMeta * __restrict__ meta,
    int16_t * __restrict__ nz_blocks,
    uint32_t * __restrict__ nz_count,
    int w, int h, int mb_w, int mb_h, const uint32_t * __restrict__ d_qp,
    uint32_t * __restrict__ wave_state
) {
    intra_mb_persistent_loop<0, 0, 0>(src_y, src_uv, recon_y, recon_u, recon_v, meta, nz_blocks, nz_count, w, h, mb_w, mb_h, d_qp, wave_state);
}

extern "C" __global__ void k_p_intra_persistent(
    const uint8_t * __restrict__ src_y,
    const uint8_t * __restrict__ src_uv,
    uint8_t * __restrict__ recon_y,
    uint8_t * __restrict__ recon_u,
    uint8_t * __restrict__ recon_v,
    Cu264EncMbMeta * __restrict__ meta,
    int16_t * __restrict__ nz_blocks,
    uint32_t * __restrict__ nz_count,
    int w, int h, int mb_w, int mb_h, const uint32_t * __restrict__ d_qp,
    uint32_t * __restrict__ wave_state
) {
    intra_mb_persistent_loop<0, 0, 1>(src_y, src_uv, recon_y, recon_u, recon_v, meta, nz_blocks, nz_count, w, h, mb_w, mb_h, d_qp, wave_state);
}

extern "C" __global__ void k_p_intra_high_persistent(
    const uint8_t * __restrict__ src_y,
    const uint8_t * __restrict__ src_uv,
    uint8_t * __restrict__ recon_y,
    uint8_t * __restrict__ recon_u,
    uint8_t * __restrict__ recon_v,
    Cu264EncMbMeta * __restrict__ meta,
    int16_t * __restrict__ nz_blocks,
    uint32_t * __restrict__ nz_count,
    int w, int h, int mb_w, int mb_h, const uint32_t * __restrict__ d_qp,
    uint32_t * __restrict__ wave_state
) {
    intra_mb_persistent_loop<0, 1, 1>(src_y, src_uv, recon_y, recon_u, recon_v, meta, nz_blocks, nz_count, w, h, mb_w, mb_h, d_qp, wave_state);
}

/* ── Shared ITU-T H.264 Section 8.7 In-Loop Deblocking Core ── */
__device__ __forceinline__ int raster_to_z(int bx4, int by4) {
    return ((by4 & 2) << 2) | ((bx4 & 2) << 1) | ((by4 & 1) << 1) | (bx4 & 1);
}

template<typename BytePtr>
__device__ __forceinline__ void filter_luma_sample_edge_t(
    BytePtr p3p, BytePtr p2p, BytePtr p1p, BytePtr p0p,
    BytePtr q0p, BytePtr q1p, BytePtr q2p, BytePtr q3p,
    int bS, int alpha, int beta, int tc0
) {
    int p0 = *p0p, q0 = *q0p, p1 = *p1p, q1 = *q1p;
    if (iabs(p0 - q0) >= alpha || iabs(p1 - p0) >= beta || iabs(q1 - q0) >= beta) return;

    int p2 = *p2p, q2 = *q2p;
    int ap = iabs(p2 - p0), aq = iabs(q2 - q0);
    if (bS == 4) {
        int small_gap = (iabs(p0 - q0) < ((alpha >> 2) + 2));
        if (ap < beta && small_gap) {
            int p3 = *p3p;
            *p0p = (uint8_t)((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
            *p1p = (uint8_t)((p2 + p1 + p0 + q0 + 2) >> 2);
            *p2p = (uint8_t)((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);
        } else {
            *p0p = (uint8_t)((2 * p1 + p0 + q1 + 2) >> 2);
        }
        if (aq < beta && small_gap) {
            int q3 = *q3p;
            *q0p = (uint8_t)((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
            *q1p = (uint8_t)((p0 + q0 + q1 + q2 + 2) >> 2);
            *q2p = (uint8_t)((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3);
        } else {
            *q0p = (uint8_t)((2 * q1 + q0 + p1 + 2) >> 2);
        }
    } else {
        int tc = tc0 + (ap < beta ? 1 : 0) + (aq < beta ? 1 : 0);
        int delta = clampi((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3, -tc, tc);
        *p0p = (uint8_t)clampi(p0 + delta, 0, 255);
        *q0p = (uint8_t)clampi(q0 - delta, 0, 255);
        if (ap < beta) {
            int dp1 = clampi((p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1, -tc0, tc0);
            *p1p = (uint8_t)clampi(p1 + dp1, 0, 255);
        }
        if (aq < beta) {
            int dq1 = clampi((q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1, -tc0, tc0);
            *q1p = (uint8_t)clampi(q1 + dq1, 0, 255);
        }
    }
}

__device__ void filter_luma_sample_edge(
    uint8_t *p3p, uint8_t *p2p, uint8_t *p1p, uint8_t *p0p,
    uint8_t *q0p, uint8_t *q1p, uint8_t *q2p, uint8_t *q3p,
    int bS, int alpha, int beta, int tc0
) {
    filter_luma_sample_edge_t<uint8_t *>(p3p, p2p, p1p, p0p, q0p, q1p, q2p, q3p, bS, alpha, beta, tc0);
}

template<typename BytePtr>
__device__ __forceinline__ void filter_chroma_sample_edge_t(
    BytePtr p1p, BytePtr p0p, BytePtr q0p, BytePtr q1p,
    int bS, int alpha, int beta, int tc0
) {
    int p0 = *p0p, q0 = *q0p, p1 = *p1p, q1 = *q1p;
    if (iabs(p0 - q0) >= alpha || iabs(p1 - p0) >= beta || iabs(q1 - q0) >= beta) return;
    if (bS == 4) {
        *p0p = (uint8_t)((2 * p1 + p0 + q1 + 2) >> 2);
        *q0p = (uint8_t)((2 * q1 + q0 + p1 + 2) >> 2);
    } else {
        int tc = tc0 + 1;
        int delta = clampi((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3, -tc, tc);
        *p0p = (uint8_t)clampi(p0 + delta, 0, 255);
        *q0p = (uint8_t)clampi(q0 - delta, 0, 255);
    }
}

__device__ void filter_chroma_sample_edge(
    uint8_t *p1p, uint8_t *p0p, uint8_t *q0p, uint8_t *q1p,
    int bS, int alpha, int beta, int tc0
) {
    filter_chroma_sample_edge_t<uint8_t *>(p1p, p0p, q0p, q1p, bS, alpha, beta, tc0);
}

/* Skewed wavefront step = mb_x + 2 * mb_y guarantees left, top, AND top-right MBs are complete!
 * Parallel 32-thread CTA per active MB: tid 0..15 Luma, 16..23 Chroma U, 24..31 Chroma V. */
__device__ __forceinline__ int enc_deblock_bs(
    int is_mb_edge, int p_intra, int q_intra,
    uint16_t nz_mask_p, uint16_t nz_mask_q,
    int mv_diff, int bz_p, int bz_q
) {
    if (p_intra || q_intra) return is_mb_edge ? 4 : 3;
    if (((nz_mask_p >> bz_p) & 1u) || ((nz_mask_q >> bz_q) & 1u)) return 2;
    return mv_diff ? 1 : 0;
}

/* Deblock thresholds for one edge between MBs with luma QPs qp_p / qp_q (ITU-T 8.7.2.2):
 * luma uses the average QP; chroma averages the per-MB chroma QPs (QPc(qp_p), QPc(qp_q)). */
__device__ __forceinline__ void enc_edge_qp_params(
    int qp_p, int qp_q, int *idxA, int *alpha, int *beta, int *qpc, int *calpha, int *cbeta
) {
    int ia = clampi((qp_p + qp_q + 1) >> 1, 0, 51);
    int qc = (c_chroma_qp[clampi(qp_p, 0, 51)] + c_chroma_qp[clampi(qp_q, 0, 51)] + 1) >> 1;
    *idxA = ia;
    *alpha = c_alpha[ia];
    *beta = c_beta[ia];
    *qpc = qc;
    *calpha = c_alpha[qc];
    *cbeta = c_beta[qc];
}

/* Resolves the effective (decoder-side) QP of every MB: MBs that carry mb_qp_delta (Intra 16x16
 * or I_4x4/Inter with any coded residual) take their own QP; the rest inherit from the previous MB. */
extern "C" __global__ void k_aq_resolve(
    const Cu264EncMbMeta * __restrict__ meta, uint8_t * __restrict__ eff, int n, const uint32_t * __restrict__ d_qp
) {
    __shared__ int s_last[1024];
    int slice_qp = (int)(*d_qp);
    int t = (int)threadIdx.x;
    int chunk = (n + 1023) / 1024;
    int begin = t * chunk;
    int end = begin + chunk;
    if (end > n) end = n;
    int last = -1;
    for (int i = end - 1; i >= begin; i--) {
        if (meta[i].is_intra == 1 || meta[i].cbp_luma || meta[i].cbp_chroma) { last = i; break; }
    }
    s_last[t] = last;
    __syncthreads();
    int carry = -1;
    for (int u = t - 1; u >= 0; u--) {
        if (s_last[u] >= 0) { carry = s_last[u]; break; }
    }
    int cur = (carry >= 0) ? (int)meta[carry].qp : slice_qp;
    for (int i = begin; i < end; i++) {
        if (meta[i].is_intra == 1 || meta[i].cbp_luma || meta[i].cbp_chroma) cur = (int)meta[i].qp;
        eff[i] = (uint8_t)cur;
    }
}

__device__ __forceinline__ int enc_mv_diff(
    const Cu264EncMbMeta &mp, int px4, int py4,
    const Cu264EncMbMeta &mq, int qx4, int qy4
) {
    int p1 = (mp.mb_mode == 1 && py4 >= 2) || (mp.mb_mode == 2 && px4 >= 2);
    int q1 = (mq.mb_mode == 1 && qy4 >= 2) || (mq.mb_mode == 2 && qx4 >= 2);
    int pmx = p1 ? (int)mp.mv1x : (int)mp.mvx;
    int pmy = p1 ? (int)mp.mv1y : (int)mp.mvy;
    int qmx = q1 ? (int)mq.mv1x : (int)mq.mvx;
    int qmy = q1 ? (int)mq.mv1y : (int)mq.mvy;
    return iabs(pmx - qmx) >= 4 || iabs(pmy - qmy) >= 4;
}

template<typename RecPtr>
__device__ __forceinline__ void deblock_enc_mb_step(
    RecPtr rec_y,
    RecPtr rec_u,
    RecPtr rec_v,
    const Cu264EncMbMeta * __restrict__ meta,
    int w, int mb_w, int mb_x, int mb_y, const uint8_t * __restrict__ eff_qp
) {
    int qp_q = (int)eff_qp[mb_y * mb_w + mb_x];
    int idxA, alpha, beta, qpc, calpha, cbeta, do_luma, do_chroma;
    enc_edge_qp_params(qp_q, qp_q, &idxA, &alpha, &beta, &qpc, &calpha, &cbeta);
    do_luma = (alpha > 0 && beta > 0);
    do_chroma = (calpha > 0 && cbeta > 0);

    int tid = (int)threadIdx.x;
    int cw = w >> 1;
    int mb_q = mb_y * mb_w + mb_x;
    Cu264EncMbMeta mq = meta[mb_q];
    int q_intra = (mq.is_intra != 0);
    uint16_t nz_q = mq.luma_nz_mask;
    int blk = (tid < 16) ? (tid >> 2) : ((tid & 7) >> 1);
    int is_v = (tid >= 24) ? 1 : 0;

    // Pass 1: Vertical edges (disjoint rows per tid)
    for (int ex4 = 0; ex4 < 4; ex4++) {
        if (ex4 == 0 && mb_x == 0) continue;
        int is_mb_edge = (ex4 == 0);
        if ((ex4 & 1) && mq.transform_8x8) continue;
        int mb_p = is_mb_edge ? (mb_q - 1) : mb_q;
        enc_edge_qp_params(is_mb_edge ? (int)eff_qp[mb_p] : qp_q, qp_q, &idxA, &alpha, &beta, &qpc, &calpha, &cbeta);
        do_luma = (alpha > 0 && beta > 0);
        do_chroma = (calpha > 0 && cbeta > 0);
        Cu264EncMbMeta mp = is_mb_edge ? meta[mb_p] : mq;
        int p_intra = (mp.is_intra != 0);
        uint16_t nz_p = mp.luma_nz_mask;
        int mv_diff = (!p_intra && !q_intra && (is_mb_edge || (ex4 == 2 && mq.mb_mode == 2)))
            ? enc_mv_diff(mp, is_mb_edge ? 3 : (ex4 - 1), blk, mq, ex4, blk)
            : 0;
        if (!p_intra && !q_intra && nz_p == 0 && nz_q == 0 && !mv_diff) continue;

        int bz_q = raster_to_z(ex4, blk);
        int bz_p = raster_to_z(is_mb_edge ? 3 : (ex4 - 1), blk);
        int bS = enc_deblock_bs(is_mb_edge, p_intra, q_intra, nz_p, nz_q, mv_diff, bz_p, bz_q);
        if (bS > 0) {
            if (tid < 16) {
                if (do_luma) {
                    int tc0 = (bS <= 3) ? (int)c_tc0[idxA][bS - 1] : 0;
                    int gx = mb_x * 16 + ex4 * 4;
                    int gy = mb_y * 16 + tid;
                    RecPtr row = &rec_y[gy * w + gx];
                    filter_luma_sample_edge_t<RecPtr>(
                        &row[-4], &row[-3], &row[-2], &row[-1],
                        &row[0], &row[1], &row[2], &row[3],
                        bS, alpha, beta, tc0
                    );
                }
            } else if ((ex4 & 1) == 0 && do_chroma) {
                int ctc0 = (bS <= 3) ? (int)c_tc0[qpc][bS - 1] : 0;
                int cx = mb_x * 8 + ex4 * 2;
                int cy = mb_y * 8 + (tid & 7);
                RecPtr rc = is_v ? &rec_v[cy * cw + cx] : &rec_u[cy * cw + cx];
                filter_chroma_sample_edge_t<RecPtr>(&rc[-2], &rc[-1], &rc[0], &rc[1], bS, calpha, cbeta, ctc0);
            }
        }
    }

    __syncthreads();

    // Pass 2: Horizontal edges (disjoint columns per tid)
    for (int ey4 = 0; ey4 < 4; ey4++) {
        if (ey4 == 0 && mb_y == 0) continue;
        int is_mb_edge = (ey4 == 0);
        if ((ey4 & 1) && mq.transform_8x8) continue;
        int mb_p = is_mb_edge ? (mb_q - mb_w) : mb_q;
        enc_edge_qp_params(is_mb_edge ? (int)eff_qp[mb_p] : qp_q, qp_q, &idxA, &alpha, &beta, &qpc, &calpha, &cbeta);
        do_luma = (alpha > 0 && beta > 0);
        do_chroma = (calpha > 0 && cbeta > 0);
        Cu264EncMbMeta mp = is_mb_edge ? meta[mb_p] : mq;
        int p_intra = (mp.is_intra != 0);
        uint16_t nz_p = mp.luma_nz_mask;
        int mv_diff = (!p_intra && !q_intra && (is_mb_edge || (ey4 == 2 && mq.mb_mode == 1)))
            ? enc_mv_diff(mp, blk, is_mb_edge ? 3 : (ey4 - 1), mq, blk, ey4)
            : 0;
        if (!p_intra && !q_intra && nz_p == 0 && nz_q == 0 && !mv_diff) continue;

        int bz_q = raster_to_z(blk, ey4);
        int bz_p = raster_to_z(blk, is_mb_edge ? 3 : (ey4 - 1));
        int bS = enc_deblock_bs(is_mb_edge, p_intra, q_intra, nz_p, nz_q, mv_diff, bz_p, bz_q);
        if (bS > 0) {
            if (tid < 16) {
                if (do_luma) {
                    int tc0 = (bS <= 3) ? (int)c_tc0[idxA][bS - 1] : 0;
                    int col = mb_x * 16 + tid;
                    int gy = mb_y * 16 + ey4 * 4;
                    filter_luma_sample_edge_t<RecPtr>(
                        &rec_y[(gy - 4) * w + col], &rec_y[(gy - 3) * w + col],
                        &rec_y[(gy - 2) * w + col], &rec_y[(gy - 1) * w + col],
                        &rec_y[(gy + 0) * w + col], &rec_y[(gy + 1) * w + col],
                        &rec_y[(gy + 2) * w + col], &rec_y[(gy + 3) * w + col],
                        bS, alpha, beta, tc0
                    );
                }
            } else if ((ey4 & 1) == 0 && do_chroma) {
                int ctc0 = (bS <= 3) ? (int)c_tc0[qpc][bS - 1] : 0;
                int col = mb_x * 8 + (tid & 7);
                int cy = mb_y * 8 + ey4 * 2;
                RecPtr plane = is_v ? rec_v : rec_u;
                filter_chroma_sample_edge_t<RecPtr>(
                    &plane[(cy - 2) * cw + col], &plane[(cy - 1) * cw + col],
                    &plane[(cy + 0) * cw + col], &plane[(cy + 1) * cw + col],
                    bS, calpha, cbeta, ctc0
                );
            }
        }
    }
}

extern "C" __global__ void k_deblock_enc_diag(
    uint8_t * __restrict__ rec_y,
    uint8_t * __restrict__ rec_u,
    uint8_t * __restrict__ rec_v,
    const Cu264EncMbMeta * __restrict__ meta,
    int w, int mb_w, int mb_h, int step, const uint8_t * __restrict__ eff_qp
) {
    int idx = (int)blockIdx.x;
    int y_min = step - (mb_w - 1);
    int min_my = (y_min > 0) ? ((y_min + 1) >> 1) : 0;
    int mb_y = min_my + idx;
    int mb_x = step - 2 * mb_y;
    if (mb_y < 0 || mb_y >= mb_h || mb_x < 0 || mb_x >= mb_w) return;
    deblock_enc_mb_step<uint8_t *>(rec_y, rec_u, rec_v, meta, w, mb_w, mb_x, mb_y, eff_qp);
}

extern "C" __global__ void k_deblock_enc_persistent(
    uint8_t * __restrict__ rec_y,
    uint8_t * __restrict__ rec_u,
    uint8_t * __restrict__ rec_v,
    const Cu264EncMbMeta * __restrict__ meta,
    int w, int mb_w, int mb_h, const uint8_t * __restrict__ eff_qp,
    uint32_t * __restrict__ wave_state
) {
    __shared__ int s_row;
    int tid = (int)threadIdx.x;
    uint32_t *row_next = &wave_state[0];
    uint32_t *row_prog = &wave_state[1];

    int mb_y = (int)blockIdx.x;
    while (mb_y < mb_h) {
        for (int mb_x = 0; mb_x < mb_w; mb_x++) {
            if (mb_y > 0) {
                if (tid == 0) {
                    int need = (mb_x + 1 < mb_w) ? (mb_x + 2) : mb_w;
                    while ((int)atomicAdd(&row_prog[mb_y - 1], 0u) < need) {}
                }
                __syncthreads();
            }
            deblock_enc_mb_step<volatile uint8_t *>(
                (volatile uint8_t *)rec_y,
                (volatile uint8_t *)rec_u,
                (volatile uint8_t *)rec_v,
                meta, w, mb_w, mb_x, mb_y, eff_qp
            );
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                atomicExch(&row_prog[mb_y], (uint32_t)(mb_x + 1));
            }
        }
        if (tid == 0) s_row = (int)atomicAdd(row_next, 1u);
        __syncthreads();
        mb_y = s_row;
    }
}

/* ITU-T Sec. 8.7.2.1 unordered-reference boundary strength for P and B slices */
__device__ __forceinline__ int dec_edge_mv_diff(
    uint8_t r, int16_t ax, int16_t ay, int16_t bx, int16_t by
) {
    if (r == 0xFFu) return 0;
    return (iabs((int)ax - (int)bx) >= 4 || iabs((int)ay - (int)by) >= 4);
}

__device__ __forceinline__ int dec_edge_bs(
    const Cu264DecMbMeta *mp, int bz_p,
    const Cu264DecMbMeta *mq, int bz_q,
    int is_mb_edge
) {
    if (mp->mb_kind != 0 || mq->mb_kind != 0) return is_mb_edge ? 4 : 3;
    if (((mp->luma_nz_mask >> bz_p) & 1u) || ((mq->luma_nz_mask >> bz_q) & 1u)) return 2;
    uint8_t p0 = mp->ref_dpb[bz_p], p1 = mp->ref_dpb1[bz_p];
    uint8_t q0 = mq->ref_dpb[bz_q], q1 = mq->ref_dpb1[bz_q];
    int match_same = (p0 == q0 && p1 == q1) &&
                     !dec_edge_mv_diff(p0, mp->mvx[bz_p], mp->mvy[bz_p], mq->mvx[bz_q], mq->mvy[bz_q]) &&
                     !dec_edge_mv_diff(p1, mp->mvx1[bz_p], mp->mvy1[bz_p], mq->mvx1[bz_q], mq->mvy1[bz_q]);
    int match_swap = (p0 == q1 && p1 == q0) &&
                     !dec_edge_mv_diff(p0, mp->mvx[bz_p], mp->mvy[bz_p], mq->mvx1[bz_q], mq->mvy1[bz_q]) &&
                     !dec_edge_mv_diff(p1, mp->mvx1[bz_p], mp->mvy1[bz_p], mq->mvx[bz_q], mq->mvy[bz_q]);
    return (match_same || match_swap) ? 0 : 1;
}

__device__ __forceinline__ int dec_chroma_sample(
    const uint8_t *ref_c, int cw, int ch, int sx, int sy, int mvx, int mvy
) {
    int ix, fx, iy, fy;
    split_chroma_mv(mvx, &ix, &fx);
    split_chroma_mv(mvy, &iy, &fy);
    int w00 = (8 - fx) * (8 - fy), w10 = fx * (8 - fy);
    int w01 = (8 - fx) * fy,       w11 = fx * fy;
    int rx0 = clampi(sx + ix, 0, cw - 1), rx1 = clampi(sx + ix + 1, 0, cw - 1);
    int ry0 = clampi(sy + iy, 0, ch - 1), ry1 = clampi(sy + iy + 1, 0, ch - 1);
    return (
        w00 * (int)ref_c[ry0 * cw + rx0] + w10 * (int)ref_c[ry0 * cw + rx1] +
        w01 * (int)ref_c[ry1 * cw + rx0] + w11 * (int)ref_c[ry1 * cw + rx1] + 32
    ) >> 6;
}

__device__ __forceinline__ int dec_bipred_combine(
    int have0, int p0, int have1, int p1,
    int weighted_flag, int denom,
    int w0, int o0, int w1, int o1, int bw1
) {
    if (have0 && have1) {
        if (weighted_flag == 1) {
            return clampi(((p0 * w0 + p1 * w1 + (1 << denom)) >> (denom + 1)) + ((o0 + o1 + 1) >> 1), 0, 255);
        }
        if (weighted_flag == 2) {
            int iw0 = 64 - bw1;
            return clampi((p0 * iw0 + p1 * bw1 + 32) >> 6, 0, 255);
        }
        return (p0 + p1 + 1) >> 1;
    }
    int pv = have0 ? p0 : p1;
    if (weighted_flag == 1) {
        int w = have0 ? w0 : w1;
        int o = have0 ? o0 : o1;
        return denom ? clampi(((pv * w + (1 << (denom - 1))) >> denom) + o, 0, 255)
                     : clampi(pv * w + o, 0, 255);
    }
    return pv;
}

/* Parallel 32-thread CTA per active MB for Decoder ITU-T Sec. 8.7 in-loop deblocking */
template<typename RecPtr>
__device__ __forceinline__ void deblock_dec_mb_step(
    RecPtr rec_y,
    RecPtr rec_u,
    RecPtr rec_v,
    const Cu264DecMbMeta * __restrict__ meta,
    int w, int mb_w, int mb_x, int mb_y,
    int alpha_off, int beta_off, int chroma_qp_off,
    const Cu264DecDpbPtrs * __restrict__ dpb
) {
    int tid = (int)threadIdx.x; // 0..31: 0..15 Luma, 16..23 Chroma U, 24..31 Chroma V
    int cw = w >> 1;
    int mb_q = mb_y * mb_w + mb_x;
    const Cu264DecMbMeta *mq = &meta[mb_q];
    int qp_q = (int)mq->qp;
    int blk = (tid < 16) ? (tid >> 2) : ((tid & 7) >> 1);
    int is_v = (tid >= 24) ? 1 : 0;
    int cqp_off = is_v ? dpb->second_chroma_qp_off : chroma_qp_off;
    int qpc_q = c_chroma_qp[clampi(qp_q + cqp_off, 0, 51)];

    // Pass 1: Vertical edges (disjoint rows per tid)
    for (int ex4 = 0; ex4 < 4; ex4++) {
        if (ex4 == 0 && mb_x == 0) continue;
        int is_mb_edge = (ex4 == 0);
        if ((ex4 & 1) && mq->transform_8x8) continue;
        int mb_p = is_mb_edge ? (mb_q - 1) : mb_q;
        const Cu264DecMbMeta *mp = &meta[mb_p];
        int qp_p = is_mb_edge ? (int)mp->qp : qp_q;

        int qp_av = (qp_p + qp_q + 1) >> 1;
        int idxA = clampi(qp_av + alpha_off, 0, 51);
        int idxB = clampi(qp_av + beta_off, 0, 51);
        int alpha = c_alpha[idxA];
        int beta  = c_beta[idxB];

        int qpc_p = is_mb_edge ? c_chroma_qp[clampi(qp_p + cqp_off, 0, 51)] : qpc_q;
        int qpc_av = (qpc_p + qpc_q + 1) >> 1;
        int idxcA = clampi(qpc_av + alpha_off, 0, 51);
        int idxcB = clampi(qpc_av + beta_off, 0, 51);
        int calpha = c_alpha[idxcA];
        int cbeta  = c_beta[idxcB];

        int do_luma = (alpha > 0 && beta > 0);
        int do_chroma = ((ex4 & 1) == 0 && calpha > 0 && cbeta > 0);
        if (!do_luma && !do_chroma) continue;

        int bz_q = raster_to_z(ex4, blk);
        int bz_p = raster_to_z(is_mb_edge ? 3 : (ex4 - 1), blk);
        int bS = dec_edge_bs(mp, bz_p, mq, bz_q, is_mb_edge);
        if (bS > 0) {
            if (tid < 16) {
                if (do_luma) {
                    int tc0 = (bS <= 3) ? (int)c_tc0[idxA][bS - 1] : 0;
                    int gx = mb_x * 16 + ex4 * 4;
                    int gy = mb_y * 16 + tid;
                    RecPtr row = &rec_y[gy * w + gx];
                    filter_luma_sample_edge_t<RecPtr>(
                        &row[-4], &row[-3], &row[-2], &row[-1],
                        &row[0], &row[1], &row[2], &row[3],
                        bS, alpha, beta, tc0
                    );
                }
            } else if (do_chroma) {
                int ctc0 = (bS <= 3) ? (int)c_tc0[idxcA][bS - 1] : 0;
                int cx = mb_x * 8 + ex4 * 2;
                int cy = mb_y * 8 + (tid & 7);
                RecPtr rc = is_v ? &rec_v[cy * cw + cx] : &rec_u[cy * cw + cx];
                filter_chroma_sample_edge_t<RecPtr>(&rc[-2], &rc[-1], &rc[0], &rc[1], bS, calpha, cbeta, ctc0);
            }
        }
    }

    __syncthreads();

    // Pass 2: Horizontal edges (disjoint columns per tid)
    for (int ey4 = 0; ey4 < 4; ey4++) {
        if (ey4 == 0 && mb_y == 0) continue;
        int is_mb_edge = (ey4 == 0);
        if ((ey4 & 1) && mq->transform_8x8) continue;
        int mb_p = is_mb_edge ? (mb_q - mb_w) : mb_q;
        const Cu264DecMbMeta *mp = &meta[mb_p];
        int qp_p = is_mb_edge ? (int)mp->qp : qp_q;

        int qp_av = (qp_p + qp_q + 1) >> 1;
        int idxA = clampi(qp_av + alpha_off, 0, 51);
        int idxB = clampi(qp_av + beta_off, 0, 51);
        int alpha = c_alpha[idxA];
        int beta  = c_beta[idxB];

        int qpc_p = is_mb_edge ? c_chroma_qp[clampi(qp_p + cqp_off, 0, 51)] : qpc_q;
        int qpc_av = (qpc_p + qpc_q + 1) >> 1;
        int idxcA = clampi(qpc_av + alpha_off, 0, 51);
        int idxcB = clampi(qpc_av + beta_off, 0, 51);
        int calpha = c_alpha[idxcA];
        int cbeta  = c_beta[idxcB];

        int do_luma = (alpha > 0 && beta > 0);
        int do_chroma = ((ey4 & 1) == 0 && calpha > 0 && cbeta > 0);
        if (!do_luma && !do_chroma) continue;

        int bz_q = raster_to_z(blk, ey4);
        int bz_p = raster_to_z(blk, is_mb_edge ? 3 : (ey4 - 1));
        int bS = dec_edge_bs(mp, bz_p, mq, bz_q, is_mb_edge);
        if (bS > 0) {
            if (tid < 16) {
                if (do_luma) {
                    int tc0 = (bS <= 3) ? (int)c_tc0[idxA][bS - 1] : 0;
                    int col = mb_x * 16 + tid;
                    int gy = mb_y * 16 + ey4 * 4;
                    filter_luma_sample_edge_t<RecPtr>(
                        &rec_y[(gy - 4) * w + col], &rec_y[(gy - 3) * w + col],
                        &rec_y[(gy - 2) * w + col], &rec_y[(gy - 1) * w + col],
                        &rec_y[(gy + 0) * w + col], &rec_y[(gy + 1) * w + col],
                        &rec_y[(gy + 2) * w + col], &rec_y[(gy + 3) * w + col],
                        bS, alpha, beta, tc0
                    );
                }
            } else if (do_chroma) {
                int ctc0 = (bS <= 3) ? (int)c_tc0[idxcA][bS - 1] : 0;
                int col = mb_x * 8 + (tid & 7);
                int cy = mb_y * 8 + ey4 * 2;
                RecPtr plane = is_v ? rec_v : rec_u;
                filter_chroma_sample_edge_t<RecPtr>(
                    &plane[(cy - 2) * cw + col], &plane[(cy - 1) * cw + col],
                    &plane[(cy + 0) * cw + col], &plane[(cy + 1) * cw + col],
                    bS, calpha, cbeta, ctc0
                );
            }
        }
    }
}

extern "C" __global__ void k_deblock_dec_diag(
    uint8_t * __restrict__ rec_y,
    uint8_t * __restrict__ rec_u,
    uint8_t * __restrict__ rec_v,
    const Cu264DecMbMeta * __restrict__ meta,
    int w, int mb_w, int mb_h, int step,
    int alpha_off, int beta_off, int chroma_qp_off,
    const Cu264DecDpbPtrs * __restrict__ dpb
) {
    int idx = (int)blockIdx.x;
    int y_min = step - (mb_w - 1);
    int min_my = (y_min > 0) ? ((y_min + 1) >> 1) : 0;
    int mb_y = min_my + idx;
    int mb_x = step - 2 * mb_y;
    if (mb_y < 0 || mb_y >= mb_h || mb_x < 0 || mb_x >= mb_w) return;
    deblock_dec_mb_step<uint8_t *>(
        rec_y, rec_u, rec_v, meta, w, mb_w, mb_x, mb_y,
        alpha_off, beta_off, chroma_qp_off, dpb
    );
}

extern "C" __global__ void k_deblock_dec_persistent(
    uint8_t * __restrict__ rec_y,
    uint8_t * __restrict__ rec_u,
    uint8_t * __restrict__ rec_v,
    const Cu264DecMbMeta * __restrict__ meta,
    int w, int mb_w, int mb_h,
    int alpha_off, int beta_off, int chroma_qp_off,
    const Cu264DecDpbPtrs * __restrict__ dpb,
    uint32_t * __restrict__ wave_state
) {
    __shared__ int s_row;
    int tid = (int)threadIdx.x;
    uint32_t *row_next = &wave_state[0];
    uint32_t *row_prog = &wave_state[1];

    int mb_y = (int)blockIdx.x;
    while (mb_y < mb_h) {
        for (int mb_x = 0; mb_x < mb_w; mb_x++) {
            if (mb_y > 0) {
                if (tid == 0) {
                    int need = (mb_x + 1 < mb_w) ? (mb_x + 2) : mb_w;
                    while ((int)atomicAdd(&row_prog[mb_y - 1], 0u) < need) {}
                }
                __syncthreads();
            }
            deblock_dec_mb_step<volatile uint8_t *>(
                (volatile uint8_t *)rec_y,
                (volatile uint8_t *)rec_u,
                (volatile uint8_t *)rec_v,
                meta, w, mb_w, mb_x, mb_y,
                alpha_off, beta_off, chroma_qp_off, dpb
            );
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                atomicExch(&row_prog[mb_y], (uint32_t)(mb_x + 1));
            }
        }
        if (tid == 0) s_row = (int)atomicAdd(row_next, 1u);
        __syncthreads();
        mb_y = s_row;
    }
}

/* ── Decoder Kernel 1: Inter MB Reconstruction (Multi-Ref DPB + 4x4 Sub-Partitions) ── */
extern "C" __global__ void k_dec_inter_mb(
    const Cu264DecDpbPtrs * __restrict__ dpb,
    uint8_t * __restrict__ rec_y,
    uint8_t * __restrict__ rec_u,
    uint8_t * __restrict__ rec_v,
    const Cu264DecMbMeta * __restrict__ meta,
    const int16_t * __restrict__ nz_blocks,
    int w, int h, int mb_w, int chroma_qp_off
) {
    int mb_idx = blockIdx.x;
    const Cu264DecMbMeta *m = &meta[mb_idx];
    if (m->mb_kind != 0) return;

    int tid = threadIdx.x; // 0..31
    int mb_x = mb_idx % mb_w;
    int mb_y = mb_idx / mb_w;
    int cw = w >> 1, ch = h >> 1;
    int qp = (int)m->qp;
    int qp_mod = qp % 6, qp_div = qp / 6;
    int qpc_cb = c_chroma_qp[clampi(qp + chroma_qp_off, 0, 51)];
    int qpc_cr = c_chroma_qp[clampi(qp + dpb->second_chroma_qp_off, 0, 51)];

    __shared__ int s_c_dc[8];
    __shared__ int16_t s_c_ac[8][16];
    __shared__ int s_y_pred[256];
    __shared__ uint32_t s_mask;
    __shared__ uint32_t s_off;
    __shared__ uint8_t s_t8;

    if (tid == 0) {
        s_mask = m->block_mask;
        s_off = m->coeff_offset;
        s_t8 = m->transform_8x8;
    }
    __syncthreads();

    uint32_t mask = s_mask;
    uint32_t coeff_off = s_off;
    int t8 = (int)s_t8;
    int luma_slots = t8 ? (4 * __popc(mask & 0x0Fu)) : __popc(mask & 0xFFFFu);

    if (tid < 16) {
        int bx4 = ((tid & 1) | ((tid & 4) >> 1));
        int by4 = (((tid & 2) >> 1) | ((tid & 8) >> 2));
        int gx = mb_x * 16 + bx4 * 4;
        int gy = mb_y * 16 + by4 * 4;
        int r0 = (int)m->ref_idx[tid];
        int r1 = (int)m->ref_idx1[tid];
        int have0 = (r0 >= 0 && r0 < 16);
        int have1 = (r1 >= 0 && r1 < 16);

        int mv0x = (int)m->mvx[tid],  mv0y = (int)m->mvy[tid];
        int mv1x = (int)m->mvx1[tid], mv1y = (int)m->mvy1[tid];
        const uint8_t *ref0_y = have0 ? (const uint8_t *)(uintptr_t)dpb->y[r0]  : NULL;
        const uint8_t *ref1_y = have1 ? (const uint8_t *)(uintptr_t)dpb->y1[r1] : NULL;

        int fast0 = have0 && ((mv0x & 3) == 0 && (mv0y & 3) == 0);
        int fast1 = have1 && ((mv1x & 3) == 0 && (mv1y & 3) == 0);
        int qpx0 = gx * 4 + mv0x, qpy0 = gy * 4 + mv0y;
        int qpx1 = gx * 4 + mv1x, qpy1 = gy * 4 + mv1y;
        int ix0 = gx + (mv0x >> 2), iy0 = gy + (mv0y >> 2);
        int ix1 = gx + (mv1x >> 2), iy1 = gy + (mv1y >> 2);

        int wf = dpb->weighted_flag;
        int ld = dpb->luma_denom;
        int lw0 = have0 ? (int)dpb->luma_w[0][r0] : 0;
        int lo0 = have0 ? (int)dpb->luma_o[0][r0] : 0;
        int lw1 = have1 ? (int)dpb->luma_w[1][r1] : 0;
        int lo1 = have1 ? (int)dpb->luma_o[1][r1] : 0;
        int bw1 = (have0 && have1) ? (int)dpb->b_w1[r0][r1] : 32;

        int pred[16];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int pv0 = 0, pv1 = 0;
                if (have0) {
                    pv0 = fast0
                        ? (int)ref0_y[clampi(iy0 + r, 0, h - 1) * w + clampi(ix0 + c, 0, w - 1)]
                        : mc_luma_qpel_sample(ref0_y, w, h, qpx0 + c * 4, qpy0 + r * 4);
                }
                if (have1) {
                    pv1 = fast1
                        ? (int)ref1_y[clampi(iy1 + r, 0, h - 1) * w + clampi(ix1 + c, 0, w - 1)]
                        : mc_luma_qpel_sample(ref1_y, w, h, qpx1 + c * 4, qpy1 + r * 4);
                }
                pred[r * 4 + c] = dec_bipred_combine(
                    have0, pv0, have1, pv1, wf, ld, lw0, lo0, lw1, lo1, bw1
                );
            }
        }

        if (t8) {
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    s_y_pred[(by4 * 4 + r) * 16 + (bx4 * 4 + c)] = pred[r * 4 + c];
                }
            }
        } else if ((mask >> tid) & 1u) {
            int rank = __popc(mask & ((1u << tid) - 1u));
            const int16_t *z = &nz_blocks[(coeff_off + (uint32_t)rank) * 16u];
            int dq[16];
            #pragma unroll
            for (int k = 0; k < 16; k++) {
                int rc = c_zig[k];
                dq[rc] = dequant4x4_coeff((int)z[k], qp_mod, qp_div, rc, (int)dpb->s4[3][rc]);
            }
            inverse_dct4x4_add_clip(dq, pred, &rec_y[gy * w + gx], w);
        } else {
            uint8_t *dst = &rec_y[gy * w + gx];
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                #pragma unroll
                for (int c = 0; c < 4; c++) dst[r * w + c] = (uint8_t)pred[r * 4 + c];
            }
        }
    } else if (tid < 24) {
        int is_cr = (tid >= 20) ? 1 : 0;
        int b = tid & 3;
        int bit = is_cr ? (20 + b) : (16 + b);
        if ((mask >> bit) & 1u) {
            int rank = luma_slots
                     + ((mask >> 25) & 1u) + ((mask >> 26) & 1u)
                     + __popc((mask >> 16) & ((1u << (bit - 16)) - 1u));
            const int16_t *z = &nz_blocks[(coeff_off + (uint32_t)rank) * 16u];
            for (int k = 0; k < 16; k++) s_c_ac[tid - 16][k] = z[k];
        } else {
            for (int k = 0; k < 16; k++) s_c_ac[tid - 16][k] = 0;
        }
        if (tid == 16) {
            for (int ci = 0; ci < 2; ci++) {
                int db = 25 + ci;
                if ((mask >> db) & 1u) {
                    int rank = luma_slots + ((ci == 1 && ((mask >> 25) & 1u)) ? 1 : 0);
                    const int16_t *zd = &nz_blocks[(coeff_off + (uint32_t)rank) * 16u];
                    int q0 = zd[0], q1 = zd[1], q2 = zd[2], q3 = zd[3];
                    int w0 = q0 + q1 + q2 + q3, w1 = q0 - q1 + q2 - q3;
                    int w2 = q0 + q1 - q2 - q3, w3 = q0 - q1 - q2 + q3;
                    int qp_c = ci ? qpc_cr : qpc_cb;
                    int ls = (int)dpb->s4[4 + ci][0] * c_V[qp_c % 6][0];
                    int qp_cd = qp_c / 6;
                    s_c_dc[ci * 4 + 0] = ((w0 * ls) << qp_cd) >> 5;
                    s_c_dc[ci * 4 + 1] = ((w1 * ls) << qp_cd) >> 5;
                    s_c_dc[ci * 4 + 2] = ((w2 * ls) << qp_cd) >> 5;
                    s_c_dc[ci * 4 + 3] = ((w3 * ls) << qp_cd) >> 5;
                } else {
                    s_c_dc[ci * 4 + 0] = s_c_dc[ci * 4 + 1] = s_c_dc[ci * 4 + 2] = s_c_dc[ci * 4 + 3] = 0;
                }
            }
        }
    }
    __syncthreads();

    if (t8 && tid < 4) {
        int q = tid;
        int bx8 = q & 1, by8 = q >> 1;
        int gx = mb_x * 16 + bx8 * 8, gy = mb_y * 16 + by8 * 8;
        int pred8[64];
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 8; c++) pred8[r * 8 + c] = s_y_pred[(by8 * 8 + r) * 16 + (bx8 * 8 + c)];
        }
        if ((mask >> q) & 1u) {
            int rank = 4 * __popc(mask & ((1u << q) - 1u));
            idct8x8_add_clip(&nz_blocks[(coeff_off + (uint32_t)rank) * 16u], qp_mod, qp_div, dpb->s8[1], pred8, &rec_y[gy * w + gx], w);
        } else {
            uint8_t *dst = &rec_y[gy * w + gx];
            for (int r = 0; r < 8; r++) for (int c = 0; c < 8; c++) dst[r * w + c] = (uint8_t)pred8[r * 8 + c];
        }
    } else if (tid >= 16 && tid < 24) {
        int is_cr = (tid >= 20) ? 1 : 0;
        int b = tid & 3;
        int bx2 = (b & 1) * 2, by2 = (b >> 1) * 2;
        int cgx = mb_x * 8 + bx2 * 2, cgy = mb_y * 8 + by2 * 2;
        int qp_c = is_cr ? qpc_cr : qpc_cb;
        int qp_cm = qp_c % 6, qp_cd = qp_c / 6;
        int pred[16];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            int sy = cgy + r;
            int lby4 = by2 + (r >> 1);
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int sx = cgx + c;
                int lbx4 = bx2 + (c >> 1);
                int lb = raster_to_z(lbx4, lby4);
                int r0 = (int)m->ref_idx[lb];
                int r1 = (int)m->ref_idx1[lb];
                int have0 = (r0 >= 0 && r0 < 16);
                int have1 = (r1 >= 0 && r1 < 16);
                int pv0 = 0, pv1 = 0;
                if (have0) {
                    const uint8_t *ref0_c = (const uint8_t *)(uintptr_t)(is_cr ? dpb->v[r0] : dpb->u[r0]);
                    pv0 = dec_chroma_sample(ref0_c, cw, ch, sx, sy, (int)m->mvx[lb], (int)m->mvy[lb]);
                }
                if (have1) {
                    const uint8_t *ref1_c = (const uint8_t *)(uintptr_t)(is_cr ? dpb->v1[r1] : dpb->u1[r1]);
                    pv1 = dec_chroma_sample(ref1_c, cw, ch, sx, sy, (int)m->mvx1[lb], (int)m->mvy1[lb]);
                }
                pred[r * 4 + c] = dec_bipred_combine(
                    have0, pv0, have1, pv1,
                    dpb->weighted_flag, dpb->chroma_denom,
                    have0 ? (int)dpb->chroma_w[0][r0][is_cr] : 0,
                    have0 ? (int)dpb->chroma_o[0][r0][is_cr] : 0,
                    have1 ? (int)dpb->chroma_w[1][r1][is_cr] : 0,
                    have1 ? (int)dpb->chroma_o[1][r1][is_cr] : 0,
                    (have0 && have1) ? (int)dpb->b_w1[r0][r1] : 32
                );
            }
        }
        int dc_val = s_c_dc[is_cr * 4 + b];
        int bit = is_cr ? (20 + b) : (16 + b);
        int has_ac = ((mask >> bit) & 1u);
        uint8_t *dst_c = is_cr ? rec_v : rec_u;
        if (has_ac || dc_val != 0) {
            int dq[16];
            dq[0] = dc_val;
            #pragma unroll
            for (int k = 1; k < 16; k++) {
                int rc = c_zig[k];
                dq[rc] = has_ac ? dequant4x4_coeff((int)s_c_ac[tid - 16][k], qp_cm, qp_cd, rc, (int)dpb->s4[4 + is_cr][rc]) : 0;
            }
            inverse_dct4x4_add_clip(dq, pred, &dst_c[cgy * cw + cgx], cw);
        } else {
            uint8_t *dst = &dst_c[cgy * cw + cgx];
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                #pragma unroll
                for (int c = 0; c < 4; c++) dst[r * cw + c] = (uint8_t)pred[r * 4 + c];
            }
        }
    }
}

/* ── Decoder Kernel 2: Wavefront Intra Reconstruction (I_16x16 + I_4x4 + I_8x8 + I_PCM) ── */
template<int VOLATILE_NEIGH>
__device__ void pred_intra4x4_block(
    const uint8_t *rec_y, int w, int mb_w, int mb_x, int mb_y, int bx4, int by4,
    int mode, int have_l, int have_t, int have_tr, int have_tl, int pred_out[16]
) {
    int gx = mb_x * 16 + bx4 * 4;
    int gy = mb_y * 16 + by4 * 4;
    uint8_t T[8], L[4], TL = 128;
    int vol_t = VOLATILE_NEIGH && (by4 == 0);
    int vol_l = VOLATILE_NEIGH && (bx4 == 0);
    int vol_tl = VOLATILE_NEIGH && (bx4 == 0 || by4 == 0);

    if (have_t) {
        const uint8_t *trow = &rec_y[(gy - 1) * w + gx];
        T[0] = ld_vol_u8(&trow[0], vol_t); T[1] = ld_vol_u8(&trow[1], vol_t);
        T[2] = ld_vol_u8(&trow[2], vol_t); T[3] = ld_vol_u8(&trow[3], vol_t);
        if (have_tr) {
            T[4] = ld_vol_u8(&trow[4], vol_t); T[5] = ld_vol_u8(&trow[5], vol_t);
            T[6] = ld_vol_u8(&trow[6], vol_t); T[7] = ld_vol_u8(&trow[7], vol_t);
        } else {
            T[4] = T[5] = T[6] = T[7] = T[3];
        }
    } else {
        for (int i = 0; i < 8; i++) T[i] = 128;
    }
    if (have_l) {
        for (int i = 0; i < 4; i++) L[i] = ld_vol_u8(&rec_y[(gy + i) * w + (gx - 1)], vol_l);
    } else {
        for (int i = 0; i < 4; i++) L[i] = 128;
    }
    if (have_tl) {
        TL = ld_vol_u8(&rec_y[(gy - 1) * w + (gx - 1)], vol_tl);
    }

    uint8_t d[9] = { L[3], L[2], L[1], L[0], TL, T[0], T[1], T[2], T[3] };

    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 4; x++) {
            int val = 128;
            if (mode == 0) {
                val = T[x];
            } else if (mode == 1) {
                val = L[y];
            } else if (mode == 2) {
                if (have_t && have_l) val = (T[0]+T[1]+T[2]+T[3]+L[0]+L[1]+L[2]+L[3]+4) >> 3;
                else if (have_t) val = (T[0]+T[1]+T[2]+T[3]+2) >> 2;
                else if (have_l) val = (L[0]+L[1]+L[2]+L[3]+2) >> 2;
                else val = 128;
            } else if (mode == 3) {
                if (x == 3 && y == 3) val = (T[6] + 3 * T[7] + 2) >> 2;
                else {
                    int s = x + y;
                    val = (T[s] + 2 * T[s + 1] + T[s + 2] + 2) >> 2;
                }
            } else if (mode == 4) {
                int idx = 4 + x - y;
                val = (d[idx - 1] + 2 * d[idx] + d[idx + 1] + 2) >> 2;
            } else if (mode == 5) {
                int zVR = 2 * x - y;
                if (zVR >= 0 && (zVR & 1) == 0) {
                    int k = 4 + (zVR >> 1);
                    val = (d[k] + d[k + 1] + 1) >> 1;
                } else if (zVR > 0) {
                    int k = 5 + (zVR >> 1);
                    val = (d[k - 1] + 2 * d[k] + d[k + 1] + 2) >> 2;
                } else {
                    val = (d[4 + zVR] + 2 * d[4 + zVR + 1] + d[4 + zVR + 2] + 2) >> 2;
                }
            } else if (mode == 6) {
                int zHD = 2 * y - x;
                if (zHD >= 0 && (zHD & 1) == 0) {
                    int k = 4 - (zHD >> 1);
                    val = (d[k] + d[k - 1] + 1) >> 1;
                } else if (zHD > 0) {
                    int k = 3 - (zHD >> 1);
                    val = (d[k + 1] + 2 * d[k] + d[k - 1] + 2) >> 2;
                } else {
                    val = (d[3 - zHD - 1] + 2 * d[3 - zHD] + d[3 - zHD + 1] + 2) >> 2;
                }
            } else if (mode == 7) {
                int k = x + (y >> 1);
                if ((y & 1) == 0) val = (T[k] + T[k + 1] + 1) >> 1;
                else val = (T[k] + 2 * T[k + 1] + T[k + 2] + 2) >> 2;
            } else if (mode == 8) {
                int zHU = x + 2 * y;
                if (zHU > 5) val = L[3];
                else if (zHU == 5) val = (L[2] + 3 * L[3] + 2) >> 2;
                else if ((zHU & 1) == 0) val = (L[zHU >> 1] + L[(zHU >> 1) + 1] + 1) >> 1;
                else val = (L[zHU >> 1] + 2 * L[(zHU >> 1) + 1] + L[(zHU >> 1) + 2] + 2) >> 2;
            }
            pred_out[y * 4 + x] = val;
        }
    }
    (void)mb_w;
}

template<int VOLATILE_NEIGH>
__device__ void pred_intra8x8_block(
    const uint8_t *rec_y, int w, int mb_x, int mb_y, int bx8, int by8,
    int mode, int have_l, int have_t, int have_tr, int have_tl, int pred_out[64]
) {
    int gx = mb_x * 16 + bx8 * 8;
    int gy = mb_y * 16 + by8 * 8;
    int T[16], L[8], TL = 128;
    int vol_t = VOLATILE_NEIGH && (by8 == 0);
    int vol_l = VOLATILE_NEIGH && (bx8 == 0);
    int vol_tl = VOLATILE_NEIGH && (bx8 == 0 || by8 == 0);

    if (have_t) {
        const uint8_t *trow = &rec_y[(gy - 1) * w + gx];
        for (int i = 0; i < 8; i++) T[i] = (int)ld_vol_u8(&trow[i], vol_t);
        if (have_tr) {
            for (int i = 0; i < 8; i++) T[8 + i] = (int)ld_vol_u8(&trow[8 + i], vol_t);
        } else {
            for (int i = 8; i < 16; i++) T[i] = T[7];
        }
    } else {
        for (int i = 0; i < 16; i++) T[i] = 128;
    }
    if (have_l) {
        for (int i = 0; i < 8; i++) L[i] = (int)ld_vol_u8(&rec_y[(gy + i) * w + (gx - 1)], vol_l);
    } else {
        for (int i = 0; i < 8; i++) L[i] = 128;
    }
    if (have_tl) {
        TL = (int)ld_vol_u8(&rec_y[(gy - 1) * w + (gx - 1)], vol_tl);
    }

    uint8_t TF[16], LF[8], d8[17];
    intra8_filter_borders(T, L, TL, have_l, have_t, have_tl, TF, LF, d8);
    for (int y = 0; y < 8; y++) {
        for (int x = 0; x < 8; x++) {
            pred_out[y * 8 + x] = intra8_pred_sample(mode, x, y, TF, LF, d8, have_t, have_l);
        }
    }
}

template<int VOLATILE_NEIGH>
__device__ __forceinline__ void dec_intra_mb_step(
    uint8_t * __restrict__ rec_y,
    uint8_t * __restrict__ rec_u,
    uint8_t * __restrict__ rec_v,
    const Cu264DecMbMeta * __restrict__ meta,
    const int16_t * __restrict__ nz_blocks,
    const uint8_t * __restrict__ pcm_buf,
    int w, int mb_w, int mb_x, int mb_y, int chroma_qp_off,
    const Cu264DecDpbPtrs * __restrict__ dpb
) {
    int mb_idx = mb_y * mb_w + mb_x;
    const Cu264DecMbMeta *m = &meta[mb_idx];
    if (m->mb_kind == 0) return; // Inter MB already done!

    int tid = threadIdx.x; // 0..31 (1 warp/MB so I_16x16/I_PCM/Chroma use warp + thread0 loops I_4x4)
    int cw = w >> 1;

    // Case 3: I_PCM raw samples copy
    if (m->mb_kind == 3) {
        const uint8_t *src = &pcm_buf[(size_t)m->coeff_offset * 384u];
        for (int p = tid; p < 256; p += 32) {
            int y = p >> 4, x = p & 15;
            rec_y[(mb_y * 16 + y) * w + (mb_x * 16 + x)] = src[p];
        }
        for (int p = tid; p < 64; p += 32) {
            int y = p >> 3, x = p & 7;
            rec_u[(mb_y * 8 + y) * cw + (mb_x * 8 + x)] = src[256 + p];
            rec_v[(mb_y * 8 + y) * cw + (mb_x * 8 + x)] = src[320 + p];
        }
        return;
    }

    int qp = (int)m->qp;
    int qp_mod = qp % 6, qp_div = qp / 6;
    int qpc_cb = c_chroma_qp[clampi(qp + chroma_qp_off, 0, 51)];
    int qpc_cr = c_chroma_qp[clampi(qp + dpb->second_chroma_qp_off, 0, 51)];
    uint32_t mask = m->block_mask;
    uint32_t coeff_off = m->coeff_offset;
    int t8 = (int)m->transform_8x8;
    int luma_slots = t8 ? (4 * __popc(mask & 0x0Fu)) : (((mask >> 24) & 1u) + __popc(mask & 0xFFFFu));

    int cip = (m->constrained_intra != 0);
    int mb_have_l  = (mb_x > 0) && (!cip || meta[mb_idx - 1].mb_kind != 0);
    int mb_have_t  = (mb_y > 0) && (!cip || meta[mb_idx - mb_w].mb_kind != 0);
    int mb_have_tr = (mb_y > 0 && mb_x + 1 < mb_w) && (!cip || meta[mb_idx - mb_w + 1].mb_kind != 0);
    int mb_have_tl = (mb_x > 0 && mb_y > 0) && (!cip || meta[mb_idx - mb_w - 1].mb_kind != 0);

    __shared__ uint8_t s_top_y[16], s_left_y[16], s_tl_y;
    __shared__ uint8_t s_top_u[8], s_left_u[8], s_tl_u;
    __shared__ uint8_t s_top_v[8], s_left_v[8], s_tl_v;
    __shared__ uint8_t s_pred_y[256];
    __shared__ uint8_t s_pred_u[64], s_pred_v[64];
    __shared__ int s_y_dc[16];
    __shared__ int s_c_dc[8];

    // Load neighbor borders cleanly before writing MB pixels
    if (tid < 16) {
        s_top_y[tid]  = mb_have_t ? ld_vol_u8(&rec_y[(mb_y * 16 - 1) * w + (mb_x * 16 + tid)], VOLATILE_NEIGH) : 128;
        s_left_y[tid] = mb_have_l ? ld_vol_u8(&rec_y[(mb_y * 16 + tid) * w + (mb_x * 16 - 1)], VOLATILE_NEIGH) : 128;
    }
    if (tid < 8) {
        s_top_u[tid]  = mb_have_t ? ld_vol_u8(&rec_u[(mb_y * 8 - 1) * cw + (mb_x * 8 + tid)], VOLATILE_NEIGH) : 128;
        s_left_u[tid] = mb_have_l ? ld_vol_u8(&rec_u[(mb_y * 8 + tid) * cw + (mb_x * 8 - 1)], VOLATILE_NEIGH) : 128;
        s_top_v[tid]  = mb_have_t ? ld_vol_u8(&rec_v[(mb_y * 8 - 1) * cw + (mb_x * 8 + tid)], VOLATILE_NEIGH) : 128;
        s_left_v[tid] = mb_have_l ? ld_vol_u8(&rec_v[(mb_y * 8 + tid) * cw + (mb_x * 8 - 1)], VOLATILE_NEIGH) : 128;
    }
    if (tid == 0) {
        s_tl_y = mb_have_tl ? ld_vol_u8(&rec_y[(mb_y * 16 - 1) * w + (mb_x * 16 - 1)], VOLATILE_NEIGH) : 128;
        s_tl_u = mb_have_tl ? ld_vol_u8(&rec_u[(mb_y * 8 - 1) * cw + (mb_x * 8 - 1)], VOLATILE_NEIGH) : 128;
        s_tl_v = mb_have_tl ? ld_vol_u8(&rec_v[(mb_y * 8 - 1) * cw + (mb_x * 8 - 1)], VOLATILE_NEIGH) : 128;
    }
    __syncthreads();

    // Thread 0 prepares Chroma 8x8 prediction (+ Luma I_16x16 prediction if mb_kind==1)
    if (tid == 0) {
        // Chroma prediction
        int cm = (int)m->chroma_mode;
        if (cm == 0) {
            for (int qy = 0; qy < 2; qy++) {
                for (int qx = 0; qx < 2; qx++) {
                    int qi = qy * 2 + qx;
                    int use_t = mb_have_t && (qi != 2 || !mb_have_l);
                    int use_l = mb_have_l && (qi != 1 || !mb_have_t);
                    int su = 0, sv = 0, uval = 128, vval = 128;
                    if (use_t && use_l) {
                        for (int i = 0; i < 4; i++) {
                            su += s_top_u[qx * 4 + i] + s_left_u[qy * 4 + i];
                            sv += s_top_v[qx * 4 + i] + s_left_v[qy * 4 + i];
                        }
                        uval = (su + 4) >> 3; vval = (sv + 4) >> 3;
                    } else if (use_t) {
                        for (int i = 0; i < 4; i++) { su += s_top_u[qx * 4 + i]; sv += s_top_v[qx * 4 + i]; }
                        uval = (su + 2) >> 2; vval = (sv + 2) >> 2;
                    } else if (use_l) {
                        for (int i = 0; i < 4; i++) { su += s_left_u[qy * 4 + i]; sv += s_left_v[qy * 4 + i]; }
                        uval = (su + 2) >> 2; vval = (sv + 2) >> 2;
                    }
                    for (int y = 0; y < 4; y++) {
                        for (int x = 0; x < 4; x++) {
                            s_pred_u[(qy * 4 + y) * 8 + (qx * 4 + x)] = (uint8_t)uval;
                            s_pred_v[(qy * 4 + y) * 8 + (qx * 4 + x)] = (uint8_t)vval;
                        }
                    }
                }
            }
        } else if (cm == 1 || cm == 2) {
            for (int y = 0; y < 8; y++) {
                for (int x = 0; x < 8; x++) {
                    s_pred_u[y * 8 + x] = (cm == 1) ? s_left_u[y] : s_top_u[x];
                    s_pred_v[y * 8 + x] = (cm == 1) ? s_left_v[y] : s_top_v[x];
                }
            }
        } else { // Chroma Plane (mode 3)
            for (int ci = 0; ci < 2; ci++) {
                const uint8_t *T = ci ? s_top_v : s_top_u;
                const uint8_t *L = ci ? s_left_v : s_left_u;
                int TL = ci ? s_tl_v : s_tl_u;
                uint8_t *dst = ci ? s_pred_v : s_pred_u;
                int H = 0, V = 0;
                for (int k = 0; k < 4; k++) {
                    int tx = (k == 3) ? TL : (int)T[2 - k];
                    int ly = (k == 3) ? TL : (int)L[2 - k];
                    H += (k + 1) * ((int)T[4 + k] - tx);
                    V += (k + 1) * ((int)L[4 + k] - ly);
                }
                int a = 16 * ((int)L[7] + (int)T[7]);
                int b = (34 * H + 32) >> 6;
                int c = (34 * V + 32) >> 6;
                for (int y = 0; y < 8; y++) {
                    for (int x = 0; x < 8; x++) {
                        dst[y * 8 + x] = (uint8_t)clampi((a + b * (x - 3) + c * (y - 3) + 16) >> 5, 0, 255);
                    }
                }
            }
        }

        // Chroma DC 2x2 dequant + inv Hadamard
        for (int ci = 0; ci < 2; ci++) {
            int db = 25 + ci;
            if ((mask >> db) & 1u) {
                int rank = luma_slots + ((ci == 1 && ((mask >> 25) & 1u)) ? 1 : 0);
                const int16_t *zd = &nz_blocks[(coeff_off + (uint32_t)rank) * 16u];
                int q0 = zd[0], q1 = zd[1], q2 = zd[2], q3 = zd[3];
                int w0 = q0 + q1 + q2 + q3, w1 = q0 - q1 + q2 - q3;
                int w2 = q0 + q1 - q2 - q3, w3 = q0 - q1 - q2 + q3;
                int qp_c = ci ? qpc_cr : qpc_cb;
                int ls = (int)dpb->s4[1 + ci][0] * c_V[qp_c % 6][0];
                int qp_cd = qp_c / 6;
                s_c_dc[ci * 4 + 0] = ((w0 * ls) << qp_cd) >> 5;
                s_c_dc[ci * 4 + 1] = ((w1 * ls) << qp_cd) >> 5;
                s_c_dc[ci * 4 + 2] = ((w2 * ls) << qp_cd) >> 5;
                s_c_dc[ci * 4 + 3] = ((w3 * ls) << qp_cd) >> 5;
            } else {
                s_c_dc[ci * 4 + 0] = s_c_dc[ci * 4 + 1] = s_c_dc[ci * 4 + 2] = s_c_dc[ci * 4 + 3] = 0;
            }
        }

        // Luma I_16x16 prediction + Luma DC 4x4 inv Hadamard
        if (m->mb_kind == 1) {
            int ym = (int)m->pred_mode;
            if (ym == 0) {
                for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) s_pred_y[y * 16 + x] = s_top_y[x];
            } else if (ym == 1) {
                for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) s_pred_y[y * 16 + x] = s_left_y[y];
            } else if (ym == 2) {
                int st = 0, sl = 0;
                for (int i = 0; i < 16; i++) { st += s_top_y[i]; sl += s_left_y[i]; }
                int dc = (mb_have_t && mb_have_l) ? ((st + sl + 16) >> 5)
                       : (mb_have_t ? ((st + 8) >> 4) : (mb_have_l ? ((sl + 8) >> 4) : 128));
                for (int p = 0; p < 256; p++) s_pred_y[p] = (uint8_t)dc;
            } else { // Luma Plane (mode 3)
                int H = 0, V = 0;
                for (int k = 0; k < 8; k++) {
                    int tx = (k == 7) ? (int)s_tl_y : (int)s_top_y[6 - k];
                    int ly = (k == 7) ? (int)s_tl_y : (int)s_left_y[6 - k];
                    H += (k + 1) * ((int)s_top_y[8 + k] - tx);
                    V += (k + 1) * ((int)s_left_y[8 + k] - ly);
                }
                int a = 16 * ((int)s_left_y[15] + (int)s_top_y[15]);
                int b = (5 * H + 32) >> 6;
                int c = (5 * V + 32) >> 6;
                for (int y = 0; y < 16; y++) {
                    for (int x = 0; x < 16; x++) {
                        s_pred_y[y * 16 + x] = (uint8_t)clampi((a + b * (x - 7) + c * (y - 7) + 16) >> 5, 0, 255);
                    }
                }
            }

            if ((mask >> 24) & 1u) {
                const int16_t *zdc = &nz_blocks[coeff_off * 16u];
                int qdc[16], w_h[16];
                #pragma unroll
                for (int k = 0; k < 16; k++) qdc[c_zig[k]] = (int)zdc[k];
                hadamard4x4_inv(qdc, w_h);
                int ls = (int)dpb->s4[0][0] * c_V[qp_mod][0];
                #pragma unroll
                for (int i = 0; i < 16; i++) {
                    if (qp_div >= 6) s_y_dc[i] = (w_h[i] * ls) << (qp_div - 6);
                    else s_y_dc[i] = (w_h[i] * ls + (1 << (5 - qp_div))) >> (6 - qp_div);
                }
            } else {
                for (int i = 0; i < 16; i++) s_y_dc[i] = 0;
            }
        }
    }
    __syncthreads();

    // Parallel Chroma AC + IDCT reconstruction for threads 16..23
    if (tid >= 16 && tid < 24) {
        int is_cr = (tid >= 20) ? 1 : 0;
        int cb = tid & 3;
        int c_bx = (cb & 1) * 4, c_by = (cb >> 1) * 4;
        int c_gx = mb_x * 8 + c_bx, c_gy = mb_y * 8 + c_by;
        const uint8_t *p_arr = is_cr ? s_pred_v : s_pred_u;
        uint8_t *dst_c = is_cr ? rec_v : rec_u;
        int pred[16];
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) pred[r * 4 + c] = (int)p_arr[(c_by + r) * 8 + (c_bx + c)];
        }
        int qp_c = is_cr ? qpc_cr : qpc_cb;
        int qp_cm = qp_c % 6, qp_cd = qp_c / 6;
        int bit = is_cr ? (20 + cb) : (16 + cb);
        int has_ac = (mask >> bit) & 1u;
        int dc_v = s_c_dc[is_cr * 4 + cb];
        if (has_ac || dc_v != 0) {
            int dq[16];
            dq[0] = dc_v;
            int rank = luma_slots
                     + ((mask >> 25) & 1u) + ((mask >> 26) & 1u)
                     + __popc((mask >> 16) & ((1u << (bit - 16)) - 1u));
            const int16_t *z = has_ac ? &nz_blocks[(coeff_off + (uint32_t)rank) * 16u] : (const int16_t *)0;
            #pragma unroll
            for (int k = 1; k < 16; k++) {
                int rc = c_zig[k];
                dq[rc] = has_ac ? dequant4x4_coeff((int)z[k], qp_cm, qp_cd, rc, (int)dpb->s4[1 + is_cr][rc]) : 0;
            }
            inverse_dct4x4_add_clip(dq, pred, &dst_c[c_gy * cw + c_gx], cw);
        } else {
            uint8_t *dst = &dst_c[c_gy * cw + c_gx];
            for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) dst[r * cw + c] = (uint8_t)pred[r * 4 + c];
        }
    }

    // Luma Reconstruction: I_16x16 (parallel 0..15), I_8x8 (0..3 sequential), OR I_4x4 (0..15 sequential)
    if (m->mb_kind == 1) {
        if (tid < 16) {
            int bx4 = ((tid & 1) | ((tid & 4) >> 1));
            int by4 = (((tid & 2) >> 1) | ((tid & 8) >> 2));
            int gx = mb_x * 16 + bx4 * 4, gy = mb_y * 16 + by4 * 4;
            int pred[16], dq[16];
            for (int r = 0; r < 4; r++) {
                for (int c = 0; c < 4; c++) pred[r * 4 + c] = (int)s_pred_y[(by4 * 4 + r) * 16 + (bx4 * 4 + c)];
            }
            int has_ac = (mask >> tid) & 1u;
            dq[0] = s_y_dc[by4 * 4 + bx4];
            if (has_ac) {
                int rank = ((mask >> 24) & 1u) + __popc(mask & ((1u << tid) - 1u));
                const int16_t *z = &nz_blocks[(coeff_off + (uint32_t)rank) * 16u];
                #pragma unroll
                for (int k = 1; k < 16; k++) {
                    int rc = c_zig[k];
                    dq[rc] = dequant4x4_coeff((int)z[k], qp_mod, qp_div, rc, (int)dpb->s4[0][rc]);
                }
            } else {
                #pragma unroll
                for (int k = 1; k < 16; k++) dq[c_zig[k]] = 0;
            }
            inverse_dct4x4_add_clip(dq, pred, &rec_y[gy * w + gx], w);
        }
    } else if (m->mb_kind == 2 && t8 && tid == 0) {
        for (int q = 0; q < 4; q++) {
            int bx8 = q & 1, by8 = q >> 1;
            int have_l = (bx8 > 0) ? 1 : mb_have_l;
            int have_t = (by8 > 0) ? 1 : mb_have_t;
            int have_tr = (by8 == 0) ? ((bx8 == 0) ? mb_have_t : mb_have_tr) : ((bx8 == 0) ? 1 : 0);
            int have_tl = (bx8 > 0 && by8 > 0) ? 1 : ((bx8 == 0 && by8 > 0) ? mb_have_l : ((bx8 > 0 && by8 == 0) ? mb_have_t : mb_have_tl));
            int pred8[64];
            pred_intra8x8_block<VOLATILE_NEIGH>(rec_y, w, mb_x, mb_y, bx8, by8, (int)m->intra4x4_modes[q * 4],
                                                have_l, have_t, have_tr, have_tl, pred8);
            int gx = mb_x * 16 + bx8 * 8, gy = mb_y * 16 + by8 * 8;
            if ((mask >> q) & 1u) {
                int rank = 4 * __popc(mask & ((1u << q) - 1u));
                idct8x8_add_clip(&nz_blocks[(coeff_off + (uint32_t)rank) * 16u], qp_mod, qp_div, dpb->s8[0], pred8, &rec_y[gy * w + gx], w);
            } else {
                uint8_t *dst = &rec_y[gy * w + gx];
                for (int r = 0; r < 8; r++) for (int c = 0; c < 8; c++) dst[r * w + c] = (uint8_t)pred8[r * 8 + c];
            }
        }
    } else if (m->mb_kind == 2 && tid == 0) {
        // I_4x4: iterate 16 blocks strictly in H.264 Z-order 0..15 so each reconstructed block feeds next!
        for (int b = 0; b < 16; b++) {
            int bx4 = ((b & 1) | ((b & 4) >> 1));
            int by4 = (((b & 2) >> 1) | ((b & 8) >> 2));
            int have_l = (bx4 > 0) ? 1 : mb_have_l;
            int have_t = (by4 > 0) ? 1 : mb_have_t;
            int have_tr;
            if (by4 == 0) {
                have_tr = (bx4 < 3) ? mb_have_t : mb_have_tr;
            } else if (bx4 == 3 || (bx4 == 1 && by4 == 1) || (bx4 == 1 && by4 == 3)) {
                have_tr = 0; // Block 5 (1,1), Block 13 (1,3), and right MB column (bx4==3,by4>0) not decoded yet!
            } else {
                have_tr = 1;
            }
            int have_tl;
            if (bx4 > 0 && by4 > 0) have_tl = 1;
            else if (bx4 == 0 && by4 > 0) have_tl = mb_have_l;
            else if (bx4 > 0 && by4 == 0) have_tl = mb_have_t;
            else have_tl = mb_have_tl;

            int pred[16];
            pred_intra4x4_block<VOLATILE_NEIGH>(rec_y, w, mb_w, mb_x, mb_y, bx4, by4, (int)m->intra4x4_modes[b],
                                                have_l, have_t, have_tr, have_tl, pred);

            int gx = mb_x * 16 + bx4 * 4, gy = mb_y * 16 + by4 * 4;
            if ((mask >> b) & 1u) {
                int rank = __popc(mask & ((1u << b) - 1u));
                const int16_t *z = &nz_blocks[(coeff_off + (uint32_t)rank) * 16u];
                int dq[16];
                #pragma unroll
                for (int k = 0; k < 16; k++) {
                    int rc = c_zig[k];
                    dq[rc] = dequant4x4_coeff((int)z[k], qp_mod, qp_div, rc, (int)dpb->s4[0][rc]);
                }
                inverse_dct4x4_add_clip(dq, pred, &rec_y[gy * w + gx], w);
            } else {
                uint8_t *dst = &rec_y[gy * w + gx];
                for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) dst[r * w + c] = (uint8_t)pred[r * 4 + c];
            }
        }
    }
}

extern "C" __global__ void k_dec_intra_diag(
    uint8_t * __restrict__ rec_y,
    uint8_t * __restrict__ rec_u,
    uint8_t * __restrict__ rec_v,
    const Cu264DecMbMeta * __restrict__ meta,
    const int16_t * __restrict__ nz_blocks,
    const uint8_t * __restrict__ pcm_buf,
    int w, int mb_w, int mb_h, int step, int chroma_qp_off,
    const Cu264DecDpbPtrs * __restrict__ dpb
) {
    int k_idx = blockIdx.x;
    int y_min = step - (mb_w - 1);
    int min_my = (y_min > 0) ? ((y_min + 1) >> 1) : 0;
    int mb_y = min_my + k_idx;
    int mb_x = step - 2 * mb_y;
    if (mb_x < 0 || mb_x >= mb_w || mb_y < 0 || mb_y >= mb_h) return;
    dec_intra_mb_step<0>(
        rec_y, rec_u, rec_v, meta, nz_blocks, pcm_buf,
        w, mb_w, mb_x, mb_y, chroma_qp_off, dpb
    );
}

extern "C" __global__ void k_dec_intra_persistent(
    uint8_t * __restrict__ rec_y,
    uint8_t * __restrict__ rec_u,
    uint8_t * __restrict__ rec_v,
    const Cu264DecMbMeta * __restrict__ meta,
    const int16_t * __restrict__ nz_blocks,
    const uint8_t * __restrict__ pcm_buf,
    int w, int mb_w, int mb_h, int chroma_qp_off,
    const Cu264DecDpbPtrs * __restrict__ dpb,
    uint32_t * __restrict__ wave_state
) {
    __shared__ int s_row;
    int tid = (int)threadIdx.x;
    uint32_t *row_next = &wave_state[0];
    uint32_t *row_prog = &wave_state[1];

    int mb_y = (int)blockIdx.x;
    while (mb_y < mb_h) {
        for (int mb_x = 0; mb_x < mb_w; mb_x++) {
            uint8_t kind = meta[mb_y * mb_w + mb_x].mb_kind;
            if (kind != 0) {
                if (mb_y > 0) {
                    if (tid == 0) {
                        int need = (mb_x + 1 < mb_w) ? (mb_x + 2) : mb_w;
                        while ((int)atomicAdd(&row_prog[mb_y - 1], 0u) < need) {}
                    }
                    __syncthreads();
                }
                dec_intra_mb_step<1>(
                    rec_y, rec_u, rec_v, meta, nz_blocks, pcm_buf,
                    w, mb_w, mb_x, mb_y, chroma_qp_off, dpb
                );
                __syncthreads();
                if (tid == 0) {
                    __threadfence();
                    atomicExch(&row_prog[mb_y], (uint32_t)(mb_x + 1));
                }
            } else {
                if (tid == 0) atomicExch(&row_prog[mb_y], (uint32_t)(mb_x + 1));
            }
        }
        if (tid == 0) s_row = (int)atomicAdd(row_next, 1u);
        __syncthreads();
        mb_y = s_row;
    }
}

/* ── Decoder Kernel 3: Pack Planar U/V into Cropped Tight-Pitch NV12 UV Plane ── */
extern "C" __global__ void k_pack_nv12(
    const uint8_t * __restrict__ src_u,
    const uint8_t * __restrict__ src_v,
    uint8_t * __restrict__ dst_uv,
    int cw, int ch, int src_stride
) {
    int x = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int y = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    if (x >= cw || y >= ch) return;
    int sidx = y * src_stride + x;
    int didx = (y * cw + x) * 2;
    dst_uv[didx + 0] = src_u[sidx];
    dst_uv[didx + 1] = src_v[sidx];
}

/* ── Zero-Copy Encoder Staging Kernels (strided/cropped NV12, YUV420p, BGRA/RGBA) ── */
extern "C" __global__ void k_enc_stage_yuv(
    const uint8_t * __restrict__ src_y,
    const uint8_t * __restrict__ src_u,
    const uint8_t * __restrict__ src_v,
    uint8_t * __restrict__ dst_y,
    uint8_t * __restrict__ dst_uv,
    int orig_w, int orig_h, int coded_w, int coded_h,
    int s0, int s1, int s2, int is_i420
) {
    int cx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int cy = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    int cw = coded_w >> 1;
    int ch = coded_h >> 1;
    if (cx >= cw || cy >= ch) return;

    int x0 = cx * 2;
    int y0 = cy * 2;
    int sx0 = (x0 < orig_w) ? x0 : (orig_w - 1);
    int sx1 = (x0 + 1 < orig_w) ? (x0 + 1) : (orig_w - 1);
    int sy0 = (y0 < orig_h) ? y0 : (orig_h - 1);
    int sy1 = (y0 + 1 < orig_h) ? (y0 + 1) : (orig_h - 1);

    const uint8_t *ry0 = src_y + (size_t)sy0 * s0;
    const uint8_t *ry1 = src_y + (size_t)sy1 * s0;
    uint8_t *dy0 = dst_y + (size_t)y0 * coded_w + x0;
    uint8_t *dy1 = dy0 + coded_w;
    dy0[0] = ry0[sx0];
    dy0[1] = ry0[sx1];
    dy1[0] = ry1[sx0];
    dy1[1] = ry1[sx1];

    int ow_c = (orig_w + 1) >> 1;
    int oh_c = (orig_h + 1) >> 1;
    int ux = (cx < ow_c) ? cx : (ow_c - 1);
    int uy = (cy < oh_c) ? cy : (oh_c - 1);
    uint8_t u, v;
    if (is_i420) {
        u = src_u[(size_t)uy * s1 + ux];
        v = src_v[(size_t)uy * s2 + ux];
    } else {
        const uint8_t *uvr = src_u + (size_t)uy * s1 + ux * 2;
        u = uvr[0];
        v = uvr[1];
    }
    uint8_t *duv = dst_uv + ((size_t)cy * cw + cx) * 2;
    duv[0] = u;
    duv[1] = v;
}

extern "C" __global__ void k_enc_stage_rgb32(
    const uint8_t * __restrict__ src_rgb,
    uint8_t * __restrict__ dst_y,
    uint8_t * __restrict__ dst_uv,
    int orig_w, int orig_h, int coded_w, int coded_h,
    int pitch, int is_rgba
) {
    int cx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int cy = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    int cw = coded_w >> 1;
    int ch = coded_h >> 1;
    if (cx >= cw || cy >= ch) return;

    int x0 = cx * 2;
    int y0 = cy * 2;
    int sx0 = (x0 < orig_w) ? x0 : (orig_w - 1);
    int sx1 = (x0 + 1 < orig_w) ? (x0 + 1) : (orig_w - 1);
    int sy0 = (y0 < orig_h) ? y0 : (orig_h - 1);
    int sy1 = (y0 + 1 < orig_h) ? (y0 + 1) : (orig_h - 1);

    const uint8_t *p00 = src_rgb + (size_t)sy0 * pitch + sx0 * 4;
    const uint8_t *p10 = src_rgb + (size_t)sy0 * pitch + sx1 * 4;
    const uint8_t *p01 = src_rgb + (size_t)sy1 * pitch + sx0 * 4;
    const uint8_t *p11 = src_rgb + (size_t)sy1 * pitch + sx1 * 4;

    int r_idx = is_rgba ? 0 : 2;
    int b_idx = is_rgba ? 2 : 0;

    int r00 = p00[r_idx], g00 = p00[1], b00 = p00[b_idx];
    int r10 = p10[r_idx], g10 = p10[1], b10 = p10[b_idx];
    int r01 = p01[r_idx], g01 = p01[1], b01 = p01[b_idx];
    int r11 = p11[r_idx], g11 = p11[1], b11 = p11[b_idx];

    uint8_t *dy0 = dst_y + (size_t)y0 * coded_w + x0;
    uint8_t *dy1 = dy0 + coded_w;
    dy0[0] = (uint8_t)clampi(((66 * r00 + 129 * g00 + 25 * b00 + 128) >> 8) + 16, 0, 255);
    dy0[1] = (uint8_t)clampi(((66 * r10 + 129 * g10 + 25 * b10 + 128) >> 8) + 16, 0, 255);
    dy1[0] = (uint8_t)clampi(((66 * r01 + 129 * g01 + 25 * b01 + 128) >> 8) + 16, 0, 255);
    dy1[1] = (uint8_t)clampi(((66 * r11 + 129 * g11 + 25 * b11 + 128) >> 8) + 16, 0, 255);

    int ra = (r00 + r10 + r01 + r11 + 2) >> 2;
    int ga = (g00 + g10 + g01 + g11 + 2) >> 2;
    int ba = (b00 + b10 + b01 + b11 + 2) >> 2;
    uint8_t *duv = dst_uv + ((size_t)cy * cw + cx) * 2;
    duv[0] = (uint8_t)clampi(((-38 * ra - 74 * ga + 112 * ba + 128) >> 8) + 128, 0, 255);
    duv[1] = (uint8_t)clampi(((112 * ra - 94 * ga - 18 * ba + 128) >> 8) + 128, 0, 255);
}

/* Replicate edge texels in-place when active dimensions < coded (MB-aligned) dimensions */
extern "C" __global__ void k_enc_pad_nv12(
    uint8_t * __restrict__ dst_y,
    uint8_t * __restrict__ dst_uv,
    int orig_w, int orig_h, int coded_w, int coded_h
) {
    int cx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int cy = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    int cw = coded_w >> 1;
    int ch = coded_h >> 1;
    if (cx >= cw || cy >= ch) return;

    int x0 = cx * 2;
    int y0 = cy * 2;
    int ow_c = (orig_w + 1) >> 1;
    int oh_c = (orig_h + 1) >> 1;

    if (x0 + 1 < orig_w && y0 + 1 < orig_h && cx < ow_c && cy < oh_c)
        return;

    int sx0 = (x0 < orig_w) ? x0 : (orig_w - 1);
    int sx1 = (x0 + 1 < orig_w) ? (x0 + 1) : (orig_w - 1);
    int sy0 = (y0 < orig_h) ? y0 : (orig_h - 1);
    int sy1 = (y0 + 1 < orig_h) ? (y0 + 1) : (orig_h - 1);

    if (y0 >= orig_h || x0 + 1 >= orig_w) {
        if (x0 >= orig_w || y0 >= orig_h)
            dst_y[(size_t)y0 * coded_w + x0] = dst_y[(size_t)sy0 * coded_w + sx0];
        if (x0 + 1 >= orig_w || y0 >= orig_h)
            dst_y[(size_t)y0 * coded_w + x0 + 1] = dst_y[(size_t)sy0 * coded_w + sx1];
    }
    if (y0 + 1 >= orig_h || x0 + 1 >= orig_w) {
        if (x0 >= orig_w || y0 + 1 >= orig_h)
            dst_y[(size_t)(y0 + 1) * coded_w + x0] = dst_y[(size_t)sy1 * coded_w + sx0];
        if (x0 + 1 >= orig_w || y0 + 1 >= orig_h)
            dst_y[(size_t)(y0 + 1) * coded_w + x0 + 1] = dst_y[(size_t)sy1 * coded_w + sx1];
    }

    if (cx >= ow_c || cy >= oh_c) {
        int ux = (cx < ow_c) ? cx : (ow_c - 1);
        int uy = (cy < oh_c) ? cy : (oh_c - 1);
        const uint8_t *suv = dst_uv + ((size_t)uy * cw + ux) * 2;
        uint8_t *duv = dst_uv + ((size_t)cy * cw + cx) * 2;
        duv[0] = suv[0];
        duv[1] = suv[1];
    }
}
