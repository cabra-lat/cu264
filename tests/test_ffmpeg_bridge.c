/*
 * Automated C verification of plugins/ffmpeg/cu264_avcodec_bridge.c:
 * Encodes real FFmpeg AVFrames (AV_PIX_FMT_NV12 & AV_PIX_FMT_YUV420P) -> AVPacket via cu264,
 * decodes EVERY AVPacket with BOTH libavcodec (FFmpeg H.264 decoder) and cu264_ff_decode_avpacket,
 * and asserts exact pixel-for-pixel equality (max_diff == 0).
 *
 * Copyright (C) 2026 cabra-lat
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <libavcodec/avcodec.h>
#include <libavutil/frame.h>
#include <libavutil/pixfmt.h>

#include "cu264.h"
#include "cu264_avcodec_bridge.h"

static int compare_avframes(const AVFrame *cu_out_f, const AVFrame *ff_out_f) {
    int max_diff = 0;
    const int w = ff_out_f->width, h = ff_out_f->height;
    assert(cu_out_f->width == w && cu_out_f->height == h && cu_out_f->format == AV_PIX_FMT_NV12);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int a = cu_out_f->data[0][y * cu_out_f->linesize[0] + x];
            int b = ff_out_f->data[0][y * ff_out_f->linesize[0] + x];
            int d = a > b ? (a - b) : (b - a);
            if (d > max_diff) max_diff = d;
        }
    }
    for (int y = 0; y < h / 2; y++) {
        for (int x = 0; x < w / 2; x++) {
            int u_a = cu_out_f->data[1][y * cu_out_f->linesize[1] + x * 2 + 0];
            int v_a = cu_out_f->data[1][y * cu_out_f->linesize[1] + x * 2 + 1];
            int u_b = (ff_out_f->format == AV_PIX_FMT_NV12)
                ? ff_out_f->data[1][y * ff_out_f->linesize[1] + x * 2 + 0]
                : ff_out_f->data[1][y * ff_out_f->linesize[1] + x];
            int v_b = (ff_out_f->format == AV_PIX_FMT_NV12)
                ? ff_out_f->data[1][y * ff_out_f->linesize[1] + x * 2 + 1]
                : ff_out_f->data[2][y * ff_out_f->linesize[2] + x];
            int du = u_a > u_b ? (u_a - u_b) : (u_b - u_a);
            int dv = v_a > v_b ? (v_a - v_b) : (v_b - v_a);
            if (du > max_diff) max_diff = du;
            if (dv > max_diff) max_diff = dv;
        }
    }
    return max_diff;
}

static void run_pix_fmt_test(enum AVPixelFormat pix_fmt, const char *label) {
    const int w = 640, h = 360, frames = 16;

    Cu264EncConfig cfg;
    cu264_enc_config_default(&cfg, w, h, 30, 4000);
    assert(cu264_enc_config_preset(&cfg, "superfast") == 0);
    void *cu_enc = cu264_enc_create(&cfg);
    void *cu_dec = cu264_dec_create();
    assert(cu_enc && cu_dec);

    const AVCodec *ff_dec_codec = avcodec_find_decoder(AV_CODEC_ID_H264);
    assert(ff_dec_codec != NULL);
    AVCodecContext *ff_ctx = avcodec_alloc_context3(ff_dec_codec);
    assert(ff_ctx && avcodec_open2(ff_ctx, ff_dec_codec, NULL) == 0);

    AVFrame *src_f = av_frame_alloc();
    AVFrame *cu_out_f = av_frame_alloc();
    AVFrame *ff_out_f = av_frame_alloc();
    AVPacket *pkt = av_packet_alloc();
    assert(src_f && cu_out_f && ff_out_f && pkt);

    src_f->format = pix_fmt;
    src_f->width = w;
    src_f->height = h;
    assert(av_frame_get_buffer(src_f, 0) == 0);

    int max_diff = 0;
    for (int f = 0; f < frames; f++) {
        assert(av_frame_make_writable(src_f) == 0);
        src_f->pts = f;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                src_f->data[0][y * src_f->linesize[0] + x] = (uint8_t)((x * 2 + y + f * 5) & 0xFF);
            }
        }
        if (pix_fmt == AV_PIX_FMT_NV12) {
            for (int y = 0; y < h / 2; y++) {
                for (int x = 0; x < w; x += 2) {
                    src_f->data[1][y * src_f->linesize[1] + x + 0] = (uint8_t)((100 + f) & 0xFF);
                    src_f->data[1][y * src_f->linesize[1] + x + 1] = (uint8_t)((150 - f) & 0xFF);
                }
            }
        } else {
            for (int y = 0; y < h / 2; y++) {
                memset(src_f->data[1] + y * src_f->linesize[1], (100 + f) & 0xFF, (size_t)(w / 2));
                memset(src_f->data[2] + y * src_f->linesize[2], (150 - f) & 0xFF, (size_t)(w / 2));
            }
        }

        Cu264EncStats st;
        assert(cu264_ff_encode_avframe(cu_enc, src_f, (f == 0), pkt, &st) == 0);
        assert(pkt->size == st.bytes && pkt->pts == f);
        if (f == 0) assert((pkt->flags & AV_PKT_FLAG_KEY) != 0);

        assert(cu264_ff_decode_avpacket(cu_dec, pkt, cu_out_f, NULL) == 1);
        assert(cu_out_f->width == w && cu_out_f->height == h && cu_out_f->format == AV_PIX_FMT_NV12);

        assert(avcodec_send_packet(ff_ctx, pkt) == 0);
        assert(avcodec_receive_frame(ff_ctx, ff_out_f) == 0);
        assert(ff_out_f->width == w && ff_out_f->height == h);

        int d = compare_avframes(cu_out_f, ff_out_f);
        if (d > max_diff) max_diff = d;
        assert(max_diff == 0);
        av_frame_unref(ff_out_f);
    }
    assert(cu264_ff_flush_decoder(cu_dec, cu_out_f, NULL) == 0);

    av_packet_free(&pkt);
    av_frame_free(&src_f);
    av_frame_free(&cu_out_f);
    av_frame_free(&ff_out_f);
    avcodec_free_context(&ff_ctx);
    cu264_dec_destroy(cu_dec);
    cu264_enc_destroy(cu_enc);

    printf("[PASS] ffmpeg_bridge_%s: %d AVFrames encoded/decoded BIT-EXACT vs libavcodec (max_diff=%d)!\n",
           label, frames, max_diff);
}

typedef struct {
    uint8_t buf[2048];
    int bit_pos;
} BrBitW;

static void br_put(BrBitW *b, uint32_t val, int n) {
    for (int i = n - 1; i >= 0; i--) {
        int byte = b->bit_pos >> 3, bit = 7 - (b->bit_pos & 7);
        if (bit == 7) b->buf[byte] = 0;
        if ((val >> i) & 1u) b->buf[byte] |= (uint8_t)(1u << bit);
        b->bit_pos++;
    }
}

static void br_ue(BrBitW *b, uint32_t v) {
    uint32_t x = v + 1;
    int lz = 0;
    for (uint32_t t = x; t > 1; t >>= 1) lz++;
    br_put(b, 0, lz);
    br_put(b, x, lz + 1);
}

static void br_se(BrBitW *b, int v) {
    br_ue(b, (v <= 0) ? (uint32_t)(-2 * v) : (uint32_t)(2 * v - 1));
}

static int br_emit_nal(uint8_t *dst, int off, uint8_t hdr, const BrBitW *b) {
    int rlen = b->bit_pos >> 3;
    int z = 0;
    dst[off++] = 0; dst[off++] = 0; dst[off++] = 0; dst[off++] = 1;
    dst[off++] = hdr;
    for (int i = 0; i < rlen; i++) {
        if (z >= 2 && b->buf[i] <= 3) { dst[off++] = 3; z = 0; }
        dst[off++] = b->buf[i];
        z = (b->buf[i] == 0) ? (z + 1) : 0;
    }
    return off;
}

static int br_encode_ipcm(uint8_t *out, int off, int is_idr, int fn, int poc_lsb, uint8_t by, uint8_t bu, uint8_t bv) {
    BrBitW bw = {{0}, 0};
    br_ue(&bw, 0); br_ue(&bw, is_idr ? 7 : 5); br_ue(&bw, 0);
    br_put(&bw, (uint32_t)fn, 4);
    if (is_idr) br_ue(&bw, 0);
    br_put(&bw, (uint32_t)poc_lsb, 4);
    br_put(&bw, 0, is_idr ? 2 : 3);
    br_se(&bw, 0); br_ue(&bw, 1);
    if (!is_idr) br_ue(&bw, 0);
    br_ue(&bw, is_idr ? 25u : 30u);
    while (bw.bit_pos & 7) br_put(&bw, 0, 1);
    for (int i = 0; i < 256; i++) br_put(&bw, (uint8_t)(by + (i & 31)), 8);
    for (int i = 0; i < 64; i++) br_put(&bw, (uint8_t)(bu + (i & 15)), 8);
    for (int i = 0; i < 64; i++) br_put(&bw, (uint8_t)(bv + (i & 15)), 8);
    br_put(&bw, 1, 1);
    while (bw.bit_pos & 7) br_put(&bw, 0, 1);
    return br_emit_nal(out, off, is_idr ? 0x65 : 0x41, &bw);
}

static void run_bframe_flush_test(void) {
    uint8_t bs[4096];
    int au_offs[3], au_lens[3], off = 0;
    BrBitW bw = {{0}, 0};

    br_put(&bw, 77, 8); br_put(&bw, 0, 8); br_put(&bw, 30, 8);
    br_ue(&bw, 0); br_ue(&bw, 0); br_ue(&bw, 0); br_ue(&bw, 0); br_ue(&bw, 2); br_put(&bw, 0, 1);
    br_ue(&bw, 0); br_ue(&bw, 0); br_put(&bw, 1, 1); br_put(&bw, 1, 1); br_put(&bw, 0, 1); br_put(&bw, 0, 1);
    br_put(&bw, 1, 1); while (bw.bit_pos & 7) br_put(&bw, 0, 1);
    off = br_emit_nal(bs, off, 0x67, &bw);

    memset(&bw, 0, sizeof(bw));
    br_ue(&bw, 0); br_ue(&bw, 0); br_put(&bw, 0, 1); br_put(&bw, 0, 1); br_ue(&bw, 0);
    br_ue(&bw, 0); br_ue(&bw, 0); br_put(&bw, 0, 1); br_put(&bw, 1, 2);
    br_se(&bw, 0); br_se(&bw, 0); br_se(&bw, 0); br_put(&bw, 1, 1); br_put(&bw, 0, 2);
    br_put(&bw, 1, 1); while (bw.bit_pos & 7) br_put(&bw, 0, 1);
    off = br_emit_nal(bs, off, 0x68, &bw);

    au_offs[0] = 0;
    off = br_encode_ipcm(bs, off, 1, 0, 0, 60, 100, 140);
    au_lens[0] = off - au_offs[0];

    au_offs[1] = off;
    off = br_encode_ipcm(bs, off, 0, 1, 4, 150, 180, 90);
    au_lens[1] = off - au_offs[1];

    au_offs[2] = off;
    memset(&bw, 0, sizeof(bw));
    br_ue(&bw, 0); br_ue(&bw, 6); br_ue(&bw, 0); br_put(&bw, 2, 4); br_put(&bw, 2, 4);
    br_put(&bw, 1, 1); br_put(&bw, 0, 1); br_put(&bw, 0, 1); br_put(&bw, 0, 1);
    br_ue(&bw, 5); br_ue(&bw, 6);
    br_put(&bw, 1, 1); br_se(&bw, 48); br_se(&bw, -11); br_put(&bw, 1, 1); br_se(&bw, 80); br_se(&bw, 7); br_se(&bw, 40); br_se(&bw, -9);
    br_put(&bw, 1, 1); br_se(&bw, 20); br_se(&bw, 15); br_put(&bw, 1, 1); br_se(&bw, 52); br_se(&bw, -13); br_se(&bw, 96); br_se(&bw, 11);
    br_se(&bw, 0); br_ue(&bw, 0); br_se(&bw, 0); br_se(&bw, 0);
    br_ue(&bw, 0); br_ue(&bw, 3); br_se(&bw, 1); br_se(&bw, -1); br_se(&bw, 2); br_se(&bw, -2); br_ue(&bw, 0);
    br_put(&bw, 1, 1); while (bw.bit_pos & 7) br_put(&bw, 0, 1);
    off = br_emit_nal(bs, off, 0x01, &bw);
    au_lens[2] = off - au_offs[2];

    void *cu_dec = cu264_dec_create();
    const AVCodec *ff_dec_codec = avcodec_find_decoder(AV_CODEC_ID_H264);
    AVCodecContext *ff_ctx = avcodec_alloc_context3(ff_dec_codec);
    assert(cu_dec && ff_dec_codec && ff_ctx && avcodec_open2(ff_ctx, ff_dec_codec, NULL) == 0);
    AVFrame *cu_out_f = av_frame_alloc();
    AVFrame *ff_frames[3];
    AVPacket *pkt = av_packet_alloc();
    assert(cu_out_f && pkt);
    for (int i = 0; i < 3; i++) {
        ff_frames[i] = av_frame_alloc();
        assert(ff_frames[i] != NULL);
    }

    int ff_count = 0;
    for (int i = 0; i < 3; i++) {
        pkt->data = bs + au_offs[i];
        pkt->size = au_lens[i];
        assert(avcodec_send_packet(ff_ctx, pkt) == 0);
        while (ff_count < 3 && avcodec_receive_frame(ff_ctx, ff_frames[ff_count]) == 0)
            ff_count++;
    }
    assert(avcodec_send_packet(ff_ctx, NULL) == 0);
    while (ff_count < 3 && avcodec_receive_frame(ff_ctx, ff_frames[ff_count]) == 0)
        ff_count++;
    assert(ff_count == 3);

    int cu_frames = 0, cu_flushed = 0, max_diff = 0;
    for (int i = 0; i < 3; i++) {
        pkt->data = bs + au_offs[i];
        pkt->size = au_lens[i];
        int rc = cu264_ff_decode_avpacket(cu_dec, pkt, cu_out_f, NULL);
        assert(rc == 0 || rc == 1);
        if (rc == 1) {
            int d = compare_avframes(cu_out_f, ff_frames[cu_frames]);
            if (d > max_diff) max_diff = d;
            cu_frames++;
        }
    }
    while (1) {
        int rc = cu264_ff_flush_decoder(cu_dec, cu_out_f, NULL);
        assert(rc == 0 || rc == 1);
        if (rc == 0) break;
        assert(cu_frames < 3);
        int d = compare_avframes(cu_out_f, ff_frames[cu_frames]);
        if (d > max_diff) max_diff = d;
        cu_frames++;
        cu_flushed++;
    }
    assert(cu_frames == 3 && cu_flushed > 0 && max_diff == 0);

    av_packet_free(&pkt);
    av_frame_free(&cu_out_f);
    for (int i = 0; i < 3; i++) av_frame_free(&ff_frames[i]);
    avcodec_free_context(&ff_ctx);
    cu264_dec_destroy(cu_dec);
    printf("[PASS] ffmpeg_bridge_bframe_flush: %d frames (flushed=%d) BIT-EXACT vs libavcodec (max_diff=%d)!\n",
           cu_frames, cu_flushed, max_diff);
}

int main(void) {
    run_pix_fmt_test(AV_PIX_FMT_NV12, "nv12");
    run_pix_fmt_test(AV_PIX_FMT_YUV420P, "yuv420p");
    run_bframe_flush_test();
    return 0;
}
