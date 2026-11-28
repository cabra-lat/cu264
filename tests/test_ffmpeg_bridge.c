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
        assert(max_diff == 0);
        av_frame_unref(ff_out_f);
    }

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

int main(void) {
    run_pix_fmt_test(AV_PIX_FMT_NV12, "nv12");
    run_pix_fmt_test(AV_PIX_FMT_YUV420P, "yuv420p");
    return 0;
}
