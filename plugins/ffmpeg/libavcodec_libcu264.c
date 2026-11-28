/*
 * Reference FFmpeg libavcodec FFCodec encoder template for source builds (`--enable-cu264`).
 * Drop into FFmpeg's `libavcodec/libcu264.c` or compile against an FFmpeg internal build tree.
 * For stock distribution FFmpeg without recompiling FFmpeg, use `cu264_avcodec_bridge.h/.c`.
 *
 * Copyright (C) 2026 cabra-lat
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#ifdef CU264_FFMPEG_INTERNAL_BUILD

#include "codec_internal.h"
#include "encode.h"
#include "libavutil/hwcontext.h"
#ifndef CUDA_VERSION
#define CUDA_VERSION 11000
typedef struct CUctx_st *CUcontext;
typedef struct CUstream_st *CUstream;
#endif
#include "libavutil/hwcontext_cuda.h"
#include "libavutil/opt.h"
#include "cu264.h"

typedef struct Cu264FFContext {
    AVClass *class;
    void *enc;
    char *preset;
    int device_id;
    int deblock;
    int halfpel;
    int p_intra;
} Cu264FFContext;

static av_cold int libcu264_close(AVCodecContext *avctx) {
    Cu264FFContext *s = avctx->priv_data;
    if (s->enc) {
        cu264_enc_destroy(s->enc);
        s->enc = NULL;
    }
    return 0;
}

static av_cold int libcu264_init(AVCodecContext *avctx) {
    Cu264FFContext *s = avctx->priv_data;
    int fps = 30;
    if (avctx->framerate.num > 0 && avctx->framerate.den > 0) {
        fps = (int)av_q2d(avctx->framerate);
    } else if (avctx->time_base.den > 0 && avctx->time_base.num > 0) {
        fps = (int)(avctx->time_base.den / avctx->time_base.num);
    }
    if (fps < 1) fps = 30;

    int bitrate_kbps = (avctx->bit_rate > 0) ? (int)(avctx->bit_rate / 1000) : 4500;
    Cu264EncConfig cfg;
    cu264_enc_config_default(&cfg, avctx->width, avctx->height, fps, bitrate_kbps);
    if (s->preset && cu264_enc_config_preset(&cfg, s->preset) != 0) {
        av_log(avctx, AV_LOG_WARNING, "Unknown cu264 preset '%s'\n", s->preset);
    }
    if (avctx->gop_size > 0) cfg.gop_size = avctx->gop_size;
    if (s->deblock >= 0) cfg.enable_deblock = s->deblock ? 1 : 0;
    if (s->halfpel >= 0) cfg.enable_halfpel = s->halfpel ? 1 : 0;
    if (s->p_intra >= 0) cfg.enable_p_intra = s->p_intra ? 1 : 0;
    cfg.device_id = s->device_id;

    s->enc = cu264_enc_create(&cfg);
    if (!s->enc) {
        av_log(avctx, AV_LOG_ERROR, "cu264_enc_create failed\n");
        return AVERROR_EXTERNAL;
    }
    return 0;
}

static int libcu264_encode2(AVCodecContext *avctx, AVPacket *pkt, const AVFrame *frame, int *got_packet) {
    Cu264FFContext *s = avctx->priv_data;
    if (!frame) {
        *got_packet = 0;
        return 0;
    }
    const uint8_t *au = NULL;
    Cu264EncStats stats;
    int force_idr = (frame->pict_type == AV_PICTURE_TYPE_I) ? 1 : 0;
    int rc = -1;

    if (frame->format == AV_PIX_FMT_NV12) {
        rc = cu264_enc_encode_nv12(s->enc, frame->data[0], frame->linesize[0],
                                   frame->data[1], frame->linesize[1], force_idr, &au, &stats);
    } else if (frame->format == AV_PIX_FMT_YUV420P) {
        rc = cu264_enc_encode_yuv420p(s->enc, frame->data[0], frame->linesize[0],
                                      frame->data[1], frame->linesize[1],
                                      frame->data[2], frame->linesize[2], force_idr, &au, &stats);
    } else if (frame->format == AV_PIX_FMT_CUDA && frame->hw_frames_ctx) {
        AVHWFramesContext *fctx = (AVHWFramesContext *)frame->hw_frames_ctx->data;
        Cu264DevInput in = {0};
        in.pix_fmt = (fctx->sw_format == AV_PIX_FMT_YUV420P) ? CU264_FMT_YUV420P : CU264_FMT_NV12;
        in.planes[0] = (uint64_t)(uintptr_t)frame->data[0];
        in.planes[1] = (uint64_t)(uintptr_t)frame->data[1];
        in.planes[2] = (uint64_t)(uintptr_t)frame->data[2];
        in.strides[0] = frame->linesize[0];
        in.strides[1] = frame->linesize[1];
        in.strides[2] = frame->linesize[2];
        rc = cu264_enc_encode_device(s->enc, &in, force_idr, &au, &stats);
    } else {
        return AVERROR(EINVAL);
    }

    if (rc != 0 || !au || stats.bytes <= 0) return AVERROR_EXTERNAL;
    int ret = ff_get_encode_buffer(avctx, pkt, stats.bytes, 0);
    if (ret < 0) return ret;
    memcpy(pkt->data, au, (size_t)stats.bytes);
    pkt->pts = frame->pts;
    pkt->dts = frame->pts;
    pkt->flags = stats.is_idr ? AV_PKT_FLAG_KEY : 0;
    *got_packet = 1;
    return 0;
}

#define OFFSET(x) offsetof(Cu264FFContext, x)
#define VE AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_ENCODING_PARAM
static const AVOption libcu264_options[] = {
    { "preset", "Set encoding preset (ultrafast..slow)", OFFSET(preset), AV_OPT_TYPE_STRING, { .str = "medium" }, 0, 0, VE },
    { "cu264_device", "CUDA device index (-1 = auto)", OFFSET(device_id), AV_OPT_TYPE_INT, { .i64 = -1 }, -1, 64, VE },
    { "deblock", "Override in-loop deblocking (-1 = preset)", OFFSET(deblock), AV_OPT_TYPE_INT, { .i64 = -1 }, -1, 1, VE },
    { "halfpel", "Override 6-tap half-pel ME (-1 = preset)", OFFSET(halfpel), AV_OPT_TYPE_INT, { .i64 = -1 }, -1, 1, VE },
    { "p_intra", "Override P-frame intra fallback (-1 = preset)", OFFSET(p_intra), AV_OPT_TYPE_INT, { .i64 = -1 }, -1, 1, VE },
    { NULL }
};

static const AVClass libcu264_class = {
    .class_name = "h264_cu264",
    .item_name  = av_default_item_name,
    .option     = libcu264_options,
    .version    = LIBAVUTIL_VERSION_INT,
};

static const enum AVPixelFormat libcu264_pix_fmts[] = {
    AV_PIX_FMT_NV12, AV_PIX_FMT_YUV420P, AV_PIX_FMT_CUDA, AV_PIX_FMT_NONE
};

const FFCodec ff_h264_cu264_encoder = {
    .p.name         = "h264_cu264",
    CODEC_LONG_NAME("cu264 CUDA Compute H.264 Constrained Baseline"),
    .p.type         = AVMEDIA_TYPE_VIDEO,
    .p.id           = AV_CODEC_ID_H264,
    .p.capabilities = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_HARDWARE,
    .p.priv_class   = &libcu264_class,
    .p.pix_fmts     = libcu264_pix_fmts,
    .priv_data_size = sizeof(Cu264FFContext),
    .init           = libcu264_init,
    FF_CODEC_ENCODE_CB(libcu264_encode2),
    .close          = libcu264_close,
};

#endif /* CU264_FFMPEG_INTERNAL_BUILD */
