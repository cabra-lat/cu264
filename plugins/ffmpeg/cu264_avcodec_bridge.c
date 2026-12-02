/*
 * Standalone FFmpeg AVFrame/AVPacket <-> cu264 C bridge implementation
 * Copyright (C) 2026 cabra-lat
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <string.h>
#include <libavutil/error.h>
#include <libavutil/hwcontext.h>
#ifndef CUDA_VERSION
#define CUDA_VERSION 11000
typedef struct CUctx_st *CUcontext;
typedef struct CUstream_st *CUstream;
#endif
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/pixfmt.h>

#include "cu264_avcodec_bridge.h"

int cu264_ff_encode_avframe(
    void *enc,
    const AVFrame *frame,
    int force_idr,
    AVPacket *pkt,
    Cu264EncStats *out_stats
) {
    if (!enc || !frame || !pkt) return AVERROR(EINVAL);

    const uint8_t *au = NULL;
    Cu264EncStats stats;
    int rc = -1;

    if (frame->format == AV_PIX_FMT_NV12) {
        rc = cu264_enc_encode_nv12(
            enc,
            frame->data[0], frame->linesize[0],
            frame->data[1], frame->linesize[1],
            force_idr, &au, &stats
        );
    } else if (frame->format == AV_PIX_FMT_YUV420P) {
        rc = cu264_enc_encode_yuv420p(
            enc,
            frame->data[0], frame->linesize[0],
            frame->data[1], frame->linesize[1],
            frame->data[2], frame->linesize[2],
            force_idr, &au, &stats
        );
    } else if (frame->format == AV_PIX_FMT_CUDA && frame->hw_frames_ctx) {
        AVHWFramesContext *fctx = (AVHWFramesContext *)frame->hw_frames_ctx->data;
        Cu264DevInput dev_in = {0};
        if (fctx->sw_format == AV_PIX_FMT_NV12) {
            dev_in.pix_fmt = CU264_FMT_NV12;
            dev_in.planes[0] = (uint64_t)(uintptr_t)frame->data[0];
            dev_in.planes[1] = (uint64_t)(uintptr_t)frame->data[1];
            dev_in.strides[0] = frame->linesize[0];
            dev_in.strides[1] = frame->linesize[1];
        } else if (fctx->sw_format == AV_PIX_FMT_YUV420P) {
            dev_in.pix_fmt = CU264_FMT_YUV420P;
            dev_in.planes[0] = (uint64_t)(uintptr_t)frame->data[0];
            dev_in.planes[1] = (uint64_t)(uintptr_t)frame->data[1];
            dev_in.planes[2] = (uint64_t)(uintptr_t)frame->data[2];
            dev_in.strides[0] = frame->linesize[0];
            dev_in.strides[1] = frame->linesize[1];
            dev_in.strides[2] = frame->linesize[2];
        } else if (fctx->sw_format == AV_PIX_FMT_BGRA || fctx->sw_format == AV_PIX_FMT_RGBA) {
            dev_in.pix_fmt = (fctx->sw_format == AV_PIX_FMT_RGBA) ? CU264_FMT_RGBA : CU264_FMT_BGRA;
            dev_in.planes[0] = (uint64_t)(uintptr_t)frame->data[0];
            dev_in.strides[0] = frame->linesize[0];
        } else {
            return AVERROR(ENOSYS);
        }
        if (fctx->device_ctx && fctx->device_ctx->hwctx) {
            AVCUDADeviceContext *cuctx = (AVCUDADeviceContext *)fctx->device_ctx->hwctx;
            dev_in.cuda_stream = (void *)cuctx->stream;
        }
        rc = cu264_enc_encode_device(enc, &dev_in, force_idr, &au, &stats);
    } else {
        return AVERROR(ENOSYS);
    }

    if (rc != 0 || !au || stats.bytes <= 0) return AVERROR_EXTERNAL;

    av_packet_unref(pkt);
    int prc = av_new_packet(pkt, stats.bytes);
    if (prc < 0) return prc;

    memcpy(pkt->data, au, (size_t)stats.bytes);
    pkt->pts = frame->pts;
    pkt->dts = frame->pts;
    pkt->duration = frame->duration;
    pkt->flags = stats.is_idr ? AV_PKT_FLAG_KEY : 0;

    if (out_stats) *out_stats = stats;
    return 0;
}

static int copy_decf_to_avframe(const Cu264DecFrame *decf, AVFrame *frame, int64_t pts, Cu264DecFrame *out_meta) {
    if (frame->buf[0] && (frame->width != decf->width || frame->height != decf->height || frame->format != AV_PIX_FMT_NV12)) {
        av_frame_unref(frame);
    }
    if (!frame->buf[0]) {
        frame->format = AV_PIX_FMT_NV12;
        frame->width = decf->width;
        frame->height = decf->height;
        int grc = av_frame_get_buffer(frame, 0);
        if (grc < 0) return grc;
    } else if (av_frame_make_writable(frame) < 0) {
        return AVERROR(ENOMEM);
    }

    int w = decf->width, h = decf->height, ch = h / 2;
    for (int r = 0; r < h; r++) {
        memcpy(frame->data[0] + (size_t)r * frame->linesize[0], decf->nv12 + (size_t)r * w, (size_t)w);
    }
    const uint8_t *src_uv = decf->nv12 + (size_t)w * h;
    for (int r = 0; r < ch; r++) {
        memcpy(frame->data[1] + (size_t)r * frame->linesize[1], src_uv + (size_t)r * w, (size_t)w);
    }
    frame->pts = pts;
    if (decf->is_idr) frame->flags |= AV_FRAME_FLAG_KEY;
    else frame->flags &= ~AV_FRAME_FLAG_KEY;

    if (out_meta) *out_meta = *decf;
    return 1;
}

int cu264_ff_decode_avpacket(
    void *dec,
    const AVPacket *pkt,
    AVFrame *frame,
    Cu264DecFrame *out_meta
) {
    if (!dec || !pkt || !pkt->data || pkt->size <= 0 || !frame) return AVERROR(EINVAL);

    Cu264DecFrame decf;
    int rc = cu264_dec_decode_au(dec, pkt->data, pkt->size, &decf);
    if (rc < 0) return AVERROR_INVALIDDATA;
    if (rc == 0) return 0;
    return copy_decf_to_avframe(&decf, frame, pkt->pts, out_meta);
}

int cu264_ff_flush_decoder(
    void *dec,
    AVFrame *frame,
    Cu264DecFrame *out_meta
) {
    if (!dec || !frame) return AVERROR(EINVAL);
    Cu264DecFrame decf;
    int rc = cu264_dec_flush(dec, &decf);
    if (rc < 0) return AVERROR_INVALIDDATA;
    if (rc == 0) return 0;
    return copy_decf_to_avframe(&decf, frame, AV_NOPTS_VALUE, out_meta);
}
