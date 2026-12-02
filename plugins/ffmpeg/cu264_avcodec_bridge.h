/*
 * Standalone FFmpeg AVFrame/AVPacket <-> cu264 C bridge (works with stock system libavcodec/libavutil)
 * Supports NV12, YUV420P, and zero-copy AV_PIX_FMT_CUDA AVFrames without patching FFmpeg.
 * Copyright (C) 2026 cabra-lat
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#ifndef CU264_AVCODEC_BRIDGE_H
#define CU264_AVCODEC_BRIDGE_H

#include <libavcodec/avcodec.h>
#include <libavutil/frame.h>
#include "cu264.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Encode one FFmpeg AVFrame (AV_PIX_FMT_NV12, AV_PIX_FMT_YUV420P, or zero-copy AV_PIX_FMT_CUDA)
 * into an FFmpeg AVPacket (`AV_PKT_FLAG_KEY` set on IDR, pts/dts preserved).
 * Returns 0 on success, <0 on error.
 */
int cu264_ff_encode_avframe(
    void *enc,
    const AVFrame *frame,
    int force_idr,
    AVPacket *pkt,
    Cu264EncStats *out_stats
);

/**
 * Decode one H.264 Annex-B AVPacket into a caller-allocated or fresh NV12 AVFrame.
 * If `frame->buf[0] == NULL`, allocates NV12 buffers matching decoded width/height.
 * Returns 1 if a frame was produced, 0 on parameter-set-only AU or buffered reorder, <0 on error.
 */
int cu264_ff_decode_avpacket(
    void *dec,
    const AVPacket *pkt,
    AVFrame *frame,
    Cu264DecFrame *out_meta
);

/**
 * Flush one reordered NV12 frame from the decoder DPB at end-of-stream.
 * Returns 1 if a frame was produced, 0 when empty, <0 on error.
 */
int cu264_ff_flush_decoder(
    void *dec,
    AVFrame *frame,
    Cu264DecFrame *out_meta
);

#ifdef __cplusplus
}
#endif

#endif
