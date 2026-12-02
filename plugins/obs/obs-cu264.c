/*
 * OBS Studio Encoder Plugin for cu264 (encoder id: "cu264_h264")
 * Supports NV12 and I420 inputs, dynamic CBR bitrate updates, and Annex-B keyframe extraction.
 * Copyright (C) 2026 cabra-lat
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <obs-module.h>
#include <obs-encoder.h>
#include <obs-avc.h>

#include "cu264.h"

/* Core obs_encoder_info / video_output_info ABI is compatible across OBS 30..33+;
 * report 30.0.0 so binaries compiled on newer libobs headers still load on OBS 30+. */
#if defined(LIBOBS_API_MAJOR_VER) && LIBOBS_API_MAJOR_VER >= 30
#  undef LIBOBS_API_VER
#  define LIBOBS_API_VER MAKE_SEMANTIC_VERSION(30, 0, 0)
#endif

OBS_DECLARE_MODULE()

MODULE_EXPORT const char *obs_module_name(void) {
    return "cu264 H.264 CUDA Compute Encoder";
}

MODULE_EXPORT const char *obs_module_description(void) {
    return "Standalone CUDA compute H.264 encoder (Baseline CAVLC & Main CABAC, zero NVENC)";
}

typedef struct {
    obs_encoder_t *encoder;
    void          *cu_enc;
    enum video_format pix_fmt;
    int            width;
    int            height;
    int            fps;
    int            bitrate;
    int            keyint_sec;
    int            device_id;

    uint8_t       *extra_data;
    size_t         extra_data_size;
    uint8_t       *pkt_buf;
    size_t         pkt_cap;
} ObsCu264;

static const char *obs_cu264_get_name(void *type_data) {
    (void)type_data;
    return "cu264 H.264 (CUDA Compute)";
}

static void obs_cu264_defaults(obs_data_t *settings) {
    obs_data_set_default_int(settings, "bitrate", 6000);
    obs_data_set_default_int(settings, "keyint_sec", 2);
    obs_data_set_default_string(settings, "preset", "superfast");
    obs_data_set_default_string(settings, "profile", "baseline");
    obs_data_set_default_int(settings, "device_id", -1);
}

static obs_properties_t *obs_cu264_properties(void *unused) {
    (void)unused;
    obs_properties_t *props = obs_properties_create();
    obs_properties_add_int(props, "bitrate", "Bitrate (kbps)", 150, 100000, 50);
    obs_properties_add_int(props, "keyint_sec", "Keyframe Interval (seconds, 0=1s)", 0, 10, 1);

    obs_property_t *preset = obs_properties_add_list(
        props, "preset", "Preset", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING
    );
    static const char *const presets[] = {
        "ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", NULL
    };
    for (int i = 0; presets[i]; i++) {
        obs_property_list_add_string(preset, presets[i], presets[i]);
    }

    obs_property_t *profile = obs_properties_add_list(
        props, "profile", "Profile", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING
    );
    obs_property_list_add_string(profile, "baseline (Constrained Baseline, CAVLC)", "baseline");
    obs_property_list_add_string(profile, "main (Main Profile, CABAC)", "main");
    obs_property_list_add_string(profile, "high (Constrained High, 8x8 + CABAC)", "high");

    obs_properties_add_int(props, "device_id", "CUDA Device ID (-1 = auto)", -1, 16, 1);
    return props;
}

static inline bool cu264_valid_obs_format(enum video_format fmt) {
    return fmt == VIDEO_FORMAT_NV12 || fmt == VIDEO_FORMAT_I420;
}

static void obs_cu264_video_info(void *data, struct video_scale_info *info) {
    ObsCu264 *ctx = (ObsCu264 *)data;
    enum video_format pref = ctx ? obs_encoder_get_preferred_video_format(ctx->encoder) : VIDEO_FORMAT_NONE;
    if (!cu264_valid_obs_format(pref)) {
        pref = cu264_valid_obs_format(info->format) ? info->format : VIDEO_FORMAT_NV12;
    }
    info->format = pref;
}

static void *obs_cu264_create(obs_data_t *settings, obs_encoder_t *encoder) {
    ObsCu264 *ctx = (ObsCu264 *)calloc(1, sizeof(ObsCu264));
    if (!ctx) return NULL;
    ctx->encoder = encoder;

    video_t *video = obs_encoder_video(encoder);
    const struct video_output_info *voi = video_output_get_info(video);
    struct video_scale_info vsi = {0};
    vsi.format = voi->format;
    vsi.colorspace = voi->colorspace;
    vsi.range = voi->range;
    obs_cu264_video_info(ctx, &vsi);

    ctx->pix_fmt = vsi.format;
    ctx->width = (int)obs_encoder_get_width(encoder);
    ctx->height = (int)obs_encoder_get_height(encoder);
    ctx->fps = (voi->fps_num > 0 && voi->fps_den > 0) ? (int)((voi->fps_num + voi->fps_den / 2) / voi->fps_den) : 30;
    if (ctx->fps < 1) ctx->fps = 30;

    ctx->bitrate = (int)obs_data_get_int(settings, "bitrate");
    if (ctx->bitrate < 150) ctx->bitrate = 6000;
    ctx->keyint_sec = (int)obs_data_get_int(settings, "keyint_sec");
    ctx->device_id = (int)obs_data_get_int(settings, "device_id");
    const char *preset = obs_data_get_string(settings, "preset");
    const char *profile = obs_data_get_string(settings, "profile");

    Cu264EncConfig cfg;
    cu264_enc_config_default(&cfg, ctx->width, ctx->height, ctx->fps, ctx->bitrate);
    if (preset && *preset) (void)cu264_enc_config_preset(&cfg, preset);
    if (profile && *profile) (void)cu264_enc_config_profile(&cfg, profile);
    cfg.gop_size = (ctx->keyint_sec > 0) ? (ctx->keyint_sec * ctx->fps) : ctx->fps;
    cfg.device_id = ctx->device_id;

    ctx->cu_enc = cu264_enc_create(&cfg);
    if (!ctx->cu_enc) {
        blog(LOG_ERROR, "[cu264] cu264_enc_create(%dx%d@%d) failed", ctx->width, ctx->height, ctx->fps);
        free(ctx);
        return NULL;
    }
    return ctx;
}

static void obs_cu264_destroy(void *data) {
    ObsCu264 *ctx = (ObsCu264 *)data;
    if (!ctx) return;
    if (ctx->cu_enc) cu264_enc_destroy(ctx->cu_enc);
    free(ctx->extra_data);
    free(ctx->pkt_buf);
    free(ctx);
}

static bool obs_cu264_update(void *data, obs_data_t *settings) {
    ObsCu264 *ctx = (ObsCu264 *)data;
    if (!ctx || !ctx->cu_enc) return false;
    int br = (int)obs_data_get_int(settings, "bitrate");
    if (br >= 200) {
        ctx->bitrate = br;
        cu264_enc_set_bitrate(ctx->cu_enc, br);
    }
    return true;
}

static void extract_annexb_sps_pps(ObsCu264 *ctx, const uint8_t *au, size_t len) {
    if (ctx->extra_data || len < 8) return;
    /* SPS and PPS NALs appear at the beginning of the first IDR AU before slice IDR NAL (type 5) */
    size_t hdr_end = 0;
    for (size_t i = 0; i + 4 < len; i++) {
        if (au[i] == 0 && au[i + 1] == 0 && au[i + 2] == 0 && au[i + 3] == 1) {
            uint8_t ntype = au[i + 4] & 0x1Fu;
            if (ntype != 7 && ntype != 8 && ntype != 6) {
                hdr_end = i;
                break;
            }
        } else if (au[i] == 0 && au[i + 1] == 0 && au[i + 2] == 1) {
            uint8_t ntype = au[i + 3] & 0x1Fu;
            if (ntype != 7 && ntype != 8 && ntype != 6) {
                hdr_end = i;
                break;
            }
        }
    }
    if (hdr_end > 0) {
        ctx->extra_data = (uint8_t *)malloc(hdr_end);
        if (ctx->extra_data) {
            memcpy(ctx->extra_data, au, hdr_end);
            ctx->extra_data_size = hdr_end;
        }
    }
}

static bool obs_cu264_encode(
    void *data,
    struct encoder_frame *frame,
    struct encoder_packet *packet,
    bool *received_packet
) {
    ObsCu264 *ctx = (ObsCu264 *)data;
    if (!ctx || !ctx->cu_enc || !frame || !packet || !received_packet) return false;

    const uint8_t *au = NULL;
    Cu264EncStats stats;
    int rc = -1;
    if (ctx->pix_fmt == VIDEO_FORMAT_I420) {
        rc = cu264_enc_encode_yuv420p(
            ctx->cu_enc,
            frame->data[0], (int)frame->linesize[0],
            frame->data[1], (int)frame->linesize[1],
            frame->data[2], (int)frame->linesize[2],
            0, &au, &stats
        );
    } else {
        rc = cu264_enc_encode_nv12(
            ctx->cu_enc,
            frame->data[0], (int)frame->linesize[0],
            frame->data[1], (int)frame->linesize[1],
            0, &au, &stats
        );
    }
    if (rc != 0 || !au || stats.bytes <= 0) return false;

    if ((size_t)stats.bytes > ctx->pkt_cap) {
        size_t ncap = (size_t)stats.bytes * 2u;
        uint8_t *nb = (uint8_t *)realloc(ctx->pkt_buf, ncap);
        if (!nb) return false;
        ctx->pkt_buf = nb;
        ctx->pkt_cap = ncap;
    }
    memcpy(ctx->pkt_buf, au, (size_t)stats.bytes);
    if (stats.is_idr) extract_annexb_sps_pps(ctx, ctx->pkt_buf, (size_t)stats.bytes);

    packet->data = ctx->pkt_buf;
    packet->size = (size_t)stats.bytes;
    packet->type = OBS_ENCODER_VIDEO;
    packet->pts = frame->pts;
    packet->dts = frame->pts;
    packet->keyframe = (stats.is_idr != 0);
    *received_packet = true;
    return true;
}

static bool obs_cu264_extra_data(void *data, uint8_t **extra_data, size_t *size) {
    ObsCu264 *ctx = (ObsCu264 *)data;
    if (!ctx || !ctx->extra_data || !ctx->extra_data_size) return false;
    *extra_data = ctx->extra_data;
    *size = ctx->extra_data_size;
    return true;
}

static struct obs_encoder_info obs_cu264_encoder = {
    .id = "cu264_h264",
    .type = OBS_ENCODER_VIDEO,
    .codec = "h264",
    .get_name = obs_cu264_get_name,
    .create = obs_cu264_create,
    .destroy = obs_cu264_destroy,
    .encode = obs_cu264_encode,
    .update = obs_cu264_update,
    .get_properties = obs_cu264_properties,
    .get_defaults = obs_cu264_defaults,
    .get_extra_data = obs_cu264_extra_data,
    .get_video_info = obs_cu264_video_info,
    .caps = OBS_ENCODER_CAP_DYN_BITRATE,
};

bool obs_module_load(void) {
    obs_register_encoder(&obs_cu264_encoder);
    return true;
}
