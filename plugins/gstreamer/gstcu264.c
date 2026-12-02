/*
 * GStreamer 1.0 plugin for cu264 (elements: cu264enc, cu264dec)
 * Copyright (C) 2026 cabra-lat
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#ifndef PACKAGE
#define PACKAGE "cu264"
#endif

#include <string.h>
#include <gst/gst.h>
#include <gst/video/video.h>
#include <gst/video/gstvideoencoder.h>
#include <gst/video/gstvideodecoder.h>

#include "cu264.h"

/* ─────────────────────────────── cu264enc ─────────────────────────────── */

typedef struct _GstCu264Enc {
    GstVideoEncoder parent;
    void *enc;
    GstVideoCodecState *input_state;

    guint bitrate_kbps;
    gchar *preset;
    gchar *profile;
    gint gop_size;
    gint device_id;
    gboolean deblock;
    gboolean halfpel;
    gboolean p_intra;
    gboolean override_deblock;
    gboolean override_halfpel;
    gboolean override_p_intra;
} GstCu264Enc;

typedef struct _GstCu264EncClass {
    GstVideoEncoderClass parent_class;
} GstCu264EncClass;

enum {
    ENC_PROP_0,
    ENC_PROP_BITRATE,
    ENC_PROP_PRESET,
    ENC_PROP_PROFILE,
    ENC_PROP_GOP_SIZE,
    ENC_PROP_DEVICE_ID,
    ENC_PROP_DEBLOCK,
    ENC_PROP_HALFPEL,
    ENC_PROP_P_INTRA,
};

static GstStaticPadTemplate enc_sink_template = GST_STATIC_PAD_TEMPLATE(
    "sink",
    GST_PAD_SINK,
    GST_PAD_ALWAYS,
    GST_STATIC_CAPS(GST_VIDEO_CAPS_MAKE("{ NV12, I420 }"))
);

static GstStaticPadTemplate enc_src_template = GST_STATIC_PAD_TEMPLATE(
    "src",
    GST_PAD_SRC,
    GST_PAD_ALWAYS,
    GST_STATIC_CAPS(
        "video/x-h264, "
        "stream-format = (string) byte-stream, "
        "alignment = (string) au, "
        "profile = (string) { constrained-baseline, main, high }"
    )
);

GType gst_cu264_enc_get_type(void);
G_DEFINE_TYPE(GstCu264Enc, gst_cu264_enc, GST_TYPE_VIDEO_ENCODER)

static void gst_cu264_enc_finalize(GObject *obj) {
    GstCu264Enc *self = (GstCu264Enc *)obj;
    if (self->enc) {
        cu264_enc_destroy(self->enc);
        self->enc = NULL;
    }
    if (self->input_state) {
        gst_video_codec_state_unref(self->input_state);
        self->input_state = NULL;
    }
    g_free(self->preset);
    self->preset = NULL;
    g_free(self->profile);
    self->profile = NULL;
    G_OBJECT_CLASS(gst_cu264_enc_parent_class)->finalize(obj);
}

static void gst_cu264_enc_set_property(GObject *obj, guint prop_id, const GValue *val, GParamSpec *pspec) {
    GstCu264Enc *self = (GstCu264Enc *)obj;
    switch (prop_id) {
    case ENC_PROP_BITRATE:
        self->bitrate_kbps = g_value_get_uint(val);
        if (self->enc) cu264_enc_set_bitrate(self->enc, (int)self->bitrate_kbps);
        break;
    case ENC_PROP_PRESET:
        g_free(self->preset);
        self->preset = g_value_dup_string(val);
        break;
    case ENC_PROP_PROFILE:
        g_free(self->profile);
        self->profile = g_value_dup_string(val);
        break;
    case ENC_PROP_GOP_SIZE:
        self->gop_size = g_value_get_int(val);
        break;
    case ENC_PROP_DEVICE_ID:
        self->device_id = g_value_get_int(val);
        break;
    case ENC_PROP_DEBLOCK:
        self->deblock = g_value_get_boolean(val);
        self->override_deblock = TRUE;
        break;
    case ENC_PROP_HALFPEL:
        self->halfpel = g_value_get_boolean(val);
        self->override_halfpel = TRUE;
        break;
    case ENC_PROP_P_INTRA:
        self->p_intra = g_value_get_boolean(val);
        self->override_p_intra = TRUE;
        break;
    default:
        G_OBJECT_WARN_INVALID_PROPERTY_ID(obj, prop_id, pspec);
        break;
    }
}

static void gst_cu264_enc_get_property(GObject *obj, guint prop_id, GValue *val, GParamSpec *pspec) {
    GstCu264Enc *self = (GstCu264Enc *)obj;
    switch (prop_id) {
    case ENC_PROP_BITRATE:   g_value_set_uint(val, self->bitrate_kbps); break;
    case ENC_PROP_PRESET:    g_value_set_string(val, self->preset); break;
    case ENC_PROP_PROFILE:   g_value_set_string(val, self->profile); break;
    case ENC_PROP_GOP_SIZE:  g_value_set_int(val, self->gop_size); break;
    case ENC_PROP_DEVICE_ID: g_value_set_int(val, self->device_id); break;
    case ENC_PROP_DEBLOCK:   g_value_set_boolean(val, self->deblock); break;
    case ENC_PROP_HALFPEL:   g_value_set_boolean(val, self->halfpel); break;
    case ENC_PROP_P_INTRA:   g_value_set_boolean(val, self->p_intra); break;
    default:
        G_OBJECT_WARN_INVALID_PROPERTY_ID(obj, prop_id, pspec);
        break;
    }
}

static gboolean gst_cu264_enc_stop(GstVideoEncoder *encoder) {
    GstCu264Enc *self = (GstCu264Enc *)encoder;
    if (self->enc) {
        cu264_enc_destroy(self->enc);
        self->enc = NULL;
    }
    if (self->input_state) {
        gst_video_codec_state_unref(self->input_state);
        self->input_state = NULL;
    }
    return TRUE;
}

static gboolean gst_cu264_enc_set_format(GstVideoEncoder *encoder, GstVideoCodecState *state) {
    GstCu264Enc *self = (GstCu264Enc *)encoder;
    if (self->enc) {
        cu264_enc_destroy(self->enc);
        self->enc = NULL;
    }
    if (self->input_state) {
        gst_video_codec_state_unref(self->input_state);
        self->input_state = NULL;
    }

    gint w = GST_VIDEO_INFO_WIDTH(&state->info);
    gint h = GST_VIDEO_INFO_HEIGHT(&state->info);
    gint fps_n = GST_VIDEO_INFO_FPS_N(&state->info);
    gint fps_d = GST_VIDEO_INFO_FPS_D(&state->info);
    gint fps = (fps_n > 0 && fps_d > 0) ? (int)((fps_n + fps_d / 2) / fps_d) : 30;
    if (fps < 1) fps = 30;

    Cu264EncConfig cfg;
    cu264_enc_config_default(&cfg, w, h, fps, (int)self->bitrate_kbps);
    if (self->preset && cu264_enc_config_preset(&cfg, self->preset) != 0) {
        GST_WARNING_OBJECT(self, "Unknown preset '%s', using medium", self->preset);
    }
    if (self->profile && cu264_enc_config_profile(&cfg, self->profile) != 0) {
        GST_WARNING_OBJECT(self, "Unknown profile '%s', using baseline", self->profile);
    }
    if (self->gop_size > 0) cfg.gop_size = self->gop_size;
    if (self->override_deblock) cfg.enable_deblock = self->deblock ? 1 : 0;
    if (self->override_halfpel) cfg.enable_halfpel = self->halfpel ? 1 : 0;
    if (self->override_p_intra) cfg.enable_p_intra = self->p_intra ? 1 : 0;
    cfg.device_id = self->device_id;

    self->enc = cu264_enc_create(&cfg);
    if (!self->enc) {
        GST_ERROR_OBJECT(self, "cu264_enc_create failed for %dx%d@%d", w, h, fps);
        return FALSE;
    }
    self->input_state = gst_video_codec_state_ref(state);

    const char *caps_profile = (cfg.profile == CU264_PROFILE_HIGH) ? "high"
                             : ((cfg.profile == CU264_PROFILE_MAIN) ? "main" : "constrained-baseline");
    GstCaps *out_caps = gst_caps_new_simple(
        "video/x-h264",
        "stream-format", G_TYPE_STRING, "byte-stream",
        "alignment", G_TYPE_STRING, "au",
        "profile", G_TYPE_STRING, caps_profile,
        "width", G_TYPE_INT, w,
        "height", G_TYPE_INT, h,
        NULL
    );
    GstVideoCodecState *out_state = gst_video_encoder_set_output_state(encoder, out_caps, state);
    gst_video_codec_state_unref(out_state);
    return gst_video_encoder_negotiate(encoder);
}

static GstFlowReturn gst_cu264_enc_handle_frame(GstVideoEncoder *encoder, GstVideoCodecFrame *frame) {
    GstCu264Enc *self = (GstCu264Enc *)encoder;
    if (!self->enc || !self->input_state) {
        gst_video_encoder_finish_frame(encoder, frame);
        return GST_FLOW_NOT_NEGOTIATED;
    }

    GstVideoFrame vf;
    if (!gst_video_frame_map(&vf, &self->input_state->info, frame->input_buffer, GST_MAP_READ)) {
        GST_ERROR_OBJECT(self, "Failed to map input GstVideoFrame");
        gst_video_encoder_finish_frame(encoder, frame);
        return GST_FLOW_ERROR;
    }

    int force_idr = GST_VIDEO_CODEC_FRAME_IS_FORCE_KEYFRAME(frame) ? 1 : 0;
    const uint8_t *au = NULL;
    Cu264EncStats stats;
    int rc = -1;

    GstVideoFormat fmt = GST_VIDEO_INFO_FORMAT(&self->input_state->info);
    if (fmt == GST_VIDEO_FORMAT_NV12) {
        rc = cu264_enc_encode_nv12(
            self->enc,
            (const uint8_t *)GST_VIDEO_FRAME_PLANE_DATA(&vf, 0),
            (int)GST_VIDEO_FRAME_PLANE_STRIDE(&vf, 0),
            (const uint8_t *)GST_VIDEO_FRAME_PLANE_DATA(&vf, 1),
            (int)GST_VIDEO_FRAME_PLANE_STRIDE(&vf, 1),
            force_idr, &au, &stats
        );
    } else if (fmt == GST_VIDEO_FORMAT_I420) {
        rc = cu264_enc_encode_yuv420p(
            self->enc,
            (const uint8_t *)GST_VIDEO_FRAME_PLANE_DATA(&vf, 0),
            (int)GST_VIDEO_FRAME_PLANE_STRIDE(&vf, 0),
            (const uint8_t *)GST_VIDEO_FRAME_PLANE_DATA(&vf, 1),
            (int)GST_VIDEO_FRAME_PLANE_STRIDE(&vf, 1),
            (const uint8_t *)GST_VIDEO_FRAME_PLANE_DATA(&vf, 2),
            (int)GST_VIDEO_FRAME_PLANE_STRIDE(&vf, 2),
            force_idr, &au, &stats
        );
    }
    gst_video_frame_unmap(&vf);

    if (rc != 0 || !au || stats.bytes <= 0) {
        GST_ERROR_OBJECT(self, "cu264 encode failed rc=%d", rc);
        gst_video_encoder_finish_frame(encoder, frame);
        return GST_FLOW_ERROR;
    }

    GstFlowReturn flow = gst_video_encoder_allocate_output_frame(encoder, frame, (gsize)stats.bytes);
    if (flow != GST_FLOW_OK) {
        gst_video_encoder_finish_frame(encoder, frame);
        return flow;
    }

    gst_buffer_fill(frame->output_buffer, 0, au, (gsize)stats.bytes);
    if (stats.is_idr) {
        GST_VIDEO_CODEC_FRAME_SET_SYNC_POINT(frame);
    } else {
        GST_VIDEO_CODEC_FRAME_UNSET_SYNC_POINT(frame);
    }
    frame->dts = frame->pts;
    return gst_video_encoder_finish_frame(encoder, frame);
}

static void gst_cu264_enc_class_init(GstCu264EncClass *klass) {
    GObjectClass *gobj_class = G_OBJECT_CLASS(klass);
    GstElementClass *el_class = GST_ELEMENT_CLASS(klass);
    GstVideoEncoderClass *venc_class = GST_VIDEO_ENCODER_CLASS(klass);

    gobj_class->finalize = gst_cu264_enc_finalize;
    gobj_class->set_property = gst_cu264_enc_set_property;
    gobj_class->get_property = gst_cu264_enc_get_property;

    g_object_class_install_property(gobj_class, ENC_PROP_BITRATE,
        g_param_spec_uint("bitrate", "Bitrate", "Target CBR bitrate in kbps", 100, 100000, 4500,
                          (GParamFlags)(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS)));
    g_object_class_install_property(gobj_class, ENC_PROP_PRESET,
        g_param_spec_string("preset", "Preset", "Encoder speed/quality preset (ultrafast..slow)", "medium",
                            (GParamFlags)(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS)));
    g_object_class_install_property(gobj_class, ENC_PROP_PROFILE,
        g_param_spec_string("profile", "Profile", "H.264 profile (baseline, main, high)", "baseline",
                            (GParamFlags)(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS)));
    g_object_class_install_property(gobj_class, ENC_PROP_GOP_SIZE,
        g_param_spec_int("gop-size", "GOP Size", "IDR interval in frames (0 = fps)", 0, 250, 0,
                         (GParamFlags)(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS)));
    g_object_class_install_property(gobj_class, ENC_PROP_DEVICE_ID,
        g_param_spec_int("device-id", "CUDA Device ID", "CUDA GPU index (-1 = auto/CU264_DEVICE)", -1, 64, -1,
                         (GParamFlags)(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS)));
    g_object_class_install_property(gobj_class, ENC_PROP_DEBLOCK,
        g_param_spec_boolean("deblock", "Deblock", "Enable ITU-T in-loop deblocking", TRUE,
                             (GParamFlags)(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS)));
    g_object_class_install_property(gobj_class, ENC_PROP_HALFPEL,
        g_param_spec_boolean("halfpel", "Half-Pel", "Enable 6-tap Wiener half-pel/quarter-pel ME", TRUE,
                             (GParamFlags)(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS)));
    g_object_class_install_property(gobj_class, ENC_PROP_P_INTRA,
        g_param_spec_boolean("p-intra", "P-Intra", "Enable intra MB fallback inside P-frames", TRUE,
                             (GParamFlags)(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS)));

    gst_element_class_add_static_pad_template(el_class, &enc_sink_template);
    gst_element_class_add_static_pad_template(el_class, &enc_src_template);
    gst_element_class_set_static_metadata(
        el_class,
        "cu264 CUDA H.264 Encoder",
        "Codec/Encoder/Video/Hardware",
        "Standalone CUDA Compute H.264 encoder (Baseline CAVLC & Main CABAC, zero NVENC)",
        "cu264 contributors"
    );

    venc_class->stop = GST_DEBUG_FUNCPTR(gst_cu264_enc_stop);
    venc_class->set_format = GST_DEBUG_FUNCPTR(gst_cu264_enc_set_format);
    venc_class->handle_frame = GST_DEBUG_FUNCPTR(gst_cu264_enc_handle_frame);
}

static void gst_cu264_enc_init(GstCu264Enc *self) {
    self->bitrate_kbps = 4500;
    self->preset = g_strdup("medium");
    self->profile = g_strdup("baseline");
    self->gop_size = 0;
    self->device_id = -1;
    self->deblock = TRUE;
    self->halfpel = TRUE;
    self->p_intra = TRUE;
}

/* ─────────────────────────────── cu264dec ─────────────────────────────── */

typedef struct _GstCu264Dec {
    GstVideoDecoder parent;
    void *dec;
    GstVideoCodecState *input_state;
    GstVideoCodecState *output_state;
    gint out_w;
    gint out_h;
    gint device_id;
} GstCu264Dec;

typedef struct _GstCu264DecClass {
    GstVideoDecoderClass parent_class;
} GstCu264DecClass;

enum {
    DEC_PROP_0,
    DEC_PROP_DEVICE_ID,
};

static GstStaticPadTemplate dec_sink_template = GST_STATIC_PAD_TEMPLATE(
    "sink",
    GST_PAD_SINK,
    GST_PAD_ALWAYS,
    GST_STATIC_CAPS(
        "video/x-h264, "
        "stream-format = (string) byte-stream, "
        "alignment = (string) au"
    )
);

static GstStaticPadTemplate dec_src_template = GST_STATIC_PAD_TEMPLATE(
    "src",
    GST_PAD_SRC,
    GST_PAD_ALWAYS,
    GST_STATIC_CAPS(GST_VIDEO_CAPS_MAKE("NV12"))
);

GType gst_cu264_dec_get_type(void);
G_DEFINE_TYPE(GstCu264Dec, gst_cu264_dec, GST_TYPE_VIDEO_DECODER)

static void gst_cu264_dec_finalize(GObject *obj) {
    GstCu264Dec *self = (GstCu264Dec *)obj;
    if (self->dec) {
        cu264_dec_destroy(self->dec);
        self->dec = NULL;
    }
    if (self->input_state) {
        gst_video_codec_state_unref(self->input_state);
        self->input_state = NULL;
    }
    if (self->output_state) {
        gst_video_codec_state_unref(self->output_state);
        self->output_state = NULL;
    }
    G_OBJECT_CLASS(gst_cu264_dec_parent_class)->finalize(obj);
}

static void gst_cu264_dec_set_property(GObject *obj, guint prop_id, const GValue *val, GParamSpec *pspec) {
    GstCu264Dec *self = (GstCu264Dec *)obj;
    switch (prop_id) {
    case DEC_PROP_DEVICE_ID: self->device_id = g_value_get_int(val); break;
    default: G_OBJECT_WARN_INVALID_PROPERTY_ID(obj, prop_id, pspec); break;
    }
}

static void gst_cu264_dec_get_property(GObject *obj, guint prop_id, GValue *val, GParamSpec *pspec) {
    GstCu264Dec *self = (GstCu264Dec *)obj;
    switch (prop_id) {
    case DEC_PROP_DEVICE_ID: g_value_set_int(val, self->device_id); break;
    default: G_OBJECT_WARN_INVALID_PROPERTY_ID(obj, prop_id, pspec); break;
    }
}

static gboolean gst_cu264_dec_start(GstVideoDecoder *decoder) {
    GstCu264Dec *self = (GstCu264Dec *)decoder;
    if (!self->dec) {
        self->dec = cu264_dec_create_device(self->device_id);
        if (!self->dec) {
            GST_ERROR_OBJECT(self, "cu264_dec_create_device(%d) failed", self->device_id);
            return FALSE;
        }
    }
    return TRUE;
}

static gboolean gst_cu264_dec_stop(GstVideoDecoder *decoder) {
    GstCu264Dec *self = (GstCu264Dec *)decoder;
    if (self->dec) {
        cu264_dec_destroy(self->dec);
        self->dec = NULL;
    }
    if (self->input_state) {
        gst_video_codec_state_unref(self->input_state);
        self->input_state = NULL;
    }
    if (self->output_state) {
        gst_video_codec_state_unref(self->output_state);
        self->output_state = NULL;
    }
    self->out_w = 0;
    self->out_h = 0;
    return TRUE;
}

static gboolean gst_cu264_dec_set_format(GstVideoDecoder *decoder, GstVideoCodecState *state) {
    GstCu264Dec *self = (GstCu264Dec *)decoder;
    if (self->input_state) gst_video_codec_state_unref(self->input_state);
    self->input_state = gst_video_codec_state_ref(state);
    return TRUE;
}

static int annexb_has_vcl(const guint8 *data, gsize size) {
    for (gsize i = 0; i + 3 < size; i++) {
        if (data[i] == 0 && data[i + 1] == 0) {
            gsize off = 0;
            if (data[i + 2] == 1) off = 3;
            else if (i + 4 < size && data[i + 2] == 0 && data[i + 3] == 1) off = 4;
            if (off) {
                guint8 nt = data[i + off] & 0x1F;
                if (nt == 1 || nt == 5) return 1;
                i += off;
            }
        }
    }
    return 0;
}

static GstFlowReturn gst_cu264_dec_emit_oldest(
    GstVideoDecoder *decoder, GstCu264Dec *self, const Cu264DecFrame *fr
) {
    if (!self->output_state || self->out_w != fr->width || self->out_h != fr->height) {
        if (self->output_state) gst_video_codec_state_unref(self->output_state);
        self->output_state = gst_video_decoder_set_output_state(
            decoder, GST_VIDEO_FORMAT_NV12, (guint)fr->width, (guint)fr->height, self->input_state
        );
        self->out_w = fr->width;
        self->out_h = fr->height;
        if (!gst_video_decoder_negotiate(decoder)) {
            return GST_FLOW_NOT_NEGOTIATED;
        }
    }

    GstVideoCodecFrame *out_frame = gst_video_decoder_get_oldest_frame(decoder);
    if (!out_frame) return GST_FLOW_OK;

    GstFlowReturn flow = gst_video_decoder_allocate_output_frame(decoder, out_frame);
    if (flow != GST_FLOW_OK) {
        gst_video_decoder_drop_frame(decoder, out_frame);
        return flow;
    }

    GstVideoFrame vf;
    if (!gst_video_frame_map(&vf, &self->output_state->info, out_frame->output_buffer, GST_MAP_WRITE)) {
        gst_video_decoder_drop_frame(decoder, out_frame);
        return GST_FLOW_ERROR;
    }

    int w = fr->width, h = fr->height;
    int ch = h / 2;
    guint8 *dst_y = (guint8 *)GST_VIDEO_FRAME_PLANE_DATA(&vf, 0);
    gint dst_ys = GST_VIDEO_FRAME_PLANE_STRIDE(&vf, 0);
    for (int r = 0; r < h; r++) {
        memcpy(dst_y + (size_t)r * dst_ys, fr->nv12 + (size_t)r * w, (size_t)w);
    }
    guint8 *dst_uv = (guint8 *)GST_VIDEO_FRAME_PLANE_DATA(&vf, 1);
    gint dst_uvs = GST_VIDEO_FRAME_PLANE_STRIDE(&vf, 1);
    const uint8_t *src_uv = fr->nv12 + (size_t)w * h;
    for (int r = 0; r < ch; r++) {
        memcpy(dst_uv + (size_t)r * dst_uvs, src_uv + (size_t)r * w, (size_t)w);
    }

    gst_video_frame_unmap(&vf);
    return gst_video_decoder_finish_frame(decoder, out_frame);
}

static GstFlowReturn gst_cu264_dec_handle_frame(GstVideoDecoder *decoder, GstVideoCodecFrame *frame) {
    GstCu264Dec *self = (GstCu264Dec *)decoder;
    if (!self->dec) return GST_FLOW_ERROR;

    GstMapInfo map;
    if (!gst_buffer_map(frame->input_buffer, &map, GST_MAP_READ)) {
        gst_video_decoder_drop_frame(decoder, frame);
        return GST_FLOW_ERROR;
    }

    int has_vcl = annexb_has_vcl(map.data, map.size);
    Cu264DecFrame fr;
    int rc = cu264_dec_decode_au(self->dec, map.data, (int)map.size, &fr);
    gst_buffer_unmap(frame->input_buffer, &map);

    if (rc < 0) {
        GST_ERROR_OBJECT(self, "cu264_dec_decode_au failed rc=%d", rc);
        gst_video_decoder_drop_frame(decoder, frame);
        return GST_FLOW_ERROR;
    }
    if (rc == 0) {
        if (!has_vcl) gst_video_decoder_drop_frame(decoder, frame);
        else gst_video_codec_frame_unref(frame);
        return GST_FLOW_OK;
    }

    gst_video_codec_frame_unref(frame);
    return gst_cu264_dec_emit_oldest(decoder, self, &fr);
}

static GstFlowReturn gst_cu264_dec_finish(GstVideoDecoder *decoder) {
    GstCu264Dec *self = (GstCu264Dec *)decoder;
    if (!self->dec) return GST_FLOW_OK;
    for (;;) {
        Cu264DecFrame fr;
        int rc = cu264_dec_flush(self->dec, &fr);
        if (rc < 0) return GST_FLOW_ERROR;
        if (rc == 0) break;
        GstFlowReturn flow = gst_cu264_dec_emit_oldest(decoder, self, &fr);
        if (flow != GST_FLOW_OK) return flow;
    }
    return GST_FLOW_OK;
}

static void gst_cu264_dec_class_init(GstCu264DecClass *klass) {
    GObjectClass *gobj_class = G_OBJECT_CLASS(klass);
    GstElementClass *el_class = GST_ELEMENT_CLASS(klass);
    GstVideoDecoderClass *vdec_class = GST_VIDEO_DECODER_CLASS(klass);

    gobj_class->finalize = gst_cu264_dec_finalize;
    gobj_class->set_property = gst_cu264_dec_set_property;
    gobj_class->get_property = gst_cu264_dec_get_property;

    g_object_class_install_property(gobj_class, DEC_PROP_DEVICE_ID,
        g_param_spec_int("device-id", "CUDA Device ID", "CUDA GPU index (-1 = auto/CU264_DEVICE)", -1, 64, -1,
                         (GParamFlags)(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS)));

    gst_element_class_add_static_pad_template(el_class, &dec_sink_template);
    gst_element_class_add_static_pad_template(el_class, &dec_src_template);
    gst_element_class_set_static_metadata(
        el_class,
        "cu264 CUDA H.264 Decoder",
        "Codec/Decoder/Video/Hardware",
        "Bit-exact CUDA Compute H.264 Constrained Baseline decoder (zero NVDEC)",
        "cu264 contributors"
    );

    vdec_class->start = GST_DEBUG_FUNCPTR(gst_cu264_dec_start);
    vdec_class->stop = GST_DEBUG_FUNCPTR(gst_cu264_dec_stop);
    vdec_class->set_format = GST_DEBUG_FUNCPTR(gst_cu264_dec_set_format);
    vdec_class->handle_frame = GST_DEBUG_FUNCPTR(gst_cu264_dec_handle_frame);
    vdec_class->finish = GST_DEBUG_FUNCPTR(gst_cu264_dec_finish);
}

static void gst_cu264_dec_init(GstCu264Dec *self) {
    self->device_id = -1;
}

/* ─────────────────────────────── Plugin Init ─────────────────────────────── */

static gboolean plugin_init(GstPlugin *plugin) {
    gboolean ok = TRUE;
    ok &= gst_element_register(plugin, "cu264enc", GST_RANK_NONE, gst_cu264_enc_get_type());
    ok &= gst_element_register(plugin, "cu264dec", GST_RANK_NONE, gst_cu264_dec_get_type());
    return ok;
}

GST_PLUGIN_DEFINE(
    GST_VERSION_MAJOR,
    GST_VERSION_MINOR,
    cu264,
    "Standalone CUDA Compute H.264 Constrained Baseline plugin",
    plugin_init,
    "0.2.3",
    "GPL",
    "cu264",
    "https://github.com/cabra-lat/cu264"
)
