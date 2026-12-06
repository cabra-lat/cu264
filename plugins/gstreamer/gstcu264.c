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

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "cu264.h"

GST_DEBUG_CATEGORY_STATIC(gst_cu264_debug);
#define GST_CAT_DEFAULT gst_cu264_debug

#ifndef CU264_GST_MAP_GL
#define CU264_GST_MAP_GL ((GstMapFlags)(GST_MAP_FLAG_LAST << 1))
#endif

typedef void (*Cu264GstGLThreadFunc)(gpointer gl_ctx, gpointer data);
typedef void (*Cu264PfnGstGLContextThreadAdd)(gpointer gl_ctx, Cu264GstGLThreadFunc func, gpointer data);
typedef gint (*Cu264PfnGstDmabufGetFd)(GstMemory *mem);

static Cu264PfnGstGLContextThreadAdd load_gst_gl_thread_add(void) {
    static gsize once = 0;
    static Cu264PfnGstGLContextThreadAdd fn = NULL;
    if (g_once_init_enter(&once)) {
#ifdef _WIN32
        HMODULE m = GetModuleHandleA("gstgl-1.0-0.dll");
        if (!m) m = LoadLibraryA("gstgl-1.0-0.dll");
        if (m) fn = (Cu264PfnGstGLContextThreadAdd)(void *)GetProcAddress(m, "gst_gl_context_thread_add");
#else
        void *h = dlopen("libgstgl-1.0.so.0", RTLD_LAZY | RTLD_GLOBAL);
        if (!h) h = dlopen("libgstgl-1.0.so", RTLD_LAZY | RTLD_GLOBAL);
        if (!h) h = dlopen(NULL, RTLD_LAZY);
        if (h) fn = (Cu264PfnGstGLContextThreadAdd)dlsym(h, "gst_gl_context_thread_add");
#endif
        g_once_init_leave(&once, 1);
    }
    return fn;
}

static Cu264PfnGstDmabufGetFd load_gst_dmabuf_get_fd(void) {
#ifdef _WIN32
    return NULL;
#else
    static gsize once = 0;
    static Cu264PfnGstDmabufGetFd fn = NULL;
    if (g_once_init_enter(&once)) {
        void *h = dlopen("libgstallocators-1.0.so.0", RTLD_LAZY | RTLD_GLOBAL);
        if (!h) h = dlopen("libgstallocators-1.0.so", RTLD_LAZY | RTLD_GLOBAL);
        if (!h) h = dlopen(NULL, RTLD_LAZY);
        if (h) fn = (Cu264PfnGstDmabufGetFd)dlsym(h, "gst_dmabuf_memory_get_fd");
        g_once_init_leave(&once, 1);
    }
    return fn;
#endif
}

/* ─────────────────────────────── cu264enc ─────────────────────────────── */

typedef struct _GstCu264Enc {
    GstVideoEncoder parent;
    void *enc;
    GstVideoCodecState *input_state;
    gpointer gl_ctx;
    int gl_target;
    gboolean caps_is_gl;
    gboolean gl_probed;
    gboolean gl_unsupported;
    gboolean dmabuf_unsupported;
    uint8_t *host_stage_y;
    uint8_t *host_stage_uv;
    gsize host_stage_cap;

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
    GST_STATIC_CAPS(
        "video/x-raw(memory:GLMemory), "
        "format = (string) { NV12, I420, RGBA, BGRA }, "
        "texture-target = (string) { 2D, rectangle }; "
        "video/x-raw(memory:DMABuf), "
        "format = (string) { NV12, I420, RGBA, BGRA }; "
        GST_VIDEO_CAPS_MAKE("{ NV12, I420, RGBA, BGRA }")
    )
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
    if (self->gl_ctx) {
        g_object_unref(self->gl_ctx);
        self->gl_ctx = NULL;
    }
    if (self->input_state) {
        gst_video_codec_state_unref(self->input_state);
        self->input_state = NULL;
    }
    g_free(self->host_stage_y);
    self->host_stage_y = NULL;
    g_free(self->host_stage_uv);
    self->host_stage_uv = NULL;
    self->host_stage_cap = 0;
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

static int gst_fmt_to_cu264(GstVideoFormat fmt) {
    switch (fmt) {
    case GST_VIDEO_FORMAT_NV12: return CU264_FMT_NV12;
    case GST_VIDEO_FORMAT_I420: return CU264_FMT_YUV420P;
    case GST_VIDEO_FORMAT_RGBA: return CU264_FMT_RGBA;
    case GST_VIDEO_FORMAT_BGRA: return CU264_FMT_BGRA;
    default: return -1;
    }
}

static gboolean extract_gl_ctx_from_gst_context(GstContext *ctx, gpointer *out_gl_ctx) {
    if (!ctx || !gst_context_has_context_type(ctx, "gst.gl.local_context")) return FALSE;
    const GstStructure *st = gst_context_get_structure(ctx);
    const GValue *val = st ? gst_structure_get_value(st, "context") : NULL;
    if (!val || !G_VALUE_HOLDS_OBJECT(val)) return FALSE;
    GObject *obj = g_value_get_object(val);
    if (!obj) return FALSE;
    if (*out_gl_ctx) g_object_unref(*out_gl_ctx);
    *out_gl_ctx = g_object_ref(obj);
    return TRUE;
}

static void gst_cu264_enc_set_context(GstElement *element, GstContext *context) {
    GstCu264Enc *self = (GstCu264Enc *)element;
    (void)extract_gl_ctx_from_gst_context(context, &self->gl_ctx);
    GST_ELEMENT_CLASS(gst_cu264_enc_parent_class)->set_context(element, context);
}

static void gst_cu264_enc_ensure_gl_ctx(GstCu264Enc *self) {
    if (self->gl_ctx) return;
    GstQuery *q = gst_query_new_context("gst.gl.local_context");
    if (gst_pad_peer_query(GST_VIDEO_ENCODER_SINK_PAD(self), q)) {
        GstContext *ctx = NULL;
        gst_query_parse_context(q, &ctx);
        if (ctx) (void)extract_gl_ctx_from_gst_context(ctx, &self->gl_ctx);
    }
    gst_query_unref(q);
}

static gboolean gst_cu264_enc_stop(GstVideoEncoder *encoder) {
    GstCu264Enc *self = (GstCu264Enc *)encoder;
    if (self->enc) {
        cu264_enc_destroy(self->enc);
        self->enc = NULL;
    }
    if (self->gl_ctx) {
        g_object_unref(self->gl_ctx);
        self->gl_ctx = NULL;
    }
    if (self->input_state) {
        gst_video_codec_state_unref(self->input_state);
        self->input_state = NULL;
    }
    self->caps_is_gl = FALSE;
    self->gl_probed = FALSE;
    self->gl_unsupported = FALSE;
    self->dmabuf_unsupported = FALSE;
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
    self->gl_probed = FALSE;
    self->gl_unsupported = FALSE;
    self->dmabuf_unsupported = FALSE;

    gint w = GST_VIDEO_INFO_WIDTH(&state->info);
    gint h = GST_VIDEO_INFO_HEIGHT(&state->info);
    gint fps_n = GST_VIDEO_INFO_FPS_N(&state->info);
    gint fps_d = GST_VIDEO_INFO_FPS_D(&state->info);
    gint fps = (fps_n > 0 && fps_d > 0) ? (int)((fps_n + fps_d / 2) / fps_d) : 30;
    if (fps < 1) fps = 30;

    self->gl_target = CU264_GL_TARGET_2D;
    self->caps_is_gl = FALSE;
    if (state->caps && gst_caps_get_size(state->caps) > 0) {
        const GstCapsFeatures *feats = gst_caps_get_features(state->caps, 0);
        if (feats && gst_caps_features_contains(feats, "memory:GLMemory")) {
            self->caps_is_gl = TRUE;
            gst_cu264_enc_ensure_gl_ctx(self);
        }
        const GstStructure *st = gst_caps_get_structure(state->caps, 0);
        const gchar *tgt = st ? gst_structure_get_string(st, "texture-target") : NULL;
        if (tgt && strcmp(tgt, "rectangle") == 0) {
            self->gl_target = CU264_GL_TARGET_RECTANGLE;
        }
    }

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

typedef struct {
    GstCu264Enc *self;
    GstBuffer *buf;
    int cu_fmt;
    gboolean ok;
} Cu264GstGlStageJob;

static void gst_cu264_enc_gl_stage_cb(gpointer gl_ctx, gpointer data) {
    (void)gl_ctx;
    Cu264GstGlStageJob *job = (Cu264GstGlStageJob *)data;
    GstCu264Enc *self = job->self;
    job->ok = FALSE;

    if (!self->gl_probed) {
        self->gl_probed = TRUE;
        if (!cu264_enc_gl_available(self->enc)) {
            self->gl_unsupported = TRUE;
            GST_WARNING_OBJECT(self, "Upstream GL context does not match CUDA GPU; falling back to host map");
            return;
        }
        GST_INFO_OBJECT(self, "Zero-copy OpenGL GLMemory ingest active (fmt=%d target=0x%x)",
                        job->cu_fmt, (unsigned)self->gl_target);
    }
    if (self->gl_unsupported) return;

    GstVideoFrame vf;
    if (!gst_video_frame_map(&vf, &self->input_state->info, job->buf,
                             (GstMapFlags)(GST_MAP_READ | CU264_GST_MAP_GL))) {
        return;
    }

    uint32_t tex_ids[3] = {0u, 0u, 0u};
    int targets[3] = {self->gl_target, self->gl_target, self->gl_target};
    guint n_planes = GST_VIDEO_FRAME_N_PLANES(&vf);
    for (guint p = 0; p < n_planes && p < 3u; p++) {
        const guint *tp = (const guint *)GST_VIDEO_FRAME_PLANE_DATA(&vf, p);
        tex_ids[p] = tp ? (uint32_t)(*tp) : 0u;
    }

    if (cu264_enc_stage_gl_textures(self->enc, tex_ids, targets, job->cu_fmt) == 0) {
        job->ok = TRUE;
    }
    gst_video_frame_unmap(&vf);
}

static gboolean gst_cu264_enc_try_gl(GstCu264Enc *self, GstBuffer *buf, int cu_fmt) {
    if (self->gl_unsupported || gst_buffer_n_memory(buf) == 0) return FALSE;
    GstMemory *m0 = gst_buffer_peek_memory(buf, 0);
    if (!m0 || (!gst_memory_is_type(m0, "GLMemory") && !gst_memory_is_type(m0, "GLMemoryPBO"))) {
        return FALSE;
    }
    if (!self->gl_ctx) gst_cu264_enc_ensure_gl_ctx(self);
    Cu264PfnGstGLContextThreadAdd pfn_thread_add = load_gst_gl_thread_add();
    if (!self->gl_ctx || !pfn_thread_add) return FALSE;

    Cu264GstGlStageJob job;
    job.self = self;
    job.buf = buf;
    job.cu_fmt = cu_fmt;
    job.ok = FALSE;
    pfn_thread_add(self->gl_ctx, gst_cu264_enc_gl_stage_cb, &job);
    return job.ok;
}

static gboolean gst_cu264_enc_try_dmabuf(GstCu264Enc *self, GstBuffer *buf, int cu_fmt) {
    if (self->dmabuf_unsupported || gst_buffer_n_memory(buf) == 0) return FALSE;
    GstMemory *m0 = gst_buffer_peek_memory(buf, 0);
    if (!m0 || !gst_memory_is_type(m0, "dmabuf")) return FALSE;

    Cu264PfnGstDmabufGetFd pfn_fd = load_gst_dmabuf_get_fd();
    if (!pfn_fd) {
        self->dmabuf_unsupported = TRUE;
        return FALSE;
    }

    const GstVideoInfo *vinfo = &self->input_state->info;
    GstVideoMeta *vmeta = gst_buffer_get_video_meta(buf);
    guint n_planes = vmeta ? vmeta->n_planes : GST_VIDEO_INFO_N_PLANES(vinfo);
    if (n_planes == 0 || n_planes > 3u) return FALSE;

    int fds[3] = {-1, -1, -1};
    size_t offsets[3] = {0, 0, 0};
    int strides[3] = {0, 0, 0};
    size_t sizes[3] = {0, 0, 0};

    for (guint p = 0; p < n_planes; p++) {
        gsize plane_off = vmeta ? vmeta->offset[p] : GST_VIDEO_INFO_PLANE_OFFSET(vinfo, p);
        strides[p] = vmeta ? (int)vmeta->stride[p] : (int)GST_VIDEO_INFO_PLANE_STRIDE(vinfo, p);

        guint mem_idx = 0, mem_len = 0;
        gsize skip = 0;
        if (!gst_buffer_find_memory(buf, plane_off, 1, &mem_idx, &mem_len, &skip)) return FALSE;
        GstMemory *mem = gst_buffer_peek_memory(buf, mem_idx);
        if (!mem || !gst_memory_is_type(mem, "dmabuf")) return FALSE;
        int fd = pfn_fd(mem);
        if (fd < 0) return FALSE;
        gsize mem_off = 0, mem_max = 0;
        (void)gst_memory_get_sizes(mem, &mem_off, &mem_max);

        fds[p] = fd;
        offsets[p] = (size_t)(mem_off + skip);
        sizes[p] = (size_t)mem_max;
    }

    if (cu264_enc_stage_dmabuf(self->enc, fds, offsets, strides, sizes, cu_fmt) == 0) {
        return TRUE;
    }
    self->dmabuf_unsupported = TRUE;
    return FALSE;
}

static inline uint8_t cu264_clamp_u8(int x) {
    return (uint8_t)((x < 0) ? 0 : ((x > 255) ? 255 : x));
}

static int encode_host_rgb32_bt601(
    GstCu264Enc *self,
    const uint8_t *src, int pitch, int w, int h, int is_rgba,
    int force_idr, const uint8_t **out_buf, Cu264EncStats *out_stats
) {
    int cw = w & ~1;
    int ch = h & ~1;
    gsize y_sz = (gsize)w * (gsize)h;
    if (!self->host_stage_y || self->host_stage_cap < y_sz) {
        g_free(self->host_stage_y);
        g_free(self->host_stage_uv);
        self->host_stage_y = (uint8_t *)g_malloc(y_sz + (gsize)w + 16u);
        self->host_stage_uv = (uint8_t *)g_malloc((gsize)((w + 1) & ~1) * (gsize)((h + 1) >> 1) + 16u);
        self->host_stage_cap = y_sz;
    }
    int uv_stride = (w + 1) & ~1;
    int ri = is_rgba ? 0 : 2;
    int bi = is_rgba ? 2 : 0;

    for (int y = 0; y < h; y++) {
        const uint8_t *row = src + (gsize)y * (gsize)pitch;
        uint8_t *dy = self->host_stage_y + (gsize)y * (gsize)w;
        for (int x = 0; x < w; x++) {
            const uint8_t *px = row + (gsize)x * 4u;
            dy[x] = cu264_clamp_u8(((66 * px[ri] + 129 * px[1] + 25 * px[bi] + 128) >> 8) + 16);
        }
    }
    for (int cy = 0; cy < ((h + 1) >> 1); cy++) {
        int y0 = cy * 2;
        int y1 = (y0 + 1 < h) ? (y0 + 1) : (h - 1);
        const uint8_t *row0 = src + (gsize)y0 * (gsize)pitch;
        const uint8_t *row1 = src + (gsize)y1 * (gsize)pitch;
        uint8_t *duv = self->host_stage_uv + (gsize)cy * (gsize)uv_stride;
        for (int cx = 0; cx < ((w + 1) >> 1); cx++) {
            int x0 = cx * 2;
            int x1 = (x0 + 1 < w) ? (x0 + 1) : (w - 1);
            const uint8_t *p00 = row0 + (gsize)x0 * 4u;
            const uint8_t *p10 = row0 + (gsize)x1 * 4u;
            const uint8_t *p01 = row1 + (gsize)x0 * 4u;
            const uint8_t *p11 = row1 + (gsize)x1 * 4u;
            int ra = (p00[ri] + p10[ri] + p01[ri] + p11[ri] + 2) >> 2;
            int ga = (p00[1]  + p10[1]  + p01[1]  + p11[1]  + 2) >> 2;
            int ba = (p00[bi] + p10[bi] + p01[bi] + p11[bi] + 2) >> 2;
            duv[cx * 2 + 0] = cu264_clamp_u8(((-38 * ra - 74 * ga + 112 * ba + 128) >> 8) + 128);
            duv[cx * 2 + 1] = cu264_clamp_u8(((112 * ra - 94 * ga - 18 * ba + 128) >> 8) + 128);
        }
    }
    (void)cw;
    (void)ch;
    return cu264_enc_encode_nv12(self->enc, self->host_stage_y, w, self->host_stage_uv, uv_stride,
                                 force_idr, out_buf, out_stats);
}

static GstFlowReturn gst_cu264_enc_handle_frame(GstVideoEncoder *encoder, GstVideoCodecFrame *frame) {
    GstCu264Enc *self = (GstCu264Enc *)encoder;
    if (!self->enc || !self->input_state) {
        gst_video_encoder_finish_frame(encoder, frame);
        return GST_FLOW_NOT_NEGOTIATED;
    }

    int force_idr = GST_VIDEO_CODEC_FRAME_IS_FORCE_KEYFRAME(frame) ? 1 : 0;
    const uint8_t *au = NULL;
    Cu264EncStats stats;
    int rc = -1;

    GstVideoFormat fmt = GST_VIDEO_INFO_FORMAT(&self->input_state->info);
    int cu_fmt = gst_fmt_to_cu264(fmt);
    gboolean staged_gpu = FALSE;

    if (cu_fmt >= 0 && gst_cu264_enc_try_gl(self, frame->input_buffer, cu_fmt)) {
        staged_gpu = TRUE;
    } else if (cu_fmt >= 0 && gst_cu264_enc_try_dmabuf(self, frame->input_buffer, cu_fmt)) {
        staged_gpu = TRUE;
    }

    if (staged_gpu) {
        Cu264DevInput dev;
        memset(&dev, 0, sizeof(dev));
        dev.pix_fmt = CU264_FMT_STAGED;
        rc = cu264_enc_encode_device(self->enc, &dev, force_idr, &au, &stats);
    } else {
        GstVideoFrame vf;
        if (!gst_video_frame_map(&vf, &self->input_state->info, frame->input_buffer, GST_MAP_READ)) {
            GST_ERROR_OBJECT(self, "Failed to map input GstVideoFrame");
            gst_video_encoder_finish_frame(encoder, frame);
            return GST_FLOW_ERROR;
        }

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
        } else if (fmt == GST_VIDEO_FORMAT_RGBA || fmt == GST_VIDEO_FORMAT_BGRA) {
            rc = encode_host_rgb32_bt601(
                self,
                (const uint8_t *)GST_VIDEO_FRAME_PLANE_DATA(&vf, 0),
                (int)GST_VIDEO_FRAME_PLANE_STRIDE(&vf, 0),
                GST_VIDEO_FRAME_WIDTH(&vf),
                GST_VIDEO_FRAME_HEIGHT(&vf),
                (fmt == GST_VIDEO_FORMAT_RGBA) ? 1 : 0,
                force_idr, &au, &stats
            );
        }
        gst_video_frame_unmap(&vf);
    }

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

static gboolean gst_cu264_enc_propose_allocation(GstVideoEncoder *encoder, GstQuery *query) {
    gst_query_add_allocation_meta(query, GST_VIDEO_META_API_TYPE, NULL);
    return GST_VIDEO_ENCODER_CLASS(gst_cu264_enc_parent_class)->propose_allocation(encoder, query);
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

    el_class->set_context = GST_DEBUG_FUNCPTR(gst_cu264_enc_set_context);
    venc_class->stop = GST_DEBUG_FUNCPTR(gst_cu264_enc_stop);
    venc_class->set_format = GST_DEBUG_FUNCPTR(gst_cu264_enc_set_format);
    venc_class->handle_frame = GST_DEBUG_FUNCPTR(gst_cu264_enc_handle_frame);
    venc_class->propose_allocation = GST_DEBUG_FUNCPTR(gst_cu264_enc_propose_allocation);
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
    GST_DEBUG_CATEGORY_INIT(gst_cu264_debug, "cu264", 0, "cu264 CUDA Compute H.264 plugin");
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
    "0.3.0",
    "GPL",
    "cu264",
    "https://github.com/cabra-lat/cu264"
)
