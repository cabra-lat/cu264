/*
 * Automated harness verifying plugins/obs/obs-cu264.so against real libobs v32 ABI headers.
 * Loads obs-cu264.so via dlopen, calls obs_module_ver/obs_module_load, exercises encoder lifecycle
 * (defaults, properties, get_video_info, create, NV12 + I420 encode, dynamic update, extra_data, destroy),
 * and verifies output Annex-B bitstream decode parity via libcu264 decoder.
 *
 * Copyright (C) 2026 cabra-lat
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <assert.h>
#include <dlfcn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <obs-module.h>
#include <obs-encoder.h>
#include <graphics/graphics.h>

#include "cu264.h"

#define EGL_SURFACE_TYPE         0x3033
#define EGL_PBUFFER_BIT          0x0001
#define EGL_RENDERABLE_TYPE      0x3040
#define EGL_OPENGL_BIT           0x0008
#define EGL_NONE                 0x3038
#define EGL_WIDTH                0x3057
#define EGL_HEIGHT               0x3056
#define EGL_OPENGL_API           0x30A2
#define EGL_VENDOR               0x3053
#define EGL_PLATFORM_DEVICE_EXT  0x313F

#define GL_TEXTURE_2D         0x0DE1
#define GL_TEXTURE_MAG_FILTER 0x2800
#define GL_TEXTURE_MIN_FILTER 0x2801
#define GL_NEAREST            0x2600
#define GL_UNPACK_ALIGNMENT   0x0CF5
#define GL_RED                0x1903
#define GL_RG                 0x8227
#define GL_R8                 0x8229
#define GL_RG8                0x822B
#define GL_UNSIGNED_BYTE      0x1401

/* ── Minimal mock libobs host runtime exported to loaded module via -rdynamic ── */

typedef struct {
    int64_t bitrate;
    int64_t keyint_sec;
    int64_t device_id;
    char preset[64];
    char profile[64];
} MockObsData;

struct gs_texture {
    unsigned int tex_id;
};

struct obs_encoder {
    uint32_t width;
    uint32_t height;
    enum video_format pref_fmt;
    struct video_output_info voi;
    bool nv12_tex_active;
    bool scaling_enabled;
    bool gpu_scaling_enabled;
    int device_type;
    bool make_gl_current_in_graphics;
    int rerouted_to_soft;
    MockObsData *active_settings;
    void *egl_dpy;
    void *egl_surf;
    void *egl_ctx;
    unsigned int (*eglMakeCurrent)(void *, void *, void *, void *);
};

static struct obs_encoder_info g_registered_encs[4];
static int g_num_registered = 0;
static struct obs_encoder *g_cur_enc = NULL;

static const struct obs_encoder_info *find_enc_info(const char *id) {
    for (int i = 0; i < g_num_registered; i++) {
        if (strcmp(g_registered_encs[i].id, id) == 0) return &g_registered_encs[i];
    }
    return NULL;
}

void blogva(int log_level, const char *format, va_list args) {
    (void)log_level;
    vfprintf(stderr, format, args);
    fputc('\n', stderr);
}

void blog(int log_level, const char *format, ...) {
    va_list args;
    va_start(args, format);
    blogva(log_level, format, args);
    va_end(args);
}

void obs_register_encoder_s(const struct obs_encoder_info *info, size_t size) {
    assert(size == sizeof(struct obs_encoder_info));
    assert(g_num_registered < 4);
    g_registered_encs[g_num_registered++] = *info;
}

void obs_data_set_default_int(obs_data_t *data, const char *name, long long val) {
    MockObsData *d = (MockObsData *)data;
    if (!strcmp(name, "bitrate")) d->bitrate = val;
    else if (!strcmp(name, "keyint_sec")) d->keyint_sec = val;
    else if (!strcmp(name, "device_id")) d->device_id = val;
}

void obs_data_set_default_string(obs_data_t *data, const char *name, const char *val) {
    MockObsData *d = (MockObsData *)data;
    if (!strcmp(name, "preset")) snprintf(d->preset, sizeof(d->preset), "%s", val);
    else if (!strcmp(name, "profile")) snprintf(d->profile, sizeof(d->profile), "%s", val);
}

long long obs_data_get_int(obs_data_t *data, const char *name) {
    MockObsData *d = (MockObsData *)data;
    if (!strcmp(name, "bitrate")) return d->bitrate;
    if (!strcmp(name, "keyint_sec")) return d->keyint_sec;
    if (!strcmp(name, "device_id")) return d->device_id;
    return 0;
}

const char *obs_data_get_string(obs_data_t *data, const char *name) {
    MockObsData *d = (MockObsData *)data;
    if (!strcmp(name, "preset")) return d->preset;
    if (!strcmp(name, "profile")) return d->profile;
    return "";
}

obs_properties_t *obs_properties_create(void) { return (obs_properties_t *)calloc(1, 64); }
void obs_properties_destroy(obs_properties_t *props) { free(props); }

obs_property_t *obs_properties_add_int(obs_properties_t *p, const char *name, const char *desc, int mn, int mx, int step) {
    (void)p; (void)name; (void)desc; (void)mn; (void)mx; (void)step;
    return (obs_property_t *)(uintptr_t)1;
}

obs_property_t *obs_properties_add_list(obs_properties_t *p, const char *name, const char *desc,
                                        enum obs_combo_type type, enum obs_combo_format format) {
    (void)p; (void)name; (void)desc; (void)type; (void)format;
    return (obs_property_t *)(uintptr_t)2;
}

size_t obs_property_list_add_string(obs_property_t *p, const char *name, const char *val) {
    (void)p; (void)name; (void)val;
    return 0;
}

video_t *obs_encoder_video(const obs_encoder_t *encoder) { return (video_t *)(uintptr_t)&encoder->voi; }
const struct video_output_info *video_output_get_info(const video_t *video) { return (const struct video_output_info *)video; }
uint32_t obs_encoder_get_width(const obs_encoder_t *encoder) { return encoder->width; }
uint32_t obs_encoder_get_height(const obs_encoder_t *encoder) { return encoder->height; }
enum video_format obs_encoder_get_preferred_video_format(const obs_encoder_t *encoder) { return encoder->pref_fmt; }
bool obs_encoder_video_tex_active(const obs_encoder_t *encoder, enum video_format format) {
    return encoder->nv12_tex_active && format == VIDEO_FORMAT_NV12;
}
bool obs_encoder_scaling_enabled(const obs_encoder_t *encoder) { return encoder->scaling_enabled; }
bool obs_encoder_gpu_scaling_enabled(obs_encoder_t *encoder) { return encoder->gpu_scaling_enabled; }
void *obs_encoder_create_rerouted(obs_encoder_t *encoder, const char *reroute_id) {
    const struct obs_encoder_info *soft = find_enc_info(reroute_id);
    assert(soft != NULL);
    encoder->rerouted_to_soft = 1;
    return soft->create((obs_data_t *)encoder->active_settings, encoder);
}
void obs_enter_graphics(void) {
    if (g_cur_enc && g_cur_enc->make_gl_current_in_graphics && g_cur_enc->eglMakeCurrent) {
        g_cur_enc->eglMakeCurrent(g_cur_enc->egl_dpy, g_cur_enc->egl_surf, g_cur_enc->egl_surf, g_cur_enc->egl_ctx);
    }
}
void obs_leave_graphics(void) {
    if (g_cur_enc && g_cur_enc->make_gl_current_in_graphics && g_cur_enc->eglMakeCurrent) {
        g_cur_enc->eglMakeCurrent(g_cur_enc->egl_dpy, NULL, NULL, NULL);
    }
}
int gs_get_device_type(void) { return g_cur_enc ? g_cur_enc->device_type : GS_DEVICE_OPENGL; }
void *gs_texture_get_obj(gs_texture_t *tex) { return tex ? (void *)&((struct gs_texture *)tex)->tex_id : NULL; }

static void run_format_case(enum video_format fmt, const char *label) {
    const struct obs_encoder_info *tex_info = find_enc_info("cu264_h264");
    const struct obs_encoder_info *soft_info = find_enc_info("cu264_h264_soft");
    assert(tex_info && soft_info);

    MockObsData settings;
    memset(&settings, 0, sizeof(settings));
    tex_info->get_defaults((obs_data_t *)&settings);
    assert(settings.bitrate == 6000);
    assert(strcmp(settings.preset, "superfast") == 0);

    obs_properties_t *props = tex_info->get_properties(NULL);
    assert(props != NULL);
    obs_properties_destroy(props);

    struct obs_encoder enc_stub = {
        .width = 640,
        .height = 360,
        .pref_fmt = fmt,
        .voi = {
            .name = "test",
            .format = fmt,
            .fps_num = 30,
            .fps_den = 1,
            .width = 640,
            .height = 360,
        },
        .nv12_tex_active = false,
        .scaling_enabled = false,
        .gpu_scaling_enabled = false,
        .device_type = GS_DEVICE_OPENGL,
        .make_gl_current_in_graphics = false,
        .active_settings = &settings,
    };
    g_cur_enc = &enc_stub;

    struct video_scale_info vsi = {.format = VIDEO_FORMAT_RGBA};
    void *ctx = tex_info->create((obs_data_t *)&settings, &enc_stub);
    assert(ctx != NULL && enc_stub.rerouted_to_soft == 1);
    soft_info->get_video_info(ctx, &vsi);
    assert(vsi.format == fmt);

    void *dec = cu264_dec_create();
    assert(dec != NULL);

    uint8_t *p0 = (uint8_t *)malloc(640u * 360u);
    uint8_t *p1 = (uint8_t *)malloc(640u * 180u);
    uint8_t *p2 = (uint8_t *)malloc(320u * 180u);
    assert(p0 && p1 && p2);

    for (int f = 0; f < 12; f++) {
        for (int y = 0; y < 360; y++) {
            for (int x = 0; x < 640; x++) p0[y * 640 + x] = (uint8_t)((x + f * 4 + y) & 0xFF);
        }
        memset(p1, 128 + f, 640u * 180u);
        memset(p2, 128 - f, 320u * 180u);

        if (f == 6) {
            settings.bitrate = 8000;
            assert(soft_info->update(ctx, (obs_data_t *)&settings) == true);
        }

        struct encoder_frame ef = {0};
        ef.pts = f;
        if (fmt == VIDEO_FORMAT_NV12) {
            ef.data[0] = p0; ef.linesize[0] = 640;
            ef.data[1] = p1; ef.linesize[1] = 640;
        } else {
            ef.data[0] = p0; ef.linesize[0] = 640;
            ef.data[1] = p1; ef.linesize[1] = 320;
            ef.data[2] = p2; ef.linesize[2] = 320;
        }

        struct encoder_packet pkt = {0};
        bool got = false;
        assert(soft_info->encode(ctx, &ef, &pkt, &got) == true);
        assert(got == true && pkt.data != NULL && pkt.size > 0);
        assert(pkt.pts == f && pkt.dts == f && pkt.type == OBS_ENCODER_VIDEO);
        if (f == 0) {
            assert(pkt.keyframe == true);
            uint8_t *ex = NULL;
            size_t ex_sz = 0;
            assert(soft_info->get_extra_data(ctx, &ex, &ex_sz) == true);
            assert(ex != NULL && ex_sz >= 8 && ex[0] == 0 && ex[1] == 0 && ex[2] == 0 && ex[3] == 1);
        }

        Cu264DecFrame df;
        assert(cu264_dec_decode_au(dec, pkt.data, (int)pkt.size, &df) == 1);
        assert(df.width == 640 && df.height == 360);
    }

    free(p0); free(p1); free(p2);
    cu264_dec_destroy(dec);
    soft_info->destroy(ctx);
    g_cur_enc = NULL;
    printf("[PASS] obs_plugin_%s: rerouted soft fallback + 12 frames + dynamic update + extra_data verified!\n", label);
}

static void run_gl_texture_case(void) {
    const struct obs_encoder_info *tex_info = find_enc_info("cu264_h264");
    assert(tex_info != NULL && tex_info->encode_texture2 != NULL);

    void *egl_so = dlopen("libEGL.so.1", RTLD_LAZY | RTLD_GLOBAL);
    if (!egl_so) {
        void *gstgl = dlopen("libgstgl-1.0.so.0", RTLD_LAZY | RTLD_GLOBAL);
        (void)gstgl;
        egl_so = dlopen("libEGL.so.1", RTLD_LAZY | RTLD_GLOBAL);
    }
    void *gl_so = dlopen("libGL.so.1", RTLD_LAZY | RTLD_GLOBAL);
    if (!gl_so) gl_so = dlopen("libOpenGL.so.0", RTLD_LAZY | RTLD_GLOBAL);
    if (!egl_so) {
        if (gl_so) dlclose(gl_so);
        printf("[SKIP] obs_plugin_gl_texture: EGL libraries unavailable\n");
        return;
    }

    void *(*eglGetDisplay)(void *) = (void *(*)(void *))dlsym(egl_so, "eglGetDisplay");
    unsigned int (*eglInitialize)(void *, int *, int *) =
        (unsigned int (*)(void *, int *, int *))dlsym(egl_so, "eglInitialize");
    const char *(*eglQueryString)(void *, int) =
        (const char *(*)(void *, int))dlsym(egl_so, "eglQueryString");
    unsigned int (*eglBindAPI)(unsigned int) = (unsigned int (*)(unsigned int))dlsym(egl_so, "eglBindAPI");
    unsigned int (*eglChooseConfig)(void *, const int *, void **, int, int *) =
        (unsigned int (*)(void *, const int *, void **, int, int *))dlsym(egl_so, "eglChooseConfig");
    void *(*eglCreatePbufferSurface)(void *, void *, const int *) =
        (void *(*)(void *, void *, const int *))dlsym(egl_so, "eglCreatePbufferSurface");
    void *(*eglCreateContext)(void *, void *, void *, const int *) =
        (void *(*)(void *, void *, void *, const int *))dlsym(egl_so, "eglCreateContext");
    unsigned int (*eglMakeCurrent)(void *, void *, void *, void *) =
        (unsigned int (*)(void *, void *, void *, void *))dlsym(egl_so, "eglMakeCurrent");
    void *(*eglGetProcAddress)(const char *) =
        (void *(*)(const char *))dlsym(egl_so, "eglGetProcAddress");
    void (*eglDestroyContext)(void *, void *) = (void (*)(void *, void *))dlsym(egl_so, "eglDestroyContext");
    void (*eglDestroySurface)(void *, void *) = (void (*)(void *, void *))dlsym(egl_so, "eglDestroySurface");
    void (*eglTerminate)(void *) = (void (*)(void *))dlsym(egl_so, "eglTerminate");

    void *dpy = NULL;
    unsigned int (*eglQueryDevicesEXT)(int, void **, int *) =
        eglGetProcAddress ? (unsigned int (*)(int, void **, int *))eglGetProcAddress("eglQueryDevicesEXT") : NULL;
    void *(*eglGetPlatformDisplayEXT)(unsigned int, void *, const int *) =
        eglGetProcAddress ? (void *(*)(unsigned int, void *, const int *))eglGetProcAddress("eglGetPlatformDisplayEXT") : NULL;
    if (eglQueryDevicesEXT && eglGetPlatformDisplayEXT && eglQueryString && eglInitialize) {
        void *devs[16];
        int ndevs = 0;
        if (eglQueryDevicesEXT(16, devs, &ndevs)) {
            for (int i = 0; i < ndevs; i++) {
                void *cand = eglGetPlatformDisplayEXT(EGL_PLATFORM_DEVICE_EXT, devs[i], NULL);
                if (!cand || !eglInitialize(cand, NULL, NULL)) continue;
                const char *vnd = eglQueryString(cand, EGL_VENDOR);
                if (vnd && strstr(vnd, "NVIDIA") != NULL) {
                    dpy = cand;
                    break;
                }
            }
        }
    }
    if (!dpy && eglGetDisplay && eglInitialize) {
        dpy = eglGetDisplay(NULL);
        if (!dpy || !eglInitialize(dpy, NULL, NULL)) dpy = NULL;
    }
    void *cfg = NULL, *surf = NULL, *gl_ctx = NULL;
    int ncfg = 0;
    static const int cfg_attrs[] = { EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE };
    static const int pb_attrs[] = { EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE };
    if (!dpy || !eglBindAPI(EGL_OPENGL_API) || !eglChooseConfig(dpy, cfg_attrs, &cfg, 1, &ncfg) || ncfg < 1) {
        if (gl_so) dlclose(gl_so);
        dlclose(egl_so);
        printf("[SKIP] obs_plugin_gl_texture: headless EGL OpenGL init failed\n");
        return;
    }
    surf = eglCreatePbufferSurface(dpy, cfg, pb_attrs);
    gl_ctx = eglCreateContext(dpy, cfg, NULL, NULL);
    assert(surf && gl_ctx);

    #define LOAD_GL(name) ((gl_so && dlsym(gl_so, name)) ? dlsym(gl_so, name) : eglGetProcAddress(name))
    void (*glPixelStorei)(unsigned int, int) = (void (*)(unsigned int, int))LOAD_GL("glPixelStorei");
    void (*glGenTextures)(int, unsigned int *) = (void (*)(int, unsigned int *))LOAD_GL("glGenTextures");
    void (*glDeleteTextures)(int, const unsigned int *) =
        (void (*)(int, const unsigned int *))LOAD_GL("glDeleteTextures");
    void (*glBindTexture)(unsigned int, unsigned int) =
        (void (*)(unsigned int, unsigned int))LOAD_GL("glBindTexture");
    void (*glTexParameteri)(unsigned int, unsigned int, int) =
        (void (*)(unsigned int, unsigned int, int))LOAD_GL("glTexParameteri");
    void (*glTexImage2D)(unsigned int, int, int, int, int, int, unsigned int, unsigned int, const void *) =
        (void (*)(unsigned int, int, int, int, int, int, unsigned int, unsigned int, const void *))
        LOAD_GL("glTexImage2D");
    void (*glTexSubImage2D)(unsigned int, int, int, int, int, int, unsigned int, unsigned int, const void *) =
        (void (*)(unsigned int, int, int, int, int, int, unsigned int, unsigned int, const void *))
        LOAD_GL("glTexSubImage2D");
    void (*glFinish)(void) = (void (*)(void))LOAD_GL("glFinish");
    #undef LOAD_GL
    assert(glPixelStorei && glGenTextures && glDeleteTextures && glBindTexture &&
           glTexParameteri && glTexImage2D && glTexSubImage2D && glFinish);

    MockObsData settings;
    memset(&settings, 0, sizeof(settings));
    tex_info->get_defaults((obs_data_t *)&settings);
    struct obs_encoder enc_stub = {
        .width = 640,
        .height = 360,
        .pref_fmt = VIDEO_FORMAT_NV12,
        .voi = { .name = "gl-tex", .format = VIDEO_FORMAT_NV12, .fps_num = 30, .fps_den = 1, .width = 640, .height = 360 },
        .nv12_tex_active = true,
        .scaling_enabled = true,
        .gpu_scaling_enabled = true,
        .device_type = GS_DEVICE_OPENGL,
        .make_gl_current_in_graphics = true,
        .active_settings = &settings,
        .egl_dpy = dpy,
        .egl_surf = surf,
        .egl_ctx = gl_ctx,
        .eglMakeCurrent = eglMakeCurrent,
    };
    g_cur_enc = &enc_stub;

    void *ctx = tex_info->create((obs_data_t *)&settings, &enc_stub);
    assert(ctx != NULL);
    if (enc_stub.rerouted_to_soft) {
        tex_info->destroy(ctx);
        eglDestroyContext(dpy, gl_ctx);
        eglDestroySurface(dpy, surf);
        eglTerminate(dpy);
        dlclose(gl_so); dlclose(egl_so);
        g_cur_enc = NULL;
        printf("[SKIP] obs_plugin_gl_texture: active EGL context does not match CUDA GPU\n");
        return;
    }

    assert(eglMakeCurrent(dpy, surf, surf, gl_ctx));
    unsigned int tids[2] = {0u, 0u};
    glGenTextures(2, tids);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glBindTexture(GL_TEXTURE_2D, tids[0]);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, 640, 360, 0, GL_RED, GL_UNSIGNED_BYTE, NULL);
    glBindTexture(GL_TEXTURE_2D, tids[1]);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RG8, 320, 180, 0, GL_RG, GL_UNSIGNED_BYTE, NULL);
    glBindTexture(GL_TEXTURE_2D, 0);
    assert(eglMakeCurrent(dpy, NULL, NULL, NULL));

    struct gs_texture gs_y = { tids[0] };
    struct gs_texture gs_uv = { tids[1] };

    Cu264EncConfig ref_cfg;
    cu264_enc_config_default(&ref_cfg, 640, 360, 30, 6000);
    assert(cu264_enc_config_preset(&ref_cfg, "superfast") == 0);
    ref_cfg.gop_size = 60;
    void *ref_enc = cu264_enc_create(&ref_cfg);
    void *dec = cu264_dec_create();
    assert(ref_enc && dec);

    uint8_t *p0 = (uint8_t *)malloc(640u * 360u);
    uint8_t *p1 = (uint8_t *)malloc(640u * 180u);
    assert(p0 && p1);

    for (int f = 0; f < 12; f++) {
        for (int y = 0; y < 360; y++) {
            for (int x = 0; x < 640; x++) p0[y * 640 + x] = (uint8_t)((x * 2 + f * 7 + y * 3) & 0xFF);
        }
        memset(p1, 128 + f * 2, 640u * 180u);

        assert(eglMakeCurrent(dpy, surf, surf, gl_ctx));
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glBindTexture(GL_TEXTURE_2D, tids[0]);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 640, 360, GL_RED, GL_UNSIGNED_BYTE, p0);
        glBindTexture(GL_TEXTURE_2D, tids[1]);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 320, 180, GL_RG, GL_UNSIGNED_BYTE, p1);
        glBindTexture(GL_TEXTURE_2D, 0);
        glFinish();
        assert(eglMakeCurrent(dpy, NULL, NULL, NULL));

        if (f == 6) {
            settings.bitrate = 8000;
            assert(tex_info->update(ctx, (obs_data_t *)&settings) == true);
            cu264_enc_set_bitrate(ref_enc, 8000);
        }

        const uint8_t *ref_au = NULL;
        Cu264EncStats ref_st;
        assert(cu264_enc_encode_nv12(ref_enc, p0, 640, p1, 640, 0, &ref_au, &ref_st) == 0);

        struct encoder_texture etex = {0};
        etex.handle = (uint32_t)-1;
        etex.tex[0] = (gs_texture_t *)&gs_y;
        etex.tex[1] = (gs_texture_t *)&gs_uv;
        struct encoder_packet pkt = {0};
        bool got = false;
        uint64_t next_key = 0;
        assert(tex_info->encode_texture2(ctx, &etex, f, 0, &next_key, &pkt, &got) == true);
        assert(got == true && pkt.size == (size_t)ref_st.bytes && memcmp(pkt.data, ref_au, pkt.size) == 0);

        if (f == 0) {
            uint8_t *ex = NULL;
            size_t ex_sz = 0;
            assert(tex_info->get_extra_data(ctx, &ex, &ex_sz) == true);
            assert(ex != NULL && ex_sz >= 8);
        }
        Cu264DecFrame df;
        assert(cu264_dec_decode_au(dec, pkt.data, (int)pkt.size, &df) == 1);
        assert(df.width == 640 && df.height == 360);
    }

    assert(eglMakeCurrent(dpy, surf, surf, gl_ctx));
    glDeleteTextures(2, tids);
    assert(eglMakeCurrent(dpy, NULL, NULL, NULL));
    free(p0); free(p1);
    cu264_dec_destroy(dec);
    cu264_enc_destroy(ref_enc);
    tex_info->destroy(ctx);
    eglDestroyContext(dpy, gl_ctx);
    eglDestroySurface(dpy, surf);
    eglTerminate(dpy);
    if (gl_so) dlclose(gl_so);
    dlclose(egl_so);
    g_cur_enc = NULL;
    printf("[PASS] obs_plugin_gl_texture: 12 frames encoded via encode_texture2 BITSTREAM-IDENTICAL to host NV12!\n");
}

static void run_reroute_guards(void) {
    const struct obs_encoder_info *tex_info = find_enc_info("cu264_h264");
    const struct obs_encoder_info *soft_info = find_enc_info("cu264_h264_soft");
    assert(tex_info && soft_info);

    MockObsData settings;
    memset(&settings, 0, sizeof(settings));
    tex_info->get_defaults((obs_data_t *)&settings);

    /* Case A: CPU scaling active -> must reroute to cu264_h264_soft */
    struct obs_encoder enc_cpu_scale = {
        .width = 640, .height = 360, .pref_fmt = VIDEO_FORMAT_NV12,
        .voi = { .name = "cpu-scale", .format = VIDEO_FORMAT_NV12, .fps_num = 30, .fps_den = 1, .width = 640, .height = 360 },
        .nv12_tex_active = true, .scaling_enabled = true, .gpu_scaling_enabled = false,
        .device_type = GS_DEVICE_OPENGL, .make_gl_current_in_graphics = false,
        .active_settings = &settings,
    };
    g_cur_enc = &enc_cpu_scale;
    void *ctx_a = tex_info->create((obs_data_t *)&settings, &enc_cpu_scale);
    assert(ctx_a != NULL && enc_cpu_scale.rerouted_to_soft == 1);
    soft_info->destroy(ctx_a);

    /* Case B: Active NV12 texture but non-CUDA/unbacked GL context -> must reroute to cu264_h264_soft */
    struct obs_encoder enc_gl_miss = {
        .width = 640, .height = 360, .pref_fmt = VIDEO_FORMAT_NV12,
        .voi = { .name = "gl-miss", .format = VIDEO_FORMAT_NV12, .fps_num = 30, .fps_den = 1, .width = 640, .height = 360 },
        .nv12_tex_active = true, .scaling_enabled = false, .gpu_scaling_enabled = false,
        .device_type = GS_DEVICE_OPENGL, .make_gl_current_in_graphics = false,
        .active_settings = &settings,
    };
    g_cur_enc = &enc_gl_miss;
    void *ctx_b = tex_info->create((obs_data_t *)&settings, &enc_gl_miss);
    assert(ctx_b != NULL && enc_gl_miss.rerouted_to_soft == 1);
    soft_info->destroy(ctx_b);
    g_cur_enc = NULL;
    printf("[PASS] obs_plugin_reroute_guards: CPU-scaling and mismatched-GL reroute cleanly to cu264_h264_soft!\n");
}

int main(int argc, char **argv) {
    const char *so_path = "./plugins/obs/obs-cu264.so";
    int cpu_only = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--cpu-only")) cpu_only = 1;
        else so_path = argv[i];
    }
    void *mod = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    if (!mod) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", so_path, dlerror());
        return 1;
    }

    uint32_t (*pfn_ver)(void) = (uint32_t (*)(void))dlsym(mod, "obs_module_ver");
    bool (*pfn_load)(void) = (bool (*)(void))dlsym(mod, "obs_module_load");
    assert(pfn_ver && pfn_load);
    uint32_t mod_ver = pfn_ver();
    assert((mod_ver >> 24) >= 30 && mod_ver <= LIBOBS_API_VER);
    assert(pfn_load() == true && g_num_registered == 2);

    const struct obs_encoder_info *tex_info = find_enc_info("cu264_h264");
    const struct obs_encoder_info *soft_info = find_enc_info("cu264_h264_soft");
    assert(tex_info != NULL && soft_info != NULL);
    assert(tex_info->type == OBS_ENCODER_VIDEO && strcmp(tex_info->codec, "h264") == 0);
    assert((tex_info->caps & (OBS_ENCODER_CAP_DYN_BITRATE | OBS_ENCODER_CAP_PASS_TEXTURE)) ==
           (OBS_ENCODER_CAP_DYN_BITRATE | OBS_ENCODER_CAP_PASS_TEXTURE));
    assert(tex_info->encode_texture2 != NULL);
    assert((soft_info->caps & (OBS_ENCODER_CAP_DYN_BITRATE | OBS_ENCODER_CAP_INTERNAL)) ==
           (OBS_ENCODER_CAP_DYN_BITRATE | OBS_ENCODER_CAP_INTERNAL));

    MockObsData settings;
    memset(&settings, 0, sizeof(settings));
    tex_info->get_defaults((obs_data_t *)&settings);
    assert(settings.bitrate == 6000);
    obs_properties_t *props = tex_info->get_properties(NULL);
    assert(props != NULL);
    obs_properties_destroy(props);

    if (!cpu_only) {
        run_format_case(VIDEO_FORMAT_NV12, "nv12");
        run_format_case(VIDEO_FORMAT_I420, "i420");
        run_reroute_guards();
        run_gl_texture_case();
    } else {
        printf("[PASS] obs_plugin_cpu_abi: obs_module_ver/load/PASS_TEXTURE/soft caps/defaults/properties verified!\n");
    }

    dlclose(mod);
    return 0;
}
