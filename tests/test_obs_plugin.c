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

#include "cu264.h"

/* ── Minimal mock libobs host runtime exported to loaded module via -rdynamic ── */

typedef struct {
    int64_t bitrate;
    int64_t keyint_sec;
    int64_t device_id;
    char preset[64];
} MockObsData;

struct obs_encoder {
    uint32_t width;
    uint32_t height;
    enum video_format pref_fmt;
    struct video_output_info voi;
};

static struct obs_encoder_info g_registered_enc = {0};
static int g_enc_registered = 0;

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
    g_registered_enc = *info;
    g_enc_registered = 1;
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

static void run_format_case(enum video_format fmt, const char *label) {
    MockObsData settings;
    memset(&settings, 0, sizeof(settings));
    g_registered_enc.get_defaults((obs_data_t *)&settings);
    assert(settings.bitrate == 6000);
    assert(strcmp(settings.preset, "superfast") == 0);

    obs_properties_t *props = g_registered_enc.get_properties(NULL);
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
    };

    struct video_scale_info vsi = {.format = VIDEO_FORMAT_RGBA};
    void *ctx = g_registered_enc.create((obs_data_t *)&settings, &enc_stub);
    assert(ctx != NULL);
    g_registered_enc.get_video_info(ctx, &vsi);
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
            assert(g_registered_enc.update(ctx, (obs_data_t *)&settings) == true);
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
        assert(g_registered_enc.encode(ctx, &ef, &pkt, &got) == true);
        assert(got == true && pkt.data != NULL && pkt.size > 0);
        assert(pkt.pts == f && pkt.dts == f && pkt.type == OBS_ENCODER_VIDEO);
        if (f == 0) {
            assert(pkt.keyframe == true);
            uint8_t *ex = NULL;
            size_t ex_sz = 0;
            assert(g_registered_enc.get_extra_data(ctx, &ex, &ex_sz) == true);
            assert(ex != NULL && ex_sz >= 8 && ex[0] == 0 && ex[1] == 0 && ex[2] == 0 && ex[3] == 1);
        }

        Cu264DecFrame df;
        assert(cu264_dec_decode_au(dec, pkt.data, (int)pkt.size, &df) == 1);
        assert(df.width == 640 && df.height == 360);
    }

    free(p0); free(p1); free(p2);
    cu264_dec_destroy(dec);
    g_registered_enc.destroy(ctx);
    printf("[PASS] obs_plugin_%s: 12 frames encoded, dynamic update + extra_data + decode verified!\n", label);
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
    assert(pfn_load() == true && g_enc_registered == 1);
    assert(strcmp(g_registered_enc.id, "cu264_h264") == 0);
    assert(g_registered_enc.type == OBS_ENCODER_VIDEO);
    assert(strcmp(g_registered_enc.codec, "h264") == 0);
    assert((g_registered_enc.caps & OBS_ENCODER_CAP_DYN_BITRATE) != 0);

    MockObsData settings;
    memset(&settings, 0, sizeof(settings));
    g_registered_enc.get_defaults((obs_data_t *)&settings);
    assert(settings.bitrate == 6000);
    obs_properties_t *props = g_registered_enc.get_properties(NULL);
    assert(props != NULL);
    obs_properties_destroy(props);

    if (!cpu_only) {
        run_format_case(VIDEO_FORMAT_NV12, "nv12");
        run_format_case(VIDEO_FORMAT_I420, "i420");
    } else {
        printf("[PASS] obs_plugin_cpu_abi: obs_module_ver/load/defaults/properties verified!\n");
    }

    dlclose(mod);
    return 0;
}
