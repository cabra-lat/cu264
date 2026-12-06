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
#include <graphics/graphics.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#define COBJMACROS
#include <windows.h>
#include <d3d11.h>
#include <dxgi.h>
#else
#include <dlfcn.h>
#endif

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
    int            use_texture;
    int            is_d3d11;

#ifdef _WIN32
    ID3D11Device        *d3d_device;
    ID3D11DeviceContext *d3d_ctx;
    struct {
        int              used;
        uint32_t         handle;
        ID3D11Texture2D *tex;
        IDXGIKeyedMutex *km;
    } d3d_cache[64];
    int d3d_cache_next;
#endif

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

#ifdef _WIN32
static const GUID CU264_IID_IDXGIFactory1 = {
    0x770aae78u, 0xf26fu, 0x4dbau, {0xa8u, 0x29u, 0x25u, 0x3cu, 0x83u, 0xd1u, 0xb3u, 0x87u}
};
static const GUID CU264_IID_ID3D11Texture2D = {
    0x6f15aaf2u, 0xd208u, 0x4e89u, {0x9au, 0xb4u, 0x48u, 0x95u, 0x35u, 0xd3u, 0x4fu, 0x9cu}
};
static const GUID CU264_IID_IDXGIKeyedMutex = {
    0x9d8e1289u, 0xd7b3u, 0x465fu, {0x81u, 0x26u, 0x25u, 0x0eu, 0x34u, 0x9au, 0xf8u, 0x5du}
};
typedef HRESULT (WINAPI *Cu264CreateDXGIFactory1Fn)(REFIID, void **);

static int obs_cu264_d3d11_init(ObsCu264 *ctx) {
    HMODULE dxgi = GetModuleHandleA("DXGI.dll");
    if (!dxgi) dxgi = LoadLibraryA("DXGI.dll");
    HMODULE d3d11 = GetModuleHandleA("D3D11.dll");
    if (!d3d11) d3d11 = LoadLibraryA("D3D11.dll");
    if (!dxgi || !d3d11) return 0;

    Cu264CreateDXGIFactory1Fn pfn_factory =
        (Cu264CreateDXGIFactory1Fn)(void *)GetProcAddress(dxgi, "CreateDXGIFactory1");
    PFN_D3D11_CREATE_DEVICE pfn_create =
        (PFN_D3D11_CREATE_DEVICE)(void *)GetProcAddress(d3d11, "D3D11CreateDevice");
    if (!pfn_factory || !pfn_create) return 0;

    IDXGIFactory1 *factory = NULL;
    if (FAILED(pfn_factory(&CU264_IID_IDXGIFactory1, (void **)&factory)) || !factory) return 0;

    uint8_t cu_luid[8] = {0};
    int have_luid = (cu264_enc_device_luid(ctx->cu_enc, cu_luid, NULL) == 0);
    IDXGIAdapter *chosen = NULL;
    for (UINT i = 0; ; i++) {
        IDXGIAdapter *ad = NULL;
        if (FAILED(factory->lpVtbl->EnumAdapters(factory, i, &ad)) || !ad) break;
        if (!have_luid) {
            chosen = ad;
            break;
        }
        DXGI_ADAPTER_DESC desc;
        if (SUCCEEDED(ad->lpVtbl->GetDesc(ad, &desc)) &&
            memcmp(&desc.AdapterLuid, cu_luid, 8) == 0) {
            chosen = ad;
            break;
        }
        ad->lpVtbl->Release(ad);
    }
    factory->lpVtbl->Release(factory);
    if (!chosen) return 0;

    HRESULT hr = pfn_create(
        chosen, D3D_DRIVER_TYPE_UNKNOWN, NULL, 0u, NULL, 0u,
        D3D11_SDK_VERSION, &ctx->d3d_device, NULL, &ctx->d3d_ctx);
    chosen->lpVtbl->Release(chosen);
    if (FAILED(hr) || !ctx->d3d_device || !ctx->d3d_ctx) {
        if (ctx->d3d_ctx) ctx->d3d_ctx->lpVtbl->Release(ctx->d3d_ctx);
        if (ctx->d3d_device) ctx->d3d_device->lpVtbl->Release(ctx->d3d_device);
        ctx->d3d_device = NULL;
        ctx->d3d_ctx = NULL;
        return 0;
    }
    return 1;
}

static void obs_cu264_d3d11_free(ObsCu264 *ctx) {
    for (int i = 0; i < 64; i++) {
        if (ctx->d3d_cache[i].used) {
            if (ctx->d3d_cache[i].km) ctx->d3d_cache[i].km->lpVtbl->Release(ctx->d3d_cache[i].km);
            if (ctx->d3d_cache[i].tex) ctx->d3d_cache[i].tex->lpVtbl->Release(ctx->d3d_cache[i].tex);
            ctx->d3d_cache[i].used = 0;
        }
    }
    if (ctx->d3d_ctx) ctx->d3d_ctx->lpVtbl->Release(ctx->d3d_ctx);
    if (ctx->d3d_device) ctx->d3d_device->lpVtbl->Release(ctx->d3d_device);
    ctx->d3d_ctx = NULL;
    ctx->d3d_device = NULL;
}

static int obs_cu264_d3d11_get_tex(
    ObsCu264 *ctx, uint32_t handle, ID3D11Texture2D **out_tex, IDXGIKeyedMutex **out_km
) {
    for (int i = 0; i < 64; i++) {
        if (ctx->d3d_cache[i].used && ctx->d3d_cache[i].handle == handle) {
            *out_tex = ctx->d3d_cache[i].tex;
            *out_km = ctx->d3d_cache[i].km;
            return 1;
        }
    }
    ID3D11Texture2D *tex = NULL;
    IDXGIKeyedMutex *km = NULL;
    if (FAILED(ctx->d3d_device->lpVtbl->OpenSharedResource(
            ctx->d3d_device, (HANDLE)(uintptr_t)handle, &CU264_IID_ID3D11Texture2D, (void **)&tex)) || !tex) {
        return 0;
    }
    if (FAILED(tex->lpVtbl->QueryInterface(tex, &CU264_IID_IDXGIKeyedMutex, (void **)&km)) || !km) {
        tex->lpVtbl->Release(tex);
        return 0;
    }

    int slot = -1;
    for (int i = 0; i < 64; i++) {
        if (!ctx->d3d_cache[i].used) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        slot = ctx->d3d_cache_next;
        ctx->d3d_cache_next = (ctx->d3d_cache_next + 1) & 63;
        if (ctx->d3d_cache[slot].used) {
            ctx->d3d_cache[slot].km->lpVtbl->Release(ctx->d3d_cache[slot].km);
            ctx->d3d_cache[slot].tex->lpVtbl->Release(ctx->d3d_cache[slot].tex);
        }
    }
    ctx->d3d_cache[slot].used = 1;
    ctx->d3d_cache[slot].handle = handle;
    ctx->d3d_cache[slot].tex = tex;
    ctx->d3d_cache[slot].km = km;
    *out_tex = tex;
    *out_km = km;
    return 1;
}
#endif

static bool cu264_obs_nv12_tex_active(const obs_encoder_t *encoder) {
    typedef bool (*Cu264ObsTexActiveFn)(const obs_encoder_t *, enum video_format);
    static Cu264ObsTexActiveFn fn = NULL;
    static int probed = 0;
    if (!probed) {
        probed = 1;
#ifdef _WIN32
        HMODULE mod = GetModuleHandleA("obs.dll");
        if (mod) fn = (Cu264ObsTexActiveFn)(void *)GetProcAddress(mod, "obs_encoder_video_tex_active");
#else
        void *h = dlopen(NULL, RTLD_LAZY);
        if (h) fn = (Cu264ObsTexActiveFn)dlsym(h, "obs_encoder_video_tex_active");
#ifdef RTLD_NOLOAD
        if (!fn) {
            void *lobs = dlopen("libobs.so.0", RTLD_LAZY | RTLD_NOLOAD);
            if (lobs) fn = (Cu264ObsTexActiveFn)dlsym(lobs, "obs_encoder_video_tex_active");
        }
#endif
#endif
    }
    if (fn) return fn(encoder, VIDEO_FORMAT_NV12);
    video_t *video = obs_encoder_video(encoder);
    const struct video_output_info *voi = video ? video_output_get_info(video) : NULL;
    return voi && voi->format == VIDEO_FORMAT_NV12;
}

static void *obs_cu264_create_base(obs_data_t *settings, obs_encoder_t *encoder, bool allow_texture) {
    if (allow_texture) {
        if (obs_encoder_scaling_enabled(encoder) && !obs_encoder_gpu_scaling_enabled(encoder)) {
            blog(LOG_INFO, "[cu264] CPU scaling enabled, falling back to software-staging encoder");
            return obs_encoder_create_rerouted(encoder, "cu264_h264_soft");
        }
        if (!cu264_obs_nv12_tex_active(encoder)) {
            blog(LOG_INFO, "[cu264] NV12 GPU texture output inactive, falling back to software-staging encoder");
            return obs_encoder_create_rerouted(encoder, "cu264_h264_soft");
        }
    }

    ObsCu264 *ctx = (ObsCu264 *)calloc(1, sizeof(ObsCu264));
    if (!ctx) return NULL;
    ctx->encoder = encoder;

    video_t *video = obs_encoder_video(encoder);
    const struct video_output_info *voi = video_output_get_info(video);
    struct video_scale_info vsi = {0};
    vsi.format = allow_texture ? VIDEO_FORMAT_NV12 : voi->format;
    vsi.colorspace = voi->colorspace;
    vsi.range = voi->range;
    if (!allow_texture) obs_cu264_video_info(ctx, &vsi);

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

    if (allow_texture) {
        obs_enter_graphics();
        int gdev = gs_get_device_type();
        int gl_ok = (gdev == GS_DEVICE_OPENGL) ? cu264_enc_gl_available(ctx->cu_enc) : 0;
        obs_leave_graphics();

        if (gdev == GS_DEVICE_OPENGL && gl_ok) {
            ctx->use_texture = 1;
            ctx->is_d3d11 = 0;
            blog(LOG_INFO, "[cu264] Zero-copy OpenGL NV12 texture ingest enabled (%dx%d@%d)",
                 ctx->width, ctx->height, ctx->fps);
            return ctx;
        }
#ifdef _WIN32
        if (gdev == GS_DEVICE_DIRECT3D_11 && obs_cu264_d3d11_init(ctx)) {
            ctx->use_texture = 1;
            ctx->is_d3d11 = 1;
            blog(LOG_INFO, "[cu264] Zero-copy D3D11 NV12 texture ingest enabled (%dx%d@%d)",
                 ctx->width, ctx->height, ctx->fps);
            return ctx;
        }
#endif
        blog(LOG_INFO, "[cu264] Zero-copy texture interop unavailable (device_type=%d), falling back to software-staging", gdev);
        cu264_enc_destroy(ctx->cu_enc);
        free(ctx);
        return obs_encoder_create_rerouted(encoder, "cu264_h264_soft");
    }

    return ctx;
}

static void *obs_cu264_create(obs_data_t *settings, obs_encoder_t *encoder) {
    return obs_cu264_create_base(settings, encoder, true);
}

static void *obs_cu264_create_soft(obs_data_t *settings, obs_encoder_t *encoder) {
    return obs_cu264_create_base(settings, encoder, false);
}

static void obs_cu264_destroy(void *data) {
    ObsCu264 *ctx = (ObsCu264 *)data;
    if (!ctx) return;
#ifdef _WIN32
    obs_cu264_d3d11_free(ctx);
#endif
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

static bool obs_cu264_emit_packet(
    ObsCu264 *ctx,
    int64_t pts,
    const uint8_t *au,
    const Cu264EncStats *stats,
    struct encoder_packet *packet,
    bool *received_packet
) {
    if (!au || stats->bytes <= 0) return false;
    if ((size_t)stats->bytes > ctx->pkt_cap) {
        size_t ncap = (size_t)stats->bytes * 2u;
        uint8_t *nb = (uint8_t *)realloc(ctx->pkt_buf, ncap);
        if (!nb) return false;
        ctx->pkt_buf = nb;
        ctx->pkt_cap = ncap;
    }
    memcpy(ctx->pkt_buf, au, (size_t)stats->bytes);
    if (stats->is_idr) extract_annexb_sps_pps(ctx, ctx->pkt_buf, (size_t)stats->bytes);

    packet->data = ctx->pkt_buf;
    packet->size = (size_t)stats->bytes;
    packet->type = OBS_ENCODER_VIDEO;
    packet->pts = pts;
    packet->dts = pts;
    packet->keyframe = (stats->is_idr != 0);
    *received_packet = true;
    return true;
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
    if (rc != 0) return false;
    return obs_cu264_emit_packet(ctx, frame->pts, au, &stats, packet, received_packet);
}

static bool obs_cu264_encode_texture2(
    void *data,
    struct encoder_texture *texture,
    int64_t pts,
    uint64_t lock_key,
    uint64_t *next_key,
    struct encoder_packet *packet,
    bool *received_packet
) {
    ObsCu264 *ctx = (ObsCu264 *)data;
    if (!ctx || !ctx->cu_enc || !ctx->use_texture || !texture || !packet || !received_packet) {
        if (next_key) *next_key = lock_key;
        return false;
    }

    int stage_rc = -1;
#ifdef _WIN32
    if (ctx->is_d3d11) {
        if (texture->handle == GS_INVALID_HANDLE) {
            if (next_key) *next_key = lock_key;
            return false;
        }
        ID3D11Texture2D *d3d_tex = NULL;
        IDXGIKeyedMutex *km = NULL;
        if (!obs_cu264_d3d11_get_tex(ctx, texture->handle, &d3d_tex, &km)) {
            if (next_key) *next_key = lock_key;
            return false;
        }
        uint64_t rel_key = next_key ? *next_key : lock_key;
        if (FAILED(km->lpVtbl->AcquireSync(km, lock_key, INFINITE))) {
            if (next_key) *next_key = lock_key;
            return false;
        }
        stage_rc = cu264_enc_stage_d3d11_resource(ctx->cu_enc, d3d_tex, CU264_FMT_NV12);
        if (stage_rc != 0) {
            stage_rc = cu264_enc_stage_d3d11_handle(ctx->cu_enc, (uint64_t)texture->handle, 0, CU264_FMT_NV12);
        }
        km->lpVtbl->ReleaseSync(km, rel_key);
        if (stage_rc != 0) {
            if (next_key) *next_key = lock_key;
            return false;
        }
    } else
#else
    (void)lock_key;
    (void)next_key;
#endif
    {
        if (!texture->tex[0] || !texture->tex[1]) return false;
        obs_enter_graphics();
        void *obj0 = gs_texture_get_obj(texture->tex[0]);
        void *obj1 = gs_texture_get_obj(texture->tex[1]);
        if (obj0 && obj1) {
            uint32_t tex_ids[3] = { *(uint32_t *)obj0, *(uint32_t *)obj1, 0u };
            stage_rc = cu264_enc_stage_gl_textures(ctx->cu_enc, tex_ids, NULL, CU264_FMT_NV12);
        }
        obs_leave_graphics();
        if (stage_rc != 0) return false;
    }

    Cu264DevInput dev;
    memset(&dev, 0, sizeof(dev));
    dev.pix_fmt = CU264_FMT_STAGED;
    const uint8_t *au = NULL;
    Cu264EncStats stats;
    if (cu264_enc_encode_device(ctx->cu_enc, &dev, 0, &au, &stats) != 0) return false;
    return obs_cu264_emit_packet(ctx, pts, au, &stats, packet, received_packet);
}

static bool obs_cu264_extra_data(void *data, uint8_t **extra_data, size_t *size) {
    ObsCu264 *ctx = (ObsCu264 *)data;
    if (!ctx || !ctx->extra_data || !ctx->extra_data_size) return false;
    *extra_data = ctx->extra_data;
    *size = ctx->extra_data_size;
    return true;
}

static struct obs_encoder_info obs_cu264_encoder_soft = {
    .id = "cu264_h264_soft",
    .type = OBS_ENCODER_VIDEO,
    .codec = "h264",
    .get_name = obs_cu264_get_name,
    .create = obs_cu264_create_soft,
    .destroy = obs_cu264_destroy,
    .encode = obs_cu264_encode,
    .update = obs_cu264_update,
    .get_properties = obs_cu264_properties,
    .get_defaults = obs_cu264_defaults,
    .get_extra_data = obs_cu264_extra_data,
    .get_video_info = obs_cu264_video_info,
    .caps = OBS_ENCODER_CAP_DYN_BITRATE | OBS_ENCODER_CAP_INTERNAL,
};

static struct obs_encoder_info obs_cu264_encoder = {
    .id = "cu264_h264",
    .type = OBS_ENCODER_VIDEO,
    .codec = "h264",
    .get_name = obs_cu264_get_name,
    .create = obs_cu264_create,
    .destroy = obs_cu264_destroy,
    .encode = obs_cu264_encode,
    .encode_texture2 = obs_cu264_encode_texture2,
    .update = obs_cu264_update,
    .get_properties = obs_cu264_properties,
    .get_defaults = obs_cu264_defaults,
    .get_extra_data = obs_cu264_extra_data,
    .get_video_info = obs_cu264_video_info,
    .caps = OBS_ENCODER_CAP_DYN_BITRATE | OBS_ENCODER_CAP_PASS_TEXTURE,
};

bool obs_module_load(void) {
    obs_register_encoder(&obs_cu264_encoder_soft);
    obs_register_encoder(&obs_cu264_encoder);
    return true;
}
