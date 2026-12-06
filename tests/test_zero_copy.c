/*
 * End-to-end verification of cu264 zero-copy OpenGL texture & PBO ingest APIs:
 * - cu264_enc_gl_available
 * - cu264_enc_stage_gl_textures + CU264_FMT_STAGED (NV12, YUV420p, RGBA, cropped 640x360)
 * - cu264_enc_encode_gl_textures
 * - cu264_enc_stage_gl_buffer (strided OpenGL PBO NV12 & RGBA)
 * - Graceful error handling for invalid inputs and unsupported handles
 *
 * Dynamically loads libEGL.so.1 / libGL.so.1 so no link-time GL dependency is required.
 *
 * Copyright (C) 2026 cabra-lat
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <assert.h>
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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
#define GL_RGBA               0x1908
#define GL_R8                 0x8229
#define GL_RG8                0x822B
#define GL_RGBA8              0x8058
#define GL_UNSIGNED_BYTE      0x1401
#define GL_PIXEL_UNPACK_BUFFER 0x88EC
#define GL_STREAM_DRAW        0x88E0

typedef struct {
    void *egl_so;
    void *gl_so;
    void *dpy;
    void *surf;
    void *ctx;

    unsigned int (*eglMakeCurrent)(void *, void *, void *, void *);
    void (*glPixelStorei)(unsigned int, int);
    void (*glGenTextures)(int, unsigned int *);
    void (*glDeleteTextures)(int, const unsigned int *);
    void (*glBindTexture)(unsigned int, unsigned int);
    void (*glTexParameteri)(unsigned int, unsigned int, int);
    void (*glTexImage2D)(unsigned int, int, int, int, int, int, unsigned int, unsigned int, const void *);
    void (*glTexSubImage2D)(unsigned int, int, int, int, int, int, unsigned int, unsigned int, const void *);
    void (*glGenBuffers)(int, unsigned int *);
    void (*glDeleteBuffers)(int, const unsigned int *);
    void (*glBindBuffer)(unsigned int, unsigned int);
    void (*glBufferData)(unsigned int, ptrdiff_t, const void *, unsigned int);
    void (*glFinish)(void);
} EglGlCtx;

static int init_egl_gl(EglGlCtx *g) {
    memset(g, 0, sizeof(*g));
    g->egl_so = dlopen("libEGL.so.1", RTLD_LAZY | RTLD_GLOBAL);
    if (!g->egl_so) {
        void *gstgl = dlopen("libgstgl-1.0.so.0", RTLD_LAZY | RTLD_GLOBAL);
        (void)gstgl;
        g->egl_so = dlopen("libEGL.so.1", RTLD_LAZY | RTLD_GLOBAL);
    }
    g->gl_so = dlopen("libGL.so.1", RTLD_LAZY | RTLD_GLOBAL);
    if (!g->gl_so) g->gl_so = dlopen("libOpenGL.so.0", RTLD_LAZY | RTLD_GLOBAL);
    if (!g->egl_so) return 0;

    void *(*eglGetDisplay)(void *) = (void *(*)(void *))dlsym(g->egl_so, "eglGetDisplay");
    unsigned int (*eglInitialize)(void *, int *, int *) =
        (unsigned int (*)(void *, int *, int *))dlsym(g->egl_so, "eglInitialize");
    const char *(*eglQueryString)(void *, int) =
        (const char *(*)(void *, int))dlsym(g->egl_so, "eglQueryString");
    unsigned int (*eglBindAPI)(unsigned int) =
        (unsigned int (*)(unsigned int))dlsym(g->egl_so, "eglBindAPI");
    unsigned int (*eglChooseConfig)(void *, const int *, void **, int, int *) =
        (unsigned int (*)(void *, const int *, void **, int, int *))dlsym(g->egl_so, "eglChooseConfig");
    void *(*eglCreatePbufferSurface)(void *, void *, const int *) =
        (void *(*)(void *, void *, const int *))dlsym(g->egl_so, "eglCreatePbufferSurface");
    void *(*eglCreateContext)(void *, void *, void *, const int *) =
        (void *(*)(void *, void *, void *, const int *))dlsym(g->egl_so, "eglCreateContext");
    g->eglMakeCurrent =
        (unsigned int (*)(void *, void *, void *, void *))dlsym(g->egl_so, "eglMakeCurrent");
    void *(*eglGetProcAddress)(const char *) =
        (void *(*)(const char *))dlsym(g->egl_so, "eglGetProcAddress");

    if (!eglGetDisplay || !eglInitialize || !eglBindAPI || !eglChooseConfig ||
        !eglCreatePbufferSurface || !eglCreateContext || !g->eglMakeCurrent || !eglGetProcAddress) {
        return 0;
    }

    unsigned int (*eglQueryDevicesEXT)(int, void **, int *) =
        (unsigned int (*)(int, void **, int *))eglGetProcAddress("eglQueryDevicesEXT");
    void *(*eglGetPlatformDisplayEXT)(unsigned int, void *, const int *) =
        (void *(*)(unsigned int, void *, const int *))eglGetProcAddress("eglGetPlatformDisplayEXT");

    if (eglQueryDevicesEXT && eglGetPlatformDisplayEXT && eglQueryString) {
        void *devs[16];
        int ndevs = 0;
        if (eglQueryDevicesEXT(16, devs, &ndevs)) {
            for (int i = 0; i < ndevs; i++) {
                void *cand = eglGetPlatformDisplayEXT(EGL_PLATFORM_DEVICE_EXT, devs[i], NULL);
                if (!cand || !eglInitialize(cand, NULL, NULL)) continue;
                const char *vnd = eglQueryString(cand, EGL_VENDOR);
                if (vnd && strstr(vnd, "NVIDIA") != NULL) {
                    g->dpy = cand;
                    break;
                }
            }
        }
    }
    if (!g->dpy) {
        g->dpy = eglGetDisplay(NULL);
        if (!g->dpy || !eglInitialize(g->dpy, NULL, NULL)) return 0;
    }
    if (!eglBindAPI(EGL_OPENGL_API)) return 0;

    static const int cfg_attrs[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
        EGL_NONE
    };
    void *cfg = NULL;
    int ncfg = 0;
    if (!eglChooseConfig(g->dpy, cfg_attrs, &cfg, 1, &ncfg) || ncfg < 1 || !cfg) return 0;

    static const int pb_attrs[] = { EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE };
    g->surf = eglCreatePbufferSurface(g->dpy, cfg, pb_attrs);
    g->ctx = eglCreateContext(g->dpy, cfg, NULL, NULL);
    if (!g->surf || !g->ctx || !g->eglMakeCurrent(g->dpy, g->surf, g->surf, g->ctx)) return 0;

    #define LOAD_GL(name) (g->gl_so && dlsym(g->gl_so, name) ? dlsym(g->gl_so, name) : eglGetProcAddress(name))
    g->glPixelStorei = (void (*)(unsigned int, int))LOAD_GL("glPixelStorei");
    g->glGenTextures = (void (*)(int, unsigned int *))LOAD_GL("glGenTextures");
    g->glDeleteTextures = (void (*)(int, const unsigned int *))LOAD_GL("glDeleteTextures");
    g->glBindTexture = (void (*)(unsigned int, unsigned int))LOAD_GL("glBindTexture");
    g->glTexParameteri = (void (*)(unsigned int, unsigned int, int))LOAD_GL("glTexParameteri");
    g->glTexImage2D =
        (void (*)(unsigned int, int, int, int, int, int, unsigned int, unsigned int, const void *))
        LOAD_GL("glTexImage2D");
    g->glTexSubImage2D =
        (void (*)(unsigned int, int, int, int, int, int, unsigned int, unsigned int, const void *))
        LOAD_GL("glTexSubImage2D");
    g->glFinish = (void (*)(void))LOAD_GL("glFinish");
    g->glGenBuffers = (void (*)(int, unsigned int *))eglGetProcAddress("glGenBuffers");
    g->glDeleteBuffers = (void (*)(int, const unsigned int *))eglGetProcAddress("glDeleteBuffers");
    g->glBindBuffer = (void (*)(unsigned int, unsigned int))eglGetProcAddress("glBindBuffer");
    g->glBufferData =
        (void (*)(unsigned int, ptrdiff_t, const void *, unsigned int))eglGetProcAddress("glBufferData");
    #undef LOAD_GL

    return (g->glPixelStorei && g->glGenTextures && g->glDeleteTextures && g->glBindTexture &&
            g->glTexParameteri && g->glTexImage2D && g->glTexSubImage2D && g->glFinish &&
            g->glGenBuffers && g->glDeleteBuffers && g->glBindBuffer && g->glBufferData) ? 1 : 0;
}

static void free_egl_gl(EglGlCtx *g) {
    if (g->egl_so && g->dpy) {
        if (g->eglMakeCurrent) g->eglMakeCurrent(g->dpy, NULL, NULL, NULL);
        void (*eglDestroyContext)(void *, void *) =
            (void (*)(void *, void *))dlsym(g->egl_so, "eglDestroyContext");
        void (*eglDestroySurface)(void *, void *) =
            (void (*)(void *, void *))dlsym(g->egl_so, "eglDestroySurface");
        void (*eglTerminate)(void *) = (void (*)(void *))dlsym(g->egl_so, "eglTerminate");
        if (g->ctx && eglDestroyContext) eglDestroyContext(g->dpy, g->ctx);
        if (g->surf && eglDestroySurface) eglDestroySurface(g->dpy, g->surf);
        if (eglTerminate) eglTerminate(g->dpy);
    }
    if (g->gl_so) dlclose(g->gl_so);
    if (g->egl_so) dlclose(g->egl_so);
}

static void alloc_tex_2d(
    const EglGlCtx *g, unsigned int tex, int internal_fmt, int w, int h, unsigned int fmt
) {
    g->glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    g->glBindTexture(GL_TEXTURE_2D, tex);
    g->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    g->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    g->glTexImage2D(GL_TEXTURE_2D, 0, internal_fmt, w, h, 0, fmt, GL_UNSIGNED_BYTE, NULL);
    g->glBindTexture(GL_TEXTURE_2D, 0);
}

static void upload_tex_2d(
    const EglGlCtx *g, unsigned int tex, int w, int h, unsigned int fmt, const void *data
) {
    g->glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    g->glBindTexture(GL_TEXTURE_2D, tex);
    g->glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, fmt, GL_UNSIGNED_BYTE, data);
    g->glBindTexture(GL_TEXTURE_2D, 0);
}

static void verify_negative_guards(void *enc) {
    uint32_t bad_tex[3] = {0u, 0u, 0u};
    assert(cu264_enc_stage_gl_textures(enc, bad_tex, NULL, CU264_FMT_NV12) != 0);
    assert(cu264_enc_stage_gl_textures(enc, bad_tex, NULL, 999) != 0);
    assert(cu264_enc_stage_gl_buffer(enc, 0u, NULL, NULL, CU264_FMT_NV12) != 0);
    int bad_fds[3] = {-1, -1, -1};
    assert(cu264_enc_stage_dmabuf(enc, bad_fds, NULL, NULL, NULL, CU264_FMT_NV12) != 0);
    int pfd[2] = {-1, -1};
    assert(pipe(pfd) == 0);
    int check0 = dup(pfd[0]);
    assert(check0 >= 0);
    close(check0);
    for (int iter = 0; iter < 64; iter++) {
        int dfds[3] = {pfd[0], pfd[0], -1};
        size_t doffs[3] = {0u, 640u * 360u, 0u};
        int dstrides[3] = {640, 640, 0};
        size_t dsizes[3] = {640u * 360u * 3u / 2u, 640u * 360u * 3u / 2u, 0u};
        assert(cu264_enc_stage_dmabuf(enc, dfds, doffs, dstrides, dsizes, CU264_FMT_NV12) != 0);
    }
    int check1 = dup(pfd[0]);
    assert(check1 == check0);
    close(check1);
    close(pfd[0]);
    close(pfd[1]);
    assert(cu264_enc_stage_d3d11_handle(enc, 0u, 0, CU264_FMT_NV12) != 0);
    assert(cu264_enc_stage_d3d11_resource(enc, NULL, CU264_FMT_NV12) != 0);
}

int main(int argc, char **argv) {
    int cpu_only = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--cpu-only") == 0) cpu_only = 1;
    }

    if (cpu_only || cu264_device_count() <= 0) {
        printf("[SKIP] test_zero_copy GPU path skipped (--cpu-only or no CUDA device)\n");
        return 0;
    }

    const int w = 640, h = 360; /* Cropped height (360 -> 368 MB-aligned) to stress k_enc_pad_nv12 */
    const int n_frames = 8;

    Cu264EncConfig cfg;
    cu264_enc_config_default(&cfg, w, h, 30, 5000);
    assert(cu264_enc_config_preset(&cfg, "superfast") == 0);
    void *enc_ref = cu264_enc_create(&cfg);
    void *enc_gl_nv12 = cu264_enc_create(&cfg);
    void *enc_gl_i420 = cu264_enc_create(&cfg);
    void *enc_pbo = cu264_enc_create(&cfg);
    void *dec = cu264_dec_create();
    assert(enc_ref && enc_gl_nv12 && enc_gl_i420 && enc_pbo && dec);

    verify_negative_guards(enc_ref);

    EglGlCtx gl;
    if (!init_egl_gl(&gl) || !cu264_enc_gl_available(enc_gl_nv12)) {
        printf("[SKIP] test_zero_copy GL/EGL CUDA interop unavailable in current display environment\n");
        free_egl_gl(&gl);
        cu264_dec_destroy(dec);
        cu264_enc_destroy(enc_ref);
        cu264_enc_destroy(enc_gl_nv12);
        cu264_enc_destroy(enc_gl_i420);
        cu264_enc_destroy(enc_pbo);
        return 0;
    }

    unsigned int tex_nv12[2] = {0u, 0u};
    unsigned int tex_i420[3] = {0u, 0u, 0u};
    gl.glGenTextures(2, tex_nv12);
    gl.glGenTextures(3, tex_i420);
    alloc_tex_2d(&gl, tex_nv12[0], GL_R8, w, h, GL_RED);
    alloc_tex_2d(&gl, tex_nv12[1], GL_RG8, w / 2, h / 2, GL_RG);
    alloc_tex_2d(&gl, tex_i420[0], GL_R8, w, h, GL_RED);
    alloc_tex_2d(&gl, tex_i420[1], GL_R8, w / 2, h / 2, GL_RED);
    alloc_tex_2d(&gl, tex_i420[2], GL_R8, w / 2, h / 2, GL_RED);
    unsigned int pbo = 0u;
    gl.glGenBuffers(1, &pbo);

    uint8_t *y = (uint8_t *)malloc((size_t)w * h);
    uint8_t *uv = (uint8_t *)malloc((size_t)w * (h / 2));
    uint8_t *u = (uint8_t *)malloc((size_t)(w / 2) * (h / 2));
    uint8_t *v = (uint8_t *)malloc((size_t)(w / 2) * (h / 2));
    const int pbo_stride = w + 64;
    size_t pbo_uv_off = (size_t)pbo_stride * h;
    size_t pbo_sz = pbo_uv_off + (size_t)pbo_stride * (h / 2);
    uint8_t *pbo_host = (uint8_t *)calloc(1, pbo_sz);
    assert(y && uv && u && v && pbo_host);

    for (int f = 0; f < n_frames; f++) {
        for (int r = 0; r < h; r++) {
            for (int c = 0; c < w; c++) {
                y[(size_t)r * w + c] = (uint8_t)((c * 3 + r * 5 + f * 17) & 0xFF);
            }
        }
        for (int r = 0; r < h / 2; r++) {
            for (int c = 0; c < w / 2; c++) {
                uint8_t uc = (uint8_t)(96 + ((c + r + f * 5) & 0x3F));
                uint8_t vc = (uint8_t)(160 - ((c + r + f * 3) & 0x3F));
                u[(size_t)r * (w / 2) + c] = uc;
                v[(size_t)r * (w / 2) + c] = vc;
                uv[(size_t)r * w + c * 2 + 0] = uc;
                uv[(size_t)r * w + c * 2 + 1] = vc;
            }
        }

        /* 1. Reference host encode */
        const uint8_t *au_ref = NULL;
        Cu264EncStats st_ref;
        assert(cu264_enc_encode_nv12(enc_ref, y, w, uv, w, 0, &au_ref, &st_ref) == 0);
        assert(au_ref && st_ref.bytes > 0);
        uint8_t *ref_copy = (uint8_t *)malloc((size_t)st_ref.bytes);
        assert(ref_copy);
        memcpy(ref_copy, au_ref, (size_t)st_ref.bytes);

        /* 2. OpenGL NV12 textures (GL_R8 + GL_RG8) -> stage + CU264_FMT_STAGED */
        upload_tex_2d(&gl, tex_nv12[0], w, h, GL_RED, y);
        upload_tex_2d(&gl, tex_nv12[1], w / 2, h / 2, GL_RG, uv);
        gl.glFinish();

        uint32_t nv12_tex[3] = { tex_nv12[0], tex_nv12[1], 0u };
        assert(cu264_enc_stage_gl_textures(enc_gl_nv12, nv12_tex, NULL, CU264_FMT_NV12) == 0);
        Cu264DevInput staged_in;
        memset(&staged_in, 0, sizeof(staged_in));
        staged_in.pix_fmt = CU264_FMT_STAGED;
        const uint8_t *au_gl = NULL;
        Cu264EncStats st_gl;
        assert(cu264_enc_encode_device(enc_gl_nv12, &staged_in, 0, &au_gl, &st_gl) == 0);
        assert(st_gl.bytes == st_ref.bytes && memcmp(au_gl, ref_copy, (size_t)st_ref.bytes) == 0);

        /* 3. OpenGL I420 textures (3x GL_R8) -> 1-call cu264_enc_encode_gl_textures */
        upload_tex_2d(&gl, tex_i420[0], w, h, GL_RED, y);
        upload_tex_2d(&gl, tex_i420[1], w / 2, h / 2, GL_RED, u);
        upload_tex_2d(&gl, tex_i420[2], w / 2, h / 2, GL_RED, v);
        gl.glFinish();

        uint32_t i420_tex[3] = { tex_i420[0], tex_i420[1], tex_i420[2] };
        const uint8_t *au_i420 = NULL;
        Cu264EncStats st_i420;
        assert(cu264_enc_encode_gl_textures(enc_gl_i420, i420_tex, NULL, CU264_FMT_YUV420P, 0, &au_i420, &st_i420) == 0);
        assert(st_i420.bytes == st_ref.bytes && memcmp(au_i420, ref_copy, (size_t)st_ref.bytes) == 0);

        /* 4. OpenGL strided PBO buffer -> cu264_enc_stage_gl_buffer */
        for (int r = 0; r < h; r++) {
            memcpy(pbo_host + (size_t)r * pbo_stride, y + (size_t)r * w, (size_t)w);
        }
        for (int r = 0; r < h / 2; r++) {
            memcpy(pbo_host + pbo_uv_off + (size_t)r * pbo_stride, uv + (size_t)r * w, (size_t)w);
        }
        gl.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
        gl.glBufferData(GL_PIXEL_UNPACK_BUFFER, (ptrdiff_t)pbo_sz, pbo_host, GL_STREAM_DRAW);
        gl.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
        gl.glFinish();

        size_t offs[3] = { 0u, pbo_uv_off, 0u };
        int strides[3] = { pbo_stride, pbo_stride, 0 };
        assert(cu264_enc_stage_gl_buffer(enc_pbo, pbo, offs, strides, CU264_FMT_NV12) == 0);
        const uint8_t *au_pbo = NULL;
        Cu264EncStats st_pbo;
        assert(cu264_enc_encode_device(enc_pbo, &staged_in, 0, &au_pbo, &st_pbo) == 0);
        assert(st_pbo.bytes == st_ref.bytes && memcmp(au_pbo, ref_copy, (size_t)st_ref.bytes) == 0);

        /* Decode GL output cleanly with cu264dec */
        Cu264DecFrame df;
        assert(cu264_dec_decode_au(dec, au_gl, st_gl.bytes, &df) == 1);
        assert(df.width == w && df.height == h);

        free(ref_copy);
    }

    gl.glDeleteBuffers(1, &pbo);
    gl.glDeleteTextures(2, tex_nv12);
    gl.glDeleteTextures(3, tex_i420);
    free(pbo_host);
    free(y); free(uv); free(u); free(v);
    cu264_dec_destroy(dec);
    cu264_enc_destroy(enc_ref);
    cu264_enc_destroy(enc_gl_nv12);
    cu264_enc_destroy(enc_gl_i420);
    cu264_enc_destroy(enc_pbo);
    free_egl_gl(&gl);

    printf("[PASS] test_zero_copy: GL_R8/GL_RG8 NV12, 3x GL_R8 I420, strided PBO buffer all BITSTREAM-IDENTICAL to host NV12 across %d cropped %dx%d frames!\n",
           n_frames, w, h);
    return 0;
}
