/*
 * cu264 — Standalone CUDA H.264 Constrained Baseline Encoder & Decoder
 *
 * Uses the NVIDIA CUDA Driver API (`libcuda.so.1` via dlopen on Linux/WSL2, or
 * `nvcuda.dll` via LoadLibrary on Windows) and embedded PTX (`compute_50`) so GPUs
 * without hardware NVENC/NVDEC silicon (e.g. GeForce 940MX, MX150, GT 1030) can
 * encode and decode compliant H.264 streams with zero CUDA Toolkit dependencies.
 *
 * Copyright (C) 2026 cabra-lat
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#ifndef CU264_H
#define CU264_H

#include <stddef.h>
#include <stdint.h>

#ifndef CU264_VERSION
#define CU264_VERSION "0.3.0"
#endif

#ifndef CU264_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(CU264_BUILD_SHARED)
#      define CU264_API __declspec(dllexport)
#    elif defined(CU264_DLL)
#      define CU264_API __declspec(dllimport)
#    else
#      define CU264_API
#    endif
#  elif defined(__GNUC__) && __GNUC__ >= 4
#    define CU264_API __attribute__((visibility("default")))
#  else
#    define CU264_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/** Return number of visible CUDA GPUs (0 if CUDA Driver unavailable). */
CU264_API int cu264_device_count(void);

/**
 * Probe CUDA availability on the specified GPU (device_id < 0 resolves CU264_DEVICE or 0)
 * and verify that all cu264 PTX kernels load cleanly.
 * Returns 1 if ready, 0 otherwise. Optionally writes the GPU name into `device_name`.
 */
CU264_API int cu264_probe_device(int device_id, char *device_name, int max_len);

/** Convenience wrapper equivalent to `cu264_probe_device(-1, device_name, max_len)`. */
CU264_API int cu264_probe(char *device_name, int max_len);

/* ─────────────────────────────── Encoder API ─────────────────────────────── */

typedef enum {
    CU264_PRESET_MEDIUM    = 0, /* Balanced default (60+ FPS @ 720p, full QPel + 16x8/8x16 + Deblock + P-Intra) */
    CU264_PRESET_ULTRAFAST = 1, /* Maximum throughput (60+ FPS up to 1080p; fast diamond ME, integer only) */
    CU264_PRESET_SUPERFAST = 2, /* Very fast (2:1 subsampled ME, 5x5 fine, deblock ON, integer only) */
    CU264_PRESET_VERYFAST  = 3, /* Fast (2:1 coarse + 7x7 fine + half-pel, deblock + P-Intra) */
    CU264_PRESET_FASTER    = 4, /* Faster (2:1 coarse + 7x7 + half-pel + 4-pt QPel + splits + deblock + P-Intra) */
    CU264_PRESET_FAST      = 5, /* High-quality fast (full coarse/fine + 4-pt QPel + splits + deblock + P-Intra) */
    CU264_PRESET_SLOW      = 6  /* Maximum Constrained Baseline RDO quality */
} Cu264Preset;

typedef enum {
    CU264_PROFILE_BASELINE = 0, /* H.264 Constrained Baseline (profile_idc=66, CAVLC) */
    CU264_PROFILE_MAIN     = 1, /* H.264 Main Profile (profile_idc=77, CABAC) */
    CU264_PROFILE_HIGH     = 2  /* H.264 Constrained High Profile (profile_idc=100, 8x8 + CABAC, B=0) */
} Cu264Profile;

typedef struct {
    int width;
    int height;
    int fps;            /* default: 30 */
    int bitrate_kbps;   /* default: 4500 */
    int gop_size;       /* default: fps */
    int enable_deblock; /* 1 = ITU-T in-loop deblocking ON (default), 0 = OFF */
    int enable_halfpel; /* 1 = 6-tap Wiener half-pel ME + quarter-pel MC ON (default), 0 = integer only */
    int enable_p_intra; /* 1 = Intra I_16x16 MB fallback inside P-frames ON (default), 0 = OFF */
    int preset;         /* Cu264Preset (default: CU264_PRESET_MEDIUM = 0) */
    int profile;        /* Cu264Profile (default: CU264_PROFILE_BASELINE = 0) */
    int device_id;      /* CUDA device index (-1 = CU264_DEVICE env or GPU 0) */
} Cu264EncConfig;

typedef struct {
    double gpu_ms;
    double pack_ms;
    int    qp;
    double skip_pct;
    int    intra_mbs;
    int    is_idr;
    int    bytes;
} Cu264EncStats;

/** Return a default-initialized encoder configuration for (width x height @ fps). */
CU264_API void cu264_enc_config_default(Cu264EncConfig *cfg, int width, int height, int fps, int bitrate_kbps);

/**
 * Apply an x264-style speed/quality preset ("ultrafast", "superfast", "veryfast",
 * "faster", "fast", "medium", "slow") to an initialized Cu264EncConfig.
 * Returns 0 on success, -1 if preset_name is unknown.
 */
CU264_API int cu264_enc_config_preset(Cu264EncConfig *cfg, const char *preset_name);

/**
 * Validate/apply an H.264 profile ("baseline", "constrained_baseline", "main", "high",
 * "constrained_high"). Returns 0 on success, -1 if unsupported.
 */
CU264_API int cu264_enc_config_profile(Cu264EncConfig *cfg, const char *profile_name);

/** Create an encoder context. Returns NULL on failure. */
CU264_API void *cu264_enc_create(const Cu264EncConfig *cfg);

/** Update target CBR bitrate dynamically (kbps). */
CU264_API void cu264_enc_set_bitrate(void *enc, int bitrate_kbps);

/** Force the next encoded frame to be an IDR keyframe with SPS+PPS. */
CU264_API void cu264_enc_force_idr(void *enc);

/**
 * Encode one NV12 frame into H.264 Annex-B byte-stream.
 * `*out_buf` remains valid until the next `cu264_enc_encode_nv12` or `cu264_enc_destroy` call.
 * Returns 0 on success, non-zero on error.
 */
CU264_API int cu264_enc_encode_nv12(
    void *enc,
    const uint8_t *y_plane, int y_stride,
    const uint8_t *uv_plane, int uv_stride,
    int force_idr,
    const uint8_t **out_buf,
    Cu264EncStats *out_stats
);

/**
 * Encode one planar YUV420p (I420) frame into H.264 Annex-B byte-stream.
 * `*out_buf` remains valid until the next encode or `cu264_enc_destroy` call.
 * Returns 0 on success, non-zero on error.
 */
CU264_API int cu264_enc_encode_yuv420p(
    void *enc,
    const uint8_t *y_plane, int y_stride,
    const uint8_t *u_plane, int u_stride,
    const uint8_t *v_plane, int v_stride,
    int force_idr,
    const uint8_t **out_buf,
    Cu264EncStats *out_stats
);

typedef enum {
    CU264_FMT_NV12    = 0, /* planes[0]=Y (strides[0]), planes[1]=UV (strides[1]) */
    CU264_FMT_YUV420P = 1, /* planes[0]=Y, planes[1]=U, planes[2]=V */
    CU264_FMT_BGRA    = 2, /* planes[0]=32-bit B,G,R,A pixels (BT.601 studio conversion on GPU) */
    CU264_FMT_RGBA    = 3, /* planes[0]=32-bit R,G,B,A pixels (BT.601 studio conversion on GPU) */
    CU264_FMT_STAGED  = 4  /* Frame already staged into encoder VRAM via cu264_enc_stage_*() */
} Cu264DevPixFmt;

typedef enum {
    CU264_GL_TARGET_2D        = 0x0DE1, /* GL_TEXTURE_2D */
    CU264_GL_TARGET_RECTANGLE = 0x84F5  /* GL_TEXTURE_RECTANGLE */
} Cu264GlTarget;

typedef struct {
    uint64_t planes[3];   /* CUDA CUdeviceptr values */
    int      strides[3];  /* Row pitch in bytes for each active plane */
    int      pix_fmt;     /* Cu264DevPixFmt */
    void    *cuda_stream; /* Optional caller CUstream to sync via event before reading (NULL = ready) */
} Cu264DevInput;

/**
 * Zero-copy encode directly from CUDA device memory (no host staging or PCIe upload).
 * Tight, uncropped NV12 inputs are read directly in-place; strided/cropped NV12, YUV420p,
 * BGRA, or RGBA inputs are padded/converted in VRAM on-GPU before encoding.
 * Pass pix_fmt=CU264_FMT_STAGED after staging a frame via cu264_enc_stage_*().
 */
CU264_API int cu264_enc_encode_device(
    void *enc,
    const Cu264DevInput *input,
    int force_idr,
    const uint8_t **out_buf,
    Cu264EncStats *out_stats
);

/**
 * Check on the caller's OpenGL thread (with an active GL context) whether CUDA/GL
 * zero-copy interop matches the encoder's GPU device. Returns 1 if compatible, 0 otherwise.
 */
CU264_API int cu264_enc_gl_available(void *enc);

/**
 * Copy/convert OpenGL textures directly on-GPU into encoder staging VRAM (must be called
 * on the OpenGL context thread while textures are bound/valid; afterwards release any GL locks
 * and call cu264_enc_encode_device with pix_fmt=CU264_FMT_STAGED).
 * targets may be NULL to default all planes to CU264_GL_TARGET_2D.
 */
CU264_API int cu264_enc_stage_gl_textures(
    void *enc,
    const uint32_t tex_ids[3],
    const int targets[3],
    int pix_fmt
);

/**
 * Convenience single-call OpenGL texture encode (must be called on the OpenGL context thread).
 */
CU264_API int cu264_enc_encode_gl_textures(
    void *enc,
    const uint32_t tex_ids[3],
    const int targets[3],
    int pix_fmt,
    int force_idr,
    const uint8_t **out_buf,
    Cu264EncStats *out_stats
);

/**
 * Copy/convert a linear OpenGL PBO/buffer object on-GPU into encoder staging VRAM
 * (must be called on the OpenGL context thread). Follow with CU264_FMT_STAGED encode.
 */
CU264_API int cu264_enc_stage_gl_buffer(
    void *enc,
    uint32_t buffer_id,
    const size_t plane_offsets[3],
    const int plane_strides[3],
    int pix_fmt
);

/**
 * Zero-copy stage from Linux DMA-BUF file descriptor(s) into encoder VRAM via CUDA
 * external memory import (does not close caller fds). Returns -1 if unsupported so
 * callers can transparently fall back to host mmap/staging.
 */
CU264_API int cu264_enc_stage_dmabuf(
    void *enc,
    const int fds[3],
    const size_t plane_offsets[3],
    const int plane_strides[3],
    const size_t plane_sizes[3],
    int pix_fmt
);

/**
 * Query the 8-byte DXGI adapter LUID and node mask of the encoder's CUDA device (Windows;
 * returns 0 on success, -1 if unavailable).
 */
CU264_API int cu264_enc_device_luid(void *enc, uint8_t luid_out[8], uint32_t *node_mask_out);

/**
 * Zero-copy stage from an ID3D11Texture2D* (DXGI_FORMAT_NV12) on Windows while holding any
 * IDXGIKeyedMutex lock, copying into encoder VRAM before returning.
 */
CU264_API int cu264_enc_stage_d3d11_resource(
    void *enc,
    void *d3d11_resource,
    int pix_fmt
);

/**
 * Zero-copy stage from a Windows DXGI shared KMT/NT texture handle (NV12) into encoder VRAM
 * (Windows D3D11 interop; returns -1 on unsupported platforms/drivers).
 */
CU264_API int cu264_enc_stage_d3d11_handle(
    void *enc,
    uint64_t handle_val,
    int is_nt_handle,
    int pix_fmt
);

/** Destroy an encoder context and release CUDA device/host memory. */
CU264_API void cu264_enc_destroy(void *enc);

/* ─────────────────────────────── Decoder API ─────────────────────────────── */

typedef struct {
    const uint8_t *y;    /* Cropped luma plane (width x height, stride = y_stride) */
    const uint8_t *u;    /* Cropped Cb plane (width/2 x height/2, stride = uv_stride) */
    const uint8_t *v;    /* Cropped Cr plane (width/2 x height/2, stride = uv_stride) */
    const uint8_t *nv12; /* Optional contiguous NV12 buffer (width*height + width*height/2, tight pitch = width) */
    int width;
    int height;
    int y_stride;
    int uv_stride;
    int frame_num;
    int is_idr;
    double parse_ms;
    double gpu_ms;
} Cu264DecFrame;

typedef struct {
    uint64_t y;           /* CUDA device pointer (CUdeviceptr) to cropped Y (stride = y_stride) */
    uint64_t u;           /* CUDA device pointer to cropped Cb (stride = uv_stride) */
    uint64_t v;           /* CUDA device pointer to cropped Cr (stride = uv_stride) */
    uint64_t nv12;        /* CUDA device pointer to tight cropped NV12 (stride = nv12_stride == width) */
    int width;
    int height;
    int y_stride;
    int uv_stride;
    int nv12_stride;
    int frame_num;
    int is_idr;
    double parse_ms;
    double gpu_ms;
} Cu264DecDevFrame;

/** Create a CUDA H.264 decoder context (I/P/B slices; Baseline, Main, High up to 8x8) on a GPU (-1 = auto). */
CU264_API void *cu264_dec_create_device(int device_id);

/** Create a CUDA H.264 decoder context. Returns NULL on failure. */
CU264_API void *cu264_dec_create(void);

/**
 * Decode one Annex-B Access Unit (may contain SPS, PPS, SEI, and one IDR, P, or B slice).
 * Returns:
 *   1 if a reconstructed picture was produced in display order into `*out_frame`,
 *   0 if the input contained only parameter sets / non-VCL NALs or is buffering for B-frame reordering,
 *  <0 on parse/CUDA error.
 * Plane pointers in `*out_frame` stay valid until the next decode, flush, or `cu264_dec_destroy`.
 */
CU264_API int cu264_dec_decode_au(
    void *dec,
    const uint8_t *annexb,
    int size,
    Cu264DecFrame *out_frame
);

/**
 * Zero-copy decode keeping reconstructed Y/U/V and tight NV12 strictly on GPU (zero D2H copies).
 * Returned CUdeviceptr values remain valid until the next decode, flush, or `cu264_dec_destroy` call.
 */
CU264_API int cu264_dec_decode_au_device(
    void *dec,
    const uint8_t *annexb,
    int size,
    Cu264DecDevFrame *out_frame
);

/**
 * Flush one delayed/reordered picture from the decoder DPB in display order into host memory.
 * Call repeatedly at end-of-stream until it returns 0. Returns 1 on frame, 0 when empty, <0 on error.
 */
CU264_API int cu264_dec_flush(
    void *dec,
    Cu264DecFrame *out_frame
);

/**
 * Flush one delayed/reordered picture from the decoder DPB in display order keeping planes on GPU.
 * Call repeatedly at end-of-stream until it returns 0. Returns 1 on frame, 0 when empty, <0 on error.
 */
CU264_API int cu264_dec_flush_device(
    void *dec,
    Cu264DecDevFrame *out_frame
);

/** Destroy a decoder context and free DPB / device allocations. */
CU264_API void cu264_dec_destroy(void *dec);

#ifdef __cplusplus
}
#endif

#endif /* CU264_H */
