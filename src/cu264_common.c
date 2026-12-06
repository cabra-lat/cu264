/*
 * Shared CUDA Driver API loader & hardware probe for cu264.
 * Copyright (C) 2026 cabra-lat
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  define _GNU_SOURCE
#  include <dlfcn.h>
#  include <time.h>
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cu264.h"
#include "cu264_cuda.h"
#include "cu264_ptx.h"

Cu264CudaApi g_cu264_cu = {0};

const char *cu264_get_ptx(void) {
    return CU264_PTX;
}

double cu264_mono_ms(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, now;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

static void *cu264_cuda_open(void) {
#ifdef _WIN32
#  ifndef LOAD_LIBRARY_SEARCH_SYSTEM32
#  define CU264_LOAD_SYSTEM32 0x00000800u
#  else
#  define CU264_LOAD_SYSTEM32 LOAD_LIBRARY_SEARCH_SYSTEM32
#  endif
    HMODULE mod = LoadLibraryExA("nvcuda.dll", NULL, CU264_LOAD_SYSTEM32);
    if (!mod) mod = LoadLibraryA("nvcuda.dll");
    return (void *)mod;
#else
    const char *cands[] = {
        "libcuda.so.1",
        "/run/opengl-driver/lib/libcuda.so.1",
        "/usr/lib/wsl/lib/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
        NULL
    };
    for (int i = 0; cands[i]; i++) {
        void *so = dlopen(cands[i], RTLD_NOW | RTLD_LOCAL);
        if (so) return so;
    }
    return NULL;
#endif
}

static uintptr_t cu264_cuda_sym(void *so, const char *name) {
#ifdef _WIN32
    return (uintptr_t)GetProcAddress((HMODULE)so, name);
#else
    return (uintptr_t)dlsym(so, name);
#endif
}

static void cu264_cuda_close(void *so) {
    if (!so) return;
#ifdef _WIN32
    FreeLibrary((HMODULE)so);
#else
    dlclose(so);
#endif
}

int cu264_load_cuda(void) {
    if (g_cu264_cu.ready) return 1;
    void *so = cu264_cuda_open();
    if (!so) return 0;

    #define LOAD_SYM(field, sym, pfn_type) do { \
        g_cu264_cu.field = (pfn_type)cu264_cuda_sym(so, #sym); \
        if (!g_cu264_cu.field) { cu264_cuda_close(so); memset(&g_cu264_cu, 0, sizeof(g_cu264_cu)); return 0; } \
    } while (0)

    LOAD_SYM(cuInit, cuInit, pfn_cuInit);
    LOAD_SYM(cuDeviceGetCount, cuDeviceGetCount, pfn_cuDeviceGetCount);
    LOAD_SYM(cuDeviceGet, cuDeviceGet, pfn_cuDeviceGet);
    LOAD_SYM(cuDeviceGetName, cuDeviceGetName, pfn_cuDeviceGetName);
    LOAD_SYM(cuCtxCreate_v2, cuCtxCreate_v2, pfn_cuCtxCreate);
    LOAD_SYM(cuCtxDestroy_v2, cuCtxDestroy_v2, pfn_cuCtxDestroy);
    LOAD_SYM(cuCtxSetCurrent, cuCtxSetCurrent, pfn_cuCtxSetCurrent);
    LOAD_SYM(cuModuleLoadData, cuModuleLoadData, pfn_cuModuleLoadData);
    LOAD_SYM(cuModuleUnload, cuModuleUnload, pfn_cuModuleUnload);
    LOAD_SYM(cuModuleGetFunction, cuModuleGetFunction, pfn_cuModuleGetFunction);
    LOAD_SYM(cuStreamCreate, cuStreamCreate, pfn_cuStreamCreate);
    LOAD_SYM(cuStreamDestroy_v2, cuStreamDestroy_v2, pfn_cuStreamDestroy);
    LOAD_SYM(cuStreamSynchronize, cuStreamSynchronize, pfn_cuStreamSynchronize);
    LOAD_SYM(cuMemAlloc_v2, cuMemAlloc_v2, pfn_cuMemAlloc);
    LOAD_SYM(cuMemFree_v2, cuMemFree_v2, pfn_cuMemFree);
    LOAD_SYM(cuMemAllocHost_v2, cuMemAllocHost_v2, pfn_cuMemAllocHost);
    LOAD_SYM(cuMemFreeHost, cuMemFreeHost, pfn_cuMemFreeHost);
    LOAD_SYM(cuMemcpyHtoDAsync_v2, cuMemcpyHtoDAsync_v2, pfn_cuMemcpyHtoDAsync);
    LOAD_SYM(cuMemcpyDtoHAsync_v2, cuMemcpyDtoHAsync_v2, pfn_cuMemcpyDtoHAsync);
    LOAD_SYM(cuMemcpyDtoDAsync_v2, cuMemcpyDtoDAsync_v2, pfn_cuMemcpyDtoDAsync);
    LOAD_SYM(cuMemsetD8Async, cuMemsetD8Async, pfn_cuMemsetD8Async);
    LOAD_SYM(cuMemsetD32Async, cuMemsetD32Async, pfn_cuMemsetD32Async);
    LOAD_SYM(cuLaunchKernel, cuLaunchKernel, pfn_cuLaunchKernel);
    #undef LOAD_SYM

    g_cu264_cu.cuStreamBeginCapture_v2 = (pfn_cuStreamBeginCapture)cu264_cuda_sym(so, "cuStreamBeginCapture_v2");
    g_cu264_cu.cuStreamEndCapture = (pfn_cuStreamEndCapture)cu264_cuda_sym(so, "cuStreamEndCapture");
    g_cu264_cu.cuGraphInstantiate_v2 = (pfn_cuGraphInstantiate)cu264_cuda_sym(so, "cuGraphInstantiate_v2");
    if (!g_cu264_cu.cuGraphInstantiate_v2) {
        g_cu264_cu.cuGraphInstantiate_v2 = (pfn_cuGraphInstantiate)cu264_cuda_sym(so, "cuGraphInstantiate");
    }
    g_cu264_cu.cuGraphLaunch = (pfn_cuGraphLaunch)cu264_cuda_sym(so, "cuGraphLaunch");
    g_cu264_cu.cuGraphDestroy = (pfn_cuGraphDestroy)cu264_cuda_sym(so, "cuGraphDestroy");
    g_cu264_cu.cuGraphExecDestroy = (pfn_cuGraphExecDestroy)cu264_cuda_sym(so, "cuGraphExecDestroy");
    g_cu264_cu.has_graphs = (
        g_cu264_cu.cuStreamBeginCapture_v2 &&
        g_cu264_cu.cuStreamEndCapture &&
        g_cu264_cu.cuGraphInstantiate_v2 &&
        g_cu264_cu.cuGraphLaunch &&
        g_cu264_cu.cuGraphDestroy &&
        g_cu264_cu.cuGraphExecDestroy
    ) ? 1 : 0;

    g_cu264_cu.cuEventCreate = (pfn_cuEventCreate)cu264_cuda_sym(so, "cuEventCreate");
    g_cu264_cu.cuEventDestroy_v2 = (pfn_cuEventDestroy)cu264_cuda_sym(so, "cuEventDestroy_v2");
    if (!g_cu264_cu.cuEventDestroy_v2) {
        g_cu264_cu.cuEventDestroy_v2 = (pfn_cuEventDestroy)cu264_cuda_sym(so, "cuEventDestroy");
    }
    g_cu264_cu.cuEventRecord = (pfn_cuEventRecord)cu264_cuda_sym(so, "cuEventRecord");
    g_cu264_cu.cuEventSynchronize = (pfn_cuEventSynchronize)cu264_cuda_sym(so, "cuEventSynchronize");
    g_cu264_cu.cuStreamWaitEvent = (pfn_cuStreamWaitEvent)cu264_cuda_sym(so, "cuStreamWaitEvent");
    g_cu264_cu.has_events = (
        g_cu264_cu.cuEventCreate &&
        g_cu264_cu.cuEventDestroy_v2 &&
        g_cu264_cu.cuEventRecord &&
        g_cu264_cu.cuEventSynchronize
    ) ? 1 : 0;

    g_cu264_cu.cuDevicePrimaryCtxRetain = (pfn_cuDevicePrimaryCtxRetain)cu264_cuda_sym(so, "cuDevicePrimaryCtxRetain");
    g_cu264_cu.cuDevicePrimaryCtxRelease_v2 = (pfn_cuDevicePrimaryCtxRelease)cu264_cuda_sym(so, "cuDevicePrimaryCtxRelease_v2");
    if (!g_cu264_cu.cuDevicePrimaryCtxRelease_v2) {
        g_cu264_cu.cuDevicePrimaryCtxRelease_v2 = (pfn_cuDevicePrimaryCtxRelease)cu264_cuda_sym(so, "cuDevicePrimaryCtxRelease");
    }
    g_cu264_cu.cuDevicePrimaryCtxSetFlags_v2 = (pfn_cuDevicePrimaryCtxSetFlags)cu264_cuda_sym(so, "cuDevicePrimaryCtxSetFlags_v2");
    if (!g_cu264_cu.cuDevicePrimaryCtxSetFlags_v2) {
        g_cu264_cu.cuDevicePrimaryCtxSetFlags_v2 = (pfn_cuDevicePrimaryCtxSetFlags)cu264_cuda_sym(so, "cuDevicePrimaryCtxSetFlags");
    }
    g_cu264_cu.has_primary_ctx = (g_cu264_cu.cuDevicePrimaryCtxRetain && g_cu264_cu.cuDevicePrimaryCtxRelease_v2) ? 1 : 0;

    g_cu264_cu.cuDeviceGetAttribute = (pfn_cuDeviceGetAttribute)cu264_cuda_sym(so, "cuDeviceGetAttribute");
    g_cu264_cu.cuOccupancyMaxActiveBlocksPerMultiprocessor =
        (pfn_cuOccupancyMaxActiveBlocksPerMultiprocessor)cu264_cuda_sym(
            so, "cuOccupancyMaxActiveBlocksPerMultiprocessor");

    g_cu264_cu.cuCtxPushCurrent_v2 = (pfn_cuCtxPushCurrent)cu264_cuda_sym(so, "cuCtxPushCurrent_v2");
    if (!g_cu264_cu.cuCtxPushCurrent_v2) {
        g_cu264_cu.cuCtxPushCurrent_v2 = (pfn_cuCtxPushCurrent)cu264_cuda_sym(so, "cuCtxPushCurrent");
    }
    g_cu264_cu.cuCtxPopCurrent_v2 = (pfn_cuCtxPopCurrent)cu264_cuda_sym(so, "cuCtxPopCurrent_v2");
    if (!g_cu264_cu.cuCtxPopCurrent_v2) {
        g_cu264_cu.cuCtxPopCurrent_v2 = (pfn_cuCtxPopCurrent)cu264_cuda_sym(so, "cuCtxPopCurrent");
    }
    g_cu264_cu.cuGLGetDevices_v2 = (pfn_cuGLGetDevices)cu264_cuda_sym(so, "cuGLGetDevices_v2");
    if (!g_cu264_cu.cuGLGetDevices_v2) {
        g_cu264_cu.cuGLGetDevices_v2 = (pfn_cuGLGetDevices)cu264_cuda_sym(so, "cuGLGetDevices");
    }
    g_cu264_cu.cuGraphicsGLRegisterImage =
        (pfn_cuGraphicsGLRegisterImage)cu264_cuda_sym(so, "cuGraphicsGLRegisterImage");
    g_cu264_cu.cuGraphicsGLRegisterBuffer =
        (pfn_cuGraphicsGLRegisterBuffer)cu264_cuda_sym(so, "cuGraphicsGLRegisterBuffer");
    g_cu264_cu.cuGraphicsUnregisterResource =
        (pfn_cuGraphicsUnregisterResource)cu264_cuda_sym(so, "cuGraphicsUnregisterResource");
    g_cu264_cu.cuGraphicsMapResources =
        (pfn_cuGraphicsMapResources)cu264_cuda_sym(so, "cuGraphicsMapResources");
    g_cu264_cu.cuGraphicsUnmapResources =
        (pfn_cuGraphicsUnmapResources)cu264_cuda_sym(so, "cuGraphicsUnmapResources");
    g_cu264_cu.cuGraphicsSubResourceGetMappedArray =
        (pfn_cuGraphicsSubResourceGetMappedArray)cu264_cuda_sym(so, "cuGraphicsSubResourceGetMappedArray");
    g_cu264_cu.cuGraphicsResourceGetMappedPointer_v2 =
        (pfn_cuGraphicsResourceGetMappedPointer)cu264_cuda_sym(so, "cuGraphicsResourceGetMappedPointer_v2");
    g_cu264_cu.cuMemcpy2DAsync_v2 =
        (pfn_cuMemcpy2DAsync)cu264_cuda_sym(so, "cuMemcpy2DAsync_v2");
    g_cu264_cu.has_gl_interop = (
        g_cu264_cu.cuGraphicsGLRegisterImage &&
        g_cu264_cu.cuGraphicsGLRegisterBuffer &&
        g_cu264_cu.cuGraphicsUnregisterResource &&
        g_cu264_cu.cuGraphicsMapResources &&
        g_cu264_cu.cuGraphicsUnmapResources &&
        g_cu264_cu.cuGraphicsSubResourceGetMappedArray &&
        g_cu264_cu.cuGraphicsResourceGetMappedPointer_v2 &&
        g_cu264_cu.cuMemcpy2DAsync_v2
    ) ? 1 : 0;

    g_cu264_cu.cuImportExternalMemory =
        (pfn_cuImportExternalMemory)cu264_cuda_sym(so, "cuImportExternalMemory");
    g_cu264_cu.cuDestroyExternalMemory =
        (pfn_cuDestroyExternalMemory)cu264_cuda_sym(so, "cuDestroyExternalMemory");
    g_cu264_cu.cuExternalMemoryGetMappedBuffer =
        (pfn_cuExternalMemoryGetMappedBuffer)cu264_cuda_sym(so, "cuExternalMemoryGetMappedBuffer");
    g_cu264_cu.cuExternalMemoryGetMappedMipmappedArray =
        (pfn_cuExternalMemoryGetMappedMipmappedArray)cu264_cuda_sym(so, "cuExternalMemoryGetMappedMipmappedArray");
    g_cu264_cu.cuMipmappedArrayGetLevel =
        (pfn_cuMipmappedArrayGetLevel)cu264_cuda_sym(so, "cuMipmappedArrayGetLevel");
    g_cu264_cu.cuMipmappedArrayDestroy =
        (pfn_cuMipmappedArrayDestroy)cu264_cuda_sym(so, "cuMipmappedArrayDestroy");
    g_cu264_cu.cuArrayGetPlane =
        (pfn_cuArrayGetPlane)cu264_cuda_sym(so, "cuArrayGetPlane");
    g_cu264_cu.cuDeviceGetLuid =
        (pfn_cuDeviceGetLuid)cu264_cuda_sym(so, "cuDeviceGetLuid");
    g_cu264_cu.cuGraphicsD3D11RegisterResource =
        (pfn_cuGraphicsD3D11RegisterResource)cu264_cuda_sym(so, "cuGraphicsD3D11RegisterResource");
    g_cu264_cu.has_ext_mem = (
        g_cu264_cu.cuImportExternalMemory &&
        g_cu264_cu.cuDestroyExternalMemory &&
        g_cu264_cu.cuExternalMemoryGetMappedBuffer
    ) ? 1 : 0;
    g_cu264_cu.has_ext_mipmap = (
        g_cu264_cu.has_ext_mem &&
        g_cu264_cu.cuExternalMemoryGetMappedMipmappedArray &&
        g_cu264_cu.cuMipmappedArrayGetLevel &&
        g_cu264_cu.cuMipmappedArrayDestroy &&
        g_cu264_cu.cuArrayGetPlane &&
        g_cu264_cu.cuMemcpy2DAsync_v2
    ) ? 1 : 0;

    if (g_cu264_cu.cuInit(0) != 0) {
        cu264_cuda_close(so);
        memset(&g_cu264_cu, 0, sizeof(g_cu264_cu));
        return 0;
    }
    int cnt = 0;
    if (g_cu264_cu.cuDeviceGetCount(&cnt) != 0 || cnt <= 0) {
        cu264_cuda_close(so);
        memset(&g_cu264_cu, 0, sizeof(g_cu264_cu));
        return 0;
    }
    g_cu264_cu.so = so;
    g_cu264_cu.ready = 1;
    return 1;
}

int cu264_device_count(void) {
    if (!cu264_load_cuda()) return 0;
    int cnt = 0;
    if (g_cu264_cu.cuDeviceGetCount(&cnt) != 0 || cnt <= 0) return 0;
    return cnt;
}

int cu264_resolve_device(int requested_id, CUdevice *out_dev) {
    if (!out_dev || !cu264_load_cuda()) return -1;
    int cnt = 0;
    if (g_cu264_cu.cuDeviceGetCount(&cnt) != 0 || cnt <= 0) return -1;
    int id = requested_id;
    if (id < 0) {
        const char *env = getenv("CU264_DEVICE");
        if (env && env[0]) {
            char *end = NULL;
            long v = strtol(env, &end, 10);
            if (*end == '\0' && v >= 0 && v < cnt) id = (int)v;
            else return -1;
        } else {
            id = 0;
        }
    }
    if (id < 0 || id >= cnt) return -1;
    if (g_cu264_cu.cuDeviceGet(out_dev, id) != 0) return -1;
    return 0;
}

int cu264_ctx_acquire(CUdevice dev, CUcontext *out_ctx, int *out_is_primary) {
    if (!out_ctx || !out_is_primary) return -1;
    *out_ctx = NULL;
    *out_is_primary = 0;
    if (g_cu264_cu.has_primary_ctx) {
        if (g_cu264_cu.cuDevicePrimaryCtxSetFlags_v2) {
            (void)g_cu264_cu.cuDevicePrimaryCtxSetFlags_v2(dev, CU264_CTX_BLOCKING_SYNC);
        }
        if (g_cu264_cu.cuDevicePrimaryCtxRetain(out_ctx, dev) == 0 && *out_ctx) {
            if (g_cu264_cu.cuCtxSetCurrent(*out_ctx) == 0) {
                *out_is_primary = 1;
                return 0;
            }
            g_cu264_cu.cuDevicePrimaryCtxRelease_v2(dev);
            *out_ctx = NULL;
        }
    }
    if (g_cu264_cu.cuCtxCreate_v2(out_ctx, CU264_CTX_BLOCKING_SYNC, dev) == 0 && *out_ctx) {
        return 0;
    }
    return -1;
}

void cu264_ctx_release(CUdevice dev, CUcontext ctx, int is_primary) {
    if (!g_cu264_cu.ready || !ctx) return;
    if (is_primary && g_cu264_cu.cuDevicePrimaryCtxRelease_v2) {
        g_cu264_cu.cuDevicePrimaryCtxRelease_v2(dev);
    } else {
        g_cu264_cu.cuCtxDestroy_v2(ctx);
    }
}

int cu264_compute_persistent_grid(CUdevice dev, CUfunction fn, int mb_h) {
    if (mb_h <= 0 || !fn || !g_cu264_cu.cuDeviceGetAttribute ||
        !g_cu264_cu.cuOccupancyMaxActiveBlocksPerMultiprocessor) {
        return 0;
    }
    int sm_count = 0, occ_sm = 0;
    if (g_cu264_cu.cuDeviceGetAttribute(&sm_count, 16, dev) != 0 || sm_count <= 0) return 0;
    if (g_cu264_cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sm, fn, 32, 0) != 0 || occ_sm <= 0) return 0;
    int total_cap = sm_count * occ_sm;
    int safe_cap = (total_cap > 4) ? (total_cap - 2) : total_cap;
    int k = (mb_h < safe_cap) ? mb_h : safe_cap;
    return (k >= 1) ? k : 1;
}

void cu264_reset_wave_state(CUdeviceptr d_wave_state, int grid_k, int mb_h, CUstream strm) {
    g_cu264_cu.cuMemsetD32Async(d_wave_state, (uint32_t)grid_k, 1, strm);
    g_cu264_cu.cuMemsetD32Async(d_wave_state + 4, 0u, (size_t)mb_h, strm);
}

int cu264_probe_device(int device_id, char *device_name, int max_len) {
    CUdevice dev = 0;
    if (cu264_resolve_device(device_id, &dev) != 0) return 0;
    if (device_name && max_len > 0) {
        device_name[0] = '\0';
        g_cu264_cu.cuDeviceGetName(device_name, max_len, dev);
    }
    CUcontext ctx = NULL;
    int is_primary = 0;
    if (cu264_ctx_acquire(dev, &ctx, &is_primary) != 0 || !ctx) return 0;
    CUmodule mod = NULL;
    int ok = 0;
    static const char *const k_names[] = {
        "k_pframe_me",
        "k_pframe_encode_mb",
        "k_iframe_diag",
        "k_iframe_high_diag",
        "k_iframe_high_fast_diag",
        "k_iframe_persistent",
        "k_iframe_high_persistent",
        "k_iframe_high_fast_persistent",
        "k_iframe_i16_persistent",
        "k_p_intra_diag",
        "k_p_intra_high_diag",
        "k_p_intra_persistent",
        "k_p_intra_high_persistent",
        "k_aq_resolve",
        "k_deblock_enc_diag",
        "k_deblock_enc_persistent",
        "k_enc_stage_yuv",
        "k_enc_stage_rgb32",
        "k_enc_pad_nv12",
        "k_dec_inter_mb",
        "k_dec_intra_diag",
        "k_dec_intra_persistent",
        "k_deblock_dec_diag",
        "k_deblock_dec_persistent",
        "k_pack_nv12",
        NULL
    };
    if (g_cu264_cu.cuModuleLoadData(&mod, CU264_PTX) == 0 && mod) {
        ok = 1;
        for (int i = 0; k_names[i]; i++) {
            CUfunction f = NULL;
            if (g_cu264_cu.cuModuleGetFunction(&f, mod, k_names[i]) != 0 || !f) {
                ok = 0;
                break;
            }
        }
        g_cu264_cu.cuModuleUnload(mod);
    }
    cu264_ctx_release(dev, ctx, is_primary);
    return ok;
}

int cu264_probe(char *device_name, int max_len) {
    return cu264_probe_device(-1, device_name, max_len);
}
