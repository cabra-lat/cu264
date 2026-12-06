/*
 * Shared internal CUDA Driver API loader & host/device ABI structs for cu264.
 * Copyright (C) 2026 cabra-lat
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#ifndef CU264_CUDA_H
#define CU264_CUDA_H

#include <stdint.h>
#include <stddef.h>

/* ── Minimal CUDA Driver API ABI (`libcuda.so.1` on POSIX / `nvcuda.dll` on Windows) ── */
#ifdef _WIN32
#define CU264_CUDAAPI __stdcall
#else
#define CU264_CUDAAPI
#endif

#if defined(_MSC_VER) && !defined(__cplusplus) && (!defined(__STDC_VERSION__) || __STDC_VERSION__ < 199901L)
#ifndef inline
#define inline __inline
#endif
#endif

#ifdef _MSC_VER
#include <intrin.h>
static __inline int cu264_clz32(uint32_t x) {
    unsigned long idx = 0;
    return _BitScanReverse(&idx, (unsigned long)x) ? (int)(31u - idx) : 32;
}
static __inline int cu264_ctz32(uint32_t x) {
    unsigned long idx = 0;
    return _BitScanForward(&idx, (unsigned long)x) ? (int)idx : 32;
}
#elif defined(__GNUC__) || defined(__clang__)
static inline int cu264_clz32(uint32_t x) {
    return x ? __builtin_clz(x) : 32;
}
static inline int cu264_ctz32(uint32_t x) {
    return x ? __builtin_ctz(x) : 32;
}
#else
static inline int cu264_clz32(uint32_t x) {
    if (!x) return 32;
    int n = 0;
    if ((x & 0xFFFF0000u) == 0) { n += 16; x <<= 16; }
    if ((x & 0xFF000000u) == 0) { n += 8;  x <<= 8;  }
    if ((x & 0xF0000000u) == 0) { n += 4;  x <<= 4;  }
    if ((x & 0xC0000000u) == 0) { n += 2;  x <<= 2;  }
    if ((x & 0x80000000u) == 0) { n += 1; }
    return n;
}
static inline int cu264_ctz32(uint32_t x) {
    if (!x) return 32;
    int n = 0;
    if ((x & 0x0000FFFFu) == 0) { n += 16; x >>= 16; }
    if ((x & 0x000000FFu) == 0) { n += 8;  x >>= 8;  }
    if ((x & 0x0000000Fu) == 0) { n += 4;  x >>= 4;  }
    if ((x & 0x00000003u) == 0) { n += 2;  x >>= 2;  }
    if ((x & 0x00000001u) == 0) { n += 1; }
    return n;
}
#endif

typedef int CUresult;
typedef int CUdevice;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef struct CUevent_st *CUevent;
typedef struct CUgraph_st *CUgraph;
typedef struct CUgraphExec_st *CUgraphExec;
typedef struct CUgraphNode_st *CUgraphNode;
typedef struct CUarray_st *CUarray;
typedef struct CUmipmappedArray_st *CUmipmappedArray;
typedef struct CUgraphicsResource_st *CUgraphicsResource;
typedef struct CUextMemory_st *CUexternalMemory;
typedef uint64_t CUdeviceptr;

#define CU264_CTX_BLOCKING_SYNC          0x04u
#define CU264_STREAM_NON_BLOCKING        0x01u
#define CU264_EVENT_DISABLE_TIMING       0x02u
#define CU264_STREAM_CAPTURE_THREAD_LOCAL 0x01u

#define CU264_MEMTYPE_HOST               1u
#define CU264_MEMTYPE_DEVICE             2u
#define CU264_MEMTYPE_ARRAY              3u
#define CU264_MEMTYPE_UNIFIED            4u

#define CU264_AD_FORMAT_UNSIGNED_INT8    0x01u
#define CU264_AD_FORMAT_NV12             0xb0u

#define CU264_GRAPHICS_REGISTER_READ_ONLY 0x01u
#define CU264_GRAPHICS_MAP_READ_ONLY      0x01u
#define CU264_GL_DEVICE_LIST_ALL          0x01u
#define CU264_EXTMEM_DEDICATED            0x01u

#define CU264_EXTMEM_HANDLE_OPAQUE_FD        1u
#define CU264_EXTMEM_HANDLE_OPAQUE_WIN32     2u
#define CU264_EXTMEM_HANDLE_OPAQUE_WIN32_KMT 3u
#define CU264_EXTMEM_HANDLE_D3D11_RES        6u
#define CU264_EXTMEM_HANDLE_D3D11_KMT        7u
#define CU264_EXTMEM_HANDLE_DMABUF_FD        9u

typedef struct {
    size_t srcXInBytes;
    size_t srcY;
    unsigned int srcMemoryType;
    const void *srcHost;
    CUdeviceptr srcDevice;
    CUarray srcArray;
    size_t srcPitch;
    size_t dstXInBytes;
    size_t dstY;
    unsigned int dstMemoryType;
    void *dstHost;
    CUdeviceptr dstDevice;
    CUarray dstArray;
    size_t dstPitch;
    size_t WidthInBytes;
    size_t Height;
} Cu264CudaMemcpy2D;

typedef struct {
    size_t Width;
    size_t Height;
    size_t Depth;
    unsigned int Format;
    unsigned int NumChannels;
    unsigned int Flags;
} Cu264CudaArray3DDesc;

typedef struct {
    unsigned int type;
    union {
        int fd;
        struct {
            void *handle;
            const void *name;
        } win32;
        const void *nvSciBufObject;
    } handle;
    unsigned long long size;
    unsigned int flags;
    unsigned int reserved[16];
} Cu264CudaExtMemHandleDesc;

typedef struct {
    unsigned long long offset;
    unsigned long long size;
    unsigned int flags;
    unsigned int reserved[16];
} Cu264CudaExtMemBufDesc;

typedef struct {
    unsigned long long offset;
    Cu264CudaArray3DDesc arrayDesc;
    unsigned int numLevels;
    unsigned int reserved[16];
} Cu264CudaExtMemMipmapDesc;

/* k_pframe_me me_flags bitmask (must match cu264_kernels.cu) */
#define CU264_MEF_HALFPEL    (1 << 0)
#define CU264_MEF_PINTRA     (1 << 1)
#define CU264_MEF_SPLIT      (1 << 2)
#define CU264_MEF_QPEL_SHIFT 3         /* bits 3..4: 0=none, 1=4-pt axial, 2=8-pt full */
#define CU264_MEF_COARSE_SUB (1 << 5)  /* 2:1 row-subsampled coarse search */
#define CU264_MEF_FINE_SHIFT 6         /* bits 6..7: 0=5x5 2:1, 1=5x5 full, 2=7x7 full */
#define CU264_MEF_FAST_WIN   (1 << 8)  /* 47x47 integer-only shared load (no 6-tap halo) */
#define CU264_MEF_SLOW_RDO   (1 << 9)  /* relaxed split / intra RDO thresholds */
#define CU264_PF_NO_AQ       (1 << 8)  /* OR'd into qp arg of k_pframe_encode_mb */
#define CU264_PF_HIGH_8X8    (1 << 9)  /* OR'd into qp arg of k_pframe_encode_mb (High 8x8 RDO) */

typedef CUresult (CU264_CUDAAPI *pfn_cuInit)(unsigned int);
typedef CUresult (CU264_CUDAAPI *pfn_cuDeviceGetCount)(int *);
typedef CUresult (CU264_CUDAAPI *pfn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (CU264_CUDAAPI *pfn_cuDeviceGetName)(char *, int, CUdevice);
typedef CUresult (CU264_CUDAAPI *pfn_cuCtxCreate)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (CU264_CUDAAPI *pfn_cuCtxDestroy)(CUcontext);
typedef CUresult (CU264_CUDAAPI *pfn_cuCtxSetCurrent)(CUcontext);
typedef CUresult (CU264_CUDAAPI *pfn_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (CU264_CUDAAPI *pfn_cuModuleUnload)(CUmodule);
typedef CUresult (CU264_CUDAAPI *pfn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (CU264_CUDAAPI *pfn_cuStreamCreate)(CUstream *, unsigned int);
typedef CUresult (CU264_CUDAAPI *pfn_cuStreamDestroy)(CUstream);
typedef CUresult (CU264_CUDAAPI *pfn_cuStreamSynchronize)(CUstream);
typedef CUresult (CU264_CUDAAPI *pfn_cuMemAlloc)(CUdeviceptr *, size_t);
typedef CUresult (CU264_CUDAAPI *pfn_cuMemFree)(CUdeviceptr);
typedef CUresult (CU264_CUDAAPI *pfn_cuMemAllocHost)(void **, size_t);
typedef CUresult (CU264_CUDAAPI *pfn_cuMemFreeHost)(void *);
typedef CUresult (CU264_CUDAAPI *pfn_cuMemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, CUstream);
typedef CUresult (CU264_CUDAAPI *pfn_cuMemcpyDtoHAsync)(void *, CUdeviceptr, size_t, CUstream);
typedef CUresult (CU264_CUDAAPI *pfn_cuMemcpyDtoDAsync)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
typedef CUresult (CU264_CUDAAPI *pfn_cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream);
typedef CUresult (CU264_CUDAAPI *pfn_cuMemsetD32Async)(CUdeviceptr, unsigned int, size_t, CUstream);
typedef CUresult (CU264_CUDAAPI *pfn_cuLaunchKernel)(
    CUfunction,
    unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void **, void **);
typedef CUresult (CU264_CUDAAPI *pfn_cuStreamBeginCapture)(CUstream, unsigned int);
typedef CUresult (CU264_CUDAAPI *pfn_cuStreamEndCapture)(CUstream, CUgraph *);
typedef CUresult (CU264_CUDAAPI *pfn_cuGraphInstantiate)(CUgraphExec *, CUgraph, CUgraphNode *, char *, size_t);
typedef CUresult (CU264_CUDAAPI *pfn_cuGraphLaunch)(CUgraphExec, CUstream);
typedef CUresult (CU264_CUDAAPI *pfn_cuGraphDestroy)(CUgraph);
typedef CUresult (CU264_CUDAAPI *pfn_cuGraphExecDestroy)(CUgraphExec);
typedef CUresult (CU264_CUDAAPI *pfn_cuEventCreate)(CUevent *, unsigned int);
typedef CUresult (CU264_CUDAAPI *pfn_cuEventDestroy)(CUevent);
typedef CUresult (CU264_CUDAAPI *pfn_cuEventRecord)(CUevent, CUstream);
typedef CUresult (CU264_CUDAAPI *pfn_cuEventSynchronize)(CUevent);
typedef CUresult (CU264_CUDAAPI *pfn_cuStreamWaitEvent)(CUstream, CUevent, unsigned int);
typedef CUresult (CU264_CUDAAPI *pfn_cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
typedef CUresult (CU264_CUDAAPI *pfn_cuDevicePrimaryCtxRelease)(CUdevice);
typedef CUresult (CU264_CUDAAPI *pfn_cuDevicePrimaryCtxSetFlags)(CUdevice, unsigned int);
typedef CUresult (CU264_CUDAAPI *pfn_cuDeviceGetAttribute)(int *, int, CUdevice);
typedef CUresult (CU264_CUDAAPI *pfn_cuOccupancyMaxActiveBlocksPerMultiprocessor)(int *, CUfunction, int, size_t);
typedef CUresult (CU264_CUDAAPI *pfn_cuCtxPushCurrent)(CUcontext);
typedef CUresult (CU264_CUDAAPI *pfn_cuCtxPopCurrent)(CUcontext *);
typedef CUresult (CU264_CUDAAPI *pfn_cuGLGetDevices)(unsigned int *, CUdevice *, unsigned int, unsigned int);
typedef CUresult (CU264_CUDAAPI *pfn_cuGraphicsGLRegisterImage)(CUgraphicsResource *, unsigned int, unsigned int, unsigned int);
typedef CUresult (CU264_CUDAAPI *pfn_cuGraphicsGLRegisterBuffer)(CUgraphicsResource *, unsigned int, unsigned int);
typedef CUresult (CU264_CUDAAPI *pfn_cuGraphicsUnregisterResource)(CUgraphicsResource);
typedef CUresult (CU264_CUDAAPI *pfn_cuGraphicsMapResources)(unsigned int, CUgraphicsResource *, CUstream);
typedef CUresult (CU264_CUDAAPI *pfn_cuGraphicsUnmapResources)(unsigned int, CUgraphicsResource *, CUstream);
typedef CUresult (CU264_CUDAAPI *pfn_cuGraphicsSubResourceGetMappedArray)(CUarray *, CUgraphicsResource, unsigned int, unsigned int);
typedef CUresult (CU264_CUDAAPI *pfn_cuGraphicsResourceGetMappedPointer)(CUdeviceptr *, size_t *, CUgraphicsResource);
typedef CUresult (CU264_CUDAAPI *pfn_cuMemcpy2DAsync)(const Cu264CudaMemcpy2D *, CUstream);
typedef CUresult (CU264_CUDAAPI *pfn_cuImportExternalMemory)(CUexternalMemory *, const Cu264CudaExtMemHandleDesc *);
typedef CUresult (CU264_CUDAAPI *pfn_cuDestroyExternalMemory)(CUexternalMemory);
typedef CUresult (CU264_CUDAAPI *pfn_cuExternalMemoryGetMappedBuffer)(CUdeviceptr *, CUexternalMemory, const Cu264CudaExtMemBufDesc *);
typedef CUresult (CU264_CUDAAPI *pfn_cuExternalMemoryGetMappedMipmappedArray)(CUmipmappedArray *, CUexternalMemory, const Cu264CudaExtMemMipmapDesc *);
typedef CUresult (CU264_CUDAAPI *pfn_cuMipmappedArrayGetLevel)(CUarray *, CUmipmappedArray, unsigned int);
typedef CUresult (CU264_CUDAAPI *pfn_cuMipmappedArrayDestroy)(CUmipmappedArray);
typedef CUresult (CU264_CUDAAPI *pfn_cuArrayGetPlane)(CUarray *, CUarray, unsigned int);
typedef CUresult (CU264_CUDAAPI *pfn_cuDeviceGetLuid)(char *, unsigned int *, CUdevice);
typedef CUresult (CU264_CUDAAPI *pfn_cuGraphicsD3D11RegisterResource)(CUgraphicsResource *, void *, unsigned int);

typedef struct {
    void *so;
    int ready;
    int has_graphs;
    int has_events;
    int has_primary_ctx;
    int has_gl_interop;
    int has_ext_mem;
    int has_ext_mipmap;
    pfn_cuInit cuInit;
    pfn_cuDeviceGetCount cuDeviceGetCount;
    pfn_cuDeviceGet cuDeviceGet;
    pfn_cuDeviceGetName cuDeviceGetName;
    pfn_cuCtxCreate cuCtxCreate_v2;
    pfn_cuCtxDestroy cuCtxDestroy_v2;
    pfn_cuCtxSetCurrent cuCtxSetCurrent;
    pfn_cuModuleLoadData cuModuleLoadData;
    pfn_cuModuleUnload cuModuleUnload;
    pfn_cuModuleGetFunction cuModuleGetFunction;
    pfn_cuStreamCreate cuStreamCreate;
    pfn_cuStreamDestroy cuStreamDestroy_v2;
    pfn_cuStreamSynchronize cuStreamSynchronize;
    pfn_cuMemAlloc cuMemAlloc_v2;
    pfn_cuMemFree cuMemFree_v2;
    pfn_cuMemAllocHost cuMemAllocHost_v2;
    pfn_cuMemFreeHost cuMemFreeHost;
    pfn_cuMemcpyHtoDAsync cuMemcpyHtoDAsync_v2;
    pfn_cuMemcpyDtoHAsync cuMemcpyDtoHAsync_v2;
    pfn_cuMemcpyDtoDAsync cuMemcpyDtoDAsync_v2;
    pfn_cuMemsetD8Async cuMemsetD8Async;
    pfn_cuMemsetD32Async cuMemsetD32Async;
    pfn_cuLaunchKernel cuLaunchKernel;
    pfn_cuStreamBeginCapture cuStreamBeginCapture_v2;
    pfn_cuStreamEndCapture cuStreamEndCapture;
    pfn_cuGraphInstantiate cuGraphInstantiate_v2;
    pfn_cuGraphLaunch cuGraphLaunch;
    pfn_cuGraphDestroy cuGraphDestroy;
    pfn_cuGraphExecDestroy cuGraphExecDestroy;
    pfn_cuEventCreate cuEventCreate;
    pfn_cuEventDestroy cuEventDestroy_v2;
    pfn_cuEventRecord cuEventRecord;
    pfn_cuEventSynchronize cuEventSynchronize;
    pfn_cuStreamWaitEvent cuStreamWaitEvent;
    pfn_cuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain;
    pfn_cuDevicePrimaryCtxRelease cuDevicePrimaryCtxRelease_v2;
    pfn_cuDevicePrimaryCtxSetFlags cuDevicePrimaryCtxSetFlags_v2;
    pfn_cuDeviceGetAttribute cuDeviceGetAttribute;
    pfn_cuOccupancyMaxActiveBlocksPerMultiprocessor cuOccupancyMaxActiveBlocksPerMultiprocessor;
    pfn_cuCtxPushCurrent cuCtxPushCurrent_v2;
    pfn_cuCtxPopCurrent cuCtxPopCurrent_v2;
    pfn_cuGLGetDevices cuGLGetDevices_v2;
    pfn_cuGraphicsGLRegisterImage cuGraphicsGLRegisterImage;
    pfn_cuGraphicsGLRegisterBuffer cuGraphicsGLRegisterBuffer;
    pfn_cuGraphicsUnregisterResource cuGraphicsUnregisterResource;
    pfn_cuGraphicsMapResources cuGraphicsMapResources;
    pfn_cuGraphicsUnmapResources cuGraphicsUnmapResources;
    pfn_cuGraphicsSubResourceGetMappedArray cuGraphicsSubResourceGetMappedArray;
    pfn_cuGraphicsResourceGetMappedPointer cuGraphicsResourceGetMappedPointer_v2;
    pfn_cuMemcpy2DAsync cuMemcpy2DAsync_v2;
    pfn_cuImportExternalMemory cuImportExternalMemory;
    pfn_cuDestroyExternalMemory cuDestroyExternalMemory;
    pfn_cuExternalMemoryGetMappedBuffer cuExternalMemoryGetMappedBuffer;
    pfn_cuExternalMemoryGetMappedMipmappedArray cuExternalMemoryGetMappedMipmappedArray;
    pfn_cuMipmappedArrayGetLevel cuMipmappedArrayGetLevel;
    pfn_cuMipmappedArrayDestroy cuMipmappedArrayDestroy;
    pfn_cuArrayGetPlane cuArrayGetPlane;
    pfn_cuDeviceGetLuid cuDeviceGetLuid;
    pfn_cuGraphicsD3D11RegisterResource cuGraphicsD3D11RegisterResource;
} Cu264CudaApi;

extern Cu264CudaApi g_cu264_cu;

int cu264_load_cuda(void);
int cu264_resolve_device(int requested_id, CUdevice *out_dev);
int cu264_ctx_acquire(CUdevice dev, CUcontext *out_ctx, int *out_is_primary);
void cu264_ctx_release(CUdevice dev, CUcontext ctx, int is_primary);
const char *cu264_get_ptx(void);
double cu264_mono_ms(void);
int cu264_compute_persistent_grid(CUdevice dev, CUfunction fn, int mb_h);
void cu264_reset_wave_state(CUdeviceptr d_wave_state, int grid_k, int mb_h, CUstream strm);

/* ── Host <-> CUDA Device ABI Structs (must match cu264_kernels.cu bit-for-bit) ── */

typedef struct {
    int16_t  mvx;          /* quarter-pel */
    int16_t  mvy;          /* quarter-pel */
    uint8_t  is_intra;     /* 0=Inter, 1=Intra I_16x16, 2=Intra I_4x4 */
    uint8_t  mb_mode;      /* Inter: 0=P_16x16, 1=P_16x8, 2=P_8x16; I_16x16: 0=V, 1=H, 2=DC, 3=Plane */
    uint8_t  chroma_mode;  /* 0=DC, 1=H, 2=V, 3=Plane */
    uint8_t  cbp_luma;     /* 4-bit quadrant mask (0 or 15 for I_16x16) */
    uint8_t  cbp_chroma;   /* 0=none, 1=DC only, 2=DC+AC */
    uint8_t  qp;           /* per-MB luma QP (adaptive quantization) */
    uint16_t luma_nz_mask; /* bits 0..15 (H.264 Z-order 4x4 block non-zero coeffs, for deblock) */
    uint32_t block_mask;   /* bits 0..15: Y AC/4x4, 16..19: Cb AC, 20..23: Cr AC, 24: Y_DC, 25: Cb_DC, 26: Cr_DC */
    uint32_t coeff_offset; /* slot index into d_nz_blocks[] (16 int16_t per slot) */
    int16_t  mv1x;         /* partition 1 quarter-pel X MV (P_16x8 bottom / P_8x16 right) */
    int16_t  mv1y;         /* partition 1 quarter-pel Y MV */
    uint8_t  i4_modes[16]; /* I_4x4/I_8x8 Z-order 0..15 intra prediction modes (0..8) */
    uint8_t  transform_8x8;/* 1 = High Profile 8x8 luma transform, 0 = 4x4 */
    uint8_t  pad[3];
} Cu264EncMbMeta;          /* sizeof == 44 */

typedef struct {
    uint8_t  mb_kind;           /* 0=Inter, 1=I_16x16, 2=I_4x4, 3=I_PCM */
    uint8_t  pred_mode;         /* I_16x16 mode (0..3) */
    uint8_t  chroma_mode;       /* 0=DC, 1=H, 2=V, 3=Plane */
    uint8_t  qp;                /* Luma QP (0..51; 0 for I_PCM) */
    uint8_t  constrained_intra; /* PPS constrained_intra_pred_flag */
    uint8_t  transform_8x8;     /* 1 = High Profile 8x8 luma transform */
    uint16_t luma_nz_mask;      /* bits 0..15 (H.264 Z-order 4x4 luma block has non-zero coeff) */
    uint8_t  intra4x4_modes[16];/* H.264 Z-order 0..15 modes (0..8) */
    int16_t  mvx[16];           /* H.264 Z-order 0..15 List 0 quarter-pel MVs */
    int16_t  mvy[16];
    int16_t  mvx1[16];          /* H.264 Z-order 0..15 List 1 quarter-pel MVs */
    int16_t  mvy1[16];
    int8_t   ref_idx[16];       /* H.264 Z-order 0..15 ref_list_l0 idx (-1 if unused/intra) */
    int8_t   ref_idx1[16];      /* H.264 Z-order 0..15 ref_list_l1 idx (-1 if unused/intra) */
    uint8_t  ref_dpb[16];       /* H.264 Z-order 0..15 resolved L0 DPB slot (0xFF if unused/intra) */
    uint8_t  ref_dpb1[16];      /* H.264 Z-order 0..15 resolved L1 DPB slot (0xFF if unused/intra) */
    uint32_t block_mask;        /* transform_8x8? 0..3:Y8, 25:CbDC, 26:CrDC, 16..23:C_AC : 24,0..15,25,26,16..23 */
    uint32_t coeff_offset;      /* slot index in nz_blocks[], OR pcm_idx in pcm_buf[] for I_PCM */
} Cu264DecMbMeta;               /* sizeof == 224 */

typedef struct {
    uint64_t y[16];
    uint64_t u[16];
    uint64_t v[16];
    uint64_t y1[16];
    uint64_t u1[16];
    uint64_t v1[16];
    int16_t  luma_w[2][16];
    int16_t  luma_o[2][16];
    int16_t  chroma_w[2][16][2];
    int16_t  chroma_o[2][16][2];
    int16_t  b_w1[16][16];      /* Implicit bi-pred w1 weight (w0 = 64 - w1) for (l0, l1) pair */
    int32_t  weighted_flag;     /* 0 = none/default, 1 = explicit P/B weights, 2 = implicit B weights */
    int32_t  luma_denom;
    int32_t  chroma_denom;
    int32_t  second_chroma_qp_off;
    uint8_t  s4[6][16];         /* 4x4 raster scaling matrices: 0..2 Intra Y/Cb/Cr, 3..5 Inter Y/Cb/Cr */
    uint8_t  s8[2][64];         /* 8x8 raster scaling matrices: 0 Intra Y, 1 Inter Y */
} Cu264DecDpbPtrs;

#endif /* CU264_CUDA_H */
