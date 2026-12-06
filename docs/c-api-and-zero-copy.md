# C API & Zero-Copy Device Memory Guide

The entire public C11 interface lives in a single zero-dependency header: [`include/cu264.h`](../include/cu264.h).

---

## Linking Against `libcu264`

### Linux / POSIX (`pkg-config`)
```bash
gcc -std=c11 app.c $(pkg-config --cflags --libs cu264) -o app
```

### Windows (MSVC)
- Static library (`cu264_static.lib`, no extra preprocessor defines needed; pass `/MD` to match CMake's Release CRT):
  ```cmd
  cl /std:c11 /MD app.c /Iinclude cu264_static.lib
  ```
- Shared DLL (`cu264.dll` via `cu264.lib`; `-DCU264_DLL` optional for `__declspec(dllimport)`):
  ```cmd
  cl /std:c11 /MD /DCU264_DLL app.c /Iinclude cu264.lib
  ```

---

## Host-Memory Encoding & Decoding

```c
#include "cu264.h"

Cu264EncConfig cfg;
cu264_enc_config_default(&cfg, 1920, 1080, 60, 8000);
cu264_enc_config_preset(&cfg, "superfast"); /* ultrafast..slow */
cu264_enc_config_profile(&cfg, "baseline"); /* "baseline" (CAVLC), "main" (CABAC), or "high" (Constrained High 8x8 + CABAC) */
cfg.device_id = -1; /* -1 = CU264_DEVICE env or GPU 0 */

void *enc = cu264_enc_create(&cfg);
const uint8_t *nal = NULL;
Cu264EncStats stats;

/* NV12 input */
cu264_enc_encode_nv12(enc, y_ptr, y_stride, uv_ptr, uv_stride, 0, &nal, &stats);

/* Or planar YUV420p (I420) input */
cu264_enc_encode_yuv420p(enc, y_ptr, y_stride, u_ptr, u_stride, v_ptr, v_stride, 0, &nal, &stats);

cu264_enc_destroy(enc);
```

Decoding to host memory (`Cu264DecFrame`, including end-of-stream flush for reordered `B`-frame streams):
```c
void *dec = cu264_dec_create_device(-1);
Cu264DecFrame fr;
int rc = cu264_dec_decode_au(dec, annexb_bytes, annexb_size, &fr);
/* rc == 1: fr.y, fr.u, fr.v (cropped planar), fr.nv12 (tight WxH + WxH/2) ready */
/* rc == 0: frame buffered for POC reordering (B-frames) */

/* After feeding all AUs, drain remaining reordered frames in display order: */
while (cu264_dec_flush(dec, &fr) == 1) {
    /* consume trailing reordered frame */
}
cu264_dec_destroy(dec);
```

---

## Zero-Copy Device API (`Cu264DevInput` & `Cu264DecDevFrame`)

Both `cu264_enc` and `cu264_dec` share the CUDA Driver **Primary Context** (`cuDevicePrimaryCtxRetain` with `CU_CTX_SCHED_BLOCKING_SYNC`), so `CUdeviceptr` allocations from CUDA Runtime (`cudaMalloc`), PyTorch, CuPy, Direct3D/OpenGL-CUDA interop, or `cu264_dec_decode_au_device` can be passed directly into `cu264_enc_encode_device`.

### Supported GPU Pixel Formats (`Cu264DevPixFmt`)
| Enum | Layout | Behavior in `cu264_enc_encode_device` |
| :--- | :--- | :--- |
| `CU264_FMT_NV12` (`0`) | `planes[0]=Y`, `planes[1]=UV` | Tight uncropped (`w%16==0`, `h%16==0`, `stride==w`): **read in-place (`0` copies)**; strided/cropped: GPU `k_enc_stage_yuv` |
| `CU264_FMT_YUV420P` (`1`) | `planes[0]=Y`, `planes[1]=U`, `planes[2]=V` | Packed/padded into internal GPU NV12 via `k_enc_stage_yuv` |
| `CU264_FMT_BGRA` (`2`) | `planes[0]` packed 32-bit `B,G,R,A` | Converted in VRAM via `k_enc_stage_rgb32` (`BT.601` studio swing) |
| `CU264_FMT_RGBA` (`3`) | `planes[0]` packed 32-bit `R,G,B,A` | Converted in VRAM via `k_enc_stage_rgb32` (`BT.601` studio swing) |
| `CU264_FMT_STAGED` (`4`) | Internal encoder VRAM staging | Encodes frame already staged via `cu264_enc_stage_*()` |

### Example: Zero-Copy Decode -> Encode GPU Pipeline
```c
Cu264DecDevFrame df;
if (cu264_dec_decode_au_device(dec, in_au, in_size, &df) == 1) {
    Cu264DevInput in = {
        .planes = { df.nv12, df.nv12 + (uint64_t)df.nv12_stride * (uint64_t)df.height, 0 },
        .strides = { df.nv12_stride, df.nv12_stride, 0 },
        .pix_fmt = CU264_FMT_NV12,
        .cuda_stream = NULL, /* or caller CUstream synced via cuStreamWaitEvent */
    };
    const uint8_t *out_nal = NULL;
    Cu264EncStats stats;
    cu264_enc_encode_device(enc, &in, 0, &out_nal, &stats);
}
/* Drain trailing POC-reordered device frames at end of stream: */
while (cu264_dec_flush_device(dec, &df) == 1) {
    /* forward df.nv12 to cu264_enc_encode_device or downstream CUDA interop */
}
```

---

## Graphics & External-Memory Interop Helpers

For OpenGL, PBO, Linux DMA-BUF, and Windows D3D11 pipelines, `cu264` provides dynamic Driver API interop (zero compile/link dependency on OpenGL, `gstgl`, or `d3d11.lib`):

- **OpenGL Textures / PBOs (call while the GL context is current):**
  - `cu264_enc_gl_available(enc)` — returns `1` when the current OpenGL context is backed by the encoder's CUDA GPU (`cuGLGetDevices_v2`), `0` otherwise.
  - `cu264_enc_stage_gl_textures(enc, tex_ids, targets, pix_fmt)` — caches `cuGraphicsGLRegisterImage` handles, copies/converts (`NV12`, `YUV420P`, `RGBA`, `BGRA`) into encoder VRAM, applies edge padding (`k_enc_pad_nv12`), and unmaps immediately so the caller can release GL locks before encoding with `CU264_FMT_STAGED`. (`cu264_enc_encode_gl_textures` wraps stage + encode in one call; `Cu264GlTarget` selects `CU264_GL_TARGET_2D` or `CU264_GL_TARGET_RECTANGLE`.)
  - `cu264_enc_stage_gl_buffer(enc, buffer_id, plane_offsets, plane_strides, pix_fmt)` — zero-copy stages linear OpenGL PBOs via `cuGraphicsGLRegisterBuffer` + `cuGraphicsResourceGetMappedPointer_v2`.
- **Linux DMA-BUF:**
  - `cu264_enc_stage_dmabuf(enc, fds, plane_offsets, plane_strides, plane_sizes, pix_fmt)` — imports `dup()`-ed DMA-BUF FDs via `cuImportExternalMemory` (`CU_EXTERNAL_MEMORY_HANDLE_TYPE_DMABUF_FD`) without taking ownership of caller FDs; returns `-1` cleanly when unsupported so plugins fall back to host mmap.
- **Windows Direct3D 11:**
  - `cu264_enc_device_luid(enc, luid_out, &node_mask)` — returns the 8-byte DXGI adapter LUID of the active CUDA GPU.
  - `cu264_enc_stage_d3d11_resource(enc, d3d11_tex, CU264_FMT_NV12)` / `cu264_enc_stage_d3d11_handle(enc, handle, is_nt, CU264_FMT_NV12)` — copies locked `DXGI_FORMAT_NV12` Y and UV sub-arrays via `cuGraphicsD3D11RegisterResource` / `cuImportExternalMemory` + `cuArrayGetPlane`.
