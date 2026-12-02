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
