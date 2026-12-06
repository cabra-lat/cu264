# Architecture & Conformance Verification

`cu264` embeds a compact `sm_50` PTX module (`.version 7.4` for broad NVIDIA driver support back to R470) compiled from [`src/cu264_kernels.cu`](../src/cu264_kernels.cu) and resolves **`libcuda.so.1` via `dlopen`** (Linux/NixOS/WSL2) or **`nvcuda.dll` via `LoadLibraryExA`** (Windows) at runtime—using **CUDA Graphs** (`cuStreamBeginCapture_v2` / `cuGraphLaunch`) to eliminate kernel-launch overhead and `CU_CTX_SCHED_BLOCKING_SYNC` (`0x04`) so host CPU waiting stays near zero.

---

## Pipeline Overview (25 CUDA Kernels)

```text
  Host NV12/YUV420p ──► [Pinned Staging] ──────────────────────────────────────────┐
  GL/D3D11/DMA-BUF  ──► [cu264_enc_stage_* + k_enc_pad_nv12 / k_enc_stage_*] ─────┼─►┐
  GPU CUdeviceptr   ──► [Direct 0-Copy or k_enc_stage_yuv / k_enc_stage_rgb32] ────┘  │
                                          ▼
                               CUDA Compute (sm_50 PTX via Persistent Wavefronts + CUDA Graph, Primary Context)
                               ├── k_pframe_me               (Coarse+Fine, Qpel SATD, P_16x8/8x16, Temporal PMV, P-Intra)
                               ├── k_pframe_encode_mb        (Shared Qpel MC, 4x4/8x8 DCT/Quant/IDCT + RDO, AQ, JVT-B118)
                               ├── k_iframe_persistent       (Row-stealing persistent I_16x16 + SIMT-parallel 9-mode I_4x4)
                               ├── k_iframe_i16_persistent   (Low-latency persistent I_16x16 IDR for ultrafast)
                               ├── k_p_intra_persistent      (Persistent I_16x16 Intra fallback inside P-frames)
                               ├── k_iframe_high_persistent  (Constrained High filtered I_8x8 + I_4x4 + I_16x16)
                               ├── k_iframe_high_fast_persistent (Fast Constrained High I_8x8 + I_16x16)
                               ├── k_p_intra_high_persistent (Constrained High P-intra I_8x8 + I_4x4 + I_16x16)
                               ├── k_enc_stage_yuv / rgb32 / k_enc_pad_nv12 (Device/GL/PBO/DMABUF/D3D11 staging & edge padding)
                               ├── k_aq_resolve              (Effective MB QP propagation for deblocking)
                               └── k_deblock_enc_persistent  (Persistent 32T/MB ITU-T Sec. 8.7 filter; *_diag fallbacks kept)
                                      │
                                      ▼
                              CPU 64-bit SWAR CAVLC or Main/High CABAC Pack ──► .h264 (overlapped with GPU deblocking)

  .h264 AU  ──► CPU RBSP + Slice + CAVLC/CABAC Parser (I/P/B, POC 0/1/2 Reorder + Flush)
            └──► CUDA Compute (sm_50 PTX via Persistent Wavefronts, Primary Context)
                 ├── k_dec_inter_mb           (Multi-ref DPB, L0+L1 bi-pred + weights, 4x4/8x8 IDCT, Qpel MC)
                 ├── k_dec_intra_persistent   (Row-stealing persistent I_16x16 + 9 I_4x4/I_8x8 modes + I_PCM)
                 ├── k_deblock_dec_persistent (Persistent 32T/MB ITU-T Sec. 8.7 filter, 4x4/8x8 edges; *_diag fallbacks kept)
                 └── k_pack_nv12              (Host output: planar YUV420p -> cropped tight NV12)
```

### Persistent Row-Wavefront Kernels + Asymmetric Overlap
Both intra `I_4x4`/`I_8x8` (top-right neighbor prediction) and ITU-T Sec. 8.7 in-loop deblocking carry skewed dependencies along `step = mb_x + 2 * mb_y`. Both the encoder (`k_iframe_persistent`, `k_iframe_i16_persistent`, `k_iframe_high*_persistent`, `k_p_intra*_persistent`, `k_deblock_enc_persistent`) and decoder (`k_dec_intra_persistent`, `k_deblock_dec_persistent`) replace 168–254 diagonal grid launches (including per-DPB `CUgraphExec` captures) with a **single occupancy-sized persistent kernel launch** (`row_prog` / `row_next` atomic fence + volatile cross-SM neighbor reads, keeping `*_diag` + CUDA Graph fallbacks), while encoder `cuStreamWaitEvent(d2h_stream, ev_enc_done)` lets PCIe coefficient downloads and CPU CAVLC/CABAC packing execute concurrently with GPU in-loop deblocking.

---

## Bit-Exact Conformance (`max_diff Y=0, U=0, V=0` vs `ffmpeg`)

All conformance tests verify 0 `ffmpeg` decode errors and exact pixel equality (`max |cu264 - ffmpeg| == 0` across Y, U, V, and tight NV12) via [`tests/test_cu264.py`](../tests/test_cu264.py) (`make test`):

- `cu264_enc` (`1280×720`, 120 frames, `medium` deblock ON/OFF, `ultrafast`, `superfast`)
- `cu264_self_deblock`, `cu264_self_nodeblock`, `cu264_self_ultrafast`, `cu264_self_superfast` (`1280×720`, 120 frames each)
- `yuv420p_vs_nv12_crop_640x360` (planar `YUV420p` matches `NV12` byte-for-byte on non-multiple-of-16 cropped frames)
- `cli_y4m_stdin_stdout_pipe` (`ffmpeg` Y4M -> `cu264 encode -i - -o -` -> `cu264 decode -i - -o - --y4m` -> `ffmpeg`, bit-exact)
- `zero_copy_gpu_transcode` (`640×360` cropped NV12 + YUV420p GPU DPB transcode via `cu264_dec_decode_au_device` -> `cu264_enc_encode_device`, 24 frames bit-exact decode)
- `zero_copy_tight_nv12_720p` (`1280×720` in-place `CUdeviceptr` NV12 produces byte-exact identical bitstream vs host `cu264_enc_encode_nv12`)
- `zero_copy_bgra_strided_crop` & `zero_copy_rgba_strided_crop` (`640×360`, pitch `2624`, GPU BT.601 studio swing staging)
- `libx264_baseline_720p_refs3_deblock` (`1280×720`, 24 frames, `refs=3`, deblocking ON, `P_16x8`/`P_8x16`/`P_8x8`/`I_4x4`/`I_16x16`/`P_Skip`)
- `libx264_baseline_640x360_crop_nodeblock` (`640×360` cropped from `368`, 24 frames, `refs=1`, deblocking OFF)
- `libx264_baseline_640x360_crop_refs3_deblock` (`640×360` cropped from `368`, 24 frames, `refs=3`, deblocking ON)
- `cu264_self_main_medium` & `cu264_self_main_superfast` (`1280×720`, 60 frames each, Main Profile `CABAC`)
- `cu264_self_high_medium` & `cu264_self_high_superfast` (`1280×720`, 60 frames each, Constrained High Profile `8×8` + `CABAC`)
- `libx264_main_720p_refs3_deblock`, `libx264_main_640x360_crop_nodeblock`, & `libx264_main_640x360_weightp2_fade` (`profile=main`, `CABAC`, `refs=3`, `P_8x8`, explicit weighted P prediction)
- `libx264_high_720p_8x8_jvt_weightp2` & `libx264_high_640x360_cavlc_8x8` (`profile=high`, `8×8` IDCT, filtered `I_8x8`, JVT scaling matrices, CABAC & CAVLC)
- `libx264_main_640x360_bf3_spatial_weightb`, `libx264_high_720p_bf3_pyramid_temporal`, `libx264_high_640x360_bf3_pyramid_auto_opengop`, `libx264_high_640x360_bf3_cavlc_spatial`, & `explicit_weighted_bipred_idc1_64x16` (`B`-slices, `b-pyramid`, `open-gop`, Spatial/Temporal Direct, explicit/implicit weighted B pred, POC reordering)
- `zero_copy_device_bframe_flush` (`cu264_dec_decode_au_device` + `cu264_dec_flush_device` bit-exact parity on reordered open-GOP `B`-pyramid frames)

---

## Regenerating Embedded PTX

End users do **not** need the CUDA Toolkit (`src/cu264_ptx.h` is checked in). Only regenerate PTX when modifying [`src/cu264_kernels.cu`](../src/cu264_kernels.cu) (`libnvrtc.so` on Linux or `CUDA_PATH` `nvrtc64_*.dll` on Windows):

```bash
make ptx
```
