# Contributing to `cu264`

Contributions are warmly welcomed—especially around GPU compute optimizations, multimedia framework integrations, and conformance testing.

## Architecture Overview

- `src/cu264_kernels.cu` — Self-contained CUDA C kernels (no external SDK headers required), compiled ahead of time into `src/cu264_ptx.h` (`compute_50`, PTX `.version 7.4` for broad driver compatibility):
  - Encoder: `k_pframe_me` (coarse+fine ME, qpel SATD, `P_16x8`/`P_8x16`, temporal PMV, P-intra), `k_pframe_encode_mb` (qpel MC, 4×4 DCT/quant/IDCT, Variance AQ, JVT-B118 decimation), persistent row-stealing wavefront kernels (`k_iframe_persistent`, `k_iframe_i16_persistent`, `k_p_intra_persistent`, `k_deblock_enc_persistent`), `k_aq_resolve`, plus diagonal `*_diag` fallback kernels.
  - Decoder: `k_dec_inter_mb`, `k_dec_intra_diag`, `k_deblock_dec_diag`, and `k_pack_nv12`.
- `src/cu264_common.c` — Dynamic `dlopen("libcuda.so.1")` Driver API loader (with NixOS `/run/opengl-driver/lib/libcuda.so.1` discovery) + optional CUDA Graph symbols (`cuStreamBeginCapture_v2`, `cuGraphInstantiate_v2`, `cuGraphLaunch`).
- `src/cu264_enc.c` — Encoder v2 host runtime, Annex A `level_idc` selector, smoothed ABR rate controller (`QP 10..51`), CUDA Graph wavefront launcher, and CAVLC / CABAC Annex-B bitstream packer.
- `src/cu264_dec.c` — Decoder v1 RBSP/Slice/CAVLC/CABAC parser, multi-reference DPB manager, per-slot lazy CUDA Graph wavefront launcher (`step = mb_x + 2 * mb_y`), and cropped NV12 output staging.
- `src/cu264_cabac.h` & `src/cu264_cabac_tables.h` — Shared ITU-T Rec. H.264 Clause 9.3 CABAC context initialization tables, arithmetic coder/decoder engines, and block-category state mappings.
- `package.nix` & `flake.nix` — Pure GPL-2.0-or-later NixOS derivation, overlay, and sandbox verification checks.

## Building, Installing & Regenerating PTX

```bash
# Build from checked-in PTX (needs only gcc/make; works without CUDA Toolkit)
make

# Stage or install CLI, libcu264.so, libcu264.a, cu264.h, and cu264.pc
make install PREFIX=/usr/local

# Regenerate src/cu264_ptx.h from src/cu264_kernels.cu (requires libnvrtc.so + NVIDIA GPU)
make ptx

# Run full encoder + decoder bit-exactness suite against ffmpeg & libx264
make test
```

## Coding & Verification Standards

1. Keep zero compiler warnings under `gcc -O3 -Wall -Wextra` and zero NVRTC warnings under `--gpu-architecture=compute_50`.
2. Preserve runtime independence from `libcudart` and toolkit SDK headers.
3. All decoder or encoder conformance changes must pass `make test` (`max_diff Y=0, U=0, V=0` vs `ffmpeg` across self-encoded Constrained Baseline/Main streams and external `libx264` multi-ref / cropped bitstreams).

## High-Impact Areas

See [`ROADMAP.md`](ROADMAP.md) for the full H.264 profile and runtime plan. Immediate high-ROI areas:

- **Decoder High Profile & `B`-Slice support:** Extending [`src/cu264_dec.c`](src/cu264_dec.c) and decoder kernels for `8×8` transforms, explicit weighted P prediction, and `B`-slices so NVDEC-less GPUs can decode virtually all standard `.mp4`/`.mkv` streams.
- **Encoder `8×8` Transforms (Constrained High Profile):** Adding `8×8` integer transforms and `8×8` intra prediction alongside Main Profile CABAC without introducing B-frame reordering latency.
- **Persistent decoder wavefront kernels:** Replacing host/graph step iteration in `k_dec_intra_diag` / `k_deblock_dec_diag` with an in-kernel persistent tile scheduler (`sm_50`).
- **Zero-copy plugin texture ingest:** OpenGL PBO / Vulkan / DMA-BUF / D3D11 interop for OBS Studio and GStreamer pipelines.
