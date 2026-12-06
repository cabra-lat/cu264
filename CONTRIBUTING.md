# Contributing to `cu264`

Contributions are warmly welcomed—especially around GPU compute optimizations, multimedia framework integrations, and conformance testing.

## Architecture Overview

- `src/cu264_kernels.cu` — Self-contained CUDA C kernels (no external SDK headers required), compiled ahead of time into `src/cu264_ptx.h` (`compute_50`, PTX `.version 7.4` for broad driver compatibility):
  - Encoder: `k_pframe_me` (coarse+fine ME, qpel SATD, `P_16x8`/`P_8x16`, temporal PMV, P-intra), `k_pframe_encode_mb` (qpel MC, `4×4`/`8×8` DCT/quant/IDCT & RDO, Variance AQ, JVT-B118 decimation), persistent row-stealing wavefront kernels (`k_iframe_persistent`, `k_iframe_i16_persistent`, `k_p_intra_persistent`, `k_iframe_high_persistent`, `k_iframe_high_fast_persistent`, `k_p_intra_high_persistent`, `k_deblock_enc_persistent`), `k_aq_resolve`, `k_enc_stage_yuv`, `k_enc_stage_rgb32`, `k_enc_pad_nv12`, plus diagonal `*_diag` fallback kernels.
  - Decoder: `k_dec_inter_mb`, `k_dec_intra_persistent`, `k_deblock_dec_persistent`, `k_pack_nv12`, plus `*_diag` fallback kernels.
- `src/cu264_common.c` — Dynamic `dlopen("libcuda.so.1")` / `nvcuda.dll` Driver API loader (with NixOS `/run/opengl-driver/lib/libcuda.so.1` discovery) plus optional CUDA Graph, Event, GL/D3D11 graphics interop, and External Memory symbols.
- `src/cu264_enc.c` — Encoder v2 host runtime, Annex A `level_idc` selector, smoothed ABR rate controller (`QP 10..51`), CUDA Graph / persistent wavefront launcher, zero-copy GL texture/PBO, DMA-BUF, and D3D11 staging helpers, and CAVLC / CABAC Annex-B bitstream packer.
- `src/cu264_dec.c` — Decoder RBSP/Slice/CAVLC/CABAC parser (I/P/B slices, High Profile `8×8` & scaling lists), multi-reference POC `0/1/2` DPB manager with display-order reordering and `cu264_dec_flush*` draining, persistent row-stealing wavefront launcher (with per-slot lazy CUDA Graph `*_diag` fallback), and cropped NV12 output staging.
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
3. All decoder or encoder conformance changes must pass `make test` (`max_diff Y=0, U=0, V=0` vs `ffmpeg` across self-encoded Constrained Baseline/Main/High streams and external `libx264` multi-ref / B-frame / High Profile / cropped bitstreams).

## High-Impact Areas

See [`ROADMAP.md`](ROADMAP.md) for the full H.264 profile and plugin status. Contributions around additional hardware container integrations, Vulkan interop, or rate-control tuning are welcome!
