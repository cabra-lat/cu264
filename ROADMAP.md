# `cu264` Roadmap — H.264 Profiles & Architecture

## Current Status: Baseline / Main / Constrained High, Persistent Wavefronts & Zero-Copy Plugin Ingest

`cu264` currently encodes **H.264 Constrained Baseline, Main, and Constrained High Profile (CABAC I/P + `8×8`)**, decodes **Constrained Baseline, Main & High Profile (`profile_idc = 66 / 77 / 100`, I/P/B slices + `8×8`)**, and supports **Zero-Copy Plugin Texture Ingest**:

- **Constrained Baseline Profile (`profile_idc = 66`):** `constraint_set0_flag = 1`, `constraint_set1_flag = 1`, [`CU264_PROFILE_BASELINE`](include/cu264.h#L69) (`--profile baseline`, default). Removes obsolete error-resilience tools (FMO, ASO, RS) and uses universal `I`/`P` + `CAVLC` syntax compatible across WebRTC, browsers, mobile devices, and desktop players.
- **Main Profile (`profile_idc = 77`):** `constraint_set1_flag = 1`, `entropy_coding_mode_flag = 1`, [`CU264_PROFILE_MAIN`](include/cu264.h#L70) (`--profile main` / OBS `profile` / GStreamer `profile=main` / Python `profile="main"`). Host-side ITU-T Clause 9.3 CABAC encoder + I/P/B decoder (`multi-ref DPB`, `P_8x8` / `B_8x8`, `I_PCM`, explicit `weightp=1/2`, explicit/implicit weighted B pred), keeping zero encoding reordering latency (`B`-frames = 0 on encode).
- **Constrained High Profile Encode (`profile_idc = 100`):** `constraint_set4_flag = 1`, `constraint_set5_flag = 1`, `transform_8x8_mode_flag = 1`, [`CU264_PROFILE_HIGH`](include/cu264.h#L71) (`--profile high` / OBS `high` / GStreamer `profile=high` / Python `profile="high"`). Parallel GPU `8×8` integer DCT/quant/IDCT, `4×4` vs `8×8` RDO, filtered `9`-mode `Intra_8x8`, `8×8` deblocking, and ITU-T Clause 9.3 CABAC `8×8` coding (`last_significant_coeff_flag_8x8` / `coeff_abs_level_minus1_8x8`), with zero B-frame reordering latency.
- **High Profile Decode (`profile_idc = 100`, I/P/B slices + Persistent Wavefronts):** `cu264_dec` supports `transform_8x8_mode_flag`, `8×8` integer IDCT, `9`-mode filtered `Intra_8x8` prediction, SPS/PPS custom `4×4`/`8×8` scaling matrices (`seq_scaling_matrix`/`pic_scaling_matrix`, `second_chroma_qp_index_offset`), `8×8` deblocking rules, full `B`-slice decoding (Spatial/Temporal `B_Direct`, bi-predictive L0+L1 MC, `b-pyramid`, explicit `weighted_bipred_idc = 1` & implicit `= 2`), POC type `0/1/2` DPB frame reordering, `cu264_dec_flush` / `cu264_dec_flush_device` end-of-stream draining under both CABAC and CAVLC, and row-stealing persistent wavefront kernels (`k_dec_intra_persistent` / `k_deblock_dec_persistent`, keeping `*_diag` + CUDA Graph fallbacks).
- **Zero-Copy Plugin Texture Ingest (`obs-cu264` & `gstcu264`):** `libcu264` provides cached CUDA-GL texture/PBO (`cu264_enc_stage_gl_textures`, `cu264_enc_stage_gl_buffer`), Linux `DMA-BUF` external-memory (`cu264_enc_stage_dmabuf`), and Windows D3D11 shared resource/handle (`cu264_enc_stage_d3d11_resource`, `cu264_enc_stage_d3d11_handle`) staging into `CU264_FMT_STAGED` with GPU in-place edge padding (`k_enc_pad_nv12`) and zero new link dependencies. `obs-cu264` advertises `OBS_ENCODER_CAP_PASS_TEXTURE` (`encode_texture2`) with automatic `cu264_h264_soft` rerouting, and `gstcu264` negotiates `video/x-raw(memory:GLMemory)` (`NV12`, `I420`, `RGBA`, `BGRA`) and `memory:DMABuf` with automatic host fallback.

---

## Upcoming Priorities

- *All current Priority 1 roadmap milestones are implemented.* Contributions for future enhancements (e.g. Vulkan external semaphore sync or optional multi-pass B-frame encoding) remain welcome.

---

## Intentionally Deferred / Skipped Profiles

| Profile / Tool | Status | Architectural Reason |
| :--- | :--- | :--- |
| **Encoder `B`-Frames (Main / High)** | Deferred / Low Priority | Breaks zero-latency livestreaming (reordering delay), complicates DPB management, and roughly doubles motion-estimation work on 384-core entry-level GPUs. (Decoder `B`-slice support comes first.) |
| **Standard Baseline (FMO / ASO / RS)** | Skip | Legacy cellular error-resilience features rarely supported by modern decoders and incompatible with fixed macroblock wavefront scheduling. |
| **Extended Profile (`profile_idc = 88`)** | Skip | Superseded across modern ecosystems by Main and High profiles; SP/SI switching and data partitioning add complexity for negligible real-world usage. |
| **Interlaced Coding (`MBAFF` / `PAFF`)** | Skip | Progressive-only compute pipeline; desktop capture, web video, and modern cameras are progressive. |
| **High 10 / 4:2:2 / 4:4:4 (`110 / 122 / 244`)** | Skip (for now) | Niche studio/mastering formats; would require rewriting `NV12`/4:2:0 shared-memory tiles and 8-bit `vabsdiff4.u32.u32.u32.add` SIMD kernels in [`src/cu264_kernels.cu`](src/cu264_kernels.cu). |

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for coding standards (`make test` bit-exactness against `ffmpeg`) if you would like to take on one of these milestones.
