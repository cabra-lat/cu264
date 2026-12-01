# `cu264` Roadmap — H.264 Profiles & Architecture

## Current Status: Constrained Baseline, Main & High Profile (I/P)

`cu264` currently encodes and decodes **H.264 Constrained Baseline Profile** and **Main Profile (CABAC I/P)**, and decodes **High Profile (`profile_idc = 100` I/P + `8×8`)**:

- **Constrained Baseline Profile (`profile_idc = 66`):** `constraint_set0_flag = 1`, `constraint_set1_flag = 1`, [`CU264_PROFILE_BASELINE`](include/cu264.h#L69) (`--profile baseline`, default). Removes obsolete error-resilience tools (FMO, ASO, RS) and uses universal `I`/`P` + `CAVLC` syntax compatible across WebRTC, browsers, mobile devices, and desktop players.
- **Main Profile (`profile_idc = 77`):** `constraint_set1_flag = 1`, `entropy_coding_mode_flag = 1`, [`CU264_PROFILE_MAIN`](include/cu264.h#L70) (`--profile main` / OBS `profile` / GStreamer `profile=main` / Python `profile="main"`). Host-side ITU-T Clause 9.3 CABAC encoder + I/P-slice CABAC decoder (including multi-ref DPB, `P_8x8` sub-MBs, `I_PCM`, and explicit weighted P prediction `weightp=1/2`), keeping zero frame-reordering latency (`B`-frames = 0).
- **High Profile Decode (`profile_idc = 100`, I/P slices):** `cu264_dec` supports `transform_8x8_mode_flag`, `8×8` integer IDCT, `9`-mode filtered `Intra_8x8` prediction, SPS/PPS custom `4×4`/`8×8` scaling matrices (`seq_scaling_matrix`/`pic_scaling_matrix`, `second_chroma_qp_index_offset`), and `8×8` deblocking rules under both CABAC and CAVLC.

---

## Upcoming Priorities (High ROI)

| Priority | Target | Key Capabilities | Why It Fits `cu264` |
| :--- | :--- | :--- | :--- |
| **1. Decoder: `B`-Slices (Main & High)** | `cu264_dec` (`B`-slices) | `B_Direct` spatial/temporal MV derivation, bi-predictive L0+L1 MC, implicit/explicit weighted B pred, and POC DPB frame reordering | Completes High Profile playback support for standard `.mp4`/`.mkv`, YouTube, and Twitch bitstreams on NVDEC-less GPUs (`940MX`, `GT 1030`, MX series). |
| **2. Encoder: Constrained High Profile** | `profile_idc = 100` (`constraint_set4_flag = 1`, `constraint_set5_flag = 1`) | `8×8` integer transform (`transform_8x8_mode_flag`), custom quantization matrices, and `8×8` intra prediction (with CABAC, still **zero B-frames**) | Best visual quality upgrade for OBS Studio, GStreamer, and WebRTC: `8×8` transforms parallelize cleanly inside 32/64-thread macroblock kernels while keeping zero-latency frame ordering. |
| **3. Runtime & Zero-Copy Plugins** | Decoder & Plugin I/O | Persistent row-stealing decoder wavefront kernels (`k_dec_intra_persistent` / `k_deblock_dec_persistent`); GPU texture / DMA-BUF / GL PBO zero-copy ingest in OBS & GStreamer plugins | Replaces per-DPB diagonal CUDA Graph iterations with a single persistent launch (matching the encoder) and eliminates CPU frame uploads from compositors. |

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
