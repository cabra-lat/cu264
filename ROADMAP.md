# `cu264` Roadmap — H.264 Profiles & Architecture

## Current Status: Constrained Baseline (CAVLC) & Main Profile (CABAC)

`cu264` currently encodes and decodes both **H.264 Constrained Baseline Profile** and **Main Profile (I/P + CABAC)**:

- **Constrained Baseline Profile (`profile_idc = 66`):** `constraint_set0_flag = 1`, `constraint_set1_flag = 1`, [`CU264_PROFILE_BASELINE`](include/cu264.h#L69) (`--profile baseline`, default). Removes obsolete error-resilience tools (FMO, ASO, RS) and uses universal `I`/`P` + `CAVLC` syntax compatible across WebRTC, browsers, mobile devices, and desktop players.
- **Main Profile (`profile_idc = 77`):** `constraint_set1_flag = 1`, `entropy_coding_mode_flag = 1`, [`CU264_PROFILE_MAIN`](include/cu264.h#L70) (`--profile main` / OBS `profile` / GStreamer `profile=main` / Python `profile="main"`). Host-side ITU-T Clause 9.3 CABAC encoder + I/P-slice CABAC decoder (including multi-ref DPB, `P_8x8` sub-MBs, `I_PCM`, and identity-weight `pred_weight_table`), keeping zero frame-reordering latency (`B`-frames = 0).

---

## Upcoming Priorities (High ROI)

| Priority | Target | Key Capabilities | Why It Fits `cu264` |
| :--- | :--- | :--- | :--- |
| **1. Decoder: High Profile & `B`-Slices** | `cu264_dec` (`profile_idc = 100`) | `8×8` integer IDCT & `8×8` intra prediction, custom scaling lists, explicit weighted P prediction, and `B`-slice decoding (`B_Direct` / bi-predictive MC) | Builds on Main Profile CABAC to unlock hardware-free CUDA compute decode for virtually all real-world `.mp4`/`.mkv`, YouTube, and Twitch streams on NVDEC-less GPUs (`940MX`, `GT 1030`, MX series). |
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
