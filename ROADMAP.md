# `cu264` Roadmap — H.264 Profiles & Architecture

## Current Status: Constrained Baseline Profile (CBP)

`cu264` currently encodes and decodes **H.264 Constrained Baseline Profile** (`profile_idc = 66`, `constraint_set0_flag = 1`, `constraint_set1_flag = 1`, [`CU264_PROFILE_BASELINE`](include/cu264.h#L63)):

- **Subset of Baseline:** Removes three obsolete error-resilience tools from standard Baseline—Flexible Macroblock Ordering (FMO), Arbitrary Slice Ordering (ASO), and Redundant Slices (RS).
- **Maximum Compatibility:** Under H.264 signaling rules (including RFC 6184), Constrained Baseline uses only coding tools common across **Baseline, Main, and Extended** profiles (`I` and `P` slices + CAVLC entropy coding), making streams universally decodable across browsers, WebRTC, mobile devices, and desktop players.
- **Zero-Latency GPU Fit:** No frame reordering (`B`-frames = 0) and regular raster macroblock rows map directly to `cu264`'s `sm_50` CUDA compute wavefronts without adding DPB delay.

---

## Upcoming Priorities (High ROI)

| Priority | Target | Key Capabilities | Why It Fits `cu264` |
| :--- | :--- | :--- | :--- |
| **1. Decoder: Main & High Profile** | `cu264_dec` (`profile_idc = 77 / 100`) | CABAC parsing (`entropy_coding_mode_flag = 1`), `8×8` integer IDCT & `8×8` intra prediction, custom scaling lists, `B`-slice decoding (`B_Direct` / bi-predictive MC) | Unlocks hardware-free CUDA compute decode for almost all real-world `.mp4`/`.mkv`, YouTube, and Twitch bitstreams on NVDEC-less GPUs (`940MX`, `GT 1030`, MX series). |
| **2. Encoder: Main Profile (CABAC)** | `profile_idc = 77` | Host-side Context-Adaptive Binary Arithmetic Coding (`CABAC`) as an optional entropy coder alongside CAVLC | ~10–15% bitrate/quality efficiency gain at equal QP without altering ME or P-frame latency. Bit-serial CABAC stays on CPU, overlapped with GPU in-loop deblocking via `d2h_stream` + `ev_enc_done`. |
| **3. Encoder: Constrained High Profile** | `profile_idc = 100` (`constraint_set4_flag = 1`, `constraint_set5_flag = 1`) | `8×8` integer transform (`transform_8x8_mode_flag`), custom quantization matrices, and `8×8` intra prediction (with CABAC, still **zero B-frames**) | Best visual quality upgrade for OBS Studio, GStreamer, and WebRTC: `8×8` transforms parallelize cleanly inside 32/64-thread macroblock kernels while keeping zero-latency frame ordering. |
| **4. Runtime & Zero-Copy Plugins** | Decoder & Plugin I/O | Persistent row-stealing decoder wavefront kernels (`k_dec_intra_persistent` / `k_deblock_dec_persistent`); GPU texture / DMA-BUF / GL PBO zero-copy ingest in OBS & GStreamer plugins | Replaces per-DPB diagonal CUDA Graph iterations with a single persistent launch (matching the encoder) and eliminates CPU frame uploads from compositors. |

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
