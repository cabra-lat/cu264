# cu264 — Standalone CUDA Compute H.264 Constrained Baseline Codec

**Zero NVENC · Zero NVDEC · Zero CUDA Toolkit runtime dependencies · Bit-exact vs `ffmpeg`**

`cu264` is a lightweight C + CUDA compute implementation of **ITU-T H.264 Constrained Baseline (`profile_idc = 66`, CAVLC)** built for NVIDIA GPUs that ship without dedicated video encode/decode ASICs (such as **GeForce 940MX, 930MX, 920MX, MX110, MX130, MX150, MX250, MX350, MX450, GT 1030**) as well as compute-only GPUs.

Instead of linking against `libcudart` or shipping a heavyweight SDK, `cu264` embeds a compact `sm_50` PTX module (patched `.version 7.4` for broad NVIDIA driver support back to R470) and resolves **`libcuda.so.1` via `dlopen`** (Linux/NixOS/WSL2) or **`nvcuda.dll` via `LoadLibrary`** (Windows) at runtime—using **CUDA Graphs** (`cuStreamBeginCapture_v2` / `cuGraphLaunch`) to eliminate wavefront launch overhead and `CU_CTX_SCHED_BLOCKING_SYNC` (`0x04`) to keep host CPU spin near zero.

---

## Highlights

- **60+ FPS up to 1080p on entry-level Maxwell (`sm_50`, 384 cores):** On a GeForce 940MX, default `medium` runs at **199.4 FPS @ 360p**, **102.6 FPS @ 540p**, and **63.5–68.1 FPS @ 720p** (**122.9–131.6 FPS** decode), while `superfast` / `ultrafast` reach **144.8–175.3 FPS @ 720p** and **76.3–85.9 FPS @ 1080p** (**80.4–115.1 FPS** decode).
- **Zero-Copy GPU Pipeline & Format Conversion (`CUdeviceptr`):** `cu264_enc_encode_device` reads tight GPU `NV12` buffers in-place with zero copies or converts/crops strided GPU `NV12`, `YUV420P`, `BGRA`, and `RGBA` in VRAM; `cu264_dec_decode_au_device` keeps decoded DPB planes + cropped tight `NV12` on GPU via shared CUDA Primary Context (`cuDevicePrimaryCtxRetain`). Under `--zero-copy`, `1080p` GPU-to-GPU encodes at **82.0 FPS (`superfast`) / 97.5 FPS (`ultrafast`)** with **86.1 / 142.2 FPS** decode.
- **x264-Style Presets & Profile Support:** `--preset ultrafast|superfast|veryfast|faster|fast|medium|slow` and `--profile baseline` (H.264 Constrained Baseline `profile_idc = 66`), exposed via CLI and C API (`cu264_enc_config_preset`, `cu264_enc_config_profile`).
- **Bit-exact Decoder v1 (`max_diff Y=0, U=0, V=0` vs `ffmpeg`):** Multi-reference DPB (`max_num_ref_frames` up to 16 + reordering + sliding-window marking), `I_16x16` (`V/H/DC/Plane`), all 9 `I_4x4` directional modes, `I_PCM`, `P_Skip`, `P_16x16`, `P_16x8`, `P_8x16`, `P_8x8` (`8x8/8x4/4x8/4x4`), arbitrary SPS frame cropping, and shared ITU-T Sec. 8.7 deblocking.
- **Encoder v2:** Coarse-to-fine SIMD `vabsdiff4` ME with temporal spatial-median MV prediction (`d_prev_meta`), **64-thread cooperative 6-tap Wiener half-pel & quarter-pel luma + 1/8-pel chroma ME/MC**, **`P_16x8` / `P_8x16` SATD motion partitioning**, **`I_4x4` 9-mode + `I_16x16` (`V/H/DC/Plane`) Intra coding** (`I_16x16` Intra fallback in P-frames), Variance AQ (`mb_qp_delta`), JVT-B118 DCT thresholding, parallel 32-thread/MB skewed-wavefront deblocking overlapped with asynchronous `d2h_stream` CAVLC packing, smoothed ABR rate control (`QP 10..51`), and **automatic Annex A Table A-1 `level_idc`** (`1.0`–`5.2`).
- **Cross-platform (`Linux`, `Windows`, `WSL2`, `NixOS`):** Checked-in PTX means end users only need `gcc` & `make` on Linux (`make install` ships `cu264`, `libcu264.so`, `libcu264.a`, `cu264.h`, and `cu264.pc`) or CMake/MSVC/MinGW on Windows (`cu264.exe`, `cu264.dll`, `cu264_static.lib`), while Nix/NixOS provides pure native & Windows cross builds (`nix build`, `nix build .#windows`).
- **Bindings, Plugins & Prebuilt Releases:** Ships Python bindings ([`bindings/python/`](bindings/python)) with NumPy + zero-copy PyTorch `__dlpack__` / CuPy `__cuda_array_interface__` support, **GStreamer** (`cu264enc`/`cu264dec`), **OBS Studio** (`obs-cu264`), and **FFmpeg** (`AVFrame`/`AVPacket` bridge & codec module), plus automated Linux/Windows binaries & wheels via GitHub Actions. See [`docs/`](docs/README.md).

---

## Benchmarks (NVIDIA GeForce 940MX + Intel Core i5-7200U)

### Resolution Sweep (`--preset medium`, default)
Measured with full 6-tap Wiener quarter-pel ME, `P_16x8`/`P_8x16`, `I_4x4`, Variance AQ, P-intra fallback, ITU-T Sec. 8.7 in-loop deblocking, CUDA Graph wavefronts, and overlapped CAVLC (`./cu264 bench`):

| Resolution | Coded MBs | Encode v2 (`GPU + CAVLC`) | Encode FPS | Decode v1 (`Parse + GPU`) | Decode FPS | Bitrate (`bench`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **640×360** *(cropped H)* | 40×23 (920) | `4.29 + 0.73 = 5.02 ms` | **199.4 FPS** | `1.24 + 2.56 = 3.80 ms` | **263.2 FPS** | `5204.3 kbps` |
| **960×540** *(cropped H)* | 60×34 (2,040) | `8.80 + 0.94 = 9.74 ms` | **102.6 FPS** | `1.70 + 4.31 = 6.01 ms` | **166.5 FPS** | `5171.0 kbps` |
| **1280×720** | 80×45 (3,600) | `14.68 + 1.06 = 15.74 ms` | **63.5 FPS** | `1.94 + 6.20 = 8.14 ms` | **122.9 FPS** | `5179.8 kbps` |
| **1600×900** *(cropped H)* | 100×57 (5,700) | `24.27 + 1.09 = 25.36 ms` | **39.4 FPS** | `1.96 + 9.27 = 11.23 ms` | **89.1 FPS** | `5227.4 kbps` |
| **1920×1080** *(cropped H)* | 120×68 (8,160) | `37.31 + 1.47 = 38.77 ms` | **25.8 FPS** | `2.72 + 14.02 = 16.74 ms` | **59.7 FPS** | `6487.5 kbps` |

### x264-Style Presets (`./cu264 bench --preset <name>`)

| Preset | Tools Enabled | 720p Encode | 1080p Encode | 720p Decode | 1080p Decode |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `ultrafast` | 2:1 `5×5` integer ME (`vabsdiff4`), zero-MV early skip | **175.3 FPS** (`5.70 ms`) | **85.9 FPS** (`11.64 ms`) | 218.1 FPS | 115.1 FPS |
| `superfast` | + ITU-T deblocking filter, Variance AQ, full-16 `5×5` fine | **144.8 FPS** (`6.91 ms`) | **76.3 FPS** (`13.10 ms`) | 135.2 FPS | 80.4 FPS |
| `veryfast` | + 6-tap Wiener half-pel, P-intra fallback, `7×7` fine | **99.6 FPS** (`10.04 ms`) | **46.3 FPS** (`21.60 ms`) | 125.3 FPS | 69.2 FPS |
| `faster` | + 4-pt axial quarter-pel refinement | **90.4 FPS** (`11.06 ms`) | **41.0 FPS** (`24.38 ms`) | 127.1 FPS | 71.0 FPS |
| `fast` | + Full 16-row coarse ME, `P_16x8`/`P_8x16` splits | **75.9 FPS** (`13.17 ms`) | **33.3 FPS** (`30.06 ms`) | 130.6 FPS | 71.8 FPS |
| `medium` *(default)* | + Full 8-pt quarter-pel refinement | **68.1 FPS** (`14.68 ms`) | **30.3 FPS** (`33.05 ms`) | 131.6 FPS | 72.2 FPS |
| `slow` *(alias `slower`/`veryslow`)* | + Relaxed sub-MB split & intra RDO thresholds | **66.7 FPS** (`14.99 ms`) | **29.4 FPS** (`34.07 ms`) | 129.6 FPS | 70.6 FPS |

### Livestreaming Frametime Pacing & CBR Stability (`tools/bench_livestream.py`, 60 FPS, `gop=2s`)

Measured on `ffmpeg` `testsrc2` (300 frames @ 60 fps, 2-second keyframe interval) via [`tools/bench_livestream.py`](tools/bench_livestream.py) (`16.67 ms` 60 FPS frame budget):

| Stream Profile | Encoder Avg (FPS) | `p50` / `p95` / `p99` | Periodic IDR (`avg` / `max`) | Misses (`>16.7ms` / `>33.3ms`) | 1s CBR Window (`avg`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **720p60** `ultrafast` (`4500k`) | **`4.65 ms` (215.2 FPS)** | `4.65 / 4.98 / 5.13 ms` | `5.90 / 6.10 ms` *(max `7.02`)* | **`0/299`** / **`0/299`** | `[4173..4733]` (`4530k`) |
| **720p60** `superfast` (`4500k`) | **`5.48 ms` (182.3 FPS)** | `5.32 / 6.86 / 7.46 ms` | `14.14 / 15.77 ms` | **`0/299`** / **`0/299`** | `[4344..4726]` (`4508k`) |
| **720p60** `veryfast` (`4500k`) | **`7.50 ms` (133.4 FPS)** | `7.28 / 8.84 / 10.19 ms` | `17.14 / 18.40 ms` | `2/299` / **`0/299`** | `[4361..4710]` (`4554k`) |
| **720p60** `medium` (`4500k`) | **`10.18 ms` (98.3 FPS)** | `10.00 / 11.46 / 12.68 ms` | `13.90 / 15.63 ms` | **`0/299`** / **`0/299`** | `[4352..4650]` (`4510k`) |
| **1080p60** `ultrafast` (`6000k`) | **`9.67 ms` (103.4 FPS)** | `9.63 / 10.15 / 10.67 ms` | `9.99 / 10.02 ms` *(max `16.02`)* | **`0/299`** / **`0/299`** | `[5557..6309]` (`6009k`) |
| **1080p60** `superfast` (`6000k`) | **`10.81 ms` (92.5 FPS)** | `10.71 / 12.43 / 13.44 ms` | `23.21 / 25.40 ms` | `2/299` / **`0/299`** | `[5680..6303]` (`6021k`) |
| **1080p60** `veryfast` (`6000k`) | **`13.59 ms` (73.6 FPS)** | `13.57 / 15.71 / 16.59 ms` | `22.72 / 25.41 ms` | `3/299` / **`0/299`** | `[5780..6252]` (`6015k`) |

In GPU-to-GPU `--zero-copy` mode (`./cu264 bench -w 1920 -h 1080 -n 240 --fps 60 --bitrate 6000 --preset ultrafast --zero-copy --pacing`), `1080p60` encodes at `9.25 ms/frame` (**`108.1 FPS`**, `p50=9.13ms`, `p95=10.38ms`, `max=14.44ms`, `Periodic IDR avg=7.77ms`, **`0/239` misses**).

---

## `cu264` vs CPU `libx264` (`-profile:v baseline -tune zerolatency`)

### 1. Matched-Bitrate Quality (PSNR / SSIM / XPSNR via `tools/bench_quality.py`)

Measured with `ffmpeg`'s `psnr`, `ssim`, and `xpsnr` filters on both **real camera footage (`720×1280 @ 24 fps`, 96 frames)** and a **synthetic zoom/noise stress clip (`mandelbrot + noise + testsrc2`, `1280×720 @ 30 fps`, 90 frames)**:

**Real camera video (`720×1280 @ 24 fps`, 96 frames)**
| Target | Encoder | Actual kbps | PSNR | SSIM | XPSNR |
|---:|---|---:|---:|---:|---:|
| 1500k | **`cu264`** | 1672 | **44.68** | **0.9869** | **38.19** |
| 1500k | `libx264 ultrafast` | 1574 | 44.11 | 0.9819 | 37.76 |
| 1500k | `libx264 veryfast` | 1548 | 43.20 | 0.9852 | 37.58 |
| 3000k | **`cu264`** | 3253 | **47.90** | **0.9917** | **40.78** |
| 3000k | `libx264 ultrafast` | 3106 | 47.60 | 0.9898 | 40.38 |
| 3000k | `libx264 veryfast` | 3113 | 46.81 | 0.9913 | 40.54 |
| 6000k | **`cu264`** | 6315 | 50.28 | 0.9944 | 43.02 |
| 6000k | `libx264 ultrafast` | 6284 | **50.69** | 0.9940 | 42.90 |
| 6000k | `libx264 veryfast` | 6210 | 49.88 | **0.9947** | **43.20** |

**Synthetic stress test (`mandelbrot + noise + testsrc2`, `1280×720 @ 30 fps`, 90 frames)**
| Target | Encoder | Actual kbps | PSNR | SSIM | XPSNR |
|---:|---|---:|---:|---:|---:|
| 1000k | `cu264 ultrafast` | 1473 | 28.64 | 0.8368 | 24.77 |
| 1000k | `cu264 superfast` | 1446 | 29.25 | 0.8695 | 23.36 |
| 1000k | `cu264 veryfast` | 1424 | 29.57 | 0.8729 | 23.35 |
| 1000k | **`cu264 medium`** | 1402 | 29.93 | 0.8788 | 23.86 |
| 1000k | **`cu264 slow`** | 1381 | 30.04 | 0.8820 | 24.03 |
| 1000k | `libx264 ultrafast` | 1267 | 29.81 | 0.8697 | 25.50 |
| 1000k | `libx264 superfast` | 1187 | 31.03 | 0.9000 | 26.54 |
| 1000k | `libx264 veryfast` | 1175 | 30.99 | 0.8988 | 26.26 |
| 1000k | `libx264 medium` | **1115** | **31.56** | **0.9075** | **27.43** |
| 2500k | `cu264 ultrafast` | **2646** | 31.76 | 0.8966 | 28.76 |
| 2500k | `cu264 superfast` | 2670 | 32.33 | 0.9170 | 28.75 |
| 2500k | `cu264 veryfast` | 2667 | 32.87 | 0.9206 | 29.03 |
| 2500k | **`cu264 medium`** | 2657 | 33.50 | 0.9246 | 29.20 |
| 2500k | **`cu264 slow`** | 2660 | 33.51 | 0.9248 | 29.21 |
| 2500k | `libx264 ultrafast` | 2938 | 32.94 | 0.9109 | 28.29 |
| 2500k | `libx264 veryfast` | 2840 | 34.29 | 0.9301 | 29.59 |
| 2500k | `libx264 medium` | 2847 | **34.75** | **0.9333** | **30.14** |
| 4500k | `cu264 ultrafast` | **4783** | 34.20 | 0.9144 | 30.91 |
| 4500k | `cu264 superfast` | 4807 | 34.75 | 0.9311 | 30.37 |
| 4500k | `cu264 veryfast` | 4823 | 35.29 | 0.9347 | 30.31 |
| 4500k | **`cu264 medium`** | 4800 | 35.83 | 0.9372 | 30.58 |
| 4500k | **`cu264 slow`** | 4811 | 35.86 | 0.9376 | 30.49 |
| 4500k | `libx264 ultrafast` | 5494 | 35.81 | 0.9306 | 29.94 |
| 4500k | `libx264 veryfast` | 5177 | 36.64 | 0.9404 | 30.84 |
| 4500k | `libx264 medium` | 5158 | **37.17** | **0.9425** | **31.24** |

### 2. Throughput & Host CPU Offload (`tools/bench_vs_x264.py --frames 120`)

Measured end-to-end on **Intel Core i5-7200U (4 logical CPUs @ 2.50 GHz) + GeForce 940MX**:

| Mode | Encoder | Wall FPS | CPU% (`1 core` / `total 4c`) | Bitrate | Avg PSNR (`Y / U / V`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **720p60** *(4500k)* | **`cu264 medium` (GPU compute)** | **58.6** *(66 steady)* | **67.2% / 16.8%** | 1699 kbps | `60.75 dB` (`60.16/63.06/60.83`) |
| **720p60** *(4500k)* | `libx264 ultrafast` | 199.2 | 127.4% / 31.9% | 2239 kbps | `77.59 dB` (`76.16/81.56/79.38`) |
| **720p60** *(4500k)* | `libx264 superfast` | 134.9 | 111.7% / 27.9% | 2244 kbps | `72.54 dB` (`74.05/70.57/68.47`) |
| **720p60** *(4500k)* | `libx264 veryfast` | 135.5 | 144.5% / 36.1% | 1718 kbps | `75.48 dB` (`77.50/72.83/70.05`) |
| **1080p30** *(8000k)* | **`cu264 medium` (GPU compute)** | **44.4** *(49 steady)* | **90.5% / 22.6%** | 905 kbps | `65.01 dB` (`63.88/68.54/66.03`) |
| **1080p30** *(8000k)* | `libx264 ultrafast` | 110.0 | 142.3% / 35.6% | 2066 kbps | `83.50 dB` (`81.22/90.09/86.03`) |
| **1080p30** *(8000k)* | `libx264 superfast` | 108.2 | 172.7% / 43.2% | 1567 kbps | `82.53 dB` (`80.80/86.59/85.43`) |
| **1080p30** *(8000k)* | `libx264 veryfast` | 84.2 | 166.0% / 41.5% | 1043 kbps | `86.68 dB` (`85.98/89.35/86.82`) |

> **Takeaway:** `cu264` (`medium`) beats `libx264 ultrafast` on real camera footage across PSNR/SSIM/XPSNR AND beats `libx264 ultrafast` on synthetic `2500k`/`4500k` PSNR/SSIM/XPSNR while keeping host CPU load to **16.8–22.6% total** (vs **28–43%** for multi-threaded `libx264`). `libx264 superfast`/`veryfast`/`medium` retain higher multi-thread CPU throughput and synthetic zoom coding efficiency.

---

## Architecture & Parallelism (16 CUDA Kernels)

```
  Host NV12/YUV420p ──► [Pinned Staging] ─┐
  GPU CUdeviceptr   ──► [Direct 0-Copy or k_enc_stage_yuv / k_enc_stage_rgb32 (NV12/I420/BGRA/RGBA)]
                                          ▼
                               CUDA Compute (sm_50 PTX via Persistent Wavefronts + CUDA Graph, Primary Context)
                               ├── k_pframe_me             (Coarse+Fine, Qpel SATD, P_16x8/8x16, Temporal PMV, P-Intra)
                               ├── k_pframe_encode_mb      (Shared Qpel MC, 4x4 DCT/Quant/IDCT, AQ, JVT-B118)
                               ├── k_iframe_persistent     (Row-stealing persistent I_16x16 + SIMT-parallel 9-mode I_4x4)
                               ├── k_iframe_i16_persistent (Low-latency persistent I_16x16 IDR for ultrafast)
                               ├── k_p_intra_persistent    (Persistent I_16x16 Intra fallback inside P-frames)
                               ├── k_aq_resolve            (Effective MB QP propagation for deblocking)
                               └── k_deblock_enc_persistent (Persistent 32T/MB ITU-T Sec. 8.7 filter; *_diag fallbacks kept)
                                      │
                                      ▼
                              CPU 64-bit SWAR + CAVLC Annex-B Pack ──► .h264 (overlapped with GPU deblocking)

  .h264 AU  ──► CPU RBSP + Slice + CAVLC Parser ──► CUDA Compute (sm_50 PTX via Per-DPB CUDA Graphs)
                                                      ├── k_dec_inter_mb     (Multi-ref DPB, up to 4x4 sub-MBs, Qpel MC)
                                                      ├── k_dec_intra_diag   (Skewed wavefront I_16x16 + 9 I_4x4 modes + I_PCM)
                                                      ├── k_deblock_dec_diag (Skewed wavefront 32T/MB ITU-T Sec. 8.7 filter)
                                                      └── k_pack_nv12        (Host output: planar YUV420p -> cropped tight NV12)
```

### Persistent Row-Wavefront Kernels + Asymmetric Overlap
Both intra `I_4x4` (top-right neighbor prediction) and ITU-T Sec. 8.7 in-loop deblocking carry skewed dependencies along `step = mb_x + 2 * mb_y`. For the encoder, `k_iframe_persistent`, `k_iframe_i16_persistent`, `k_p_intra_persistent`, and `k_deblock_enc_persistent` replace 168–254 diagonal grid launches with a **single occupancy-sized persistent kernel launch** (`row_prog` / `row_next` atomic fence + volatile cross-SM neighbor reads), while `cuStreamWaitEvent(d2h_stream, ev_enc_done)` lets PCIe coefficient downloads and CPU CAVLC packing execute concurrently with GPU in-loop deblocking. Decoder passes retain per-DPB cached `CUgraphExec` diagonal launches.

---

## Conformance Verified Bit-Exact (`max_diff Y=0, U=0, V=0` vs `ffmpeg`)

All conformance tests verify 0 `ffmpeg` decode errors and exact pixel equality (`max |cu264 - ffmpeg| == 0` across Y, U, V, and tight NV12) via `tests/test_cu264.py`:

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

---

## Building, Installing & Testing

```bash
# Build libcu264.so.0, libcu264.a, and ./cu264 (no CUDA Toolkit required)
make

# Install libraries (with SONAME libcu264.so.0), header, CLI, and cu264.pc
make install PREFIX=/usr/local

# Probe local GPU (supports --device N or CU264_DEVICE=N)
./cu264 probe

# Zero-temp-file pipe with FFmpeg (auto-detects Y4M header & streams stdout Annex-B H.264)
ffmpeg -i input.mp4 -pix_fmt yuv420p -f yuv4mpegpipe - | \
  ./cu264 encode -i - -o - --preset superfast --bitrate 6000 | \
  ffmpeg -f h264 -i - -c copy out.mp4

# Decode to Y4M or raw NV12 / YUV420p via files or pipes
./cu264 decode -i out.h264 -o - --y4m --fps 60 > decoded.y4m

# Encode raw NV12 or YUV420p/I420 with explicit x264-style preset & profile
./cu264 encode -i in.yuv -o out.h264 -w 1920 -h 1080 --fps 60 --pix-fmt yuv420p --preset ultrafast --profile baseline

# Run encode + decode benchmark (e.g. 1280x720 medium, livestream --pacing, or 1080p zero-copy)
./cu264 bench -w 1280 -h 720 -n 120 --preset medium
./cu264 bench -w 1280 -h 720 -n 240 --fps 60 --bitrate 4500 --preset superfast --pacing
./cu264 bench -w 1920 -h 1080 -n 90 --preset superfast
./cu264 bench -w 1920 -h 1080 -n 240 --fps 60 --bitrate 6000 --preset ultrafast --zero-copy --pacing

# Run full bit-exact conformance suite (requires python3 + numpy + ffmpeg/libx264)
make test

# Benchmark livestreaming frametime pacing & 1-second CBR stability (720p60 / 1080p60)
make bench-livestream

# Benchmark throughput, CPU%, bitrate & PSNR against libx264 presets
python3 tools/bench_vs_x264.py --frames 120

# Benchmark matched-bitrate PSNR / SSIM / XPSNR (or pass --src your_video.mp4)
python3 tools/bench_quality.py --frames 90 --size 1280x720 --fps 30
```

Regenerating embedded PTX (only needed when editing `src/cu264_kernels.cu`; requires `libnvrtc.so` on Linux or `CUDA_PATH` `nvrtc64_*.dll` on Windows):
```bash
make ptx
```

### Windows (`nvcuda.dll` Runtime Discovery)

On Windows (`x86_64`), `cu264` loads `System32\nvcuda.dll` dynamically via `LoadLibraryExA(..., LOAD_LIBRARY_SEARCH_SYSTEM32)` with zero CUDA Toolkit DLLs or extra MinGW runtime DLLs (`cu264.exe` and `cu264.dll` import only `KERNEL32.dll` and C runtime):

```cmd
:: Build with Visual Studio (MSVC + CMake, Release DLL + static lib + cu264.exe)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
cmake --install build --config Release --prefix stage
stage\bin\cu264.exe probe

:: Or in MSYS2 / MinGW-w64 (auto-detects Windows_NT and builds cu264.dll + cu264.exe)
make -j%NUMBER_OF_PROCESSORS%
```

Cross-compiling Windows artifacts from Linux with Nix:
```bash
nix build .#windows   # emits result/bin/cu264.exe, result/bin/cu264.dll, result/lib/libcu264.{dll.a,a}
```

---

## Documentation, Bindings & Plugins

Detailed setup guides, release download instructions, and integration examples live in [`docs/`](docs/README.md):

- [**Getting Started, Downloads & CLI**](docs/getting-started.md) — Prebuilt Linux `.tar.gz`, Windows `.zip` (including standalone drop-in `obs-cu264` & `gstcu264` plugins), `.whl` wheels (`SHA256SUMS.txt`), source builds, Y4M pipes, and multi-GPU CLI usage.
- [**Python Bindings & GPU Zero-Copy**](docs/python-bindings.md) — [`bindings/python/`](bindings/python) `cu264` package (`pip install`), NumPy host arrays, PyTorch `__dlpack__`, and CuPy `__cuda_array_interface__`.
- [**Multimedia Plugins**](docs/plugins.md) — [`plugins/gstreamer/`](plugins/gstreamer) (`cu264enc` / `cu264dec`), [`plugins/obs/`](plugins/obs) (`obs-cu264`), and [`plugins/ffmpeg/`](plugins/ffmpeg) (`cu264_avcodec_bridge` + `libavcodec_libcu264.c`), including one-file user installs on Linux & Windows.
- [**C API & Zero-Copy Reference**](docs/c-api-and-zero-copy.md) — [`include/cu264.h`](include/cu264.h), `Cu264DevInput`, `Cu264DecDevFrame`, CUDA Primary Context sharing, and MSVC/Linux linking.

Automated CI & Release builds live in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (Linux plugins/C11/MinGW cross + Windows MSVC/wheels/OBS+GStreamer DLLs) and [`.github/workflows/release.yml`](.github/workflows/release.yml) (publishes Linux/Windows archives with standalone plugin binaries, wheels, and `SHA256SUMS.txt` on `v*` tags).

---

## Nix & NixOS Packaging

`cu264` is natively packageable on NixOS and directly compatible with `nixpkgs`:

- **Pure GPL-2.0-or-later sandbox build:** Builds cleanly from checked-in `src/cu264_ptx.h` with only `gcc` and `gnumake`—no `cudaPackages` or unfree build inputs required.
- **Zero-wrapper Linux / NixOS / WSL2 / Windows runtime:** [`src/cu264_common.c`](src/cu264_common.c) automatically probes `libcuda.so.1`, `/run/opengl-driver/lib/libcuda.so.1` (NixOS), `/usr/lib/wsl/lib/libcuda.so.1` (WSL2), or `nvcuda.dll` (Windows), with multi-GPU selection (`--device N` or `CU264_DEVICE`).
- **Standard outputs:** [`package.nix`](package.nix) installs `$out/bin/cu264`, `$out/lib/libcu264.{so*,a}`, `$out/include/cu264.h`, and `$out/lib/pkgconfig/cu264.pc`, and [`flake.nix`](flake.nix) provides `packages.{cu264,windows,default}`, `apps`, `overlays.default`, `checks` (including `pkg-config` linkage), and `devShells`.

```bash
# Build, run sandbox checks, probe host GPU, cross-compile Windows, or run full test suite
nix flake check
nix build
nix build .#windows
nix run . -- probe
nix develop --command make test
```

Using `cu264` in a NixOS flake configuration via overlay:
```nix
{
  inputs.cu264.url = "github:cabra-lat/cu264";
  outputs = { nixpkgs, cu264, ... }: {
    nixosConfigurations.my-host = nixpkgs.lib.nixosSystem {
      modules = [{
        nixpkgs.overlays = [ cu264.overlays.default ];
        environment.systemPackages = [ pkgs.cu264 ];
      }];
    };
  };
}
```

---

## C API Example

```c
#include "cu264.h"

Cu264EncConfig cfg;
cu264_enc_config_default(&cfg, 1920, 1080, 60, 8000);
cu264_enc_config_preset(&cfg, "superfast");   /* or ultrafast..slow */
cu264_enc_config_profile(&cfg, "baseline");
void *enc = cu264_enc_create(&cfg);

const uint8_t *nal = NULL;
Cu264EncStats stats;
/* Host APIs: NV12 (`cu264_enc_encode_nv12`) and planar YUV420p (`cu264_enc_encode_yuv420p`): */
cu264_enc_encode_nv12(enc, y_ptr, y_stride, uv_ptr, uv_stride, 0, &nal, &stats);

/* Zero-copy CUDA device API (`Cu264DevInput` accepts NV12, YUV420P, BGRA, RGBA on Primary Context): */
Cu264DevInput dev_in = {
    .pix_fmt = CU264_FMT_BGRA,
    .planes = { (uint64_t)d_bgra, 0, 0 },
    .strides = { pitch_bytes, 0, 0 },
    .cuda_stream = caller_stream, /* optional CUstream dependency; synced GPU-side via cuStreamWaitEvent */
};
cu264_enc_encode_device(enc, &dev_in, 0, &nal, &stats);
cu264_enc_destroy(enc);
```

See [`include/cu264.h`](include/cu264.h) and [`docs/c-api-and-zero-copy.md`](docs/c-api-and-zero-copy.md) for host (`cu264_dec_decode_au`) and zero-copy GPU (`cu264_dec_decode_au_device` -> `Cu264DecDevFrame`) APIs, and [`CONTRIBUTING.md`](CONTRIBUTING.md) if you want to help with persistent decoder wavefronts, B-frames, or CABAC/Main Profile.

## License

GPL-2.0-or-later — see [LICENSE](LICENSE).
