# cu264 — Standalone CUDA Compute H.264 Constrained Baseline Codec

**Zero NVENC · Zero NVDEC · Zero CUDA Toolkit runtime dependencies · Bit-exact vs `ffmpeg`**

`cu264` is a lightweight C + CUDA compute implementation of **ITU-T H.264 Constrained Baseline (`profile_idc = 66`, CAVLC)** built for NVIDIA GPUs that ship without dedicated video encode/decode ASICs (such as **GeForce 940MX, 930MX, 920MX, MX110, MX130, MX150, MX250, MX350, MX450, GT 1030**) as well as compute-only GPUs.

Instead of linking against `libcudart` or shipping a heavyweight SDK, `cu264` embeds a compact `sm_50` PTX module (patched `.version 7.4` for broad NVIDIA driver support back to R470) and resolves **`libcuda.so.1` dynamically at runtime via `dlopen`**—using **CUDA Graphs** (`cuStreamBeginCapture_v2` / `cuGraphLaunch`) to eliminate wavefront launch overhead and `CU_CTX_SCHED_BLOCKING_SYNC` (`0x04`) to keep host CPU spin near zero.

---

## Highlights

- **Real-time on entry-level Maxwell (`sm_50`, 384 cores):** **162.6 FPS encode / 281.0 FPS decode at 360p**, **100.2 FPS encode / 197.0 FPS decode at 480p**, and **53.1 FPS encode / 127.3 FPS decode at 720p** (plus **34.1 / 90.8 FPS** at 900p and **24.0 / 67.1 FPS** at 1080p) on a GeForce 940MX.
- **Bit-exact Decoder v1 (`max_diff Y=0, U=0, V=0` vs `ffmpeg`):** Multi-reference DPB (`max_num_ref_frames` up to 16 + reordering + sliding-window marking), `I_16x16` (`V/H/DC/Plane`), all 9 `I_4x4` directional modes, `I_PCM`, `P_Skip`, `P_16x16`, `P_16x8`, `P_8x16`, `P_8x8` (`8x8/8x4/4x8/4x4`), arbitrary SPS frame cropping, and shared ITU-T Sec. 8.7 deblocking.
- **Encoder v2:** Hierarchical 4:1 coarse + 1:1 fine integer ME with temporal spatial-median MV prediction (`d_prev_meta`), **64-thread cooperative 6-tap Wiener half-pel & quarter-pel luma + 1/8-pel chroma ME/MC**, **`P_16x8` / `P_8x16` SATD motion partitioning** (ITU-T 8.4.1.3.1 directional MV prediction), **`I_4x4` 9-mode + `I_16x16` (`V/H/DC/Plane`) Intra coding** (`I_16x16` Intra fallback in P-frames), Variance AQ (`mb_qp_delta`), JVT-B118 DCT thresholding, parallel 32-thread/MB skewed-wavefront deblocking, smoothed ABR rate control (`QP 10..51`), and **automatic Annex A Table A-1 `level_idc`** (`1.0`–`5.2`).
- **Build anywhere & NixOS-ready:** Checked-in PTX means end users only need `gcc` & `make` (`make install` ships `cu264`, `libcu264.so`, `libcu264.a`, `cu264.h`, and `cu264.pc`), and Nix/NixOS users can build purely from source (`package.nix` / `flake.nix`, GPL-2.0-or-later) with automatic `/run/opengl-driver/lib/libcuda.so.1` discovery at runtime.

---

## Benchmarks (NVIDIA GeForce 940MX + Intel Core i5-7200U)

Measured with the GPU idle under 6-tap Wiener quarter-pel ME, `P_16x8`/`P_8x16`, `I_4x4`, Variance AQ, P-intra fallback, ITU-T Sec. 8.7 in-loop deblocking, and CUDA Graph wavefront capture enabled (`./cu264 bench`):

| Resolution | Coded MBs | Encode v2 (`GPU + CAVLC`) | Encode FPS | Decode v1 (`Parse + GPU`) | Decode FPS | Bitrate (`bench`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **640×360** *(cropped H)* | 40×23 (920) | `5.50 + 0.65 = 6.15 ms` | **162.6 FPS** | `1.15 + 2.41 = 3.56 ms` | **281.0 FPS** | `5203.8 kbps` |
| **854×480** *(cropped W)* | 54×30 (1,620) | `9.21 + 0.77 = 9.98 ms` | **100.2 FPS** | `1.41 + 3.67 = 5.08 ms` | **197.0 FPS** | `5274.6 kbps` |
| **1280×720** | 80×45 (3,600) | `17.86 + 0.96 = 18.82 ms` | **53.1 FPS** | `1.84 + 6.02 = 7.85 ms` | **127.3 FPS** | `5179.1 kbps` |
| **1600×900** *(cropped H)* | 100×57 (5,700) | `28.28 + 1.05 = 29.33 ms` | **34.1 FPS** | `2.06 + 8.96 = 11.01 ms` | **90.8 FPS** | `5425.4 kbps` |
| **1920×1080** *(cropped H)* | 120×68 (8,160) | `40.30 + 1.30 = 41.60 ms` | **24.0 FPS** | `2.36 + 12.55 = 14.91 ms` | **67.1 FPS** | `6490.3 kbps` |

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
| 1000k | `cu264` | 1394 | 29.93 | 0.8789 | 23.85 |
| 1000k | `libx264 ultrafast` | 1267 | 29.81 | 0.8697 | 25.50 |
| 1000k | `libx264 veryfast` | 1175 | **30.99** | **0.8988** | **26.26** |
| 2500k | `cu264` | **2657** | 33.50 | 0.9246 | 29.20 |
| 2500k | `libx264 ultrafast` | 2938 | 32.94 | 0.9109 | 28.29 |
| 2500k | `libx264 veryfast` | 2840 | **34.29** | **0.9301** | **29.59** |
| 4500k | `cu264` | **4803** | 35.84 | 0.9372 | 30.59 |
| 4500k | `libx264 ultrafast` | 5494 | 35.81 | 0.9306 | 29.94 |
| 4500k | `libx264 veryfast` | 5177 | **36.64** | **0.9404** | **30.84** |
| 8000k | `cu264` | **8618** | 38.56 | 0.9461 | **31.82** |
| 8000k | `libx264 ultrafast` | 9660 | **38.80** | 0.9417 | 31.43 |
| 8000k | `libx264 veryfast` | 8833 | 38.60 | **0.9467** | 31.68 |

### 2. Throughput & Host CPU Offload (`tools/bench_vs_x264.py --frames 120`)

Measured end-to-end on **Intel Core i5-7200U (4 logical CPUs @ 2.50 GHz) + GeForce 940MX**:

| Mode | Encoder | Wall FPS | CPU% (`1 core` / `total 4c`) | Bitrate | Avg PSNR (`Y / U / V`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **720p60** *(4500k)* | **`cu264` (GPU compute)** | **46.4** *(54 steady)* | **63.7% / 15.9%** | 1633 kbps | `60.76 dB` (`60.17/63.05/60.81`) |
| **720p60** *(4500k)* | `libx264 ultrafast` | 144.9 | 101.6% / 25.4% | 2204 kbps | `77.73 dB` (`76.28/81.60/79.66`) |
| **720p60** *(4500k)* | `libx264 superfast` | 113.1 | 103.3% / 25.8% | 2247 kbps | `72.47 dB` (`74.03/70.40/68.34`) |
| **720p60** *(4500k)* | `libx264 veryfast` | 133.6 | 148.6% / 37.2% | 1710 kbps | `75.54 dB` (`77.54/72.94/70.12`) |
| **1080p30** *(8000k)* | **`cu264` (GPU compute)** | **25.7** *(29 steady)* | **87.8% / 22.0%** | 898 kbps | `65.02 dB` (`63.88/68.58/66.04`) |
| **1080p30** *(8000k)* | `libx264 ultrafast` | 152.2 | 200.2% / 50.0% | 2043 kbps | `83.47 dB` (`81.20/90.03/86.02`) |
| **1080p30** *(8000k)* | `libx264 superfast` | 129.3 | 233.0% / 58.2% | 1567 kbps | `82.54 dB` (`80.80/86.58/85.44`) |
| **1080p30** *(8000k)* | `libx264 veryfast` | 109.7 | 229.6% / 57.4% | 1044 kbps | `86.66 dB` (`85.97/89.30/86.80`) |

> **Takeaway:** `cu264` beats `libx264 ultrafast` (and `veryfast` at 1500k/3000k) on real camera footage while cutting host CPU load to **16–22% total (single-core CAVLC entropy packing)** vs **41–58%** for multi-threaded `libx264`, giving NVENC-less GPUs hardware-offloaded encoding without sacrificing perceptual quality. Meanwhile `libx264` retains higher CPU throughput and coding efficiency on synthetic multi-scale zoom patterns (`mandelbrot`).

---

## Architecture & Parallelism (10 CUDA Kernels)

```
  NV12 Frame ──► [Pinned Host Staging] ──► CUDA Compute (sm_50 PTX via CUDA Graph)
                                             ├── k_pframe_me        (Coarse+Fine, Qpel SATD, P_16x8/8x16, Temporal PMV, P-Intra)
                                             ├── k_pframe_encode_mb (Shared Qpel MC, 4x4 DCT/Quant/IDCT, AQ, JVT-B118)
                                             ├── k_iframe_diag      (Knight wavefront I_16x16 V/H/DC/Plane + 9 I_4x4 modes)
                                             ├── k_p_intra_diag     (I_16x16 V/H/DC/Plane Intra fallback inside P-frames)
                                             ├── k_aq_resolve       (Effective MB QP propagation for deblocking)
                                             └── k_deblock_enc_diag (Skewed wavefront 32T/MB ITU-T Sec. 8.7 filter)
                                                    │
                                                    ▼
                                            CPU CAVLC Annex-B Pack ──► .h264 (Annex A level_idc 1.0..5.2)

  .h264 AU  ──► CPU RBSP + Slice + CAVLC Parser ──► CUDA Compute (sm_50 PTX via Per-DPB CUDA Graphs)
                                                      ├── k_dec_inter_mb     (Multi-ref DPB, up to 4x4 sub-MBs, Qpel MC)
                                                      ├── k_dec_intra_diag   (Skewed wavefront I_16x16 + 9 I_4x4 modes + I_PCM)
                                                      ├── k_deblock_dec_diag (Skewed wavefront 32T/MB ITU-T Sec. 8.7 filter)
                                                      └── k_pack_nv12        (Planar YUV420p -> cropped tight NV12)
```

### Skewed Wavefront (`step = mb_x + 2 * mb_y`) + CUDA Graphs
Both intra `I_4x4` (top-right neighbor prediction) and ITU-T Sec. 8.7 in-loop deblocking carry spatial dependencies that collide under naive `mb_x + mb_y` diagonals (`MB(33,1)` vs `MB(34,0)`). Scheduling macroblocks along `step = mb_x + 2 * mb_y` guarantees left (`step - 1`), top (`step - 2`), top-left (`step - 3`), and top-right (`step - 1`) blocks are already completed. Capturing each wavefront schedule into cached `CUgraphExec` objects collapses sequential kernel launches into a single `cuGraphLaunch`.

---

## Conformance Verified Bit-Exact (`max_diff Y=0, U=0, V=0` vs `ffmpeg`)

All conformance tests verify 0 `ffmpeg` decode errors and exact pixel equality (`max |cu264 - ffmpeg| == 0` across Y, U, V, and tight NV12) via `tests/test_cu264.py`:

- `cu264_enc` (`1280×720`, 120 frames, deblocking ON & OFF, qpel + P-intra fallback)
- `cu264_self_deblock` (`1280×720`, 120 frames, deblocking ON)
- `cu264_self_nodeblock` (`1280×720`, 120 frames, deblocking OFF)
- `libx264_baseline_720p_refs3_deblock` (`1280×720`, 24 frames, `refs=3`, deblocking ON, `P_16x8`/`P_8x16`/`P_8x8`/`I_4x4`/`I_16x16`/`P_Skip`)
- `libx264_baseline_640x360_crop_nodeblock` (`640×360` cropped from `368`, 24 frames, `refs=1`, deblocking OFF)
- `libx264_baseline_640x360_crop_refs3_deblock` (`640×360` cropped from `368`, 24 frames, `refs=3`, deblocking ON)

---

## Building, Installing & Testing

```bash
# Build libcu264.so, libcu264.a, and ./cu264 (no CUDA Toolkit required)
make

# Install libraries, header, CLI, and cu264.pc (supports DESTDIR & PREFIX)
make install PREFIX=/usr/local

# Probe local GPU, Driver API load, and all 10 PTX kernels
./cu264 probe

# Run encode + decode benchmark (e.g. 1280x720 x 120 frames)
./cu264 bench -w 1280 -h 720 -n 120

# Run full bit-exact conformance suite (requires python3 + numpy + ffmpeg/libx264)
make test

# Benchmark throughput, CPU%, bitrate & PSNR against libx264 presets
python3 tools/bench_vs_x264.py --frames 120

# Benchmark matched-bitrate PSNR / SSIM / XPSNR (or pass --src your_video.mp4)
python3 tools/bench_quality.py --frames 90 --size 1280x720 --fps 30
```

Regenerating embedded PTX (only needed when editing `src/cu264_kernels.cu`; requires `libnvrtc.so`):
```bash
make ptx
```

---

## Nix & NixOS Packaging

`cu264` is natively packageable on NixOS and directly compatible with `nixpkgs`:

- **Pure GPL-2.0-or-later sandbox build:** Builds cleanly from checked-in `src/cu264_ptx.h` with only `gcc` and `gnumake`—no `cudaPackages` or unfree build inputs required.
- **Zero-wrapper NixOS GPU runtime:** [`src/cu264_common.c`](src/cu264_common.c) automatically probes `/run/opengl-driver/lib/libcuda.so.1` via `dlopen`, so the packaged binary works out of the box on NixOS hosts without `LD_LIBRARY_PATH` overrides.
- **Standard outputs:** [`package.nix`](package.nix) installs `$out/bin/cu264`, `$out/lib/libcu264.{so,a}`, `$out/include/cu264.h`, and `$out/lib/pkgconfig/cu264.pc`, and [`flake.nix`](flake.nix) provides `packages`, `apps`, `overlays.default`, `checks` (including `pkg-config` linkage), and `devShells`.

```bash
# Build, run sandbox checks, probe host GPU, or run full test suite via Nix Flakes
nix flake check
nix build
nix run . -- probe
nix develop --command make test
```

Using `cu264` in a NixOS flake configuration via overlay:
```nix
{
  inputs.cu264.url = "github:<owner>/cu264";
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
cu264_enc_config_default(&cfg, 1280, 720, 60, 4500);
void *enc = cu264_enc_create(&cfg);

const uint8_t *nal = NULL;
Cu264EncStats stats;
cu264_enc_encode_nv12(enc, y_ptr, y_stride, uv_ptr, uv_stride, 0, &nal, &stats);
cu264_enc_destroy(enc);
```

See [include/cu264.h](include/cu264.h) for both Encoder and Decoder APIs (`cu264_dec_create`, `cu264_dec_decode_au`, `cu264_dec_destroy`), and [CONTRIBUTING.md](CONTRIBUTING.md) if you want to help with persistent wavefront kernels, zero-copy `CUdeviceptr` staging, or GStreamer/OBS/FFmpeg plugins.

## License

GPL-2.0-or-later — see [LICENSE](LICENSE).
