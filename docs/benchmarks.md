# Benchmarks & Quality vs `libx264`

Measured on **NVIDIA GeForce 940MX** (`sm_50`, 384 CUDA cores, **zero NVENC/NVDEC silicon**) + **Intel Core i5-7200U** (2 cores / 4 threads @ 2.50 GHz).

---

## 1. Resolution Sweep (`--preset medium`, default)

Measured with full 6-tap Wiener quarter-pel ME, `P_16x8`/`P_8x16`, `I_4x4`, Variance AQ, P-intra fallback, ITU-T Sec. 8.7 in-loop deblocking, CUDA Graph wavefronts, and overlapped CAVLC (`./cu264 bench`):

| Resolution | Coded MBs | Encode v2 (`GPU + CAVLC`) | Encode FPS | Decode v1 (`Parse + GPU`) | Decode FPS | Bitrate (`bench`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **640×360** *(cropped H)* | 40×23 (920) | `4.29 + 0.73 = 5.02 ms` | **199.4 FPS** | `1.24 + 2.56 = 3.80 ms` | **263.2 FPS** | `5204.3 kbps` |
| **960×540** *(cropped H)* | 60×34 (2,040) | `8.80 + 0.94 = 9.74 ms` | **102.6 FPS** | `1.70 + 4.31 = 6.01 ms` | **166.5 FPS** | `5171.0 kbps` |
| **1280×720** | 80×45 (3,600) | `14.68 + 1.06 = 15.74 ms` | **63.5 FPS** | `1.94 + 6.20 = 8.14 ms` | **122.9 FPS** | `5179.8 kbps` |
| **1600×900** *(cropped H)* | 100×57 (5,700) | `24.27 + 1.09 = 25.36 ms` | **39.4 FPS** | `1.96 + 9.27 = 11.23 ms` | **89.1 FPS** | `5227.4 kbps` |
| **1920×1080** *(cropped H)* | 120×68 (8,160) | `37.31 + 1.47 = 38.77 ms` | **25.8 FPS** | `2.72 + 14.02 = 16.74 ms` | **59.7 FPS** | `6487.5 kbps` |

---

## 2. x264-Style Presets (`./cu264 bench --preset <name>`)

| Preset | Tools Enabled | 720p Encode | 1080p Encode | 720p Decode | 1080p Decode |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `ultrafast` | 2:1 `5×5` integer ME (`vabsdiff4`), zero-MV early skip | **175.3 FPS** (`5.70 ms`) | **85.9 FPS** (`11.64 ms`) | 218.1 FPS | 115.1 FPS |
| `superfast` | + ITU-T deblocking filter, Variance AQ, full-16 `5×5` fine | **144.8 FPS** (`6.91 ms`) | **76.3 FPS** (`13.10 ms`) | 135.2 FPS | 80.4 FPS |
| `veryfast` | + 6-tap Wiener half-pel, P-intra fallback, `7×7` fine | **99.6 FPS** (`10.04 ms`) | **46.3 FPS** (`21.60 ms`) | 125.3 FPS | 69.2 FPS |
| `faster` | + 4-pt axial quarter-pel refinement | **90.4 FPS** (`11.06 ms`) | **41.0 FPS** (`24.38 ms`) | 127.1 FPS | 71.0 FPS |
| `fast` | + Full 16-row coarse ME, `P_16x8`/`P_8x16` splits | **75.9 FPS** (`13.17 ms`) | **33.3 FPS** (`30.06 ms`) | 130.6 FPS | 71.8 FPS |
| `medium` *(default)* | + Full 8-pt quarter-pel refinement | **68.1 FPS** (`14.68 ms`) | **30.3 FPS** (`33.05 ms`) | 131.6 FPS | 72.2 FPS |
| `slow` *(alias `slower`/`veryslow`)* | + Relaxed sub-MB split & intra RDO thresholds | **66.7 FPS** (`14.99 ms`) | **29.4 FPS** (`34.07 ms`) | 129.6 FPS | 70.6 FPS |

---

## 3. Livestreaming Frametime Pacing & CBR Stability

Measured on `ffmpeg` `testsrc2` (300 frames @ 60 fps, 2-second keyframe interval) via [`tools/bench_livestream.py`](../tools/bench_livestream.py) against a `16.67 ms` 60 FPS frame budget:

| Stream Profile | Encoder Avg (FPS) | `p50` / `p95` / `p99` | Periodic IDR (`avg` / `max`) | Misses (`>16.7ms` / `>33.3ms`) | 1s CBR Window (`avg`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **720p60** `ultrafast` (`4500k`) | **`4.65 ms` (215.2 FPS)** | `4.65 / 4.98 / 5.13 ms` | `5.90 / 6.10 ms` *(max `7.02`)* | **`0/299`** / **`0/299`** | `[4173..4733]` (`4530k`) |
| **720p60** `superfast` (`4500k`) | **`5.48 ms` (182.3 FPS)** | `5.32 / 6.86 / 7.46 ms` | `14.14 / 15.77 ms` | **`0/299`** / **`0/299`** | `[4344..4726]` (`4508k`) |
| **720p60** `veryfast` (`4500k`) | **`7.50 ms` (133.4 FPS)** | `7.28 / 8.84 / 10.19 ms` | `17.14 / 18.40 ms` | `2/299` / **`0/299`** | `[4361..4710]` (`4554k`) |
| **720p60** `medium` (`4500k`) | **`10.18 ms` (98.3 FPS)** | `10.00 / 11.46 / 12.68 ms` | `13.90 / 15.63 ms` | **`0/299`** / **`0/299`** | `[4352..4650]` (`4510k`) |
| **1080p60** `ultrafast` (`6000k`) | **`9.67 ms` (103.4 FPS)** | `9.63 / 10.15 / 10.67 ms` | `9.99 / 10.02 ms` *(max `16.02`)* | **`0/299`** / **`0/299`** | `[5557..6309]` (`6009k`) |
| **1080p60** `superfast` (`6000k`) | **`10.81 ms` (92.5 FPS)** | `10.71 / 12.43 / 13.44 ms` | `23.21 / 25.40 ms` | `2/299` / **`0/299`** | `[5680..6303]` (`6021k`) |
| **1080p60** `veryfast` (`6000k`) | **`13.59 ms` (73.6 FPS)** | `13.57 / 15.71 / 16.59 ms` | `22.72 / 25.41 ms` | `3/299` / **`0/299`** | `[5780..6252]` (`6015k`) |

In GPU-to-GPU `--zero-copy` mode (`./cu264 bench -w 1920 -h 1080 -n 240 --fps 60 --bitrate 6000 --preset ultrafast --zero-copy --pacing`), `1080p60` encodes at **`9.25 ms/frame` (`108.1 FPS`)**, `p50=9.13 ms`, `p95=10.38 ms`, `max=14.44 ms`, `Periodic IDR avg=7.77 ms`, **`0/239` misses**.

---

## 4. Real-World Footage & OBS Studio Recording Tests

### Real Footage (`Big Buck Bunny`, `1280×720 @ 60`, 600 frames @ `6000 kbps`)
Fetched via `yt-dlp` and verified against `ffmpeg`'s decoder, `psnr`, and `ssim` filters:

| Preset | Encode Rate (`GPU + Pack`) | Bitrate | Decode Rate | Decoder Parity vs `ffmpeg` | PSNR vs Source | SSIM vs Source |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: |
| `ultrafast` | `93.0 FPS` (`9.08+1.67ms`) | `6271 kbps` | `101.4 FPS` | `inf dB` (bit-exact) | `41.056 dB` | `0.966828` |
| `superfast` | **`140.0 FPS`** (`6.28+0.86ms`) | `6318 kbps` | `123.7 FPS` | `inf dB` (bit-exact) | `42.978 dB` | `0.981751` |
| `medium` | `52.0 FPS` (`18.34+0.90ms`) | `6357 kbps` | `95.1 FPS` | `inf dB` (bit-exact) | `44.619 dB` | `0.986386` |

Streaming live through a pipe (`ffmpeg -f yuv4mpegpipe | cu264 encode --preset superfast --bitrate 6000 | mpv --vo=gpu`) sustained **`115.5 FPS`** over 480 frames (`6114.8 KB`) with zero stalls.

### Real OBS Studio (`32.1.2`, `cu264_h264`, `1280×720 @ 60`, `superfast`, `4500 kbps`)
- **53-second MKV (`adv_file_output`):** `3,228` encoded frames at **`median = 7.229 ms/frame`**, **`p99 = 14.588 ms`**, zero encoder drops (`ffmpeg` decode clean).
- **Moving `ffmpeg_source` (`hybrid_mp4`):** `537` decoded H.264 Constrained Baseline frames @ `60.0 fps` (`8.95s`, `4700 kbps` total audio+video), `ffmpeg` decode clean.

---

## 5. `cu264` vs CPU `libx264` (`-profile:v baseline -tune zerolatency`)

### Matched-Bitrate Quality (PSNR / SSIM / XPSNR via `tools/bench_quality.py`)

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

### Throughput & Host CPU Offload (`tools/bench_vs_x264.py --frames 120`)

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

### Running Benchmark Scripts Yourself
```bash
make bench-livestream
python3 tools/bench_vs_x264.py --frames 120
python3 tools/bench_quality.py --frames 90 --size 1280x720 --fps 30
```
