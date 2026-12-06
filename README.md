# cu264 — CUDA Compute H.264 Codec (Zero NVENC)

**Software-free CUDA compute H.264 encoder (Constrained Baseline CAVLC, Main & Constrained High CABAC + `8×8`) & bit-exact decoder (Baseline, Main & High Profile I/P/B + `8×8`) for NVIDIA GPUs without NVENC/NVDEC**

`cu264` runs H.264 encoding and decoding directly on CUDA shader cores (`sm_50+`, driver R470+) with **zero CUDA Toolkit runtime dependencies** and **bit-exact decoding (`max_diff = 0` vs `ffmpeg`)**. Ideal for NVENC-less GPUs such as **GeForce 940MX, MX150, MX250, MX350, MX450, and GT 1030**, or freeing CPU cores on low-power laptops.

---

## Highlights

- **60+ FPS H.264 without NVENC:** On a GeForce 940MX (`384` cores), `superfast` reaches **140–182 FPS @ 720p60** and **76–92 FPS @ 1080p**, with OBS Studio `720p60` recording at **`7.2 ms` median frame time** (`0` dropped encoder frames).
- **Zero Dependencies:** Single embedded PTX module (`src/cu264_ptx.h`); loads `libcuda.so.1` (Linux/WSL2) or `System32\nvcuda.dll` (Windows) dynamically at runtime.
- **Drop-In Single-File Plugins with Zero-Copy Texture Ingest:** Standalone `obs-cu264` (OBS Studio `30+`, `OBS_ENCODER_CAP_PASS_TEXTURE` OpenGL / Windows D3D11 texture ingest + `cu264_h264_soft` fallback) and `gstcu264` (GStreamer `memory:GLMemory` / `memory:DMABuf` zero-copy + host fallback) binaries on **both Linux and Windows**—just copy one `.so` or `.dll`.
- **Zero-Copy Python & C11 APIs:** `pip` wheels with NumPy host arrays, PyTorch `__dlpack__`, CuPy `__cuda_array_interface__`, plus a single-header C11 library ([`include/cu264.h`](include/cu264.h)) supporting GPU `NV12`, `YUV420P`, `BGRA`, and `RGBA`.

---

## Quick Start

### 1. Download Prebuilt Release
Grab the latest archive or Python wheel from [**GitHub Releases**](https://github.com/cabra-lat/cu264/releases) *(verified with `SHA256SUMS.txt`)*:

- **OBS Studio (copy just one file):**
  - **Linux:** `install -Dm755 plugins/obs-cu264.so ~/.config/obs-studio/plugins/obs-cu264/bin/64bit/obs-cu264.so`
  - **Windows:** copy `plugins\obs-cu264.dll` into `%APPDATA%\obs-studio\plugins\obs-cu264\bin\64bit\`
- **GStreamer:**
  - **Linux:** copy `plugins/libgstcu264.so` into `~/.local/share/gstreamer-1.0/plugins/`
  - **Windows:** copy `plugins\gstcu264.dll` into `%GSTREAMER_1_0_ROOT_MSVC_X86_64%\lib\gstreamer-1.0\`
- **Python wheel (`manylinux_2_28_x86_64` / `win_amd64`):**
  ```bash
  pip install cu264-*.whl
  python3 -m cu264
  ```

### 2. CLI & FFmpeg Pipe
```bash
# Check GPU availability
cu264 probe

# Zero-temp-file pipe with FFmpeg
ffmpeg -i input.mp4 -pix_fmt yuv420p -f yuv4mpegpipe - | \
  cu264 encode -i - -o - --preset superfast --bitrate 6000 | \
  ffmpeg -f h264 -i - -c copy out.mp4
```

### 3. Build from Source
```bash
# Linux (gcc + make; no CUDA Toolkit required)
make -j$(nproc)
make test   # bit-exact conformance suite (needs python3 + numpy + ffmpeg)

# Windows (MSVC + CMake)
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release --parallel
```

---

## Documentation

| Guide | What's Inside |
| :--- | :--- |
| [**Getting Started & CLI**](docs/getting-started.md) | Release downloads, OBS/GStreamer one-file install, CLI presets, Linux/Windows/NixOS builds |
| [**Benchmarks & Quality vs `libx264`**](docs/benchmarks.md) | Full 360p–1080p tables, livestream 60 FPS pacing, real `yt-dlp`/`mpv`/OBS tests, PSNR/SSIM/XPSNR |
| [**Python Bindings & GPU Zero-Copy**](docs/python-bindings.md) | NumPy host API, PyTorch `__dlpack__`, CuPy `__cuda_array_interface__`, GPU-to-GPU transcoding |
| [**Multimedia Plugins**](docs/plugins.md) | OBS Studio (`cu264_h264`), GStreamer (`cu264enc`/`cu264dec`), FFmpeg `libavcodec` C bridge |
| [**C API & Zero-Copy Reference**](docs/c-api-and-zero-copy.md) | [`include/cu264.h`](include/cu264.h), `Cu264DevInput` / `Cu264DecDevFrame`, CMake/MSVC/pkg-config |
| [**Architecture & Conformance**](docs/architecture.md) | 24 `sm_50` CUDA kernels, persistent enc/dec wavefront scheduling, overlapped CAVLC/CABAC, test suite |

See [`ROADMAP.md`](ROADMAP.md) for H.264 profile & plugin capabilities (Baseline/Main/Constrained High encode, Baseline/Main/High I/P/B persistent-wavefront decode, and zero-copy OBS/GStreamer texture ingest), [`CONTRIBUTING.md`](CONTRIBUTING.md) to contribute, and [`LICENSE`](LICENSE) (**GPL-2.0-or-later**).
