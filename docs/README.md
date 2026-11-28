# cu264 Documentation

Welcome to the `cu264` documentation guides:

| Guide | Topics Covered |
| :--- | :--- |
| [**Getting Started & CLI**](getting-started.md) | Release downloads (Linux / Windows), `cu264` CLI (`probe`, `encode`, `decode`, `bench`), Y4M/`stdin`/`stdout` pipes, presets, Windows & NixOS installs |
| [**Benchmarks & Quality**](benchmarks.md) | Resolution sweep, presets, 60 FPS livestream pacing, real OBS/yt-dlp tests, and PSNR/SSIM/XPSNR vs `libx264` |
| [**Architecture & Conformance**](architecture.md) | 16 CUDA `sm_50` kernels, persistent wavefront scheduling, overlapped CAVLC, PTX regen, and bit-exact `ffmpeg` test matrix |
| [**Python Bindings & GPU Zero-Copy**](python-bindings.md) | `pip` wheel install, NumPy `Encoder`/`Decoder`, PyTorch `__dlpack__`, CuPy `__cuda_array_interface__`, `BGRA`/`RGBA` conversion |
| [**Multimedia Plugins (GStreamer, OBS, FFmpeg)**](plugins.md) | `cu264enc`/`cu264dec` GStreamer elements, OBS Studio `cu264_h264` encoder plugin, FFmpeg `libavcodec` C bridge & custom build module |
| [**C API & Zero-Copy Reference**](c-api-and-zero-copy.md) | `include/cu264.h` API, `Cu264DevInput` / `Cu264DecDevFrame`, CUDA Primary Context sharing, Linux & Windows linking |
| [**Roadmap (`ROADMAP.md`)**](../ROADMAP.md) | H.264 profile strategy: Decoder Main/High, Encoder CABAC (Main) & Constrained High (`8×8`), persistent decoder wavefronts |
