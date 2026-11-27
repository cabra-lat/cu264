# cu264 Documentation

Welcome to the `cu264` documentation guides:

| Guide | Topics Covered |
| :--- | :--- |
| [**Getting Started & CLI**](getting-started.md) | Release downloads (Linux / Windows), `cu264` CLI (`probe`, `encode`, `decode`, `bench`), Y4M/`stdin`/`stdout` pipes, presets, Windows & NixOS installs |
| [**Python Bindings & GPU Zero-Copy**](python-bindings.md) | `pip` wheel install, NumPy `Encoder`/`Decoder`, PyTorch `__dlpack__`, CuPy `__cuda_array_interface__`, `BGRA`/`RGBA` conversion |
| [**Multimedia Plugins (GStreamer, OBS, FFmpeg)**](plugins.md) | `cu264enc`/`cu264dec` GStreamer elements, OBS Studio `cu264_h264` encoder plugin, FFmpeg `libavcodec` C bridge & custom build module |
| [**C API & Zero-Copy Reference**](c-api-and-zero-copy.md) | `include/cu264.h` API, `Cu264DevInput` / `Cu264DecDevFrame`, CUDA Primary Context sharing, Linux & Windows linking |
