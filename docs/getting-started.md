# Getting Started & CLI Usage

`cu264` ships a self-contained CLI (`cu264` / `cu264.exe`), shared & static C libraries, Python bindings, and plugins with **zero CUDA Toolkit dependencies**—you only need an NVIDIA graphics driver installed (`libcuda.so.1` on Linux/WSL2 or `nvcuda.dll` on Windows).

---

## Option 1: Download Prebuilt GitHub Releases

Download archives from the **GitHub Releases** page (verified with `SHA256SUMS.txt` — tagged stable releases such as `v0.3.0`, or the `rolling` pre-release channel synced on `main`):

### Linux (`x86_64`)
- Archive: `cu264-<tag>-linux-x86_64.tar.gz`
  - Contains `bin/cu264`, `lib/libcu264.so*`, `lib/libcu264.a`, `include/cu264.h`, `include/cu264_avcodec_bridge.{h,c}`, `lib/pkgconfig/cu264.pc`, plus **standalone single-file plugins** in `plugins/` (also under `lib/gstreamer-1.0/` and `lib/obs-plugins/64bit/`):
    - `plugins/obs-cu264.so` — copy this single `.so` into `~/.config/obs-studio/plugins/obs-cu264/bin/64bit/` (no `libcu264.so` copy or `LD_LIBRARY_PATH` needed).
    - `plugins/libgstcu264.so` — copy this single `.so` into `~/.local/share/gstreamer-1.0/plugins/` (auto-detected by `gst-launch-1.0` without setting `GST_PLUGIN_PATH`).
```bash
tar -xzf cu264-v0.3.0-linux-x86_64.tar.gz
cd cu264-v0.3.0-linux-x86_64
./bin/cu264 probe

# Optional single-file user plugin install (no sudo / no extra libs required):
install -Dm755 plugins/obs-cu264.so ~/.config/obs-studio/plugins/obs-cu264/bin/64bit/obs-cu264.so
install -Dm755 plugins/libgstcu264.so ~/.local/share/gstreamer-1.0/plugins/libgstcu264.so
```

### Windows (`x86_64`)
- Archive: `cu264-<tag>-windows-x86_64.zip`
  - Contains `bin\cu264.exe`, `bin\cu264.dll`, `lib\cu264.lib`, `lib\cu264_static.lib`, `include\cu264.h`, `include\cu264_avcodec_bridge.{h,c}`, plus **standalone single-file plugins** in `plugins\`:
    - `plugins\obs-cu264.dll` — just copy this single DLL into `%APPDATA%\obs-studio\plugins\obs-cu264\bin\64bit\` (or `C:\Program Files\obs-studio\obs-plugins\64bit\`).
    - `plugins\gstcu264.dll` — just copy into `%GSTREAMER_1_0_ROOT_MSVC_X86_64%\lib\gstreamer-1.0\` (or add `plugins\` to `GST_PLUGIN_PATH`).
  - No CUDA Toolkit DLLs or extra MinGW runtime DLLs required (`cu264.exe` and the standalone plugins load `System32\nvcuda.dll` dynamically).
```cmd
cu264.exe probe
```

### Python Wheel (`pip`)
- Linux wheel: `cu264-<ver>-py3-none-manylinux_2_28_x86_64.whl`
- Windows wheel: `cu264-<ver>-py3-none-win_amd64.whl`
```bash
pip install cu264-*.whl
python3 -m cu264
```

---

## Option 2: Building from Source

### Linux / macOS-style POSIX (`gcc` + `make`)
```bash
make -j$(nproc)
sudo make install PREFIX=/usr/local
```

### Windows (Visual Studio / MSVC + CMake)
Open an **x64 Native Tools Command Prompt**:
```cmd
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
cmake --install build --config Release --prefix stage
stage\bin\cu264.exe probe
```

### Windows (MSYS2 / MinGW-w64)
```cmd
make -j%NUMBER_OF_PROCESSORS%
cu264.exe probe
```

### Nix / NixOS (Native & Windows Cross-Compilation)
[`package.nix`](../package.nix) builds cleanly without `cudaPackages`, and [`flake.nix`](../flake.nix) exposes native (`packages.cu264`), MinGW Windows (`packages.windows`), `overlays.default`, `checks`, and `devShells`:
```bash
nix flake check
nix build             # -> result/bin/cu264, result/lib/libcu264.so*
nix build .#windows   # -> result/bin/cu264.exe, result/bin/cu264.dll, result/lib/libcu264.{dll.a,a}
nix run . -- probe
nix develop --command make test
```
Using `cu264` in a NixOS flake configuration via overlay:
```nix
inputs.cu264.url = "github:cabra-lat/cu264";
# In your NixOS module:
nixpkgs.overlays = [ cu264.overlays.default ];
environment.systemPackages = [ pkgs.cu264 ];
```

---

## CLI Quick Reference (`cu264`)

### Probe GPUs & Select Device
```bash
cu264 probe
cu264 probe --device 1
CU264_DEVICE=1 cu264 probe
```

### Zero-Temp-File Piping with FFmpeg (`YUV4MPEG2` / `.y4m`)
`-i -` reads from `stdin`, auto-detecting `YUV4MPEG2` headers (width, height, fps, colorspace); `-o -` streams Annex-B H.264 to `stdout`:
```bash
ffmpeg -i input.mp4 -pix_fmt yuv420p -f yuv4mpegpipe - | \
  cu264 encode -i - -o - --preset superfast --bitrate 6000 | \
  ffmpeg -f h264 -i - -c copy out.mp4
```

### Raw NV12 / YUV420p Encode & Decode
```bash
# Encode raw planar YUV420p (alias: i420) or semi-planar NV12
cu264 encode -i in.yuv -o out.h264 -w 1920 -h 1080 --fps 60 --pix-fmt yuv420p --preset ultrafast --profile baseline

# Decode Annex-B H.264 to YUV4MPEG2 (pipeable) or raw NV12 / YUV420p
cu264 decode -i out.h264 -o - --y4m --fps 60 | mpv -
cu264 decode -i out.h264 -o out.nv12 --nv12
```

### Presets & Options
- `--preset`: `ultrafast`, `superfast`, `veryfast`, `faster`, `fast`, `medium` *(default)*, `slow`
- `--profile`: `baseline` *(Constrained Baseline / CAVLC, default)*, `main` *(Main Profile / CABAC)*, `high` *(Constrained High / `8×8` + CABAC)*
- Expert overrides: `--no-deblock`, `--no-halfpel`, `--no-p-intra`

### Built-in Benchmarks (`host`, `--zero-copy`, and livestream `--pacing`)
```bash
cu264 bench -w 1280 -h 720 -n 120 --preset medium
cu264 bench -w 1280 -h 720 -n 240 --fps 60 --bitrate 4500 --preset superfast --pacing
cu264 bench -w 1920 -h 1080 -n 90 --preset superfast --zero-copy
cu264 bench -w 1920 -h 1080 -n 240 --fps 60 --bitrate 6000 --preset ultrafast --zero-copy --pacing

# Full multi-preset 720p60 / 1080p60 livestream frametime & CBR 1s-window stability benchmark
python3 tools/bench_livestream.py --frames 300 --presets ultrafast,superfast,veryfast,medium
```
