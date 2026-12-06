# Multimedia Plugins: GStreamer, OBS Studio & FFmpeg

`cu264` provides native integrations for **GStreamer 1.0**, **OBS Studio**, and **FFmpeg**.

---

## 1. GStreamer Plugin (`cu264enc` & `cu264dec`)

Source: [`plugins/gstreamer/gstcu264.c`](../plugins/gstreamer/gstcu264.c)

### Installing Prebuilt / Building
- **Prebuilt Releases (Standalone Single-File Drop-In):**
  - **Linux:** Copy `plugins/libgstcu264.so` (or `lib/gstreamer-1.0/libgstcu264.so`) from the `.tar.gz` directly into `~/.local/share/gstreamer-1.0/plugins/` — `libcu264` is statically embedded, so GStreamer auto-discovers `cu264enc`/`cu264dec` with no extra libraries needed *(on NixOS, where `GST_PLUGIN_SYSTEM_PATH` is preset, use `GST_PLUGIN_PATH=~/.local/share/gstreamer-1.0/plugins`)*.
  - **Windows:** Copy `plugins\gstcu264.dll` from the `.zip` into `%GSTREAMER_1_0_ROOT_MSVC_X86_64%\lib\gstreamer-1.0\` (or point `GST_PLUGIN_PATH` at `plugins\`).
- **From Source:** Requires GStreamer 1.0 + `gst-plugins-base` development headers (`libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev` on Debian/Ubuntu, or `nix develop .#plugins`):
```bash
make -j$(nproc)
make -C plugins/gstreamer
make -C plugins/gstreamer install-user   # installs standalone ~/.local/share/gstreamer-1.0/plugins/libgstcu264.so
# Outputs plugins/gstreamer/libgstcu264.so (or gstcu264.dll on Windows)
```

### Inspecting Elements & Pipeline Usage
```bash
export GST_PLUGIN_PATH="$PWD/plugins/gstreamer"
gst-inspect-1.0 cu264enc
gst-inspect-1.0 cu264dec
```

Encode `videotestsrc` (`NV12` or `I420`) to H.264 Annex-B or decode back to `NV12`:
```bash
gst-launch-1.0 videotestsrc num-buffers=120 ! \
  video/x-raw,format=NV12,width=1280,height=720,framerate=60/1 ! \
  cu264enc preset=superfast bitrate=4500 ! \
  h264parse ! mp4mux ! filesink location=out.mp4

# Zero-copy GPU GL pipeline (uploads once or keeps upstream GL textures on GPU — no gldownload!):
gst-launch-1.0 videotestsrc num-buffers=60 ! glupload ! glcolorconvert ! \
  "video/x-raw(memory:GLMemory),format=NV12,width=1280,height=720,framerate=60/1" ! \
  cu264enc preset=superfast profile=high bitrate=6000 ! \
  h264parse ! mp4mux ! filesink location=out_gl.mp4

# Live GPU encode -> decode loopback pipeline:
gst-launch-1.0 videotestsrc num-buffers=60 ! \
  video/x-raw,format=I420,width=640,height=360,framerate=30/1 ! \
  cu264enc preset=medium ! cu264dec ! autovideosink
```

### Zero-Copy Capabilities (`cu264enc`)
- **`video/x-raw(memory:GLMemory)` (`NV12`, `I420`, `RGBA`, `BGRA`; `2D` & `rectangle`):** Negotiates upstream `GstGLContext` (`gst.gl.local_context`), dispatches onto the GL thread via dynamically resolved `gst_gl_context_thread_add`, and copies/converts textures directly in VRAM with `cu264_enc_stage_gl_textures` before asynchronous `CU264_FMT_STAGED` encoding off the GL thread.
- **`video/x-raw(memory:DMABuf)` (`NV12`, `I420`, `RGBA`, `BGRA`):** Attempts external-memory FD import (`cu264_enc_stage_dmabuf` with `dup()`-safe ownership).
- **Automatic Fallback:** If the upstream GL context belongs to a non-NVIDIA GPU (e.g. Mesa / Intel iGPU) or DMA-BUF import is unsupported by the kernel exporter, `cu264enc` transparently falls back to `gst_video_frame_map(GST_MAP_READ)` (including BT.601 studio conversion for `RGBA`/`BGRA`).

### `cu264enc` Properties
- `bitrate` (`guint`, kbps, default `4500`, live-updatable during playback)
- `preset` (`gchararray`, `ultrafast`..`slow`, default `medium`)
- `profile` (`gchararray`, `baseline` (CAVLC, default), `main` (CABAC), or `high` (Constrained High `8×8` + CABAC))
- `gop-size` (`gint`, IDR interval in frames; `0` = `fps`)
- `device-id` (`gint`, CUDA GPU index; `-1` = auto / `CU264_DEVICE`)
- `deblock`, `halfpel`, `p-intra` (`gboolean` overrides)

### Testing GStreamer E2E Bit-Exactness
```bash
nix develop .#plugins --command python3 tests/test_gstreamer_plugin.py
```

---

## 2. OBS Studio Encoder Plugin (`obs-cu264`)

Source: [`plugins/obs/obs-cu264.c`](../plugins/obs/obs-cu264.c) (registers encoder ID `cu264_h264`)

### Building
Requires OBS `libobs` headers (`libobs-dev` on Debian/Ubuntu, or `nix develop .#plugins` where `OBS_INC` points to `obs-studio` `libobs/`):
```bash
make -j$(nproc)
make -C plugins/obs OBS_INC=/usr/include/obs
# Or with CMake:
cmake -S plugins/obs -B build-obs -DOBS_INCLUDE_DIR="$OBS_INC"
cmake --build build-obs --config Release
```

### Installing into OBS Studio
- **Linux:** Copy the single standalone `plugins/obs-cu264.so` (or `lib/obs-plugins/64bit/obs-cu264.so`) from the release `.tar.gz`, or run `make -C plugins/obs install-user`:
  ```bash
  mkdir -p ~/.config/obs-studio/plugins/obs-cu264/bin/64bit
  cp plugins/obs-cu264.so ~/.config/obs-studio/plugins/obs-cu264/bin/64bit/
  ```
  *(Note: OBS Studio requires the user plugin subfolder name `obs-cu264` to match `obs-cu264.so`. No extra `libcu264.so*` copy or `LD_LIBRARY_PATH` is needed — `libcu264` is statically embedded.)*
- **Windows:**
  Copy the standalone `plugins\obs-cu264.dll` from the release ZIP straight into `%APPDATA%\obs-studio\plugins\obs-cu264\bin\64bit\` (or `C:\Program Files\obs-studio\obs-plugins\64bit\`). No extra `cu264.dll` copy is needed alongside it.

Then select **Settings -> Output -> Streaming/Recording -> Video Encoder -> `cu264 H.264 (CUDA Compute)`**:
- **Zero-Copy Texture Ingest (`OBS_ENCODER_CAP_PASS_TEXTURE` + `encode_texture2`):**
  - **Linux OpenGL (`GS_DEVICE_OPENGL`):** Verifies CUDA-GL interoperability via `cu264_enc_gl_available`, extracts NV12 `GL_R8`/`GL_RG8` texture IDs inside `obs_enter_graphics()`, stages on-GPU via `cu264_enc_stage_gl_textures`, and encodes asynchronously off the graphics lock.
  - **Windows D3D11 (`GS_DEVICE_DIRECT3D_11`):** Dynamically loads `DXGI.dll` / `D3D11.dll`, matches the CUDA GPU LUID (`cu264_enc_device_luid`), locks `IDXGIKeyedMutex` around `cu264_enc_stage_d3d11_resource` (with `cu264_enc_stage_d3d11_handle` KMT fallback), and encodes off-mutex (`CU264_FMT_STAGED`).
  - **Automatic Software-Staging Fallback (`cu264_h264_soft`):** If CPU scaling is enabled, NV12 GPU textures are inactive, or the compositor GL/D3D11 device does not match the selected CUDA GPU, `cu264_h264` transparently reroutes via `obs_encoder_create_rerouted(encoder, "cu264_h264_soft")` (`OBS_ENCODER_CAP_INTERNAL`) supporting both `NV12` and `I420` frames, profiles `baseline` / `main` / `high`, presets `ultrafast..slow`, keyframe interval, and live bitrate updates (`OBS_ENCODER_CAP_DYN_BITRATE`).

### Testing the OBS Plugin
- **Real `libobs` registration/properties/defaults (non-mocked, used in CI on Linux & Windows):**
  ```bash
  gcc -O2 -Wall -Wextra -Werror -I/usr/include/obs tests/test_obs_real.c -lobs -o /tmp/test_obs_real
  /tmp/test_obs_real ./plugins/obs/obs-cu264.so
  # On headless Linux without DISPLAY/WAYLAND_DISPLAY:
  # xvfb-run -a -s "-screen 0 1280x720x24" /tmp/test_obs_real ./plugins/obs/obs-cu264.so
  ```
- **Standalone GPU encode/update/extradata/decode roundtrip harness:**
  ```bash
  nix develop .#plugins --command bash -c '
    make -C plugins/obs OBS_INC="$OBS_INC"
    gcc -O2 -Wall -Wextra -Werror -rdynamic -Iplugins/obs -Iinclude -I"$OBS_INC" \
      tests/test_obs_plugin.c -L. -lcu264 -Wl,-rpath,. -ldl -o /tmp/test_obs_plugin
    /tmp/test_obs_plugin ./plugins/obs/obs-cu264.so
  '
  ```

---

## 3. FFmpeg Integration (`libavcodec` Bridge & Codec Module)

Stock FFmpeg builds do not dynamically load third-party codec shared objects, so `cu264` offers two clean options in [`plugins/ffmpeg/`](../plugins/ffmpeg):

1. **Drop-in C Bridge (No FFmpeg rebuild required):** [`cu264_avcodec_bridge.h`](../plugins/ffmpeg/cu264_avcodec_bridge.h) & [`cu264_avcodec_bridge.c`](../plugins/ffmpeg/cu264_avcodec_bridge.c)
   - Encodes FFmpeg `AVFrame`s (`AV_PIX_FMT_NV12`, `AV_PIX_FMT_YUV420P`, or zero-copy **`AV_PIX_FMT_CUDA`** hardware frames!) directly into `AVPacket` (`cu264_ff_encode_avframe`), and decodes `AVPacket` -> `AV_PIX_FMT_NV12` `AVFrame` (`cu264_ff_decode_avpacket` + `cu264_ff_flush_decoder` for reordered `B`-frame streams).
   - Builds with `make -C plugins/ffmpeg` using system `libavcodec` + `libavutil` (`<cuda.h>` not needed).
2. **Custom FFmpeg Source Module (`h264_cu264`):** [`libavcodec_libcu264.c`](../plugins/ffmpeg/libavcodec_libcu264.c)
   - `FFCodec` template ready to wire into `libavcodec/allcodecs.c` when compiling a custom FFmpeg tree.
3. **FFmpeg CLI Pipe (Zero rebuild):** [`getting-started.md`](getting-started.md#zero-temp-file-piping-with-ffmpeg-yuv4mpeg2--y4m) documents zero-copy `Y4M` piping (`ffmpeg ... | cu264 encode -i - -o - | ffmpeg ...`).

### Testing the FFmpeg C Bridge (`max_diff == 0` vs `libavcodec`)
```bash
nix develop .#plugins --command bash -c '
  make -C plugins/ffmpeg
  gcc -O2 -Wall -Wextra -Werror -Iplugins/ffmpeg -Iinclude $(pkg-config --cflags libavcodec libavutil) \
    tests/test_ffmpeg_bridge.c plugins/ffmpeg/libcu264_avbridge.a -L. -lcu264 -Wl,-rpath,. \
    $(pkg-config --libs libavcodec libavutil) -o /tmp/test_ffmpeg_bridge
  /tmp/test_ffmpeg_bridge
'
```
