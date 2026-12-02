# Python Bindings & GPU Zero-Copy (`cu264`)

The Python package lives in [`bindings/python/`](../bindings/python) and wraps `libcu264.so.0` / `cu264.dll` via `ctypes`—requiring only `numpy` at runtime and supporting zero-copy GPU tensors via **`__dlpack__`** (PyTorch / JAX / CuPy) and **`__cuda_array_interface__`** (CuPy / Numba).

---

## Installation

### From Release Wheel (Includes `libcu264.so.0` / `cu264.dll`)
```bash
pip install cu264-*.whl
python3 -m cu264
```

### From Source Tree
```bash
make                        # builds libcu264.so (or cu264.dll on Windows)
pip install -e ./bindings/python
```
If `libcu264` lives in a custom path, set `CU264_LIB=/path/to/libcu264.so.0` (or `.dll`).

---

## Host NumPy Encoding & Decoding

```python
import numpy as np
import cu264

ok, gpu_name = cu264.probe()
print(f"CUDA ready={ok}, GPU={gpu_name}")

w, h = 1280, 720
with cu264.Encoder(w, h, fps=60, bitrate_kbps=4500, preset="superfast", profile="baseline") as enc, \
     cu264.Decoder() as dec:  # profile="main" (CABAC) or "high" (Constrained High 8x8 + CABAC)
    y = np.zeros((h, w), dtype=np.uint8)
    uv = np.full((h // 2, w), 128, dtype=np.uint8)

    annexb_bytes, stats = enc.encode_nv12(y, uv, force_idr=False)
    print(f"Encoded {stats.bytes} bytes (QP={stats.qp}, IDR={stats.is_idr})")

    frame = dec.decode_au(annexb_bytes)
    if frame is not None:
        # frame.y (H, W), frame.u (H/2, W/2), frame.v (H/2, W/2), frame.nv12 (H*3/2, W)
        assert frame.y.shape == (h, w)

    # For streams with B-frame POC reordering, drain buffered tail frames at EOS:
    while (tail := dec.flush()) is not None:
        assert tail.y.shape == (h, w)
```

Planar YUV420p (`I420`) is supported directly via `enc.encode_yuv420p(y, u, v)`.

---

## Zero-Copy PyTorch / CuPy GPU Encoding (`encode_device`)

`enc.encode_device(...)` encodes directly from GPU memory without staging to CPU RAM. Tight uncropped `NV12` buffers are read **in-place (`0` copies)**; strided/cropped `NV12`, `YUV420P`, `BGRA`, and `RGBA` tensors are converted in VRAM via GPU kernels (`BT.601` studio swing for RGB32).

### PyTorch CUDA RGBA Tensor (`__dlpack__`)
```python
import torch
import cu264

# Render directly on GPU in PyTorch (H, W, 4 uint8 RGBA)
rgba = torch.empty((1080, 1920, 4), dtype=torch.uint8, device="cuda")

with cu264.Encoder(1920, 1080, fps=60, bitrate_kbps=8000, preset="superfast") as enc:
    au, stats = enc.encode_device(
        rgba,
        pix_fmt="rgba",  # or "bgra"
        cuda_stream=torch.cuda.current_stream().cuda_stream,
    )
```

### GPU-to-GPU Transcoding (`Decoder.decode_au_device` -> `Encoder.encode_device`)
```python
with cu264.Decoder() as dec, cu264.Encoder(1280, 720, fps=60, preset="ultrafast") as enc:
    dev_frame = dec.decode_au_device(in_au)
    if dev_frame is not None:
        # Option A: pass DecDevFrame directly (cropped tight NV12 on GPU, 0 copies)
        out_au, stats = enc.encode_device(dev_frame)

        # Option B: expose as __cuda_array_interface__ planes for CuPy / Numba
        y_ca, uv_ca = dev_frame.nv12_cuda_array()
        out_au, stats = enc.encode_device((y_ca, uv_ca), pix_fmt="nv12")

    # Drain any buffered reordered GPU frames at EOS:
    while (tail_dev := dec.flush_device()) is not None:
        out_au, stats = enc.encode_device(tail_dev)
```

---

## Running the Python Bindings Test Suite

```bash
nix develop .#plugins --command pytest -v tests/test_python_bindings.py
# Or on systems with CPU-only CI runners:
CU264_CPU_ONLY=1 PYTHONPATH=bindings/python python3 tests/test_python_bindings.py
```
