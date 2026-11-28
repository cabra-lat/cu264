# Python bindings for cu264 (README packaged on PyPI / wheels)
# cu264 — Python Bindings

Zero-dependency (beyond `numpy`) ctypes & GPU zero-copy Python bindings for [`libcu264`](https://github.com/cabra-lat/cu264).

## Quick Install

```bash
# Build native libcu264 first (from repository root):
make

# Install Python bindings in editable or wheel mode:
pip install ./bindings/python
```

Supports:
- Host `numpy` arrays (`encode_nv12`, `encode_yuv420p`, `decode_au`)
- GPU zero-copy pointers (`DevInput`, `encode_device`, `decode_au_device`)
- PyTorch / CuPy / JAX GPU tensors via `__cuda_array_interface__` and `__dlpack__` (`NV12`, `YUV420P`, `BGRA`, `RGBA`)
