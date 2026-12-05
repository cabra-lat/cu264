#!/usr/bin/env python3
# Copyright (C) 2026 cabra-lat
# SPDX-License-Identifier: GPL-2.0-or-later
"""Tests for the cu264 Python bindings (Host NumPy + Zero-Copy GPU + __cuda_array_interface__ + __dlpack__)."""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bindings" / "python"))

import cu264  # noqa: E402
from cu264._dlpack import DLDataType, DLDevice, DLManagedTensor, DLTensor  # noqa: E402


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    return 99.0 if mse < 1e-9 else 10.0 * math.log10((255.0 * 255.0) / mse)


def load_cuda_driver() -> ctypes.CDLL:
    cu = None
    if sys.platform == "win32":
        cu = ctypes.WinDLL("nvcuda.dll")
    else:
        for cand in ("libcuda.so.1", "/run/opengl-driver/lib/libcuda.so.1", "/usr/lib/wsl/lib/libcuda.so.1"):
            try:
                cu = ctypes.CDLL(cand)
                break
            except OSError:
                continue
    if cu is None:
        raise RuntimeError("libcuda.so.1 unavailable")
    cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    cu.cuMemFree_v2.argtypes = [ctypes.c_uint64]
    cu.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
    cu.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
    return cu


def _split_annexb_aus(data: bytes) -> list[bytes]:
    starts = []
    i, n = 0, len(data)
    while i + 2 < n:
        if data[i : i + 3] == b"\x00\x00\x01":
            starts.append((i, 3))
            i += 3
        elif i + 3 < n and data[i : i + 4] == b"\x00\x00\x00\x01":
            starts.append((i, 4))
            i += 4
        else:
            i += 1
    aus: list[bytes] = []
    cur_start: int | None = None
    has_vcl = False
    for pos, sc_len in starts:
        nt = data[pos + sc_len] & 0x1F
        if cur_start is None:
            cur_start = pos
        if nt in (1, 5):
            if has_vcl:
                aus.append(data[cur_start:pos])
                cur_start = pos
            has_vcl = True
        elif has_vcl and nt in (6, 7, 8, 9):
            aus.append(data[cur_start:pos])
            cur_start = pos
            has_vcl = False
    if cur_start is not None and has_vcl:
        aus.append(data[cur_start:])
    return aus


def test_high_profile_bframe_reorder_flush():
    w, h, nframes = 640, 360, 24
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        raw_path = tmp / "src.yuv"
        h264_path = tmp / "bf.h264"
        yy, xx = np.mgrid[0:h, 0:w]
        with open(raw_path, "wb") as f:
            for i in range(nframes):
                y = ((xx * 3 + yy * 2 + i * 7) & 0xFF).astype(np.uint8)
                u = np.full((h // 2, w // 2), (96 + i * 3) & 0xFF, dtype=np.uint8)
                v = np.full((h // 2, w // 2), (160 - i * 3) & 0xFF, dtype=np.uint8)
                f.write(y.tobytes() + u.tobytes() + v.tobytes())
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-v", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", "30", "-i", str(raw_path),
                "-c:v", "libx264", "-profile:v", "high", "-preset", "medium", "-crf", "22", "-g", "12",
                "-x264-params", "bframes=3:b-pyramid=normal:direct=auto:ref=3",
                "-f", "h264", str(h264_path),
            ],
            check=True,
        )
        ff_raw = subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-v", "error", "-i", str(h264_path), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]
        )
        y_sz, c_sz = w * h, (w // 2) * (h // 2)
        fsz = y_sz + 2 * c_sz
        ff_frames = [
            (
                np.frombuffer(ff_raw[i * fsz : i * fsz + y_sz], dtype=np.uint8).reshape(h, w).copy(),
                np.frombuffer(ff_raw[i * fsz + y_sz : i * fsz + y_sz + c_sz], dtype=np.uint8).reshape(h // 2, w // 2).copy(),
                np.frombuffer(ff_raw[i * fsz + y_sz + c_sz : (i + 1) * fsz], dtype=np.uint8).reshape(h // 2, w // 2).copy(),
            )
            for i in range(nframes)
        ]
        aus = _split_annexb_aus(h264_path.read_bytes())

    # 1. Host decode_au + flush (also check flush returns None on empty/zero-reorder decoder)
    host_frames = []
    host_delayed = 0
    host_flushed = 0
    with cu264.Decoder() as dec:
        assert dec.flush() is None
        for au in aus:
            fr = dec.decode_au(au)
            if fr is None:
                host_delayed += 1
            else:
                host_frames.append((fr.y.copy(), fr.u.copy(), fr.v.copy()))
        while (fr := dec.flush()) is not None:
            host_flushed += 1
            host_frames.append((fr.y.copy(), fr.u.copy(), fr.v.copy()))
    assert host_delayed > 0 and host_flushed == host_delayed and len(host_frames) == nframes
    for i, ((fy, fu, fv), (cy, cu_, cv)) in enumerate(zip(ff_frames, host_frames)):
        assert np.array_equal(fy, cy) and np.array_equal(fu, cu_) and np.array_equal(fv, cv), f"Host B-frame mismatch at {i}"

    # 2. Zero-copy device decode_au_device + flush_device
    cu = load_cuda_driver()

    def dl_dev(df):
        nv_y = np.empty((h, df.nv12_stride), dtype=np.uint8)
        nv_uv = np.empty((h // 2, df.nv12_stride), dtype=np.uint8)
        assert cu.cuMemcpyDtoH_v2(nv_y.ctypes.data, df.nv12, nv_y.nbytes) == 0
        assert cu.cuMemcpyDtoH_v2(nv_uv.ctypes.data, df.nv12 + df.nv12_stride * h, nv_uv.nbytes) == 0
        return (nv_y[:, :w].copy(), nv_uv[:, :w:2].copy(), nv_uv[:, 1:w:2].copy())

    dev_frames = []
    dev_flushed = 0
    with cu264.Decoder() as dec:
        assert dec.flush_device() is None
        for au in aus:
            df = dec.decode_au_device(au)
            if df is not None:
                dev_frames.append(dl_dev(df))
        while (df := dec.flush_device()) is not None:
            dev_flushed += 1
            dev_frames.append(dl_dev(df))
    assert dev_flushed == host_flushed and len(dev_frames) == nframes
    for i, ((fy, fu, fv), (dy, du, dv)) in enumerate(zip(ff_frames, dev_frames)):
        assert np.array_equal(fy, dy) and np.array_equal(fu, du) and np.array_equal(fv, dv), f"Device B-frame mismatch at {i}"
    print(f"[PASS] Python Decoder.flush/flush_device High B-pyramid ({nframes} frames, flushed={host_flushed}) BIT-EXACT!")


class MockCudaArray:
    def __init__(self, ptr: int, shape: tuple[int, ...], strides: tuple[int, ...] | None = None):
        self.__cuda_array_interface__ = {
            "shape": shape,
            "typestr": "|u1",
            "data": (ptr, False),
            "strides": strides,
            "version": 3,
        }


_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
_PyCapsule_New.restype = ctypes.py_object


class MockDLPackTensor:
    def __init__(self, ptr: int, shape: tuple[int, ...], strides_elems: tuple[int, ...] | None = None):
        self._shape_arr = (ctypes.c_int64 * len(shape))(*shape)
        self._strides_arr = (ctypes.c_int64 * len(strides_elems))(*strides_elems) if strides_elems else None
        self._mt = DLManagedTensor()
        self._mt.dl_tensor.data = ctypes.c_void_p(ptr)
        self._mt.dl_tensor.device = DLDevice(device_type=2, device_id=0)
        self._mt.dl_tensor.ndim = len(shape)
        self._mt.dl_tensor.dtype = DLDataType(code=1, bits=8, lanes=1)
        self._mt.dl_tensor.shape = self._shape_arr
        self._mt.dl_tensor.strides = self._strides_arr
        self._mt.dl_tensor.byte_offset = 0
        self._mt.manager_ctx = None
        self._mt.deleter = None

    def __dlpack__(self, stream: int | None = None):  # noqa: ARG002
        return _PyCapsule_New(ctypes.addressof(self._mt), b"dltensor", None)


def test_api_validation():
    assert cu264.device_count() >= 0
    lib = cu264.get_lib()
    assert hasattr(lib, "cu264_dec_flush") and hasattr(lib, "cu264_dec_flush_device")
    assert callable(getattr(cu264.Decoder, "flush", None))
    assert callable(getattr(cu264.Decoder, "flush_device", None))
    try:
        cu264.Encoder(640, 360, preset="nonexistent")
        raise AssertionError("Expected ValueError for invalid preset")
    except ValueError:
        pass
    try:
        cu264.Encoder(640, 360, profile="high10")
        raise AssertionError("Expected ValueError for invalid profile")
    except ValueError:
        pass


def test_probe_and_errors():
    test_api_validation()
    assert cu264.device_count() >= 1
    ok, name = cu264.probe()
    assert ok and len(name) > 0
    print(f"[PASS] py_probe_and_errors: {name}")


def test_nv12_and_i420_roundtrip():
    w, h, n = 640, 360, 12
    yy, xx = np.mgrid[0:h, 0:w]
    bs_nv12 = bytearray()
    bs_i420 = bytearray()
    with cu264.Encoder(w, h, fps=30, bitrate_kbps=3500, preset="superfast") as enc_nv, \
         cu264.Encoder(w, h, fps=30, bitrate_kbps=3500, preset="superfast") as enc_i420, \
         cu264.Decoder() as dec:
        for f in range(n):
            y = ((xx + f * 7 + yy * 2) & 0xFF).astype(np.uint8)
            u = np.full((h // 2, w // 2), (90 + f) & 0xFF, dtype=np.uint8)
            v = np.full((h // 2, w // 2), (160 - f) & 0xFF, dtype=np.uint8)
            uv = np.empty((h // 2, w), dtype=np.uint8)
            uv[:, 0::2] = u
            uv[:, 1::2] = v

            if f == 5:
                enc_nv.set_bitrate(5000)
                enc_i420.set_bitrate(5000)
            force_idr = (f == 7)
            b1, s1 = enc_nv.encode_nv12(y, uv, force_idr=force_idr)
            b2, s2 = enc_i420.encode_yuv420p(y, u, v, force_idr=force_idr)
            assert b1 == b2 and s1.is_idr == (f in (0, 7)) and s2.is_idr == s1.is_idr
            bs_nv12.extend(b1)
            bs_i420.extend(b2)

            fr = dec.decode_au(b1)
            assert fr is not None and fr.width == w and fr.height == h
            assert psnr(y, fr.y) > 35.0

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "py_out.h264"
        p.write_bytes(bytes(bs_nv12))
        raw = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(p), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
        ])
        assert len(raw) == n * w * h * 3 // 2
    print("[PASS] py_nv12_and_i420_roundtrip: bit-exact parity & ffmpeg clean decode")


def _run_cabac_profile_roundtrip(profile: str, expected_ffprobe: str):
    w, h, n = 640, 360, 10
    yy, xx = np.mgrid[0:h, 0:w]
    bs = bytearray()
    dec_frames = []
    with cu264.Encoder(w, h, fps=30, bitrate_kbps=3500, preset="medium", profile=profile) as enc_nv, \
         cu264.Encoder(w, h, fps=30, bitrate_kbps=3500, preset="medium", profile=profile) as enc_i420, \
         cu264.Decoder() as dec:
        for f in range(n):
            y = ((xx * 3 + f * 11 + yy * 2) & 0xFF).astype(np.uint8)
            u = np.full((h // 2, w // 2), (96 + f * 2) & 0xFF, dtype=np.uint8)
            v = np.full((h // 2, w // 2), (152 - f * 2) & 0xFF, dtype=np.uint8)
            uv = np.empty((h // 2, w), dtype=np.uint8)
            uv[:, 0::2] = u
            uv[:, 1::2] = v

            force_idr = (f == 5)
            b1, s1 = enc_nv.encode_nv12(y, uv, force_idr=force_idr)
            b2, s2 = enc_i420.encode_yuv420p(y, u, v, force_idr=force_idr)
            assert b1 == b2 and s1.is_idr == (f in (0, 5)) and s2.is_idr == s1.is_idr
            bs.extend(b1)

            fr = dec.decode_au(b1)
            assert fr is not None and fr.width == w and fr.height == h
            assert psnr(y, fr.y) > 35.0
            dec_frames.append(fr.nv12)

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / f"py_{profile}.h264"
        p.write_bytes(bytes(bs))
        prof = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=profile", "-of", "csv=p=0", str(p)],
            text=True,
        ).strip()
        assert expected_ffprobe in prof, f"Expected {expected_ffprobe} profile, got {prof!r}"
        raw = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(p), "-f", "rawvideo", "-pix_fmt", "nv12", "-",
        ])
        fsz = w * h * 3 // 2
        assert len(raw) == n * fsz
        for i in range(n):
            ff = np.frombuffer(raw[i * fsz:(i + 1) * fsz], dtype=np.uint8).reshape(h + h // 2, w)
            assert np.array_equal(dec_frames[i], ff), f"Python {expected_ffprobe} CABAC frame {i} mismatch vs ffmpeg"
    print(f"[PASS] py_{profile}_profile_cabac_roundtrip: {expected_ffprobe} Profile NV12/I420 parity & bit-exact decode")


def test_main_profile_cabac_roundtrip():
    _run_cabac_profile_roundtrip("main", "Main")


def test_high_profile_cabac_roundtrip():
    _run_cabac_profile_roundtrip("high", "High")


def test_zero_copy_gpu_cuda_array_and_dlpack():
    w, h = 640, 360
    pitch = w * 4 + 64
    rgb = np.zeros((h, pitch // 4, 4), dtype=np.uint8)
    rgb[:, :w, 0] = (np.arange(w)[None, :] * 255 // w).astype(np.uint8)
    rgb[:, :w, 1] = (np.arange(h)[:, None] * 255 // h).astype(np.uint8)
    rgb[:, :w, 2] = 175
    rgb[:, :w, 3] = 255

    cu = load_cuda_driver()
    d_ptr = ctypes.c_uint64()
    with cu264.Encoder(w, h, fps=30, bitrate_kbps=8000) as enc_bgra, \
         cu264.Encoder(w, h, fps=30, bitrate_kbps=8000) as enc_rgba, \
         cu264.Encoder(w, h, fps=30, bitrate_kbps=6000) as enc_trans, \
         cu264.Decoder() as dec:
        assert cu.cuMemAlloc_v2(ctypes.byref(d_ptr), rgb.nbytes) == 0
        try:
            assert cu.cuMemcpyHtoD_v2(d_ptr.value, rgb.ctypes.data, rgb.nbytes) == 0

            # 1. __cuda_array_interface__ (strided BGRA)
            cai_view = MockCudaArray(d_ptr.value, shape=(h, w, 4), strides=(pitch, 4, 1))
            au_bgra, _ = enc_bgra.encode_device(cai_view, pix_fmt="bgra")
            dec_bgra = dec.decode_au(au_bgra)
            assert dec_bgra is not None
            arr = rgb[:, :w, :]
            exp_y_bgra = np.clip(((66 * arr[:, :, 2].astype(int) + 129 * arr[:, :, 1].astype(int) + 25 * arr[:, :, 0].astype(int) + 128) >> 8) + 16, 0, 255).astype(np.uint8)
            assert psnr(exp_y_bgra, dec_bgra.y) > 38.0

            # 2. __dlpack__ (strided RGBA, strides in elements == bytes for uint8)
            dl_view = MockDLPackTensor(d_ptr.value, shape=(h, w, 4), strides_elems=(pitch, 4, 1))
            au_rgba, _ = enc_rgba.encode_device(dl_view, pix_fmt="rgba")
            dec_rgba = dec.decode_au(au_rgba)
            assert dec_rgba is not None
            exp_y_rgba = np.clip(((66 * arr[:, :, 0].astype(int) + 129 * arr[:, :, 1].astype(int) + 25 * arr[:, :, 2].astype(int) + 128) >> 8) + 16, 0, 255).astype(np.uint8)
            assert psnr(exp_y_rgba, dec_rgba.y) > 38.0

            # 3. GPU-to-GPU decode_au_device -> encode_device (nv12_cuda_array + yuv420p_cuda_arrays)
            dev_f = dec.decode_au_device(au_rgba)
            assert dev_f is not None and dev_f.nv12 != 0
            au_t1, _ = enc_trans.encode_device(dev_f.nv12_cuda_array(), pix_fmt="nv12")
            au_t2, _ = enc_trans.encode_device(dev_f.yuv420p_cuda_arrays(), pix_fmt="yuv420p")
            assert len(au_t1) > 0 and len(au_t2) > 0
            assert dec.decode_au(au_t1) is not None and dec.decode_au(au_t2) is not None
        finally:
            cu.cuMemFree_v2(d_ptr.value)
    print("[PASS] py_zero_copy_gpu: __cuda_array_interface__ + __dlpack__ + GPU-to-GPU transcode")


def test_dynamic_resolution_switch():
    with cu264.Decoder() as dec:
        for w, h, prof in [(640, 360, "high"), (1280, 720, "high"), (640, 360, "baseline")]:
            with cu264.Encoder(w, h, fps=30, bitrate_kbps=3500, preset="superfast", profile=prof) as enc:
                uv = np.full((h // 2, w), 128, dtype=np.uint8)
                for i in range(4):
                    y = np.full((h, w), (50 + i * 20) & 0xFF, dtype=np.uint8)
                    bs, _ = enc.encode_nv12(y, uv, force_idr=(i == 0))
                    fr = dec.decode_au(bs)
                    assert fr is not None and fr.width == w and fr.height == h
    print("[PASS] py_dynamic_resolution_switch: 640x360 -> 1280x720 -> 640x360 decoder realloc cleanly passed")


def main():
    if os.environ.get("CU264_CPU_ONLY") == "1" or "--cpu-only" in sys.argv:
        test_api_validation()
        print("[PASS] cu264 Python bindings CPU-only ABI/validation check passed!")
        return
    test_probe_and_errors()
    test_nv12_and_i420_roundtrip()
    test_main_profile_cabac_roundtrip()
    test_high_profile_cabac_roundtrip()
    test_zero_copy_gpu_cuda_array_and_dlpack()
    test_high_profile_bframe_reorder_flush()
    test_dynamic_resolution_switch()
    print("[ALL PASS] cu264 Python bindings verified cleanly!")


if __name__ == "__main__":
    main()
