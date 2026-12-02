# Copyright (C) 2026 cabra-lat
# SPDX-License-Identifier: GPL-2.0-or-later
"""High-level Python & zero-copy GPU API for cu264."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._core import (
    Cu264DecDevFrame,
    Cu264DecFrame,
    Cu264DevInput,
    Cu264EncConfig,
    Cu264EncStats,
    get_lib,
)
from ._dlpack import extract_gpu_view

FMT_NV12 = 0
FMT_YUV420P = 1
FMT_BGRA = 2
FMT_RGBA = 3

_PIX_FMT_MAP = {
    FMT_NV12: FMT_NV12,
    "nv12": FMT_NV12,
    FMT_YUV420P: FMT_YUV420P,
    "yuv420p": FMT_YUV420P,
    "i420": FMT_YUV420P,
    FMT_BGRA: FMT_BGRA,
    "bgra": FMT_BGRA,
    FMT_RGBA: FMT_RGBA,
    "rgba": FMT_RGBA,
}


@dataclass(frozen=True)
class EncStats:
    gpu_ms: float
    pack_ms: float
    qp: int
    skip_pct: float
    intra_mbs: int
    is_idr: bool
    bytes: int


@dataclass(frozen=True)
class DevInput:
    planes: tuple[int, ...]
    strides: tuple[int, ...]
    pix_fmt: int | str = FMT_NV12
    cuda_stream: int | None = None


@dataclass
class DecFrame:
    y: np.ndarray
    u: np.ndarray
    v: np.ndarray
    nv12: np.ndarray
    width: int
    height: int
    frame_num: int
    is_idr: bool
    parse_ms: float
    gpu_ms: float


class CudaPlaneView:
    """__cuda_array_interface__ view onto a GPU buffer."""

    def __init__(self, ptr: int, shape: tuple[int, ...], strides_bytes: tuple[int, ...], owner: Any = None):
        self._owner = owner
        self.__cuda_array_interface__ = {
            "shape": shape,
            "typestr": "|u1",
            "data": (int(ptr), False),
            "strides": strides_bytes,
            "version": 3,
        }


@dataclass
class DecDevFrame:
    y: int
    u: int
    v: int
    nv12: int
    width: int
    height: int
    y_stride: int
    uv_stride: int
    nv12_stride: int
    frame_num: int
    is_idr: bool
    parse_ms: float
    gpu_ms: float

    def to_dev_input(self, pix_fmt: str = "nv12", cuda_stream: int | None = None) -> DevInput:
        fmt = _resolve_pix_fmt(pix_fmt)
        if fmt == FMT_NV12:
            return DevInput(
                planes=(self.nv12, self.nv12 + self.nv12_stride * self.height),
                strides=(self.nv12_stride, self.nv12_stride),
                pix_fmt=FMT_NV12,
                cuda_stream=cuda_stream,
            )
        if fmt == FMT_YUV420P:
            return DevInput(
                planes=(self.y, self.u, self.v),
                strides=(self.y_stride, self.uv_stride, self.uv_stride),
                pix_fmt=FMT_YUV420P,
                cuda_stream=cuda_stream,
            )
        raise ValueError(f"Decoded frame only exposes NV12 or YUV420P GPU planes, got {pix_fmt!r}")

    def nv12_cuda_array(self) -> tuple[CudaPlaneView, CudaPlaneView]:
        y_view = CudaPlaneView(self.nv12, (self.height, self.width), (self.nv12_stride, 1), owner=self)
        uv_view = CudaPlaneView(
            self.nv12 + self.nv12_stride * self.height,
            (self.height // 2, self.width),
            (self.nv12_stride, 1),
            owner=self,
        )
        return y_view, uv_view

    def yuv420p_cuda_arrays(self) -> tuple[CudaPlaneView, CudaPlaneView, CudaPlaneView]:
        cw, ch = (self.width + 1) // 2, (self.height + 1) // 2
        return (
            CudaPlaneView(self.y, (self.height, self.width), (self.y_stride, 1), owner=self),
            CudaPlaneView(self.u, (ch, cw), (self.uv_stride, 1), owner=self),
            CudaPlaneView(self.v, (ch, cw), (self.uv_stride, 1), owner=self),
        )


def _resolve_pix_fmt(pix_fmt: int | str) -> int:
    key = pix_fmt.lower() if isinstance(pix_fmt, str) else pix_fmt
    if key not in _PIX_FMT_MAP:
        raise ValueError(f"Unsupported pixel format: {pix_fmt!r}")
    return _PIX_FMT_MAP[key]


def device_count() -> int:
    return int(get_lib().cu264_device_count())


def probe(device_id: int = -1) -> tuple[bool, str]:
    buf = ctypes.create_string_buffer(256)
    ok = int(get_lib().cu264_probe_device(int(device_id), buf, len(buf)))
    return bool(ok), buf.value.decode("utf-8", errors="replace")


def _as_uint8_plane(arr: Any, height: int, width: int, explicit_stride: int | None) -> tuple[np.ndarray, int]:
    np_arr = np.asarray(arr, dtype=np.uint8)
    if np_arr.ndim == 2:
        if np_arr.shape[0] < height or np_arr.shape[1] < width:
            raise ValueError(f"Plane shape {np_arr.shape} smaller than expected ({height}, {width})")
        if np_arr.strides[1] != 1:
            np_arr = np.ascontiguousarray(np_arr)
        stride = explicit_stride if explicit_stride is not None else int(np_arr.strides[0])
        return np_arr, stride
    if np_arr.ndim == 1:
        stride = explicit_stride if explicit_stride is not None else width
        if np_arr.size < height * stride:
            raise ValueError(f"1D plane too small ({np_arr.size} < {height * stride})")
        np_arr = np.ascontiguousarray(np_arr)
        return np_arr, stride
    raise ValueError(f"Expected 1D or 2D uint8 array, got ndim={np_arr.ndim}")


class Encoder:
    """cu264 CUDA compute H.264 encoder (Constrained Baseline, Main, or Constrained High Profile)."""

    def __init__(
        self,
        width: int,
        height: int,
        fps: int = 30,
        bitrate_kbps: int = 4500,
        gop_size: int | None = None,
        preset: str = "medium",
        profile: str = "baseline",
        enable_deblock: bool | None = None,
        enable_halfpel: bool | None = None,
        enable_p_intra: bool | None = None,
        device_id: int = -1,
    ):
        self._lib = get_lib()
        self.width = int(width)
        self.height = int(height)
        cfg = Cu264EncConfig()
        self._lib.cu264_enc_config_default(ctypes.byref(cfg), self.width, self.height, int(fps), int(bitrate_kbps))
        if self._lib.cu264_enc_config_preset(ctypes.byref(cfg), preset.encode("utf-8")) != 0:
            raise ValueError(f"Unknown preset: {preset!r}")
        if self._lib.cu264_enc_config_profile(ctypes.byref(cfg), profile.encode("utf-8")) != 0:
            raise ValueError(f"Unsupported profile: {profile!r}")
        if gop_size is not None:
            cfg.gop_size = int(gop_size)
        if enable_deblock is not None:
            cfg.enable_deblock = 1 if enable_deblock else 0
        if enable_halfpel is not None:
            cfg.enable_halfpel = 1 if enable_halfpel else 0
        if enable_p_intra is not None:
            cfg.enable_p_intra = 1 if enable_p_intra else 0
        cfg.device_id = int(device_id)
        self._handle = self._lib.cu264_enc_create(ctypes.byref(cfg))
        if not self._handle:
            raise RuntimeError("cu264_enc_create failed (check GPU availability and dimensions)")

    def __enter__(self) -> Encoder:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.cu264_enc_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def _require_open(self) -> int:
        if not self._handle:
            raise RuntimeError("Encoder is closed")
        return self._handle

    def set_bitrate(self, bitrate_kbps: int) -> None:
        self._lib.cu264_enc_set_bitrate(self._require_open(), int(bitrate_kbps))

    def force_idr(self) -> None:
        self._lib.cu264_enc_force_idr(self._require_open())

    def encode_nv12(
        self,
        y: Any,
        uv: Any | None = None,
        force_idr: bool = False,
        y_stride: int | None = None,
        uv_stride: int | None = None,
    ) -> tuple[bytes, EncStats]:
        enc = self._require_open()
        ch = (self.height + 1) // 2
        if uv is None:
            full = np.ascontiguousarray(np.asarray(y, dtype=np.uint8))
            y_arr = full[: self.height * self.width]
            uv_arr = full[self.height * self.width :]
            ys = self.width
            uvs = self.width
        else:
            y_arr, ys = _as_uint8_plane(y, self.height, self.width, y_stride)
            uv_arr, uvs = _as_uint8_plane(uv, ch, self.width, uv_stride)
        out_ptr = ctypes.c_void_p()
        st = Cu264EncStats()
        rc = self._lib.cu264_enc_encode_nv12(
            enc,
            y_arr.ctypes.data,
            ys,
            uv_arr.ctypes.data,
            uvs,
            1 if force_idr else 0,
            ctypes.byref(out_ptr),
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(f"cu264_enc_encode_nv12 failed with rc={rc}")
        return ctypes.string_at(out_ptr.value, st.bytes), EncStats(
            gpu_ms=st.gpu_ms,
            pack_ms=st.pack_ms,
            qp=st.qp,
            skip_pct=st.skip_pct,
            intra_mbs=st.intra_mbs,
            is_idr=bool(st.is_idr),
            bytes=st.bytes,
        )

    def encode_yuv420p(
        self,
        y: Any,
        u: Any,
        v: Any,
        force_idr: bool = False,
        y_stride: int | None = None,
        u_stride: int | None = None,
        v_stride: int | None = None,
    ) -> tuple[bytes, EncStats]:
        enc = self._require_open()
        cw = (self.width + 1) // 2
        ch = (self.height + 1) // 2
        y_arr, ys = _as_uint8_plane(y, self.height, self.width, y_stride)
        u_arr, us = _as_uint8_plane(u, ch, cw, u_stride)
        v_arr, vs = _as_uint8_plane(v, ch, cw, v_stride)
        out_ptr = ctypes.c_void_p()
        st = Cu264EncStats()
        rc = self._lib.cu264_enc_encode_yuv420p(
            enc,
            y_arr.ctypes.data, ys,
            u_arr.ctypes.data, us,
            v_arr.ctypes.data, vs,
            1 if force_idr else 0,
            ctypes.byref(out_ptr),
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(f"cu264_enc_encode_yuv420p failed with rc={rc}")
        return ctypes.string_at(out_ptr.value, st.bytes), EncStats(
            gpu_ms=st.gpu_ms,
            pack_ms=st.pack_ms,
            qp=st.qp,
            skip_pct=st.skip_pct,
            intra_mbs=st.intra_mbs,
            is_idr=bool(st.is_idr),
            bytes=st.bytes,
        )

    def encode_device(
        self,
        frame: DevInput | DecDevFrame | Any | tuple[Any, ...],
        pix_fmt: int | str | None = None,
        cuda_stream: int | None = None,
        force_idr: bool = False,
    ) -> tuple[bytes, EncStats]:
        """Encode zero-copy from GPU pointers, DecDevFrame, __cuda_array_interface__, or __dlpack__."""
        enc = self._require_open()
        keepalive: Any = None
        dev_in = Cu264DevInput()

        if isinstance(frame, DecDevFrame):
            frame = frame.to_dev_input(pix_fmt or "nv12", cuda_stream=cuda_stream)

        if isinstance(frame, DevInput):
            fmt = _resolve_pix_fmt(pix_fmt if pix_fmt is not None else frame.pix_fmt)
            for i, p in enumerate(frame.planes[:3]):
                dev_in.planes[i] = int(p)
            for i, s in enumerate(frame.strides[:3]):
                dev_in.strides[i] = int(s)
            dev_in.pix_fmt = fmt
            stream_val = cuda_stream if cuda_stream is not None else frame.cuda_stream
            dev_in.cuda_stream = ctypes.c_void_p(int(stream_val)) if stream_val else None
        elif isinstance(frame, (tuple, list)):
            views = [extract_gpu_view(item) for item in frame]
            keepalive = views
            if len(views) == 2:
                fmt = _resolve_pix_fmt(pix_fmt if pix_fmt is not None else FMT_NV12)
                if fmt != FMT_NV12:
                    raise ValueError("2-plane GPU tuple requires NV12 pix_fmt")
                dev_in.planes[0], dev_in.planes[1] = views[0].ptr, views[1].ptr
                dev_in.strides[0] = views[0].strides_bytes[0]
                dev_in.strides[1] = views[1].strides_bytes[0]
            elif len(views) == 3:
                fmt = _resolve_pix_fmt(pix_fmt if pix_fmt is not None else FMT_YUV420P)
                if fmt != FMT_YUV420P:
                    raise ValueError("3-plane GPU tuple requires YUV420P pix_fmt")
                for i in range(3):
                    dev_in.planes[i] = views[i].ptr
                    dev_in.strides[i] = views[i].strides_bytes[0]
            else:
                raise ValueError(f"Expected 2 (NV12) or 3 (YUV420P) GPU planes, got {len(views)}")
            dev_in.pix_fmt = fmt
            stream_val = cuda_stream if cuda_stream is not None else (views[0].stream or None)
            dev_in.cuda_stream = ctypes.c_void_p(int(stream_val)) if stream_val else None
        else:
            view = extract_gpu_view(frame)
            keepalive = view
            if len(view.shape) == 3 and view.shape[2] == 4:
                if view.strides_bytes[1] != 4 or view.strides_bytes[2] != 1:
                    raise ValueError(f"RGB32 GPU tensor must have packed 4-byte pixels, got strides {view.strides_bytes}")
                fmt = _resolve_pix_fmt(pix_fmt if pix_fmt is not None else FMT_RGBA)
                if fmt not in (FMT_BGRA, FMT_RGBA):
                    raise ValueError("3D (H,W,4) tensor requires BGRA or RGBA pix_fmt")
                dev_in.planes[0] = view.ptr
                dev_in.strides[0] = view.strides_bytes[0]
                dev_in.pix_fmt = fmt
            elif len(view.shape) == 2 and view.shape[0] >= self.height + (self.height + 1) // 2:
                fmt = _resolve_pix_fmt(pix_fmt if pix_fmt is not None else FMT_NV12)
                if fmt != FMT_NV12 or view.strides_bytes[1] != 1:
                    raise ValueError("2D packed GPU tensor requires contiguous-row NV12")
                row_pitch = view.strides_bytes[0]
                dev_in.planes[0] = view.ptr
                dev_in.planes[1] = view.ptr + row_pitch * self.height
                dev_in.strides[0] = row_pitch
                dev_in.strides[1] = row_pitch
                dev_in.pix_fmt = FMT_NV12
            else:
                raise ValueError(f"Unsupported single-tensor GPU shape {view.shape}; expected (H,W,4) RGBA/BGRA or (H*3//2,W) NV12")
            stream_val = cuda_stream if cuda_stream is not None else (view.stream or None)
            dev_in.cuda_stream = ctypes.c_void_p(int(stream_val)) if stream_val else None

        out_ptr = ctypes.c_void_p()
        st = Cu264EncStats()
        rc = self._lib.cu264_enc_encode_device(
            enc,
            ctypes.byref(dev_in),
            1 if force_idr else 0,
            ctypes.byref(out_ptr),
            ctypes.byref(st),
        )
        del keepalive
        if rc != 0:
            raise RuntimeError(f"cu264_enc_encode_device failed with rc={rc}")
        return ctypes.string_at(out_ptr.value, st.bytes), EncStats(
            gpu_ms=st.gpu_ms,
            pack_ms=st.pack_ms,
            qp=st.qp,
            skip_pct=st.skip_pct,
            intra_mbs=st.intra_mbs,
            is_idr=bool(st.is_idr),
            bytes=st.bytes,
        )


class Decoder:
    """cu264 CUDA compute H.264 Constrained Baseline decoder."""

    def __init__(self, device_id: int = -1):
        self._lib = get_lib()
        self._handle = self._lib.cu264_dec_create_device(int(device_id))
        if not self._handle:
            raise RuntimeError("cu264_dec_create_device failed")

    def __enter__(self) -> Decoder:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.cu264_dec_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def _require_open(self) -> int:
        if not self._handle:
            raise RuntimeError("Decoder is closed")
        return self._handle

    @staticmethod
    def _to_dec_frame(fr: Cu264DecFrame) -> DecFrame:
        w, h = fr.width, fr.height
        cw, ch = w // 2, h // 2
        y = np.empty((h, w), dtype=np.uint8)
        u = np.empty((ch, cw), dtype=np.uint8)
        v = np.empty((ch, cw), dtype=np.uint8)
        for r in range(h):
            y[r] = np.frombuffer(ctypes.string_at(fr.y + r * fr.y_stride, w), dtype=np.uint8)
        for r in range(ch):
            u[r] = np.frombuffer(ctypes.string_at(fr.u + r * fr.uv_stride, cw), dtype=np.uint8)
            v[r] = np.frombuffer(ctypes.string_at(fr.v + r * fr.uv_stride, cw), dtype=np.uint8)
        nv12_raw = ctypes.string_at(fr.nv12, w * h + w * ch)
        nv12 = np.frombuffer(nv12_raw, dtype=np.uint8).reshape((h + ch, w)).copy()
        return DecFrame(
            y=y,
            u=u,
            v=v,
            nv12=nv12,
            width=w,
            height=h,
            frame_num=fr.frame_num,
            is_idr=bool(fr.is_idr),
            parse_ms=fr.parse_ms,
            gpu_ms=fr.gpu_ms,
        )

    @staticmethod
    def _to_dec_dev_frame(df: Cu264DecDevFrame) -> DecDevFrame:
        return DecDevFrame(
            y=df.y,
            u=df.u,
            v=df.v,
            nv12=df.nv12,
            width=df.width,
            height=df.height,
            y_stride=df.y_stride,
            uv_stride=df.uv_stride,
            nv12_stride=df.nv12_stride,
            frame_num=df.frame_num,
            is_idr=bool(df.is_idr),
            parse_ms=df.parse_ms,
            gpu_ms=df.gpu_ms,
        )

    def decode_au(self, annexb: bytes | bytearray | memoryview) -> DecFrame | None:
        dec = self._require_open()
        raw = bytes(annexb)
        buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        fr = Cu264DecFrame()
        rc = self._lib.cu264_dec_decode_au(dec, ctypes.cast(buf, ctypes.c_void_p), len(raw), ctypes.byref(fr))
        if rc < 0:
            raise RuntimeError(f"cu264_dec_decode_au failed with rc={rc}")
        if rc == 0:
            return None
        return self._to_dec_frame(fr)

    def decode_au_device(self, annexb: bytes | bytearray | memoryview) -> DecDevFrame | None:
        dec = self._require_open()
        raw = bytes(annexb)
        buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        df = Cu264DecDevFrame()
        rc = self._lib.cu264_dec_decode_au_device(dec, ctypes.cast(buf, ctypes.c_void_p), len(raw), ctypes.byref(df))
        if rc < 0:
            raise RuntimeError(f"cu264_dec_decode_au_device failed with rc={rc}")
        if rc == 0:
            return None
        return self._to_dec_dev_frame(df)

    def flush(self) -> DecFrame | None:
        dec = self._require_open()
        fr = Cu264DecFrame()
        rc = self._lib.cu264_dec_flush(dec, ctypes.byref(fr))
        if rc < 0:
            raise RuntimeError(f"cu264_dec_flush failed with rc={rc}")
        if rc == 0:
            return None
        return self._to_dec_frame(fr)

    def flush_device(self) -> DecDevFrame | None:
        dec = self._require_open()
        df = Cu264DecDevFrame()
        rc = self._lib.cu264_dec_flush_device(dec, ctypes.byref(df))
        if rc < 0:
            raise RuntimeError(f"cu264_dec_flush_device failed with rc={rc}")
        if rc == 0:
            return None
        return self._to_dec_dev_frame(df)


__all__ = [
    "CudaPlaneView",
    "DecDevFrame",
    "DecFrame",
    "Decoder",
    "DevInput",
    "EncStats",
    "Encoder",
    "FMT_BGRA",
    "FMT_NV12",
    "FMT_RGBA",
    "FMT_YUV420P",
    "device_count",
    "probe",
]
