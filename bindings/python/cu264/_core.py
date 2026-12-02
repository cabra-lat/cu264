# Copyright (C) 2026 cabra-lat
# SPDX-License-Identifier: GPL-2.0-or-later
"""Low-level ctypes bindings and shared library discovery for libcu264."""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
from pathlib import Path


class Cu264EncConfig(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("fps", ctypes.c_int),
        ("bitrate_kbps", ctypes.c_int),
        ("gop_size", ctypes.c_int),
        ("enable_deblock", ctypes.c_int),
        ("enable_halfpel", ctypes.c_int),
        ("enable_p_intra", ctypes.c_int),
        ("preset", ctypes.c_int),
        ("profile", ctypes.c_int),
        ("device_id", ctypes.c_int),
    ]


class Cu264EncStats(ctypes.Structure):
    _fields_ = [
        ("gpu_ms", ctypes.c_double),
        ("pack_ms", ctypes.c_double),
        ("qp", ctypes.c_int),
        ("skip_pct", ctypes.c_double),
        ("intra_mbs", ctypes.c_int),
        ("is_idr", ctypes.c_int),
        ("bytes", ctypes.c_int),
    ]


class Cu264DevInput(ctypes.Structure):
    _fields_ = [
        ("planes", ctypes.c_uint64 * 3),
        ("strides", ctypes.c_int * 3),
        ("pix_fmt", ctypes.c_int),
        ("cuda_stream", ctypes.c_void_p),
    ]


class Cu264DecFrame(ctypes.Structure):
    _fields_ = [
        ("y", ctypes.c_void_p),
        ("u", ctypes.c_void_p),
        ("v", ctypes.c_void_p),
        ("nv12", ctypes.c_void_p),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("y_stride", ctypes.c_int),
        ("uv_stride", ctypes.c_int),
        ("frame_num", ctypes.c_int),
        ("is_idr", ctypes.c_int),
        ("parse_ms", ctypes.c_double),
        ("gpu_ms", ctypes.c_double),
    ]


class Cu264DecDevFrame(ctypes.Structure):
    _fields_ = [
        ("y", ctypes.c_uint64),
        ("u", ctypes.c_uint64),
        ("v", ctypes.c_uint64),
        ("nv12", ctypes.c_uint64),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("y_stride", ctypes.c_int),
        ("uv_stride", ctypes.c_int),
        ("nv12_stride", ctypes.c_int),
        ("frame_num", ctypes.c_int),
        ("is_idr", ctypes.c_int),
        ("parse_ms", ctypes.c_double),
        ("gpu_ms", ctypes.c_double),
    ]


def _load_library() -> ctypes.CDLL:
    here = Path(__file__).resolve().parent
    names = ["cu264.dll", "libcu264.dll"] if sys.platform == "win32" else ["libcu264.so.0", "libcu264.so"]
    candidates: list[str] = []

    env_path = os.environ.get("CU264_LIB")
    if env_path:
        candidates.append(env_path)

    for nm in names:
        candidates.append(str(here / "_lib" / nm))

    # Walk upward toward repo root / build dirs during uninstalled source or editable runs
    for base in (here, here.parent, here.parent.parent, here.parent.parent.parent):
        for nm in names:
            candidates.append(str(base / nm))
            candidates.append(str(base / "build" / nm))
            candidates.append(str(base / "build" / "Release" / nm))

    found_sys = ctypes.util.find_library("cu264")
    if found_sys:
        candidates.append(found_sys)

    candidates.extend(names)
    if sys.platform != "win32":
        candidates.extend(["/usr/local/lib/libcu264.so.0", "/usr/lib/libcu264.so.0"])

    last_err: OSError | None = None
    seen: set[str] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if os.path.isabs(cand) and not os.path.exists(cand):
            continue
        try:
            lib = ctypes.CDLL(cand)
            _bind_symbols(lib)
            return lib
        except OSError as exc:
            last_err = exc
    raise ImportError(
        "Could not locate libcu264 shared library (tried CU264_LIB, bundled _lib, repo root, system library paths). "
        f"Last error: {last_err}"
    )


def _bind_symbols(lib: ctypes.CDLL) -> None:
    lib.cu264_device_count.argtypes = []
    lib.cu264_device_count.restype = ctypes.c_int
    lib.cu264_probe_device.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.cu264_probe_device.restype = ctypes.c_int
    lib.cu264_probe.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.cu264_probe.restype = ctypes.c_int

    lib.cu264_enc_config_default.argtypes = [ctypes.POINTER(Cu264EncConfig), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.cu264_enc_config_default.restype = None
    lib.cu264_enc_config_preset.argtypes = [ctypes.POINTER(Cu264EncConfig), ctypes.c_char_p]
    lib.cu264_enc_config_preset.restype = ctypes.c_int
    lib.cu264_enc_config_profile.argtypes = [ctypes.POINTER(Cu264EncConfig), ctypes.c_char_p]
    lib.cu264_enc_config_profile.restype = ctypes.c_int

    lib.cu264_enc_create.argtypes = [ctypes.POINTER(Cu264EncConfig)]
    lib.cu264_enc_create.restype = ctypes.c_void_p
    lib.cu264_enc_set_bitrate.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.cu264_enc_set_bitrate.restype = None
    lib.cu264_enc_force_idr.argtypes = [ctypes.c_void_p]
    lib.cu264_enc_force_idr.restype = None

    lib.cu264_enc_encode_nv12.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(Cu264EncStats),
    ]
    lib.cu264_enc_encode_nv12.restype = ctypes.c_int

    lib.cu264_enc_encode_yuv420p.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(Cu264EncStats),
    ]
    lib.cu264_enc_encode_yuv420p.restype = ctypes.c_int

    lib.cu264_enc_encode_device.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(Cu264DevInput),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(Cu264EncStats),
    ]
    lib.cu264_enc_encode_device.restype = ctypes.c_int

    lib.cu264_enc_destroy.argtypes = [ctypes.c_void_p]
    lib.cu264_enc_destroy.restype = None

    lib.cu264_dec_create_device.argtypes = [ctypes.c_int]
    lib.cu264_dec_create_device.restype = ctypes.c_void_p
    lib.cu264_dec_create.argtypes = []
    lib.cu264_dec_create.restype = ctypes.c_void_p
    lib.cu264_dec_decode_au.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(Cu264DecFrame)]
    lib.cu264_dec_decode_au.restype = ctypes.c_int
    lib.cu264_dec_decode_au_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(Cu264DecDevFrame)]
    lib.cu264_dec_decode_au_device.restype = ctypes.c_int
    lib.cu264_dec_flush.argtypes = [ctypes.c_void_p, ctypes.POINTER(Cu264DecFrame)]
    lib.cu264_dec_flush.restype = ctypes.c_int
    lib.cu264_dec_flush_device.argtypes = [ctypes.c_void_p, ctypes.POINTER(Cu264DecDevFrame)]
    lib.cu264_dec_flush_device.restype = ctypes.c_int
    lib.cu264_dec_destroy.argtypes = [ctypes.c_void_p]
    lib.cu264_dec_destroy.restype = None


_LIB: ctypes.CDLL | None = None


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_library()
    return _LIB
