# Copyright (C) 2026 cabra-lat
# SPDX-License-Identifier: GPL-2.0-or-later
"""Zero-copy GPU tensor extraction for __cuda_array_interface__ and __dlpack__."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any


KDL_CUDA = 2
KDL_CUDA_HOST = 3
KDL_CUDA_MANAGED = 13


class DLDevice(ctypes.Structure):
    _fields_ = [
        ("device_type", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
    ]


class DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),   # 0=int, 1=uint, 2=float
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class DLManagedTensor(ctypes.Structure):
    pass


DLManagedTensor._fields_ = [
    ("dl_tensor", DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", ctypes.c_void_p),
]


_PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
_PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PyCapsule_GetPointer.restype = ctypes.c_void_p


@dataclass
class GpuArrayView:
    ptr: int
    shape: tuple[int, ...]
    strides_bytes: tuple[int, ...]
    itemsize: int
    stream: int = 0
    _keepalive: Any = None


def extract_cuda_array_interface(obj: Any) -> GpuArrayView:
    """Inspect __cuda_array_interface__ (strides in bytes)."""
    cai = obj.__cuda_array_interface__
    shape = tuple(int(d) for d in cai["shape"])
    typestr = cai["typestr"]
    itemsize = int(typestr[2:]) if len(typestr) >= 3 and typestr[2:].isdigit() else 1
    if typestr not in ("|u1", "<u1", ">u1", "B"):
        raise TypeError(f"cu264 expects uint8 GPU array ('|u1'), got {typestr!r}")
    data = cai["data"]
    ptr = int(data[0])
    if not ptr:
        raise ValueError("Null GPU pointer in __cuda_array_interface__")
    raw_strides = cai.get("strides")
    if raw_strides is None:
        strides = []
        acc = itemsize
        for d in reversed(shape):
            strides.append(acc)
            acc *= d
        strides_bytes = tuple(reversed(strides))
    else:
        strides_bytes = tuple(int(s) for s in raw_strides)
    stream = int(cai.get("stream") or 0)
    # Per __cuda_array_interface__ spec, stream=1 is legacy default stream, stream=2 is per-thread default
    if stream in (0, 1, 2):
        stream = 0
    return GpuArrayView(ptr=ptr, shape=shape, strides_bytes=strides_bytes, itemsize=itemsize, stream=stream, _keepalive=obj)


def extract_dlpack(obj: Any) -> GpuArrayView:
    """Inspect __dlpack__ capsule (DLTensor strides are in elements, NULL means C-contiguous)."""
    capsule = obj.__dlpack__()
    ptr_mt = _PyCapsule_GetPointer(capsule, b"dltensor")
    if not ptr_mt:
        raise ValueError("Failed to read 'dltensor' PyCapsule pointer")
    mt = ctypes.cast(ptr_mt, ctypes.POINTER(DLManagedTensor)).contents
    dt = mt.dl_tensor
    if dt.device.device_type not in (KDL_CUDA, KDL_CUDA_MANAGED):
        raise TypeError(f"cu264 expects CUDA DLPack device (device_type={KDL_CUDA}), got {dt.device.device_type}")
    if dt.dtype.code != 1 or dt.dtype.bits != 8 or dt.dtype.lanes != 1:
        raise TypeError(f"cu264 expects uint8 DLPack tensor, got code={dt.dtype.code} bits={dt.dtype.bits}")
    ndim = int(dt.ndim)
    shape = tuple(int(dt.shape[i]) for i in range(ndim))
    itemsize = 1
    if not dt.strides:
        strides = []
        acc = itemsize
        for d in reversed(shape):
            strides.append(acc)
            acc *= d
        strides_bytes = tuple(reversed(strides))
    else:
        strides_bytes = tuple(int(dt.strides[i]) * itemsize for i in range(ndim))
    data_ptr = int(dt.data or 0) + int(dt.byte_offset or 0)
    if not data_ptr:
        raise ValueError("Null GPU data pointer inside DLManagedTensor")
    return GpuArrayView(
        ptr=data_ptr,
        shape=shape,
        strides_bytes=strides_bytes,
        itemsize=itemsize,
        stream=0,
        _keepalive=(obj, capsule),
    )


def extract_gpu_view(obj: Any) -> GpuArrayView:
    if hasattr(obj, "__cuda_array_interface__"):
        return extract_cuda_array_interface(obj)
    if hasattr(obj, "__dlpack__"):
        return extract_dlpack(obj)
    raise TypeError(f"Object of type {type(obj).__name__} does not expose __cuda_array_interface__ or __dlpack__")
