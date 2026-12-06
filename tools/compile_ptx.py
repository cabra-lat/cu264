#!/usr/bin/env python3
# Copyright (C) 2026 cabra-lat
# SPDX-License-Identifier: GPL-2.0-or-later
"""
Compiles `src/cu264_kernels.cu` to PTX via NVRTC (`compute_50` / Maxwell sm_50),
patches PTX ISA `.version 7.8 -> 7.4` for NVIDIA driver R470 compatibility,
verifies loading every encoder + decoder + deblock kernel via `libcuda.so.1`,
and emits `src/cu264_ptx.h`.
"""

import ctypes
import glob
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def find_nvrtc() -> Path:
    env_p = os.environ.get("NVRTC_LIB")
    if env_p and os.path.isfile(env_p):
        return Path(env_p)
    if os.name == "nt":
        cuda_path = os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        for pat in (
            f"{cuda_path}/bin/nvrtc64_*.dll",
            f"{cuda_path}/*/bin/nvrtc64_*.dll",
        ):
            hits = sorted(glob.glob(pat))
            if hits:
                return Path(hits[-1])
        raise FileNotFoundError("nvrtc64_*.dll not found (set CUDA_PATH or NVRTC_LIB)")
    cands = (
        glob.glob("/nix/store/*cuda-merged*/lib/libnvrtc.so")
        + glob.glob("/nix/store/*cuda_nvrtc*-lib/lib/libnvrtc.so")
        + ["/usr/local/cuda/lib64/libnvrtc.so", "/usr/lib/x86_64-linux-gnu/libnvrtc.so"]
    )
    for p in sorted(cands):
        if os.path.isfile(p):
            return Path(p)
    raise FileNotFoundError("libnvrtc.so not found (set NVRTC_LIB)")


def find_libcuda() -> ctypes.CDLL:
    if os.name == "nt":
        return ctypes.WinDLL("nvcuda.dll")
    for cand in (
        "libcuda.so.1",
        "/run/opengl-driver/lib/libcuda.so.1",
        "/usr/lib/wsl/lib/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
    ):
        try:
            return ctypes.CDLL(cand)
        except OSError:
            continue
    raise OSError("libcuda.so.1 not found")


def compile_ptx(cu_path: Path) -> bytes:
    nvrtc_path = find_nvrtc()
    nvrtc = ctypes.CDLL(str(nvrtc_path))
    nvrtc.nvrtcGetErrorString.restype = ctypes.c_char_p
    nvrtc.nvrtcGetErrorString.argtypes = [ctypes.c_int]

    src_text = cu_path.read_text(encoding="utf-8")
    src_text = src_text.replace(
        "#include <stdint.h>",
        "typedef signed char int8_t; typedef unsigned char uint8_t;\n"
        "typedef short int16_t; typedef unsigned short uint16_t;\n"
        "typedef int int32_t; typedef unsigned int uint32_t;\n"
        "typedef long long int64_t; typedef unsigned long long uint64_t;\n"
        "typedef unsigned long long uintptr_t;\n",
    )
    src_bytes = src_text.encode("utf-8")

    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, cu_path.name.encode("utf-8"), 0, None, None)
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed: {nvrtc.nvrtcGetErrorString(rc).decode()}")

    opts = (ctypes.c_char_p * 1)(b"--gpu-architecture=compute_50")
    rc = nvrtc.nvrtcCompileProgram(prog, 1, opts)

    log_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    if log_sz.value > 1:
        log_buf = ctypes.create_string_buffer(log_sz.value)
        nvrtc.nvrtcGetProgramLog(prog, log_buf)
        log_msg = log_buf.value.decode(errors="ignore").strip()
        if log_msg:
            print(f"[nvrtc log]\n{log_msg}")

    if rc != 0:
        raise RuntimeError(f"nvrtcCompileProgram failed ({rc}): {nvrtc.nvrtcGetErrorString(rc).decode()}")

    ptx_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
    nvrtc.nvrtcGetPTX(prog, ptx_buf)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    ptx_str = ptx_buf.value.decode("utf-8")
    ptx_str = re.sub(r"^\.version\s+7\.[5-9]\b", ".version 7.4", ptx_str, flags=re.MULTILINE)
    return ptx_str.encode("utf-8") + b"\x00"


REQUIRED_KERNELS = (
    b"k_pframe_me",
    b"k_pframe_encode_mb",
    b"k_iframe_diag",
    b"k_iframe_high_diag",
    b"k_iframe_high_fast_diag",
    b"k_iframe_persistent",
    b"k_iframe_high_persistent",
    b"k_iframe_high_fast_persistent",
    b"k_iframe_i16_persistent",
    b"k_p_intra_diag",
    b"k_p_intra_high_diag",
    b"k_p_intra_persistent",
    b"k_p_intra_high_persistent",
    b"k_aq_resolve",
    b"k_deblock_enc_diag",
    b"k_deblock_enc_persistent",
    b"k_enc_stage_yuv",
    b"k_enc_stage_rgb32",
    b"k_enc_pad_nv12",
    b"k_dec_inter_mb",
    b"k_dec_intra_diag",
    b"k_dec_intra_persistent",
    b"k_deblock_dec_diag",
    b"k_deblock_dec_persistent",
    b"k_pack_nv12",
)


def verify_ptx_with_cuda(ptx_bytes: bytes):
    cuda = find_libcuda()
    assert cuda.cuInit(0) == 0, "cuInit failed"
    dev = ctypes.c_int()
    assert cuda.cuDeviceGet(ctypes.byref(dev), 0) == 0, "cuDeviceGet failed"
    ctx = ctypes.c_void_p()
    assert cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0x04, dev) == 0, "cuCtxCreate_v2 failed"
    try:
        mod = ctypes.c_void_p()
        rc = cuda.cuModuleLoadData(ctypes.byref(mod), ptx_bytes)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData failed rc={rc}")
        for kname in REQUIRED_KERNELS:
            fn = ctypes.c_void_p()
            rc_f = cuda.cuModuleGetFunction(ctypes.byref(fn), mod, kname)
            assert rc_f == 0 and fn.value, f"Missing kernel {kname.decode()} (rc={rc_f})"
        cuda.cuModuleUnload(mod)
    finally:
        cuda.cuCtxDestroy_v2(ctx)


def write_ptx_header(ptx_bytes: bytes, hdr_path: Path):
    raw = ptx_bytes if ptx_bytes.endswith(b"\x00") else (ptx_bytes + b"\x00")
    lines = [
        "/* Auto-generated by tools/compile_ptx.py — do not edit manually. */",
        "#pragma once",
        f"static const unsigned int CU264_PTX_LEN = {len(raw)};",
        "static const char CU264_PTX[] = {",
    ]
    for off in range(0, len(raw), 16):
        chunk = raw[off:off + 16]
        lines.append("    " + ",".join(f"0x{b:02x}" for b in chunk) + ",")
    lines.append("};")
    hdr_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    cu_path = ROOT / "src" / "cu264_kernels.cu"
    hdr_path = ROOT / "src" / "cu264_ptx.h"
    print(f"[cu264-ptx] Compiling {cu_path.relative_to(ROOT)} with NVRTC compute_50...")
    ptx = compile_ptx(cu_path)
    print(f"[cu264-ptx] Verifying PTX ({len(ptx)} bytes) & {len(REQUIRED_KERNELS)} kernels on libcuda.so.1...")
    verify_ptx_with_cuda(ptx)
    write_ptx_header(ptx, hdr_path)
    print(f"[cu264-ptx] Generated {hdr_path.relative_to(ROOT)} cleanly.")


if __name__ == "__main__":
    main()
