#!/usr/bin/env python3
# Copyright (C) 2026 cabra-lat
# SPDX-License-Identifier: GPL-2.0-or-later
"""
Milestone 2 & Milestone 3 Conformance & Bit-Exactness Verification Suite for cu264:
  1. cu264 Encoder v2 (half-pel + P-intra + deblocking ON) -> ffmpeg -v error decode + zero-drift PSNR
  2. cu264 Decoder v1 vs ffmpeg bit-exact comparison (max_abs_diff == 0 on Y, U, V for ALL frames) on:
       a) cu264 Encoder v2 stream (1280x720, half-pel + P-intra + deblock ON)
       b) cu264 Encoder v2 stream with deblocking OFF
       c) External libx264 -profile:v baseline stream (I_4x4, I_16x16, P_16x16, P_16x8, P_8x16, P_8x8, P_Skip, refs=3, qpel, deblock ON)
       d) External libx264 -profile:v baseline stream with --no-deblock & cropped 640x360 resolution!
"""

import ctypes
import math
import os
import subprocess
import sys
from pathlib import Path
import tempfile

TMPD = Path(tempfile.mkdtemp(prefix="cu264_test_"))

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def load_cu264_lib() -> ctypes.CDLL:
    env_p = os.environ.get("CU264_LIB")
    if env_p:
        return ctypes.CDLL(env_p)
    if sys.platform == "win32":
        for cand in (ROOT / "cu264.dll", ROOT / "build" / "Release" / "cu264.dll", ROOT / "build" / "cu264.dll"):
            if cand.exists():
                return ctypes.CDLL(str(cand))
    return ctypes.CDLL(str(ROOT / "libcu264.so"))


LIB = load_cu264_lib()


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
        ("y", ctypes.POINTER(ctypes.c_uint8)),
        ("u", ctypes.POINTER(ctypes.c_uint8)),
        ("v", ctypes.POINTER(ctypes.c_uint8)),
        ("nv12", ctypes.POINTER(ctypes.c_uint8)),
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


LIB.cu264_device_count.argtypes = []
LIB.cu264_device_count.restype = ctypes.c_int
LIB.cu264_probe_device.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
LIB.cu264_probe_device.restype = ctypes.c_int
LIB.cu264_probe.argtypes = [ctypes.c_char_p, ctypes.c_int]
LIB.cu264_probe.restype = ctypes.c_int
LIB.cu264_enc_config_default.argtypes = [ctypes.POINTER(Cu264EncConfig), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
LIB.cu264_enc_config_preset.argtypes = [ctypes.POINTER(Cu264EncConfig), ctypes.c_char_p]
LIB.cu264_enc_config_preset.restype = ctypes.c_int
LIB.cu264_enc_config_profile.argtypes = [ctypes.POINTER(Cu264EncConfig), ctypes.c_char_p]
LIB.cu264_enc_config_profile.restype = ctypes.c_int
LIB.cu264_enc_create.argtypes = [ctypes.POINTER(Cu264EncConfig)]
LIB.cu264_enc_create.restype = ctypes.c_void_p
LIB.cu264_enc_encode_nv12.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(Cu264EncStats),
]
LIB.cu264_enc_encode_nv12.restype = ctypes.c_int
LIB.cu264_enc_encode_yuv420p.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(Cu264EncStats),
]
LIB.cu264_enc_encode_yuv420p.restype = ctypes.c_int
LIB.cu264_enc_encode_device.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(Cu264DevInput),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(Cu264EncStats),
]
LIB.cu264_enc_encode_device.restype = ctypes.c_int
LIB.cu264_enc_destroy.argtypes = [ctypes.c_void_p]

LIB.cu264_dec_create_device.argtypes = [ctypes.c_int]
LIB.cu264_dec_create_device.restype = ctypes.c_void_p
LIB.cu264_dec_create.argtypes = []
LIB.cu264_dec_create.restype = ctypes.c_void_p
LIB.cu264_dec_decode_au.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(Cu264DecFrame)]
LIB.cu264_dec_decode_au.restype = ctypes.c_int
LIB.cu264_dec_flush.argtypes = [ctypes.c_void_p, ctypes.POINTER(Cu264DecFrame)]
LIB.cu264_dec_flush.restype = ctypes.c_int
LIB.cu264_dec_decode_au_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(Cu264DecDevFrame)]
LIB.cu264_dec_decode_au_device.restype = ctypes.c_int
LIB.cu264_dec_flush_device.argtypes = [ctypes.c_void_p, ctypes.POINTER(Cu264DecDevFrame)]
LIB.cu264_dec_flush_device.restype = ctypes.c_int
LIB.cu264_dec_destroy.argtypes = [ctypes.c_void_p]


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    return 99.0 if mse < 1e-9 else 10.0 * math.log10((255.0 * 255.0) / mse)


def split_annexb_aus(data: bytes) -> list[bytes]:
    starts = []
    i = 0
    n = len(data)
    while i + 2 < n:
        if data[i] == 0 and data[i + 1] == 0 and data[i + 2] == 1:
            starts.append((i, 3))
            i += 3
        elif i + 3 < n and data[i] == 0 and data[i + 1] == 0 and data[i + 2] == 0 and data[i + 3] == 1:
            starts.append((i, 4))
            i += 4
        else:
            i += 1
    aus = []
    cur_start = None
    has_vcl = False
    for idx, (pos, sc_len) in enumerate(starts):
        nt = data[pos + sc_len] & 0x1F
        if cur_start is None:
            cur_start = pos
        if nt in (1, 5):
            if has_vcl:
                aus.append(data[cur_start:pos])
                cur_start = pos
            has_vcl = True
        elif has_vcl and nt in (7, 8, 9, 6):
            aus.append(data[cur_start:pos])
            cur_start = pos
            has_vcl = False
    if cur_start is not None and has_vcl:
        aus.append(data[cur_start:])
    return aus


def _extract_dec_frame(
    fr: Cu264DecFrame, expected_w: int, expected_h: int
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    assert fr.width == expected_w and fr.height == expected_h, (fr.width, fr.height)
    y_addr = ctypes.cast(fr.y, ctypes.c_void_p).value
    u_addr = ctypes.cast(fr.u, ctypes.c_void_p).value
    v_addr = ctypes.cast(fr.v, ctypes.c_void_p).value
    cw, ch = expected_w // 2, expected_h // 2
    y = np.empty((expected_h, expected_w), dtype=np.uint8)
    u = np.empty((ch, cw), dtype=np.uint8)
    v = np.empty((ch, cw), dtype=np.uint8)
    for r in range(expected_h):
        y[r] = np.frombuffer(ctypes.string_at(y_addr + r * fr.y_stride, expected_w), dtype=np.uint8)
    for r in range(ch):
        u[r] = np.frombuffer(ctypes.string_at(u_addr + r * fr.uv_stride, cw), dtype=np.uint8)
        v[r] = np.frombuffer(ctypes.string_at(v_addr + r * fr.uv_stride, cw), dtype=np.uint8)
    nv12_bytes = ctypes.string_at(ctypes.cast(fr.nv12, ctypes.c_void_p).value, expected_w * expected_h * 3 // 2)
    nv_y = np.frombuffer(nv12_bytes[:expected_w * expected_h], dtype=np.uint8).reshape(expected_h, expected_w)
    nv_uv = np.frombuffer(nv12_bytes[expected_w * expected_h:], dtype=np.uint8).reshape(ch, cw, 2)
    return (y, u, v), (nv_y.copy(), nv_uv.copy())


def decode_with_cu264(
    h264_path: Path, expected_w: int, expected_h: int, expect_zero_reorder: bool = True
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]]]:
    bs = h264_path.read_bytes()
    aus = split_annexb_aus(bs)
    dec = LIB.cu264_dec_create()
    assert dec, "cu264_dec_create failed"
    yuv_frames = []
    nv12_frames = []
    try:
        for idx, au in enumerate(aus):
            buf = (ctypes.c_ubyte * len(au)).from_buffer_copy(au)
            fr = Cu264DecFrame()
            rc = LIB.cu264_dec_decode_au(dec, buf, len(au), ctypes.byref(fr))
            if expect_zero_reorder:
                assert rc == 1, f"cu264_dec_decode_au failed at AU {idx}: rc={rc}"
            else:
                assert rc in (0, 1), f"cu264_dec_decode_au failed at AU {idx}: rc={rc}"
            if rc == 1:
                yuv, nv = _extract_dec_frame(fr, expected_w, expected_h)
                yuv_frames.append(yuv)
                nv12_frames.append(nv)
        while True:
            fr = Cu264DecFrame()
            rc = LIB.cu264_dec_flush(dec, ctypes.byref(fr))
            assert rc in (0, 1), f"cu264_dec_flush failed: rc={rc}"
            if rc == 0:
                break
            assert not expect_zero_reorder, "Zero-reorder stream delayed frames until flush!"
            yuv, nv = _extract_dec_frame(fr, expected_w, expected_h)
            yuv_frames.append(yuv)
            nv12_frames.append(nv)
    finally:
        LIB.cu264_dec_destroy(dec)
    return yuv_frames, nv12_frames


def decode_with_ffmpeg(h264_path: Path, w: int, h: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    # First check 0 errors in ffmpeg
    chk = subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-i", str(h264_path), "-f", "null", "-"], capture_output=True, text=True)
    assert chk.returncode == 0 and chk.stderr.strip() == "", f"ffmpeg error on {h264_path}: {chk.stderr}"
    raw_yuv = subprocess.check_output(
        ["ffmpeg", "-hide_banner", "-v", "error", "-i", str(h264_path), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
        stderr=subprocess.PIPE,
    )
    y_sz = w * h
    c_sz = (w // 2) * (h // 2)
    fsz = y_sz + 2 * c_sz
    assert len(raw_yuv) % fsz == 0
    nf = len(raw_yuv) // fsz
    out = []
    for i in range(nf):
        chunk = raw_yuv[i * fsz:(i + 1) * fsz]
        y = np.frombuffer(chunk[:y_sz], dtype=np.uint8).reshape(h, w).copy()
        u = np.frombuffer(chunk[y_sz:y_sz + c_sz], dtype=np.uint8).reshape(h // 2, w // 2).copy()
        v = np.frombuffer(chunk[y_sz + c_sz:], dtype=np.uint8).reshape(h // 2, w // 2).copy()
        out.append((y, u, v))
    return out


def verify_bitexact(name: str, h264_path: Path, w: int, h: int, expect_zero_reorder: bool = True):
    ff = decode_with_ffmpeg(h264_path, w, h)
    cu, nv = decode_with_cu264(h264_path, w, h, expect_zero_reorder=expect_zero_reorder)
    assert len(ff) == len(cu), f"{name}: frame count mismatch ffmpeg={len(ff)} cu264={len(cu)}"
    max_dy = max_du = max_dv = 0
    for i, ((fy, fu, fv), (cy, cu_, cv), (ny, nuv)) in enumerate(zip(ff, cu, nv)):
        dy = int(np.max(np.abs(fy.astype(np.int32) - cy.astype(np.int32))))
        du = int(np.max(np.abs(fu.astype(np.int32) - cu_.astype(np.int32))))
        dv = int(np.max(np.abs(fv.astype(np.int32) - cv.astype(np.int32))))
        max_dy = max(max_dy, dy)
        max_du = max(max_du, du)
        max_dv = max(max_dv, dv)
        # Also verify NV12 output matches Y, U, V bit-for-bit
        assert np.array_equal(ny, cy) and np.array_equal(nuv[:, :, 0], cu_) and np.array_equal(nuv[:, :, 1], cv), f"{name} frame {i}: NV12 mismatch"
        if dy or du or dv:
            # Locate first mismatch coordinates for easy diagnostics
            yx, xx = np.argwhere(fy != cy)[0] if dy else (0, 0)
            raise AssertionError(
                f"{name} frame {i} MISMATCH! max_diff=(Y:{dy}, U:{du}, V:{dv}) "
                f"first Y mismatch at ({xx},{yx}) [MB ({xx//16},{yx//16})]: ffmpeg={fy[yx,xx]} cu264={cy[yx,xx]}"
            )
    print(f"[PASS] {name}: {len(ff)} frames ({w}x{h}) BIT-EXACT match vs ffmpeg (max_diff Y={max_dy}, U={max_du}, V={max_dv})!")


def verify_ffprobe_profile(name: str, h264_path: Path, expected_profile: str):
    prof = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=profile", "-of", "csv=p=0", str(h264_path)],
        text=True,
    ).strip()
    assert expected_profile in prof, f"{name}: expected ffprobe profile containing {expected_profile!r}, got {prof!r}"


def run_cu264_encoder_test(enable_deblock: int, preset: str = "medium", profile: str = "baseline", n: int = 120) -> tuple[Path, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    w, h = 1280, 720
    cfg = Cu264EncConfig()
    LIB.cu264_enc_config_default(ctypes.byref(cfg), w, h, 60, 4500)
    assert LIB.cu264_enc_config_preset(ctypes.byref(cfg), preset.encode()) == 0
    assert LIB.cu264_enc_config_profile(ctypes.byref(cfg), profile.encode()) == 0
    cfg.enable_deblock = enable_deblock
    if preset == "medium":
        cfg.enable_halfpel = 1
        cfg.enable_p_intra = 1
    enc = LIB.cu264_enc_create(ctypes.byref(cfg))
    assert enc

    src_list = []
    out_bytes = bytearray()
    gpu_ms, pack_ms, p_intra_cnt = [], [], 0

    yy, xx = np.mgrid[0:h, 0:w]
    for f in range(n):
        # Smooth moving gradient + fine checkerboard to test half-pel ME & deblocking
        dx = f * 1.5
        y = ((xx - dx) * 0.35 + yy * 0.25 + 40 * np.sin((xx - dx) * 0.03) * np.cos(yy * 0.03)).clip(16, 235).astype(np.uint8)
        # Sharp high-contrast text-like box + sudden bright patch starting frame 35 (triggers P-Intra MBs!)
        bx, by = 120 + f * 3, 180 + (f % 15) * 2
        y[by:by + 64, bx:bx + 96] = 225
        if 35 <= f < 60:
            y[400:544, 700:960] = 240  # Sudden flat bright popup!
        u = np.full((h // 2, w // 2), 96 + (f % 20), dtype=np.uint8)
        v = np.full((h // 2, w // 2), 144 - (f % 20), dtype=np.uint8)
        uv = np.empty((h // 2, w), dtype=np.uint8)
        uv[:, 0::2] = u
        uv[:, 1::2] = v
        src_list.append((y, u, v))

        out_ptr = ctypes.c_void_p()
        st = Cu264EncStats()
        rc = LIB.cu264_enc_encode_nv12(enc, y.ctypes.data, w, uv.ctypes.data, w, 0, ctypes.byref(out_ptr), ctypes.byref(st))
        assert rc == 0 and st.bytes > 0
        out_bytes.extend(ctypes.string_at(out_ptr.value, st.bytes))
        if f >= 2:
            gpu_ms.append(st.gpu_ms)
            pack_ms.append(st.pack_ms)
        if not st.is_idr and st.intra_mbs > 0:
            p_intra_cnt += st.intra_mbs

    LIB.cu264_enc_destroy(enc)
    deblock_str = "deblock" if enable_deblock else "nodeblock"
    entropy_str = "CABAC" if profile in ("main", "high") else "CAVLC"
    h264_path = TMPD / (f"cu264_v2_{profile}_{preset}_{deblock_str}.h264")
    h264_path.write_bytes(bytes(out_bytes))

    dec_ff = decode_with_ffmpeg(h264_path, w, h)
    psnrs = [psnr(s[0], d[0]) for s, d in zip(src_list, dec_ff)]
    avg_gpu = float(np.mean(gpu_ms))
    avg_pack = float(np.mean(pack_ms))
    fps = 1000.0 / (avg_gpu + avg_pack)
    print(
        f"[PASS] cu264_enc ({profile}/{preset}/{deblock_str}, halfpel={cfg.enable_halfpel}, p_intra={p_intra_cnt} MBs): "
        f"GPU={avg_gpu:.2f}ms + {entropy_str}={avg_pack:.2f}ms = {avg_gpu+avg_pack:.2f}ms/f ({fps:.1f} FPS), "
        f"Y-PSNR min={min(psnrs):.2f} dB avg={np.mean(psnrs):.2f} dB, last={psnrs[-1]:.2f} dB"
    )
    return h264_path, dec_ff


def make_x264_stream(
    out_path: Path, w: int, h: int, refs: int, deblock: bool,
    profile: str = "baseline", weightp: int = 0, fade: bool = False,
    coder: int | None = None, cqm: str | None = None,
    bframes: int = 0, b_pyramid: str | None = None, direct: str | None = None,
    weightb: bool | None = None, open_gop: bool = False, frames: int = 24,
):
    # Generate test frames (textured noise + moving boxes + flash or fade) encoded by libx264!
    raw_path = out_path.with_suffix(".yuv")
    yy, xx = np.mgrid[0:h, 0:w]
    rng = np.random.default_rng(42)
    tex = rng.integers(20, 220, size=(h, w), dtype=np.uint8)
    base_y = (60 + 80 * np.sin(xx * 0.05) * np.cos(yy * 0.05) + (xx % 32)).astype(np.float32)
    base_u = (100 + 30 * np.sin(xx[::2, ::2] * 0.04)).astype(np.float32)
    base_v = (150 + 30 * np.cos(yy[::2, ::2] * 0.04)).astype(np.float32)
    with open(raw_path, "wb") as f:
        for i in range(frames):
            if fade:
                gain = 0.4 + 0.05 * i
                frame_y = np.clip(base_y * gain + i * 3, 16, 235).astype(np.uint8)
                frame_u = np.clip((base_u - 128) * gain + 128 + i * 2, 16, 240).astype(np.uint8)
                frame_v = np.clip((base_v - 128) * gain + 128 - i * 2, 16, 240).astype(np.uint8)
            else:
                frame_y = np.roll(tex, shift=(i * 3, i * 2), axis=(0, 1)).copy()
                if i % 7 == 3:
                    frame_y[h // 4:3 * h // 4, w // 4:3 * w // 4] = (40 + i * 7) % 240
                frame_u = ((xx[::2, ::2] + i * 5) & 0xFF).astype(np.uint8)
                frame_v = ((yy[::2, ::2] * 2 + i * 3) & 0xFF).astype(np.uint8)
            f.write(frame_y.tobytes() + frame_u.tobytes() + frame_v.tobytes())

    cabac = (1 if profile in ("main", "high") else 0) if coder is None else coder
    x264_params = f"bframes={bframes}:cabac={cabac}:ref={refs}:deblock={1 if deblock else 0}:weightp={weightp}"
    if b_pyramid:
        x264_params += f":b-pyramid={b_pyramid}"
    if direct:
        x264_params += f":direct={direct}"
    if weightb is not None:
        x264_params += f":weightb={1 if weightb else 0}"
    if open_gop:
        x264_params += ":open-gop=1"
    if cqm:
        x264_params += f":cqm={cqm}"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", "30", "-i", str(raw_path),
        "-c:v", "libx264", "-profile:v", profile, "-partitions", "all", "-preset", "medium", "-crf", "23",
        "-g", "12", "-x264-params", x264_params,
        "-f", "h264", str(out_path),
    ], check=True)


def make_explicit_weighted_b_stream(out_path: Path):
    """Synthesize a 64x16 Main CAVLC stream with explicit weighted_bipred_idc=1."""
    bits: list[int] = []

    def put(val: int, n: int):
        for i in range(n - 1, -1, -1):
            bits.append((val >> i) & 1)

    def ue(v: int):
        x = v + 1
        lz = x.bit_length() - 1
        put(0, lz)
        put(x, lz + 1)

    def se(v: int):
        ue(-2 * v if v <= 0 else 2 * v - 1)

    def flush_nal(hdr: int) -> bytes:
        put(1, 1)
        while len(bits) & 7:
            put(0, 1)
        rbsp = bytes(
            sum(bits[i + b] << (7 - b) for b in range(8))
            for i in range(0, len(bits), 8)
        )
        bits.clear()
        out = bytearray(b"\x00\x00\x00\x01" + bytes([hdr]))
        zeros = 0
        for byte in rbsp:
            if zeros >= 2 and byte <= 3:
                out.append(3)
                zeros = 0
            out.append(byte)
            zeros = zeros + 1 if byte == 0 else 0
        return bytes(out)

    def encode_ipcm(is_idr: bool, fn: int, poc_lsb: int, by: int, bu: int, bv: int) -> bytes:
        ue(0); ue(7 if is_idr else 5); ue(0); put(fn, 4)
        if is_idr:
            ue(0)
        put(poc_lsb, 4)
        put(0, 2 if is_idr else 3)
        se(0); ue(1)
        for _ in range(4):
            if not is_idr:
                ue(0)
            ue(25 if is_idr else 30)
            while len(bits) & 7:
                put(0, 1)
            for i in range(256):
                put((by + (i & 31)) & 0xFF, 8)
            for i in range(64):
                put((bu + (i & 15)) & 0xFF, 8)
            for i in range(64):
                put((bv + (i & 15)) & 0xFF, 8)
        return flush_nal(0x65 if is_idr else 0x41)

    # SPS + PPS (weighted_bipred_idc = 1)
    put(77, 8); put(0, 8); put(30, 8)
    ue(0); ue(0); ue(0); ue(0); ue(2); put(0, 1)
    ue(3); ue(0); put(1, 1); put(1, 1); put(0, 1); put(0, 1)
    bs = bytearray(flush_nal(0x67))

    ue(0); ue(0); put(0, 1); put(0, 1); ue(0); ue(0); ue(0); put(0, 1)
    put(1, 2); se(0); se(0); se(0); put(1, 1); put(0, 2)
    bs.extend(flush_nal(0x68))

    bs.extend(encode_ipcm(True, 0, 0, 60, 100, 140))
    bs.extend(encode_ipcm(False, 1, 4, 150, 180, 90))

    # B-slice exercising B_L0_16x16, B_L1_16x16, B_Bi_16x16, and B_Bi_Bi_16x8
    ue(0); ue(6); ue(0); put(2, 4); put(2, 4)
    put(1, 1); put(0, 1); put(0, 1); put(0, 1)
    ue(5); ue(6)
    put(1, 1); se(48); se(-11); put(1, 1); se(80); se(7); se(40); se(-9)
    put(1, 1); se(20); se(15); put(1, 1); se(52); se(-13); se(96); se(11)
    se(0); ue(0); se(0); se(0)
    ue(0); ue(1); se(3); se(-1); ue(0)
    ue(0); ue(2); se(-2); se(2); ue(0)
    ue(0); ue(3); se(1); se(2); se(-1); se(3); ue(0)
    ue(0); ue(20)
    for i in range(8):
        se(1 if (i & 1) else -2)
    ue(0)
    bs.extend(flush_nal(0x01))
    out_path.write_bytes(bytes(bs))


def main():
    dev = ctypes.create_string_buffer(128)
    assert LIB.cu264_probe(dev, 128) == 1
    print(f"GPU Probe: {dev.value.decode()}")

    # Milestone 2 Gate: Encoder v2 (deblocking ON & OFF, plus fast presets)
    p_deb, _ = run_cu264_encoder_test(enable_deblock=1, preset="medium")
    p_nodeb, _ = run_cu264_encoder_test(enable_deblock=0, preset="medium")
    p_ultra, _ = run_cu264_encoder_test(enable_deblock=0, preset="ultrafast")
    p_super, _ = run_cu264_encoder_test(enable_deblock=1, preset="superfast")

    # Milestone 3 Gate A: cu264 Decoder vs ffmpeg on cu264 own bitstreams
    verify_bitexact("cu264_self_deblock", p_deb, 1280, 720)
    verify_bitexact("cu264_self_nodeblock", p_nodeb, 1280, 720)
    verify_bitexact("cu264_self_ultrafast", p_ultra, 1280, 720)
    verify_bitexact("cu264_self_superfast", p_super, 1280, 720)

    # Main Profile (CABAC) Self Roundtrip & External libx264 Gate
    p_main_med, _ = run_cu264_encoder_test(enable_deblock=1, preset="medium", profile="main", n=60)
    p_main_sup, _ = run_cu264_encoder_test(enable_deblock=1, preset="superfast", profile="main", n=60)
    verify_ffprobe_profile("cu264_self_main_medium", p_main_med, "Main")
    verify_ffprobe_profile("cu264_self_main_superfast", p_main_sup, "Main")
    verify_bitexact("cu264_self_main_medium", p_main_med, 1280, 720)
    verify_bitexact("cu264_self_main_superfast", p_main_sup, 1280, 720)

    # Constrained High Profile (8x8 Transforms, Intra_8x8, CABAC) Self Roundtrip
    p_high_med, _ = run_cu264_encoder_test(enable_deblock=1, preset="medium", profile="high", n=60)
    p_high_sup, _ = run_cu264_encoder_test(enable_deblock=1, preset="superfast", profile="high", n=60)
    verify_ffprobe_profile("cu264_self_high_medium", p_high_med, "High")
    verify_ffprobe_profile("cu264_self_high_superfast", p_high_sup, "High")
    verify_bitexact("cu264_self_high_medium", p_high_med, 1280, 720)
    verify_bitexact("cu264_self_high_superfast", p_high_sup, 1280, 720)

    # Milestone 3 Gate B: cu264 Decoder vs ffmpeg on external libx264 Baseline & Main bitstreams!
    x264_1 = TMPD / ("test_x264_720_deb_ref3.h264")
    make_x264_stream(x264_1, 1280, 720, refs=3, deblock=True)
    verify_bitexact("libx264_baseline_720p_refs3_deblock", x264_1, 1280, 720)

    # Cropped 640x360 (non-multiple-of-16 height: 360 -> 368 coded with bottom crop=4!)
    x264_2 = TMPD / ("test_x264_360_nodeb_ref1.h264")
    make_x264_stream(x264_2, 640, 360, refs=1, deblock=False)
    verify_bitexact("libx264_baseline_640x360_crop_nodeblock", x264_2, 640, 360)

    # Multi-ref cropped 640x360 with deblock ON
    x264_3 = TMPD / ("test_x264_360_deb_ref3.h264")
    make_x264_stream(x264_3, 640, 360, refs=3, deblock=True)
    verify_bitexact("libx264_baseline_640x360_crop_refs3_deblock", x264_3, 640, 360)

    # Main Profile (CABAC) external libx264 720p refs=3 + cropped 640x360 no-deblock
    x264_m1 = TMPD / ("test_x264_main_720_deb_ref3.h264")
    make_x264_stream(x264_m1, 1280, 720, refs=3, deblock=True, profile="main")
    verify_bitexact("libx264_main_720p_refs3_deblock", x264_m1, 1280, 720)

    x264_m2 = TMPD / ("test_x264_main_360_nodeb_ref1.h264")
    make_x264_stream(x264_m2, 640, 360, refs=1, deblock=False, profile="main")
    verify_bitexact("libx264_main_640x360_crop_nodeblock", x264_m2, 640, 360)

    x264_m3 = TMPD / ("test_x264_main_360_weightp2.h264")
    make_x264_stream(x264_m3, 640, 360, refs=3, deblock=True, profile="main", weightp=2, fade=True)
    verify_bitexact("libx264_main_640x360_weightp2_fade", x264_m3, 640, 360)

    # High Profile (8x8 transforms, 8x8 intra + filtering, custom scaling matrices, CABAC & CAVLC)
    x264_h1 = TMPD / ("test_x264_high_720_8x8_jvt_weightp2.h264")
    make_x264_stream(x264_h1, 1280, 720, refs=3, deblock=True, profile="high", weightp=2, fade=True, cqm="jvt")
    verify_bitexact("libx264_high_720p_8x8_jvt_weightp2", x264_h1, 1280, 720)

    x264_h2 = TMPD / ("test_x264_high_360_cavlc_8x8.h264")
    make_x264_stream(x264_h2, 640, 360, refs=2, deblock=True, profile="high", weightp=0, coder=0)
    verify_bitexact("libx264_high_640x360_cavlc_8x8", x264_h2, 640, 360)

    # B-Slice Conformance Gate (Main & High, CABAC & CAVLC, spatial & temporal direct, b-pyramid, open-gop, weightb=1/2)
    x264_b0 = TMPD / "test_x264_main_360_bf3_spatial_wb.h264"
    make_x264_stream(x264_b0, 640, 360, refs=3, deblock=True, profile="main", weightp=2,
                     bframes=3, direct="spatial", weightb=True, frames=30)
    verify_bitexact("libx264_main_640x360_bf3_spatial_weightb", x264_b0, 640, 360, expect_zero_reorder=False)

    x264_b1 = TMPD / "test_x264_high_720_bf3_pyramid_temporal.h264"
    make_x264_stream(x264_b1, 1280, 720, refs=4, deblock=True, profile="high", weightp=2, cqm="jvt",
                     bframes=3, b_pyramid="normal", direct="temporal", weightb=True, frames=30)
    verify_bitexact("libx264_high_720p_bf3_pyramid_temporal", x264_b1, 1280, 720, expect_zero_reorder=False)

    x264_b2 = TMPD / "test_x264_high_360_bf3_pyramid_auto_opengop.h264"
    make_x264_stream(x264_b2, 640, 360, refs=3, deblock=True, profile="high", weightp=2,
                     bframes=3, b_pyramid="strict", direct="auto", weightb=True, open_gop=True, frames=30)
    verify_bitexact("libx264_high_640x360_bf3_pyramid_auto_opengop", x264_b2, 640, 360, expect_zero_reorder=False)

    x264_b3 = TMPD / "test_x264_high_360_bf3_cavlc_spatial.h264"
    make_x264_stream(x264_b3, 640, 360, refs=3, deblock=True, profile="high", coder=0,
                     bframes=3, b_pyramid="none", direct="spatial", weightb=False, frames=30)
    verify_bitexact("libx264_high_640x360_bf3_cavlc_spatial", x264_b3, 640, 360, expect_zero_reorder=False)

    wb1_path = TMPD / "test_explicit_weightb1_64x16.h264"
    make_explicit_weighted_b_stream(wb1_path)
    verify_bitexact("explicit_weighted_bipred_idc1_64x16", wb1_path, 64, 16, expect_zero_reorder=False)

    # Tier 1 API & Pipe Tests: YUV420p byte-identical vs NV12 + Y4M/stdin/stdout streaming roundtrip
    assert LIB.cu264_device_count() >= 1
    assert LIB.cu264_probe_device(0, dev, 128) == 1
    assert LIB.cu264_probe_device(99, dev, 128) == 0

    # Verify cropped non-multiple-of-16 YUV420p produces byte-exact bitstream vs NV12
    cw, ch = 640, 360
    c_u_w, c_u_h = cw // 2, ch // 2
    yy_c, xx_c = np.mgrid[0:ch, 0:cw]
    y_c = ((xx_c * 3 + yy_c) & 0xFF).astype(np.uint8)
    u_c = ((np.arange(c_u_w)[None, :] * 5 + np.arange(c_u_h)[:, None]) & 0xFF).astype(np.uint8)
    v_c = ((255 - u_c)).astype(np.uint8)
    uv_c = np.empty((c_u_h, cw), dtype=np.uint8)
    uv_c[:, 0::2] = u_c
    uv_c[:, 1::2] = v_c

    def encode_one(use_i420: bool) -> bytes:
        c = Cu264EncConfig()
        LIB.cu264_enc_config_default(ctypes.byref(c), cw, ch, 30, 2000)
        e = LIB.cu264_enc_create(ctypes.byref(c))
        assert e
        p = ctypes.c_void_p()
        s = Cu264EncStats()
        if use_i420:
            rc = LIB.cu264_enc_encode_yuv420p(e, y_c.ctypes.data, cw, u_c.ctypes.data, c_u_w, v_c.ctypes.data, c_u_w, 0, ctypes.byref(p), ctypes.byref(s))
        else:
            rc = LIB.cu264_enc_encode_nv12(e, y_c.ctypes.data, cw, uv_c.ctypes.data, cw, 0, ctypes.byref(p), ctypes.byref(s))
        assert rc == 0 and s.bytes > 0
        b = ctypes.string_at(p.value, s.bytes)
        LIB.cu264_enc_destroy(e)
        return b

    assert encode_one(False) == encode_one(True), "YUV420p vs NV12 encoding mismatch!"
    print("[PASS] yuv420p_vs_nv12_crop_640x360: byte-exact identical bitstream!")

    # CLI pipe test: ffmpeg testsrc2 Y4M -> cu264 encode -i - -o - -> cu264 decode -i - -o - --y4m -> ffmpeg verify
    cli = os.environ.get("CU264_CLI") or str(ROOT / ("cu264.exe" if sys.platform == "win32" else "cu264"))
    y4m_bytes = subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30",
        "-frames:v", "12", "-pix_fmt", "yuv420p", "-f", "yuv4mpegpipe", "-",
    ], capture_output=True, check=True).stdout
    enc_p = subprocess.run([cli, "encode", "-i", "-", "-o", "-", "--preset", "superfast"],
                           input=y4m_bytes, capture_output=True, check=True)
    dec_p = subprocess.run([cli, "decode", "-i", "-", "-o", "-", "--y4m", "--fps", "30"],
                           input=enc_p.stdout, capture_output=True, check=True)
    ff_dec = subprocess.run([
        "ffmpeg", "-v", "error", "-f", "h264", "-i", "-", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
    ], input=enc_p.stdout, capture_output=True, check=True).stdout
    cli_yuv = subprocess.run([
        "ffmpeg", "-v", "error", "-f", "yuv4mpegpipe", "-i", "-", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
    ], input=dec_p.stdout, capture_output=True, check=True).stdout
    assert len(cli_yuv) == len(ff_dec) and cli_yuv == ff_dec, "CLI Y4M stdin/stdout pipeline mismatch!"
    print("[PASS] cli_y4m_stdin_stdout_pipe: 12 frames (640x360) BIT-EXACT Y4M pipeline roundtrip!")

    # Zero-Copy Tier 2 Tests:
    # 1. GPU-to-GPU cropped YUV420p & tight NV12 transcode (cu264_dec_decode_au_device -> cu264_enc_encode_device)
    z_dec = LIB.cu264_dec_create()
    assert z_dec
    z_cfg_crop = Cu264EncConfig()
    LIB.cu264_enc_config_default(ctypes.byref(z_cfg_crop), 640, 360, 30, 3500)
    z_enc_crop = LIB.cu264_enc_create(ctypes.byref(z_cfg_crop))
    assert z_enc_crop

    src_stream_bs = x264_2.read_bytes()
    aus_crop = split_annexb_aus(src_stream_bs)
    assert len(aus_crop) == 24
    trans_crop = bytearray()
    ref_crop_dec = decode_with_ffmpeg(x264_2, 640, 360)
    for idx_au, au_b in enumerate(aus_crop):
        buf_au = (ctypes.c_uint8 * len(au_b)).from_buffer_copy(au_b)
        df = Cu264DecDevFrame()
        assert LIB.cu264_dec_decode_au_device(z_dec, ctypes.cast(buf_au, ctypes.c_void_p), len(au_b), ctypes.byref(df)) == 1
        assert df.width == 640 and df.height == 360 and df.nv12 != 0
        dev_in = Cu264DevInput()
        if idx_au % 2 == 0:
            # Test tight NV12 GPU pointer direct path
            dev_in.pix_fmt = 0
            dev_in.planes[0] = df.nv12
            dev_in.planes[1] = df.nv12 + df.nv12_stride * df.height
            dev_in.strides[0] = df.nv12_stride
            dev_in.strides[1] = df.nv12_stride
        else:
            # Test strided/cropped YUV420p GPU staging kernel directly from DPB slot
            dev_in.pix_fmt = 1
            dev_in.planes[0] = df.y
            dev_in.planes[1] = df.u
            dev_in.planes[2] = df.v
            dev_in.strides[0] = df.y_stride
            dev_in.strides[1] = df.uv_stride
            dev_in.strides[2] = df.uv_stride
        op = ctypes.c_void_p()
        ost = Cu264EncStats()
        assert LIB.cu264_enc_encode_device(z_enc_crop, ctypes.byref(dev_in), 0, ctypes.byref(op), ctypes.byref(ost)) == 0
        trans_crop.extend(ctypes.string_at(op.value, ost.bytes))
    LIB.cu264_enc_destroy(z_enc_crop)
    LIB.cu264_dec_destroy(z_dec)
    z_crop_path = TMPD / "zero_copy_crop_640x360.h264"
    z_crop_path.write_bytes(bytes(trans_crop))
    z_crop_ff = decode_with_ffmpeg(z_crop_path, 640, 360)
    z_crop_cu, _ = decode_with_cu264(z_crop_path, 640, 360)
    assert len(z_crop_ff) == 24 and len(z_crop_cu) == 24 and all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2]) for a, b in zip(z_crop_ff, z_crop_cu))
    trans_psnr = float(np.mean([psnr(r[0], o[0]) for r, o in zip(ref_crop_dec, z_crop_ff)]))
    assert trans_psnr > 25.0, f"Low zero-copy transcode PSNR: {trans_psnr}"
    print(f"[PASS] zero_copy_gpu_transcode (640x360 cropped NV12+I420): 24 frames BIT-EXACT decode, avg Y-PSNR={trans_psnr:.2f} dB!")

    # 2. Tight true zero-copy 1280x720 NV12 -> exact match vs host NV12!
    z_cfg_hd = Cu264EncConfig()
    LIB.cu264_enc_config_default(ctypes.byref(z_cfg_hd), 1280, 720, 60, 4500)
    z_enc_hd = LIB.cu264_enc_create(ctypes.byref(z_cfg_hd))
    z_dec_hd = LIB.cu264_dec_create()
    assert z_enc_hd and z_dec_hd

    # Upload tight 1280x720 NV12 and BGRA/RGBA via CUDA Driver API inside active Primary Context
    cu = None
    if sys.platform == "win32":
        try:
            cu = ctypes.WinDLL("nvcuda.dll")
        except OSError:
            cu = None
    else:
        for cand in ("libcuda.so.1", "/run/opengl-driver/lib/libcuda.so.1", "/usr/lib/wsl/lib/libcuda.so.1"):
            try:
                cu = ctypes.CDLL(cand)
                break
            except OSError:
                pass
    assert cu is not None
    cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    cu.cuMemFree_v2.argtypes = [ctypes.c_uint64]
    cu.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
    cu.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]

    # Exact parity check: tight 1280x720 GPU NV12 == host NV12
    yy_hd, xx_hd = np.mgrid[0:720, 0:1280]
    y_hd = ((xx_hd * 2 + yy_hd * 3) & 0xFF).astype(np.uint8)
    uv_hd = np.full((360, 1280), 128, dtype=np.uint8)
    uv_hd[:, 0::2] = 96
    uv_hd[:, 1::2] = 160
    d_y_hd, d_uv_hd = ctypes.c_uint64(), ctypes.c_uint64()
    assert cu.cuMemAlloc_v2(ctypes.byref(d_y_hd), y_hd.nbytes) == 0
    assert cu.cuMemAlloc_v2(ctypes.byref(d_uv_hd), uv_hd.nbytes) == 0
    assert cu.cuMemcpyHtoD_v2(d_y_hd.value, y_hd.ctypes.data, y_hd.nbytes) == 0
    assert cu.cuMemcpyHtoD_v2(d_uv_hd.value, uv_hd.ctypes.data, uv_hd.nbytes) == 0

    op_d = ctypes.c_void_p()
    ost_d = Cu264EncStats()
    z_in_hd = Cu264DevInput()
    z_in_hd.pix_fmt = 0
    z_in_hd.planes[0] = d_y_hd.value
    z_in_hd.planes[1] = d_uv_hd.value
    z_in_hd.strides[0] = 1280
    z_in_hd.strides[1] = 1280
    assert LIB.cu264_enc_encode_device(z_enc_hd, ctypes.byref(z_in_hd), 0, ctypes.byref(op_d), ctypes.byref(ost_d)) == 0
    bs_dev_hd = ctypes.string_at(op_d.value, ost_d.bytes)
    LIB.cu264_enc_destroy(z_enc_hd)

    h_enc_hd = LIB.cu264_enc_create(ctypes.byref(z_cfg_hd))
    op_h = ctypes.c_void_p()
    ost_h = Cu264EncStats()
    assert LIB.cu264_enc_encode_nv12(h_enc_hd, y_hd.ctypes.data, 1280, uv_hd.ctypes.data, 1280, 0, ctypes.byref(op_h), ctypes.byref(ost_h)) == 0
    bs_host_hd = ctypes.string_at(op_h.value, ost_h.bytes)
    LIB.cu264_enc_destroy(h_enc_hd)
    cu.cuMemFree_v2(d_y_hd.value)
    cu.cuMemFree_v2(d_uv_hd.value)
    assert bs_dev_hd == bs_host_hd, "Zero-copy tight 1280x720 NV12 differs from host NV12!"
    print("[PASS] zero_copy_tight_nv12_720p: byte-exact identical bitstream vs host NV12!")

    # 3. GPU BGRA & RGBA -> BT.601 NV12 staging verification (640x360 cropped + pitch stride!)
    rw, rh = 640, 360
    r_pitch = 640 * 4 + 64
    rgb = np.zeros((rh, r_pitch // 4, 4), dtype=np.uint8)
    rgb[:, :rw, 0] = np.clip((np.arange(rw)[None, :] * 255) // rw, 0, 255).astype(np.uint8)
    rgb[:, :rw, 1] = np.clip((np.arange(rh)[:, None] * 255) // rh, 0, 255).astype(np.uint8)
    rgb[:, :rw, 2] = 180
    rgb[:, :rw, 3] = 255
    for fmt_id, fmt_name in ((2, "BGRA"), (3, "RGBA")):
        c_rgb = Cu264EncConfig()
        LIB.cu264_enc_config_default(ctypes.byref(c_rgb), rw, rh, 30, 8000)
        e_rgb = LIB.cu264_enc_create(ctypes.byref(c_rgb))
        d_rgb = ctypes.c_uint64()
        assert cu.cuMemAlloc_v2(ctypes.byref(d_rgb), rgb.nbytes) == 0
        assert cu.cuMemcpyHtoD_v2(d_rgb.value, rgb.ctypes.data, rgb.nbytes) == 0
        din = Cu264DevInput()
        din.pix_fmt = fmt_id
        din.planes[0] = d_rgb.value
        din.strides[0] = r_pitch
        op_r = ctypes.c_void_p()
        ost_r = Cu264EncStats()
        assert LIB.cu264_enc_encode_device(e_rgb, ctypes.byref(din), 0, ctypes.byref(op_r), ctypes.byref(ost_r)) == 0
        out_r = TMPD / f"zero_copy_{fmt_name.lower()}.h264"
        out_r.write_bytes(ctypes.string_at(op_r.value, ost_r.bytes))
        LIB.cu264_enc_destroy(e_rgb)
        cu.cuMemFree_v2(d_rgb.value)
        dec_r = decode_with_ffmpeg(out_r, rw, rh)[0]
        arr_crop = rgb[:, :rw, :]
        R = arr_crop[:, :, 0 if fmt_id == 3 else 2].astype(np.int32)
        G = arr_crop[:, :, 1].astype(np.int32)
        B = arr_crop[:, :, 2 if fmt_id == 3 else 0].astype(np.int32)
        exp_y = np.clip(((66 * R + 129 * G + 25 * B + 128) >> 8) + 16, 0, 255).astype(np.uint8)
        y_p = psnr(exp_y, dec_r[0])
        assert y_p > 38.0, f"{fmt_name} GPU conversion Y-PSNR too low: {y_p}"
        print(f"[PASS] zero_copy_{fmt_name.lower()}_strided_crop (640x360, pitch={r_pitch}): decoded cleanly, Y-PSNR={y_p:.2f} dB!")
    # 4. Zero-copy GPU decode + flush on reordered B-pyramid open-GOP stream (NV12 + cropped YUV420p pointers)
    def download_dev_plane(dev_ptr: int, stride: int, row_bytes: int, rows: int) -> np.ndarray:
        buf = np.empty((rows, stride), dtype=np.uint8)
        assert cu.cuMemcpyDtoH_v2(buf.ctypes.data, dev_ptr, buf.nbytes) == 0
        return buf[:, :row_bytes].copy()

    def collect_dev_frame(df: Cu264DecDevFrame, w: int, h: int, out_list: list):
        assert df.width == w and df.height == h
        nv_y = download_dev_plane(df.nv12, df.nv12_stride, w, h)
        nv_uv = download_dev_plane(df.nv12 + df.nv12_stride * h, df.nv12_stride, w, h // 2)
        py = download_dev_plane(df.y, df.y_stride, w, h)
        pu = download_dev_plane(df.u, df.uv_stride, w // 2, h // 2)
        pv = download_dev_plane(df.v, df.uv_stride, w // 2, h // 2)
        assert np.array_equal(nv_y, py)
        assert np.array_equal(nv_uv[:, 0::2], pu)
        assert np.array_equal(nv_uv[:, 1::2], pv)
        out_list.append((py, pu, pv))

    ff_dev_b = decode_with_ffmpeg(x264_b2, 640, 360)
    cu_dev_b = []
    for idx_au, au_b in enumerate(split_annexb_aus(x264_b2.read_bytes())):
        buf_au = (ctypes.c_uint8 * len(au_b)).from_buffer_copy(au_b)
        df = Cu264DecDevFrame()
        rc = LIB.cu264_dec_decode_au_device(z_dec_hd, ctypes.cast(buf_au, ctypes.c_void_p), len(au_b), ctypes.byref(df))
        assert rc in (0, 1), f"cu264_dec_decode_au_device failed at AU {idx_au}: rc={rc}"
        if rc == 1:
            collect_dev_frame(df, 640, 360, cu_dev_b)
    dev_flushed = 0
    while True:
        df = Cu264DecDevFrame()
        rc = LIB.cu264_dec_flush_device(z_dec_hd, ctypes.byref(df))
        assert rc in (0, 1), f"cu264_dec_flush_device failed: rc={rc}"
        if rc == 0:
            break
        dev_flushed += 1
        collect_dev_frame(df, 640, 360, cu_dev_b)
    assert dev_flushed > 0 and len(cu_dev_b) == len(ff_dev_b)
    assert all(
        np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
        for a, b in zip(ff_dev_b, cu_dev_b)
    ), "Zero-copy B-frame device decode/flush mismatch vs ffmpeg!"
    print(f"[PASS] zero_copy_device_bframe_flush (640x360 open-gop b-pyramid): {len(cu_dev_b)} frames (flushed={dev_flushed}) BIT-EXACT!")
    LIB.cu264_dec_destroy(z_dec_hd)

    print("\n[ALL PASS] Milestone 2, Milestone 3, CLI Y4M/YUV420p & Zero-Copy GPU pipelines verified!")


if __name__ == "__main__":
    main()
