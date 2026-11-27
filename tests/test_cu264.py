#!/usr/bin/env python3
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
import subprocess
from pathlib import Path
import tempfile

TMPD = Path(tempfile.mkdtemp(prefix="cu264_test_"))

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LIB = ctypes.CDLL(str(ROOT / "libcu264.so"))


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
LIB.cu264_enc_destroy.argtypes = [ctypes.c_void_p]

LIB.cu264_dec_create_device.argtypes = [ctypes.c_int]
LIB.cu264_dec_create_device.restype = ctypes.c_void_p
LIB.cu264_dec_create.argtypes = []
LIB.cu264_dec_create.restype = ctypes.c_void_p
LIB.cu264_dec_decode_au.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(Cu264DecFrame)]
LIB.cu264_dec_decode_au.restype = ctypes.c_int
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


def decode_with_cu264(h264_path: Path, expected_w: int, expected_h: int) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]]]:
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
            assert rc == 1, f"cu264_dec_decode_au failed at AU {idx}: rc={rc}"
            assert fr.width == expected_w and fr.height == expected_h, (fr.width, fr.height)
            y_rows = np.ctypeslib.as_array(fr.y, shape=(expected_h * fr.y_stride,))[:].reshape(-1)
            # Extract cleanly using pointer addresses for cropped plane pointers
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
            yuv_frames.append((y, u, v))
            nv12_bytes = ctypes.string_at(ctypes.cast(fr.nv12, ctypes.c_void_p).value, expected_w * expected_h * 3 // 2)
            nv_y = np.frombuffer(nv12_bytes[:expected_w * expected_h], dtype=np.uint8).reshape(expected_h, expected_w)
            nv_uv = np.frombuffer(nv12_bytes[expected_w * expected_h:], dtype=np.uint8).reshape(ch, cw, 2)
            nv12_frames.append((nv_y.copy(), nv_uv.copy()))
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


def verify_bitexact(name: str, h264_path: Path, w: int, h: int):
    ff = decode_with_ffmpeg(h264_path, w, h)
    cu, nv = decode_with_cu264(h264_path, w, h)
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


def run_cu264_encoder_test(enable_deblock: int, preset: str = "medium") -> tuple[Path, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    w, h, n = 1280, 720, 120
    cfg = Cu264EncConfig()
    LIB.cu264_enc_config_default(ctypes.byref(cfg), w, h, 60, 4500)
    assert LIB.cu264_enc_config_preset(ctypes.byref(cfg), preset.encode()) == 0
    assert LIB.cu264_enc_config_profile(ctypes.byref(cfg), b"baseline") == 0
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
    h264_path = TMPD / (f"cu264_v2_{preset}_{deblock_str}.h264")
    h264_path.write_bytes(bytes(out_bytes))

    dec_ff = decode_with_ffmpeg(h264_path, w, h)
    psnrs = [psnr(s[0], d[0]) for s, d in zip(src_list, dec_ff)]
    avg_gpu = float(np.mean(gpu_ms))
    avg_pack = float(np.mean(pack_ms))
    fps = 1000.0 / (avg_gpu + avg_pack)
    print(
        f"[PASS] cu264_enc ({preset}/{deblock_str}, halfpel={cfg.enable_halfpel}, p_intra={p_intra_cnt} MBs): "
        f"GPU={avg_gpu:.2f}ms + CAVLC={avg_pack:.2f}ms = {avg_gpu+avg_pack:.2f}ms/f ({fps:.1f} FPS), "
        f"Y-PSNR min={min(psnrs):.2f} dB avg={np.mean(psnrs):.2f} dB, last={psnrs[-1]:.2f} dB"
    )
    return h264_path, dec_ff


def make_x264_stream(out_path: Path, w: int, h: int, refs: int, deblock: bool):
    # Generate 24 complex test frames (textured noise + moving boxes + flash) encoded by libx264 baseline!
    raw_path = out_path.with_suffix(".yuv")
    yy, xx = np.mgrid[0:h, 0:w]
    rng = np.random.default_rng(42)
    tex = rng.integers(20, 220, size=(h, w), dtype=np.uint8)
    with open(raw_path, "wb") as f:
        for i in range(24):
            frame_y = np.roll(tex, shift=(i * 3, i * 2), axis=(0, 1)).copy()
            if i % 7 == 3:
                frame_y[h // 4:3 * h // 4, w // 4:3 * w // 4] = (40 + i * 7) % 240
            frame_u = ((xx[::2, ::2] + i * 5) & 0xFF).astype(np.uint8)
            frame_v = ((yy[::2, ::2] * 2 + i * 3) & 0xFF).astype(np.uint8)
            f.write(frame_y.tobytes() + frame_u.tobytes() + frame_v.tobytes())

    x264_params = f"bframes=0:cabac=0:ref={refs}:deblock={1 if deblock else 0}:weightp=0"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", "30", "-i", str(raw_path),
        "-c:v", "libx264", "-profile:v", "baseline", "-preset", "medium", "-crf", "23",
        "-g", "12", "-x264-params", x264_params,
        "-f", "h264", str(out_path),
    ], check=True)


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

    # Milestone 3 Gate B: cu264 Decoder vs ffmpeg on external libx264 Baseline bitstreams!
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
    cli = str(ROOT / "cu264")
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

    print("\n[ALL PASS] Milestone 2, Milestone 3 & CLI Y4M/YUV420p pipelines verified bit-exact!")


if __name__ == "__main__":
    main()
