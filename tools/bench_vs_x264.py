#!/usr/bin/env python3
"""
Benchmarks cu264 (GPU compute CUDA H.264) vs CPU libx264 (-profile:v baseline -tune zerolatency)
on realistic streaming video at 1280x720@60 and 1920x1080@30, measuring:
  - Wall-clock FPS & total wall time
  - Process CPU usage (% of 1 core and % of all host logical CPUs)
  - Achieved bitrate (kbps) and PSNR (Y / U / V dB) decoded via ffmpeg
"""

import argparse
import ctypes
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent


def generate_stream_raw(nv12_path: Path, yuv_path: Path, w: int, h: int, n: int):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.int32)
    yc, xc = np.mgrid[0:h // 2, 0:w // 2].astype(np.int32)
    with open(nv12_path, "wb") as fnv, open(yuv_path, "wb") as fyuv:
        for f in range(n):
            if f < n // 2:
                y = np.clip(40 + ((xx * 140) // w) + ((yy * 60) // h), 16, 235).astype(np.uint8)
                u = np.full((h // 2, w // 2), 148, dtype=np.uint8)
                v = np.clip(90 + (yc * 50) // (h // 2), 16, 240).astype(np.uint8)
                bx = int((w * 0.08) + f * (w * 0.009)) % max(1, w - w // 5)
                by = int((h * 0.22) + (h * 0.11) * math.sin(f * 0.15))
                bw, bh = w // 6, h // 5
                y[by:by + bh, bx:bx + bw] = 225
                pat = ((np.arange(max(1, bw - 24))[None, :] + f * 5) % 160 + 50).astype(np.uint8)
                y[by + 12:by + bh - 12, bx + 12:bx + 12 + pat.shape[1]] = pat
                u[by // 2:(by + bh) // 2, bx // 2:(bx + bw) // 2] = 80
                v[by // 2:(by + bh) // 2, bx // 2:(bx + bw) // 2] = 210
                cx = int(w * 0.72) - f * max(4, w // 160)
                cy = int(h * 0.66)
                r = max(32, h // 10)
                mask_y = (xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2
                y[mask_y] = 200
                mask_c = (xc - cx // 2) ** 2 + (yc - cy // 2) ** 2 < (r // 2) ** 2
                u[mask_c] = 200
                v[mask_c] = 60
            else:
                y = np.clip(60 + ((yy * 130) // h), 16, 235).astype(np.uint8)
                u = np.full((h // 2, w // 2), 75, dtype=np.uint8)
                v = np.full((h // 2, w // 2), 195, dtype=np.uint8)
                bw = w // 7
                bx = (int(w * 0.12) + (f - n // 2) * max(8, w // 85)) % max(1, w - bw - 16)
                y[h // 4:3 * h // 4, bx:bx + bw] = 230
                u[h // 8:3 * h // 8, bx // 2:(bx + bw) // 2] = 190
                v[h // 8:3 * h // 8, bx // 2:(bx + bw) // 2] = 90

            # Static corner HUD bar
            y[16:64, 20:min(w - 16, 280)] = 32
            y[24:56, 32:min(w - 24, 260)] = 215

            uv = np.empty((h // 2, w), dtype=np.uint8)
            uv[:, 0::2] = u
            uv[:, 1::2] = v
            fnv.write(y.tobytes() + uv.tobytes())
            fyuv.write(y.tobytes() + u.tobytes() + v.tobytes())


def run_timed(cmd: list[str]):
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    _, status, rusage = os.wait4(proc.pid, 0)
    wall_s = time.perf_counter() - t0
    stdout_b = proc.stdout.read()
    stderr_b = proc.stderr.read()
    proc.stdout.close()
    proc.stderr.close()
    rc = os.waitstatus_to_exitcode(status)
    if rc != 0:
        raise RuntimeError(f"Command failed ({rc}): {' '.join(cmd)}\n{stderr_b.decode(errors='ignore')}")
    cpu_s = rusage.ru_utime + rusage.ru_stime
    return wall_s, cpu_s, stdout_b.decode(errors="ignore"), stderr_b.decode(errors="ignore")


def measure_psnr_ffmpeg(h264_path: Path, ref_yuv: Path, w: int, h: int, n: int):
    # First confirm 0 decode errors
    chk = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(h264_path), "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    assert chk.stderr.strip() == "", f"Decode error in {h264_path}: {chk.stderr}"

    dec_yuv = Path("/tmp/cu264_vs_dec_tmp.yuv")
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(h264_path),
        "-pix_fmt", "yuv420p", "-f", "rawvideo", str(dec_yuv),
    ], check=True)
    ref = np.fromfile(ref_yuv, dtype=np.uint8)
    dec = np.fromfile(dec_yuv, dtype=np.uint8)
    dec_yuv.unlink(missing_ok=True)
    y_sz = w * h
    c_sz = y_sz // 4
    fb = y_sz + 2 * c_sz
    assert len(dec) == n * fb and len(ref) == n * fb, f"Frame count mismatch: {len(dec)} vs {len(ref)}"

    py_l, pu_l, pv_l = [], [], []
    for i in range(n):
        rb = ref[i * fb:(i + 1) * fb]
        db = dec[i * fb:(i + 1) * fb]
        mse_y = float(np.mean((rb[:y_sz].astype(np.float64) - db[:y_sz].astype(np.float64)) ** 2))
        mse_u = float(np.mean((rb[y_sz:y_sz + c_sz].astype(np.float64) - db[y_sz:y_sz + c_sz].astype(np.float64)) ** 2))
        mse_v = float(np.mean((rb[y_sz + c_sz:].astype(np.float64) - db[y_sz + c_sz:].astype(np.float64)) ** 2))
        py_l.append(99.0 if mse_y < 1e-6 else 10.0 * math.log10(65025.0 / mse_y))
        pu_l.append(99.0 if mse_u < 1e-6 else 10.0 * math.log10(65025.0 / mse_u))
        pv_l.append(99.0 if mse_v < 1e-6 else 10.0 * math.log10(65025.0 / mse_v))
    py = float(np.mean(py_l))
    pu = float(np.mean(pu_l))
    pv = float(np.mean(pv_l))
    pavg = (4.0 * py + pu + pv) / 6.0
    return py, pu, pv, pavg


def bench_case(w: int, h: int, fps: int, br_kbps: int, n: int):
    ncpu = os.cpu_count() or 4
    nv12_path = Path(f"/tmp/cu264_vs_{w}x{h}.nv12")
    yuv_path = Path(f"/tmp/cu264_vs_{w}x{h}.yuv")
    generate_stream_raw(nv12_path, yuv_path, w, h, n)

    print(f"\n=== Benchmark {w}x{h} @ {fps} fps, {br_kbps} kbps, {n} frames ({ncpu} host CPUs) ===")
    print(f"{'Encoder':<26} | {'Wall FPS':>9} | {'CPU% (1c)':>9} | {'CPU% (sys)':>10} | {'Kbps':>7} | {'PSNR Y/U/V (avg dB)':>23}")
    print("-" * 98)

    rows = []
    try:
        # 1. cu264 CLI encode (end-to-end process including CUDA init + file I/O)
        cu_out = Path(f"/tmp/cu264_vs_cu_{w}x{h}.h264")
        wall_s, cpu_s, out_txt, _ = run_timed([
            str(ROOT / "cu264"), "encode",
            "-i", str(nv12_path), "-o", str(cu_out),
            "-w", str(w), "-h", str(h), "--fps", str(fps), "--bitrate", str(br_kbps),
        ])
        wall_fps = n / wall_s
        cpu_1c = 100.0 * cpu_s / wall_s
        cpu_sys = cpu_1c / ncpu
        kbps = (cu_out.stat().st_size * 8.0) / (n / fps) / 1000.0
        py, pu, pv, pavg = measure_psnr_ffmpeg(cu_out, yuv_path, w, h, n)
        # Extract steady-state frame FPS printed by CLI too
        m_fps = re.search(r"\(([0-9.]+)\s+FPS\)", out_txt)
        steady = f"cu264 ({float(m_fps.group(1)):.0f} steady)" if m_fps else "cu264"
        print(f"{steady:<26} | {wall_fps:9.1f} | {cpu_1c:8.1f}% | {cpu_sys:9.1f}% | {kbps:7.0f} | {py:5.2f}/{pu:5.2f}/{pv:5.2f} ({pavg:5.2f})")
        rows.append(("cu264", wall_fps, cpu_1c, cpu_sys, kbps, py, pu, pv, pavg))
        cu_out.unlink(missing_ok=True)

        # 2. libx264 presets (Baseline zerolatency CBR/VBV)
        for preset in ("ultrafast", "superfast", "veryfast"):
            x_out = Path(f"/tmp/cu264_vs_x264_{preset}_{w}x{h}.h264")
            wall_s, cpu_s, _, _ = run_timed([
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", str(fps), "-i", str(yuv_path),
                "-c:v", "libx264", "-profile:v", "baseline", "-preset", preset, "-tune", "zerolatency",
                "-b:v", f"{br_kbps}k", "-maxrate", f"{br_kbps}k", "-bufsize", f"{br_kbps * 2}k",
                "-g", str(fps), "-f", "h264", str(x_out),
            ])
            wall_fps = n / wall_s
            cpu_1c = 100.0 * cpu_s / wall_s
            cpu_sys = cpu_1c / ncpu
            kbps = (x_out.stat().st_size * 8.0) / (n / fps) / 1000.0
            py, pu, pv, pavg = measure_psnr_ffmpeg(x_out, yuv_path, w, h, n)
            label = f"libx264 {preset}"
            print(f"{label:<26} | {wall_fps:9.1f} | {cpu_1c:8.1f}% | {cpu_sys:9.1f}% | {kbps:7.0f} | {py:5.2f}/{pu:5.2f}/{pv:5.2f} ({pavg:5.2f})")
            rows.append((label, wall_fps, cpu_1c, cpu_sys, kbps, py, pu, pv, pavg))
            x_out.unlink(missing_ok=True)
    finally:
        nv12_path.unlink(missing_ok=True)
        yuv_path.unlink(missing_ok=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description="Benchmark cu264 vs libx264 Baseline")
    ap.add_argument("--frames", type=int, default=120, help="Frames per resolution test")
    args = ap.parse_args()
    bench_case(1280, 720, 60, 4500, args.frames)
    bench_case(1920, 1080, 30, 8000, min(args.frames, 90))


if __name__ == "__main__":
    main()
