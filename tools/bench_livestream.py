#!/usr/bin/env python3
# Copyright (C) 2026 cabra-lat
# SPDX-License-Identifier: GPL-2.0-or-later
"""
Livestreaming frametime stability & CBR rate-control benchmark for cu264.

Measures steady-state encode latency distribution (avg, p50, p95, p99, max),
cold-start frame 0, periodic IDR spikes vs P-frames, frame deadline misses
(>1x and >2x frame budget), and 1-second sliding-window CBR bitrate stability.

Usage:
  python3 tools/bench_livestream.py
  python3 tools/bench_livestream.py --presets ultrafast,superfast,veryfast,medium --zero-copy
  python3 tools/bench_livestream.py --cases 1280x720@60:4500,1920x1080@60:6000 --frames 300
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bindings" / "python"))

import cu264  # noqa: E402


def parse_case(spec: str) -> tuple[int, int, int, int]:
    res_fps, br = spec.split(":")
    res, fps_s = res_fps.split("@")
    w_s, h_s = res.split("x")
    return int(w_s), int(h_s), int(fps_s), int(br)


def build_synthetic_nv12(w: int, h: int, frames: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fast procedural NV12 sequence when --synthetic is chosen or ffmpeg is absent."""
    base_y = np.fromfunction(lambda r, c: ((r * 3 + c * 2) & 0xFF), (h, w), dtype=np.int32).astype(np.uint8)
    base_uv = np.empty((h // 2, w), dtype=np.uint8)
    base_uv[:, 0::2] = 96
    base_uv[:, 1::2] = 160
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(frames):
        y = np.roll(base_y, shift=(f * 5, f * 3), axis=(0, 1)).copy()
        bx = (f * 7) % max(1, w - 160)
        by = (f * 4) % max(1, h - 120)
        y[by:by + 120, bx:bx + 160] = np.uint8(210 - (f & 31))
        uv = np.roll(base_uv, shift=f * 2, axis=1).copy()
        out.append((y, uv))
    return out


def build_ffmpeg_nv12(w: int, h: int, fps: int, frames: int, src: str | None) -> list[tuple[np.ndarray, np.ndarray]]:
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if src:
        cmd += ["-i", src, "-vf", f"scale={w}:{h},fps={fps}"]
    else:
        cmd += ["-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate={fps}"]
    cmd += ["-frames:v", str(frames), "-pix_fmt", "nv12", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    y_sz = w * h
    frame_sz = y_sz + y_sz // 2
    assert len(raw) >= frames * frame_sz, f"Expected {frames * frame_sz} bytes from ffmpeg, got {len(raw)}"
    arr = np.frombuffer(raw[: frames * frame_sz], dtype=np.uint8)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(frames):
        sl = arr[i * frame_sz : (i + 1) * frame_sz]
        out.append((sl[:y_sz].reshape(h, w).copy(), sl[y_sz:].reshape(h // 2, w).copy()))
    return out


def build_seed_gpu_frames(
    nv12_frames: list[tuple[np.ndarray, np.ndarray]], w: int, h: int, fps: int, n_seed: int = 8
) -> tuple[list[cu264.Decoder], list[cu264.DecDevFrame]]:
    """Pre-decode a small ring of resident GPU NV12 frames for zero-copy encode testing."""
    decs: list[cu264.Decoder] = []
    dframes: list[cu264.DecDevFrame] = []
    with cu264.Encoder(w, h, fps=fps, bitrate_kbps=25000, gop_size=1, preset="ultrafast") as senc:
        for i in range(min(n_seed, len(nv12_frames))):
            y, uv = nv12_frames[i]
            au, _ = senc.encode_nv12(y, uv, force_idr=True)
            dec = cu264.Decoder(device_output=True)
            df = dec.decode_au_device(au)
            assert df is not None
            decs.append(dec)
            dframes.append(df)
    return decs, dframes


def run_single_benchmark(
    nv12_frames: list[tuple[np.ndarray, np.ndarray]],
    w: int,
    h: int,
    fps: int,
    bitrate: int,
    preset: str,
    gop: int,
    zero_copy: bool,
    verify_ffmpeg: bool,
) -> dict:
    seed_decs: list[cu264.Decoder] = []
    seed_dfs: list[cu264.DecDevFrame] = []
    if zero_copy:
        seed_decs, seed_dfs = build_seed_gpu_frames(nv12_frames, w, h, fps)

    ms_all: list[float] = []
    gpu_all: list[float] = []
    pack_all: list[float] = []
    wall_all: list[float] = []
    sizes: list[int] = []
    idrs: list[bool] = []
    au_chunks: list[bytes] = []

    try:
        with cu264.Encoder(w, h, fps=fps, bitrate_kbps=bitrate, gop_size=gop, preset=preset) as enc:
            for f, (y, uv) in enumerate(nv12_frames):
                t0 = time.perf_counter()
                if zero_copy:
                    au, st = enc.encode_device(seed_dfs[f % len(seed_dfs)].to_dev_input("nv12"))
                else:
                    au, st = enc.encode_nv12(y, uv)
                t_wall = (time.perf_counter() - t0) * 1000.0
                ms_all.append(st.gpu_ms + st.pack_ms)
                gpu_all.append(st.gpu_ms)
                pack_all.append(st.pack_ms)
                wall_all.append(t_wall)
                sizes.append(st.bytes)
                idrs.append(st.is_idr)
                if verify_ffmpeg:
                    au_chunks.append(au)
    finally:
        for d in seed_decs:
            d.close()

    if verify_ffmpeg and shutil.which("ffmpeg"):
        with tempfile.NamedTemporaryFile(suffix=".h264", delete=False) as tf:
            tf.write(b"".join(au_chunks))
            tmp_p = tf.name
        try:
            chk = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", tmp_p, "-f", "null", "-"],
                capture_output=True,
                text=True,
                check=True,
            )
            if chk.stderr.strip():
                raise RuntimeError(f"ffmpeg decode errors on {w}x{h} {preset}: {chk.stderr}")
        finally:
            os.unlink(tmp_p)

    start = 1 if len(ms_all) > 1 else 0
    steady = np.array(ms_all[start:], dtype=np.float64)
    steady_idr = [ms_all[i] for i in range(start, len(ms_all)) if idrs[i]]
    steady_p = [ms_all[i] for i in range(start, len(ms_all)) if not idrs[i]]
    budget = 1000.0 / fps

    if len(sizes) >= fps:
        win_sums = [sum(sizes[i : i + fps]) * 8.0 / 1000.0 for i in range(len(sizes) - fps + 1)]
        kbps_min, kbps_max = min(win_sums), max(win_sums)
    else:
        total_kbps = sum(sizes) * 8.0 / (len(sizes) / fps) / 1000.0
        kbps_min = kbps_max = total_kbps
    kbps_avg = sum(sizes) * 8.0 / (len(sizes) / fps) / 1000.0

    return {
        "case": f"{w}x{h}@{fps}:{bitrate}",
        "preset": preset,
        "zero_copy": zero_copy,
        "frames": len(ms_all),
        "gop": gop,
        "budget_ms": budget,
        "avg_ms": float(np.mean(steady)),
        "fps": float(1000.0 / np.mean(steady)),
        "gpu_avg_ms": float(np.mean(gpu_all[start:])),
        "pack_avg_ms": float(np.mean(pack_all[start:])),
        "wall_avg_ms": float(np.mean(wall_all[start:])),
        "p50_ms": float(np.percentile(steady, 50)),
        "p95_ms": float(np.percentile(steady, 95)),
        "p99_ms": float(np.percentile(steady, 99)),
        "max_ms": float(np.max(steady)),
        "f0_ms": float(ms_all[0]),
        "idr_cnt": len(steady_idr),
        "idr_avg_ms": float(np.mean(steady_idr)) if steady_idr else 0.0,
        "idr_max_ms": float(np.max(steady_idr)) if steady_idr else 0.0,
        "p_avg_ms": float(np.mean(steady_p)) if steady_p else 0.0,
        "p_p95_ms": float(np.percentile(steady_p, 95)) if steady_p else 0.0,
        "miss_1x": int(np.sum(steady > budget)),
        "miss_2x": int(np.sum(steady > 2.0 * budget)),
        "steady_n": int(len(steady)),
        "kbps_avg": float(kbps_avg),
        "kbps_1s_min": float(kbps_min),
        "kbps_1s_max": float(kbps_max),
    }


def format_row(r: dict) -> str:
    b = r["budget_ms"]
    zc = " zc" if r["zero_copy"] else ""
    idr_s = f"{r['idr_avg_ms']:.2f}/{r['idr_max_ms']:.2f}" if r["idr_cnt"] else "n/a"
    return (
        f"{r['case']:<18} {r['preset'] + zc:<12} | "
        f"avg={r['avg_ms']:5.2f} ({r['fps']:5.1f}fps) | "
        f"p50={r['p50_ms']:5.2f} p95={r['p95_ms']:5.2f} p99={r['p99_ms']:5.2f} max={r['max_ms']:6.2f} | "
        f"f0={r['f0_ms']:5.2f} idr={idr_s:<11} p95_P={r['p_p95_ms']:5.2f} | "
        f">{b:.1f}:{r['miss_1x']:>3}/{r['steady_n']} >{2*b:.1f}:{r['miss_2x']:>2}/{r['steady_n']} | "
        f"1s=[{r['kbps_1s_min']:.0f}..{r['kbps_1s_max']:.0f}] ({r['kbps_avg']:.0f})"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="cu264 livestreaming frametime pacing & CBR stability benchmark")
    ap.add_argument("--cases", default="1280x720@60:4500,1920x1080@60:6000")
    ap.add_argument("--presets", default="ultrafast,superfast,veryfast,medium")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--gop-sec", type=int, default=2, help="Keyframe interval in seconds (Twitch/YouTube recommend 2s)")
    ap.add_argument("--src", default=None, help="Optional input video file for ffmpeg decoding")
    ap.add_argument("--synthetic", action="store_true", help="Use pure numpy pattern instead of ffmpeg testsrc2")
    ap.add_argument("--zero-copy", action="store_true", help="Benchmark GPU-resident NV12 encode_device path")
    ap.add_argument("--no-verify", action="store_true", help="Skip ffmpeg decode check")
    ap.add_argument("--json", default=None, help="Optional path to dump raw JSON results")
    args = ap.parse_args()

    ok, gpu_name = cu264.probe()
    if not ok:
        print("cu264 GPU unavailable", file=sys.stderr)
        return 1
    print(f"cu264 livestream benchmark | GPU: {gpu_name} | frames={args.frames} | gop={args.gop_sec}s")

    use_ffmpeg = (not args.synthetic) and (shutil.which("ffmpeg") is not None)
    results: list[dict] = []
    for case_spec in args.cases.split(","):
        w, h, fps, br = parse_case(case_spec.strip())
        gop = max(1, args.gop_sec * fps)
        nv12_frames = (
            build_ffmpeg_nv12(w, h, fps, args.frames, args.src)
            if use_ffmpeg
            else build_synthetic_nv12(w, h, args.frames)
        )
        for preset in args.presets.split(","):
            r = run_single_benchmark(
                nv12_frames,
                w,
                h,
                fps,
                br,
                preset.strip(),
                gop=gop,
                zero_copy=args.zero_copy,
                verify_ffmpeg=not args.no_verify,
            )
            results.append(r)
            print(format_row(r))

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
