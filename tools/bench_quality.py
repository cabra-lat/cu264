#!/usr/bin/env python3
# Copyright (C) 2026 cabra-lat
# SPDX-License-Identifier: GPL-2.0-or-later
"""Matched-bitrate quality benchmark: cu264 vs libx264 (Baseline) using ffmpeg's
psnr / ssim / xpsnr filters on a complex synthetic clip (noisy mandelbrot zoom
+ testsrc2 overlay).  Pass --src to use a real video instead.

  python3 tools/bench_quality.py [--frames 90] [--size 1280x720] [--fps 30]
                                 [--bitrates 1000,2500,4500,8000] [--src clip.mp4]
"""
import argparse, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP = Path("/tmp/cu264_q")


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, check=True, **kw)


def make_source(args, w, h):
    yuv = TMP / "src.yuv"
    if args.src:
        vf = f"scale={w}:{h},fps={args.fps}"
        sh(["ffmpeg", "-y", "-v", "error", "-ss", args.ss, "-i", args.src, "-vf", vf, "-frames:v", str(args.frames),
            "-pix_fmt", "yuv420p", "-f", "rawvideo", str(yuv)])
    else:
        fg = (f"mandelbrot=size={w}x{h}:rate={args.fps}:end_scale=0.02,format=yuv420p,noise=alls=7:allf=t+u[a];"
              f"testsrc2=size={w}x{h}:rate={args.fps},crop={w // 3}:{h // 3}:0:0,format=yuv420p[b];"
              f"[a][b]overlay=W-w-32:32,format=yuv420p")
        sh(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", fg, "-frames:v", str(args.frames),
            "-f", "rawvideo", str(yuv)])
    nv12 = TMP / "src.nv12"
    sh(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}",
        "-i", str(yuv), "-pix_fmt", "nv12", "-f", "rawvideo", str(nv12)])
    return yuv, nv12


def metrics(h264, yuv, w, h, fps):
    """Return (psnr_avg, ssim_all, xpsnr_avg) of decoded h264 vs source."""
    base = ["ffmpeg", "-hide_banner", "-nostats", "-i", str(h264),
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", str(fps), "-i", str(yuv)]
    out = {}
    for name, filt in (("psnr", "psnr"), ("ssim", "ssim"), ("xpsnr", "xpsnr")):
        r = subprocess.run(base + ["-lavfi", f"[0:v][1:v]{filt}", "-f", "null", "-"],
                           capture_output=True, text=True)
        out[name] = r.stderr
    p = re.search(r"PSNR.*average:([0-9.inf]+)", out["psnr"])
    s = re.search(r"SSIM.*All:([0-9.]+)", out["ssim"])
    x = re.search(r"XPSNR\s+y:\s*([0-9.]+)\s+u:\s*([0-9.]+)\s+v:\s*([0-9.]+)", out["xpsnr"])
    xv = None
    if x:
        y_, u_, v_ = map(float, x.groups())
        xv = (4 * y_ + u_ + v_) / 6
    return (float(p.group(1)) if p else None, float(s.group(1)) if s else None, xv)


def kbps(path, n, fps):
    return path.stat().st_size * 8 / (n / fps) / 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--bitrates", default="1000,2500,4500,8000")
    ap.add_argument("--src", default=None)
    ap.add_argument("--ss", default="0", help="start offset (s) into --src")
    ap.add_argument("--presets", default="ultrafast,veryfast")
    ap.add_argument("--cu-presets", default="medium", help="comma-separated cu264 presets to test")
    args = ap.parse_args()
    w, h = map(int, args.size.split("x"))
    TMP.mkdir(exist_ok=True)
    yuv, nv12 = make_source(args, w, h)

    print(f"{w}x{h}@{args.fps}, {args.frames} frames")
    print(f"{'target':>6} | {'encoder':<18} | {'kbps':>6} | {'PSNR':>6} | {'SSIM':>6} | {'XPSNR':>6}")
    print("-" * 62)
    rows = []
    for br in map(int, args.bitrates.split(",")):
        outs = []
        for cp in args.cu_presets.split(","):
            cu = TMP / f"cu_{cp}_{br}.h264"
            sh([str(ROOT / "cu264"), "encode", "-i", str(nv12), "-o", str(cu), "-w", str(w), "-h", str(h),
                "--fps", str(args.fps), "--bitrate", str(br), "--preset", cp])
            label = "cu264" if args.cu_presets == "medium" else f"cu264 {cp}"
            outs.append((label, cu))
        for pr in args.presets.split(","):
            xo = TMP / f"x264_{pr}_{br}.h264"
            sh(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}",
                "-r", str(args.fps), "-i", str(yuv), "-c:v", "libx264", "-profile:v", "baseline",
                "-preset", pr, "-tune", "zerolatency", "-b:v", f"{br}k", "-g", str(args.fps),
                "-f", "h264", str(xo)])
            outs.append((f"x264 {pr}", xo))
        for name, p in outs:
            m = metrics(p, yuv, w, h, args.fps)
            f = lambda v, fmt: fmt % v if v is not None else "  n/a"
            print(f"{br:>6} | {name:<18} | {kbps(p, args.frames, args.fps):6.0f} | "
                  f"{f(m[0], '%6.2f')} | {f(m[1], '%6.4f')} | {f(m[2], '%6.2f')}")
            rows.append((br, name, kbps(p, args.frames, args.fps), *m))
    return 0


if __name__ == "__main__":
    sys.exit(main())
