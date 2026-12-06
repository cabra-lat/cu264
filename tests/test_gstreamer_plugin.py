#!/usr/bin/env python3
"""End-to-end GStreamer plugin test for libgstcu264 (cu264enc + cu264dec)."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def find_gst_plugin_dir() -> str:
    env_p = os.environ.get("GST_PLUGIN_PATH_CU264")
    if env_p:
        return env_p
    p = ROOT / "plugins" / "gstreamer"
    if (p / "libgstcu264.so").exists() or (p / "gstcu264.dll").exists():
        return str(p)
    raise FileNotFoundError("Compiled GStreamer plugin not found in plugins/gstreamer")


def run_gst(cmd: list[str], plugin_dir: str) -> None:
    env = os.environ.copy()
    prev = env.get("GST_PLUGIN_PATH", "")
    env["GST_PLUGIN_PATH"] = f"{plugin_dir}:{prev}" if prev else plugin_dir
    subprocess.run(cmd, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def decode_ffmpeg_nv12(h264_path: Path, w: int, h: int) -> list[np.ndarray]:
    chk = subprocess.run(["ffmpeg", "-v", "error", "-i", str(h264_path), "-f", "null", "-"], capture_output=True, text=True)
    assert chk.returncode == 0 and chk.stderr.strip() == "", f"ffmpeg error: {chk.stderr}"
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(h264_path), "-f", "rawvideo", "-pix_fmt", "nv12", "-"])
    fsz = w * h * 3 // 2
    assert len(raw) % fsz == 0
    return [np.frombuffer(raw[i * fsz:(i + 1) * fsz], dtype=np.uint8).copy() for i in range(len(raw) // fsz)]


def main():
    plugin_dir = find_gst_plugin_dir()
    env = os.environ.copy()
    prev = env.get("GST_PLUGIN_PATH", "")
    env["GST_PLUGIN_PATH"] = f"{plugin_dir}:{prev}" if prev else plugin_dir

    for elem in ("cu264enc", "cu264dec"):
        res = subprocess.run(["gst-inspect-1.0", elem], env=env, check=True, capture_output=True, text=True)
        assert elem in res.stdout, f"{elem} missing from gst-inspect-1.0"
    print("[PASS] gst_inspect: cu264enc & cu264dec registered cleanly")

    w, h, nf = 640, 360, 16
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for fmt, profile in (("NV12", "baseline"), ("I420", "baseline"), ("NV12", "main"), ("NV12", "high")):
            tag = f"{fmt.lower()}_{profile}"
            h264_out = td_p / f"gst_{tag}.h264"
            dec_out = td_p / f"gst_{tag}_dec.nv12"
            pipeline = [
                "gst-launch-1.0", "-q",
                "videotestsrc", f"num-buffers={nf}",
                "!", f"video/x-raw,format={fmt},width={w},height={h},framerate=30/1",
                "!", "cu264enc", "preset=superfast", f"profile={profile}", "bitrate=4000",
                "!", "tee", "name=t",
                "t.", "!", "queue", "!", "filesink", f"location={h264_out}",
                "t.", "!", "queue", "!", "cu264dec", "!", "filesink", f"location={dec_out}",
            ]
            subprocess.run(pipeline, env=env, check=True)

            if profile in ("main", "high"):
                prof = subprocess.check_output(
                    ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=profile", "-of", "csv=p=0", str(h264_out)],
                    text=True,
                ).strip()
                expected_prof = "High" if profile == "high" else "Main"
                assert expected_prof in prof, f"Expected {expected_prof} profile from GStreamer, got {prof!r}"

            ff_frames = decode_ffmpeg_nv12(h264_out, w, h)
            dec_raw = dec_out.read_bytes()
            fsz = w * h * 3 // 2
            assert len(ff_frames) == nf, f"Expected {nf} ffmpeg frames, got {len(ff_frames)}"
            assert len(dec_raw) == nf * fsz, f"Expected {nf * fsz} bytes from cu264dec, got {len(dec_raw)}"
            max_diff = 0
            for i in range(nf):
                gst_f = np.frombuffer(dec_raw[i * fsz:(i + 1) * fsz], dtype=np.uint8)
                d = int(np.max(np.abs(gst_f.astype(np.int32) - ff_frames[i].astype(np.int32))))
                if d > max_diff:
                    max_diff = d
                assert d == 0, f"GStreamer {fmt}/{profile} frame {i} mismatch vs ffmpeg: max_diff={d}"
            print(f"[PASS] gst_pipeline_{fmt}_{profile}: {nf} frames ({w}x{h}) cu264enc + cu264dec BIT-EXACT vs ffmpeg (max_diff={max_diff})!")

        for fmt, profile in (
            ("NV12", "baseline"),
            ("NV12", "main"),
            ("NV12", "high"),
            ("I420", "baseline"),
            ("RGBA", "baseline"),
            ("BGRA", "baseline"),
        ):
            tag = f"gl_{fmt.lower()}_{profile}"
            h264_out = td_p / f"gst_{tag}.h264"
            dec_out = td_p / f"gst_{tag}_dec.nv12"
            pipeline = [
                "gst-launch-1.0", "-q",
                "videotestsrc", f"num-buffers={nf}",
                "!", "glupload",
                "!", "glcolorconvert",
                "!", f"video/x-raw(memory:GLMemory),format={fmt},width={w},height={h},framerate=30/1",
                "!", "cu264enc", "preset=superfast", f"profile={profile}", "bitrate=4000",
                "!", "tee", "name=t",
                "t.", "!", "queue", "!", "filesink", f"location={h264_out}",
                "t.", "!", "queue", "!", "cu264dec", "!", "filesink", f"location={dec_out}",
            ]
            gl_env = env.copy()
            gl_env["GST_DEBUG"] = "cu264:5"
            gl_res = subprocess.run(pipeline, env=gl_env, capture_output=True, text=True)
            assert gl_res.returncode == 0, f"GL pipeline {fmt}/{profile} failed: {gl_res.stderr}"
            combined_log = (gl_res.stdout or "") + "\n" + (gl_res.stderr or "")
            assert "Zero-copy OpenGL GLMemory ingest active" in combined_log, (
                f"Expected zero-copy GLMemory activation log for {fmt}/{profile}, got:\n{combined_log}"
            )

            ff_frames = decode_ffmpeg_nv12(h264_out, w, h)
            dec_raw = dec_out.read_bytes()
            fsz = w * h * 3 // 2
            assert len(ff_frames) == nf, f"Expected {nf} ffmpeg frames (GL {fmt}), got {len(ff_frames)}"
            assert len(dec_raw) == nf * fsz, f"Expected {nf * fsz} bytes from cu264dec (GL {fmt})"
            max_diff = 0
            for i in range(nf):
                gst_f = np.frombuffer(dec_raw[i * fsz:(i + 1) * fsz], dtype=np.uint8)
                d = int(np.max(np.abs(gst_f.astype(np.int32) - ff_frames[i].astype(np.int32))))
                if d > max_diff:
                    max_diff = d
                assert d == 0, f"GStreamer GL {fmt}/{profile} frame {i} mismatch vs ffmpeg: max_diff={d}"
            print(f"[PASS] gst_gl_zero_copy_{fmt}_{profile}: {nf} frames ({w}x{h}) GLMemory -> cu264enc + cu264dec BIT-EXACT vs ffmpeg (max_diff={max_diff})!")


if __name__ == "__main__":
    main()
