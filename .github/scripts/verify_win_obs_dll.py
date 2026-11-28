#!/usr/bin/env python3
"""Verify standalone Windows obs-cu264.dll PE dependencies and real obs.dll loading."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("Usage: verify_win_obs_dll.py <obs-cu264.dll> <obs_bin_64bit_dir>")

    plugin_dll = Path(sys.argv[1]).resolve()
    obs_bin = Path(sys.argv[2]).resolve()

    deps = subprocess.check_output(
        ["dumpbin", "/nologo", "/dependents", str(plugin_dll)],
        text=True,
        errors="replace",
    )
    print(deps)
    dep_dlls = {line.strip().lower() for line in deps.splitlines() if line.strip().lower().endswith(".dll") and "dump of file" not in line.lower()}
    if "cu264.dll" in dep_dlls:
        raise AssertionError(f"{plugin_dll.name} must be standalone (unexpected import cu264.dll)")
    if "obs.dll" not in dep_dlls:
        raise AssertionError(f"{plugin_dll.name} must import obs.dll")

    os.add_dll_directory(str(obs_bin))
    mod = ctypes.WinDLL(str(plugin_dll))
    mod.obs_module_ver.restype = ctypes.c_uint32
    mod.obs_module_name.restype = ctypes.c_char_p
    mod.obs_module_description.restype = ctypes.c_char_p

    ver = mod.obs_module_ver()
    major, minor, patch = (ver >> 24) & 0xFF, (ver >> 16) & 0xFF, ver & 0xFFFF
    name = mod.obs_module_name().decode("utf-8")
    desc = mod.obs_module_description().decode("utf-8")
    assert major >= 30 and "cu264" in name, f"Unexpected OBS module metadata: {major}.{minor}.{patch} {name}"
    assert getattr(mod, "obs_module_load", None) is not None
    print(f"[PASS] Windows {plugin_dll.name} loaded cleanly with real obs.dll: ver={major}.{minor}.{patch}, name={name!r}, desc={desc!r}")


if __name__ == "__main__":
    main()
