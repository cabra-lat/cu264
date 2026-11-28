# Copyright (C) 2026 cabra-lat
# SPDX-License-Identifier: GPL-2.0-or-later
"""Diagnostic entrypoint: python -m cu264"""

from __future__ import annotations

import sys

from . import device_count, probe


def main() -> int:
    dev = int(sys.argv[1]) if len(sys.argv) > 1 else -1
    cnt = device_count()
    ok, name = probe(dev)
    if ok:
        print(f"cu264 Python bindings READY (GPU: {name}, visible GPUs: {cnt})")
        return 0
    print(f"cu264 Python bindings FAILED (visible GPUs: {cnt})", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
