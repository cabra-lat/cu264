#!/usr/bin/env python3
"""Generate an MSVC x64 import library (.lib) from a Windows DLL via dumpbin + lib."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

SYM_RE = re.compile(r"^\s*\d+\s+[0-9A-Fa-f]+(?:\s+[0-9A-Fa-f]+)?\s+([^\s(=]+)")


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("Usage: make_obs_import_lib.py <obs.dll> <out_obs.lib>")

    dll_path = Path(sys.argv[1]).resolve()
    out_lib = Path(sys.argv[2]).resolve()
    out_lib.parent.mkdir(parents=True, exist_ok=True)
    def_path = out_lib.with_suffix(".def")

    exports = subprocess.check_output(
        ["dumpbin", "/nologo", "/exports", str(dll_path)],
        text=True,
        errors="replace",
    )

    in_table = False
    syms: list[str] = []
    for line in exports.splitlines():
        if not in_table:
            if "ordinal" in line and "name" in line:
                in_table = True
            continue
        if line.strip() == "Summary":
            break
        m = SYM_RE.match(line)
        if not m:
            continue
        sym = m.group(1)
        if sym.startswith("[") or sym == "(forwarded":
            continue
        syms.append(sym)

    if len(syms) < 50:
        raise RuntimeError(f"Expected >= 50 exports in {dll_path}, parsed only {len(syms)}")

    def_path.write_text("LIBRARY obs\nEXPORTS\n" + "".join(f"  {s}\n" for s in syms), encoding="utf-8")
    subprocess.check_call(
        ["lib", "/nologo", "/machine:x64", f"/def:{def_path}", f"/out:{out_lib}"]
    )
    print(f"Generated {out_lib} with {len(syms)} exports from {dll_path.name}")


if __name__ == "__main__":
    main()
