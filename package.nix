{
  lib,
  stdenv,
  python3,
  src ? ./.,
}:

stdenv.mkDerivation {
  pname = "cu264";
  version = "0.2.3";

  inherit src;

  nativeBuildInputs = [ python3 ];

  strictDeps = true;

  preBuild = ''
    make clean
  '';

  makeFlags = [
    "CC=${stdenv.cc.targetPrefix}cc"
    "AR=${stdenv.cc.targetPrefix}ar"
    "PREFIX=$(out)"
  ];

  enableParallelBuilding = true;

  doCheck = true;

  checkPhase = ''
    runHook preCheck
    ${stdenv.cc.targetPrefix}cc -std=c11 -Wall -Wextra -Werror -Iinclude -fsyntax-only include/cu264.h
    ${if stdenv.hostPlatform.isWindows then ''
      test -f cu264.exe
      test -f cu264.dll
      test -f libcu264.dll.a
      test -f libcu264.a
      cat > /tmp/win_link.c <<'CEOF'
      #include <cu264.h>
      int main(void) {
          Cu264EncConfig c;
          cu264_enc_config_default(&c, 1280, 720, 60, 4500);
          return c.width == 1280 ? 0 : 1;
      }
      CEOF
      ${stdenv.cc.targetPrefix}cc -std=c11 -Wall -Wextra -Werror -DCU264_DLL /tmp/win_link.c -Iinclude -L. -lcu264 -o /tmp/win_dll.exe
      ${stdenv.cc.targetPrefix}cc -std=c11 -Wall -Wextra -Werror /tmp/win_link.c -Iinclude libcu264.a -lm -o /tmp/win_static.exe
      rm -f /tmp/win_link.c /tmp/win_dll.exe /tmp/win_static.exe
    '' else ''
      ./cu264 --help >/dev/null 2>&1
    ''}
    python3 - <<'EOF'
    import re
    from pathlib import Path

    src_txt = Path("src/cu264_tables.h").read_text(encoding="utf-8")
    m = re.search(r"g_coeff_token_vlc\[3\]\[17\]\[4\]\s*=\s*\{(.*?)\n\};", src_txt, re.S)
    assert m is not None
    for idx, body in re.findall(r"/\* VLC(\d+):.*?\n\s*\{(.*?)\n\s*\}", m.group(1), re.S):
        pairs = [
            (int(c, 0), int(l))
            for c, l in re.findall(r"\{(0x[0-9a-fA-F]+|\d+),\s*(\d+)\}", body)
            if int(l) > 0
        ]
        ml = max(l for _, l in pairs)
        reserved = {"0": 2, "1": 2, "2": 1}[idx]
        assert sum(1 << (ml - l) for _, l in pairs) == (1 << ml) - reserved
    EOF
    runHook postCheck
  '';

  meta = {
    description = "Standalone CUDA compute H.264 Constrained Baseline encoder and decoder";
    longDescription = ''
      cu264 is a lightweight C and embedded sm_50 PTX implementation of H.264
      Constrained Baseline (CAVLC) for NVIDIA GPUs without hardware NVENC/NVDEC
      silicon (e.g. GeForce 940MX, MX150, GT 1030). It resolves libcuda.so.1
      via dlopen on Linux/NixOS/WSL2 and nvcuda.dll via LoadLibrary on Windows
      with zero CUDA Toolkit build or runtime dependencies.
    '';
    license = lib.licenses.gpl2Plus;
    platforms = [ "x86_64-linux" "x86_64-windows" ];
    mainProgram = "cu264";
  };
}
