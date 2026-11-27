{
  description = "cu264 — Standalone CUDA compute H.264 Constrained Baseline encoder & decoder";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      cu264Pkg = pkgs.callPackage ./package.nix { src = self; };
      winCrossPkgs = pkgs.pkgsCross.mingw-msvcrt-x86_64 or pkgs.pkgsCross.mingwW64;
      cu264WinPkg = winCrossPkgs.callPackage ./package.nix { src = self; };
    in {
      packages.${system} = {
        cu264 = cu264Pkg;
        windows = cu264WinPkg;
        default = cu264Pkg;
      };

      apps.${system}.default = {
        type = "app";
        program = "${pkgs.lib.getExe cu264Pkg}";
        meta = {
          inherit (cu264Pkg.meta) description;
        };
      };

      overlays.default = final: _prev: {
        cu264 = final.callPackage ./package.nix { src = self; };
      };

      checks.${system} = {
        build = cu264Pkg;

        pkg-config-link = pkgs.runCommand "cu264-pkg-config-link-check" {
          nativeBuildInputs = [ pkgs.gcc pkgs.pkg-config ];
          buildInputs = [ cu264Pkg ];
        } ''
          cat > main.c <<'EOF'
          #include <cu264.h>
          int main(void) {
              Cu264EncConfig cfg;
              cu264_enc_config_default(&cfg, 1280, 720, 60, 4500);
              return (cfg.width == 1280 && cfg.height == 720) ? 0 : 1;
          }
          EOF
          gcc -std=c11 -Wall -Wextra -Werror main.c $(pkg-config --cflags --libs cu264) -Wl,-rpath,${cu264Pkg}/lib -o main
          ./main
          touch $out
        '';
      };

      devShells.${system} = {
        default = pkgs.mkShell {
          packages = [
            pkgs.gcc
            pkgs.gnumake
            pkgs.pkg-config
            (pkgs.python3.withPackages (p: [ p.numpy ]))
            pkgs.ffmpeg
          ];
        };

        plugins = pkgs.mkShell {
          packages = [
            pkgs.gcc
            pkgs.gnumake
            pkgs.cmake
            pkgs.pkg-config
            (pkgs.python3.withPackages (p: [ p.numpy p.pytest p.setuptools p.wheel ]))
            pkgs.ffmpeg
            pkgs.ffmpeg.dev
            pkgs.gst_all_1.gstreamer
            pkgs.gst_all_1.gstreamer.dev
            pkgs.gst_all_1.gst-plugins-base
            pkgs.gst_all_1.gst-plugins-base.dev
            pkgs.simde
          ];
          OBS_INC = "${pkgs.obs-studio.src}/libobs";
        };
      };
    };
}
