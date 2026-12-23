# tricksterplayer (Ryzen 5 3500U, Vega 8, no NVIDIA): what the searchlight pipeline needs from Nix.
# Built by install.sh with nix-build -o, so each result is a GC root under /root/dance2light.
#   kinect-bridge  libfreenect2 + capture/kinect_bridge.cpp (depth decode via OpenCL on the Vega)
#   python         numpy, scipy, OpenCV, onnxruntime (CPU) for pose_service / hand_demo / searchlights
#   mesa-opencl    Mesa's rusticl OpenCL driver (radeonsi) for the bridge
# nixpkgs is pinned so every controller gets identical software (nixpkgs-unstable, 2026-12-22).
{ pkgs ? import (builtins.fetchTarball {
    url = "https://github.com/NixOS/nixpkgs/archive/1e69be93f90631933f1b6cb823bc985c152d2575.tar.gz";
    sha256 = "1l2gfhv0j1fcfld8yclkp2qcq177v03li37rljv1gww4gyz4zk0w";
  }) { } }:
let
  libfreenect2 = pkgs.callPackage ../../nix/pkgs/libfreenect2.nix { };
in {
  inherit libfreenect2;
  kinect-bridge = pkgs.stdenv.mkDerivation {
    pname = "kinect-bridge"; version = "0.2"; src = ../../capture;
    nativeBuildInputs = [ pkgs.pkg-config ];
    buildInputs = [ libfreenect2 pkgs.libusb1 ];
    buildPhase = ''
      $CXX -O3 -std=c++17 -o kinect_bridge kinect_bridge.cpp \
        -I${libfreenect2}/include -L${libfreenect2}/lib -lfreenect2 -lpthread
    '';
    installPhase = "install -Dm755 kinect_bridge $out/bin/kinect_bridge";
  };
  python = pkgs.python3.withPackages (ps: with ps; [ numpy scipy opencv4 onnxruntime onnx tqdm pip ]);
  mesa-opencl = pkgs.mesa.opencl;
  # full firmware set for boxes whose system has none (sbc-deploy amd64 installs; see hwfix.sh)
  firmware = pkgs.symlinkJoin { name = "d2l-firmware"; paths = [ pkgs.linux-firmware pkgs.wireless-regdb ]; };
}
