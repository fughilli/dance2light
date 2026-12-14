# tricksterplayer (Ryzen 5 3500U, Vega 8, no NVIDIA): what the searchlight pipeline needs from Nix.
# Built by install.sh with nix-build -o, so each result is a GC root under /root/dance2light.
#   kinect-bridge  libfreenect2 + capture/kinect_bridge.cpp (depth decode via OpenCL on the Vega)
#   python         numpy, scipy, OpenCV, onnxruntime (CPU) for pose_service / hand_demo / searchlights
#   mesa-opencl    Mesa's rusticl OpenCL driver (radeonsi) for the bridge
{ pkgs ? import (builtins.getFlake "nixpkgs") { } }:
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
}
