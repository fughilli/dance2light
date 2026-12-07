# Application layer: the sensing processes, as supervised services.
#
#   kinect-bridge-A   libfreenect2 -> /run/kinect/A.shm (depth on the GPU via OpenCL;
#                     manual colour exposure so colour holds 30 fps in any light)
#   pose-service      GPU whole-body pose for every camera -> 3D keypoints -> OSC
#
# The Python side runs from the venv in /var/lib/ci-sensing/venv (pip CUDA/TensorRT
# wheels via nix-ld); its code is installed from this repo into the Nix store.
{ pkgs, lib, libfreenect2, ... }:
let
  kinect-bridge = pkgs.stdenv.mkDerivation {
    pname = "kinect-bridge";
    version = "0.2";
    src = ../capture;
    nativeBuildInputs = [ pkgs.pkg-config ];
    buildInputs = [ libfreenect2 pkgs.libusb1 ];
    buildPhase = ''
      $CXX -O3 -std=c++17 -o kinect_bridge kinect_bridge.cpp \
        -I${libfreenect2}/include -L${libfreenect2}/lib -lfreenect2 -lpthread
    '';
    installPhase = "install -Dm755 kinect_bridge $out/bin/kinect_bridge";
  };

  poseSrc = pkgs.runCommand "ci-sensing-pose" { } ''
    mkdir -p $out
    cp ${../pose/gpu_pose.py} $out/gpu_pose.py
    cp ${../pose/pose_service.py} $out/pose_service.py
  '';

  kinects = { A = "014824241347"; B = "287739635047"; };
  exposure = "semi";    # manual stopped taking after a cold boot (reads 75 ms, 15 fps)
  venv = "/var/lib/ci-sensing/venv";
  pyEnv = {
    # libstdc++ etc. for the pip wheels, libcuda from the driver, TensorRT from its wheel
    LD_LIBRARY_PATH = lib.concatStringsSep ":" [
      "/run/current-system/sw/share/nix-ld/lib"
      "/run/opengl-driver/lib"
      "${venv}/lib/python3.12/site-packages/tensorrt_libs"
    ];
    PYTHONUNBUFFERED = "1";
  };
in
{
  environment.systemPackages = [ kinect-bridge ];

  # One bridge per Kinect, pinned by serial so a replug or reboot can't swap A and B.
  # A bridge whose Kinect is absent waits for it (the bridge retries every 2 s).
  systemd.services = lib.mapAttrs' (cam: serial: lib.nameValuePair "kinect-bridge-${cam}" {
    description = "Kinect v2 bridge (camera ${cam}, ${serial}) -> /run/kinect/${cam}.shm";
    wantedBy = [ "multi-user.target" ];
    serviceConfig = {
      ExecStart = "${kinect-bridge}/bin/kinect_bridge --file /run/kinect/${cam}.shm --pipeline cl "
        + "--serial ${serial} --color-exposure ${exposure} --color-integration 25 --color-gain 2";
      RuntimeDirectory = "kinect";
      RuntimeDirectoryPreserve = "yes";
      Restart = "always";
      RestartSec = 2;
      Nice = -10;                    # capture first: a late frame is a dropped frame
    };
  }) kinects // {
  pose-service = {
    description = "GPU whole-body pose -> 3D keypoints -> OSC";
    wantedBy = [ "multi-user.target" ];
    after = [ "kinect-bridge-A.service" ];
    wants = [ "kinect-bridge-A.service" ];
    environment = pyEnv;
    unitConfig.ConditionPathExists = "${venv}/bin/python";
    serviceConfig = {
      ExecStart = "${venv}/bin/python ${poseSrc}/pose_service.py --shm /run/kinect/A.shm --shm /run/kinect/B.shm --source ir "
        + "--osc 127.0.0.1:9100 --osc 127.0.0.1:9102 --report 60";
      WorkingDirectory = "/var/lib/ci-sensing";
      Restart = "always";
      RestartSec = 3;
      Nice = -5;
    };
  };
  };
}
