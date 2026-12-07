# System layer of the sensing box: access, GPU, Kinect support, Python runtime.
# Baked into every config of this box (base and full).
{ config, lib, pkgs, ... }:
let
  libfreenect2 = pkgs.callPackage ./pkgs/libfreenect2.nix { };
in
{
  # ---- Access (never lose this: PasswordAuthentication is off) ----
  # The same deploy key the box was installed with; public half only.
  sbcDeploy.extraAuthorizedKeys = [ (lib.fileContents ./deploy_key.pub) ];
  sbcDeploy.tailscale.enable = true;

  nix.settings = {
    experimental-features = [ "nix-command" "flakes" ];
    trusted-users = [ "root" ];
  };

  # ---- NVIDIA RTX 4090 (headless compute: CUDA + OpenCL) ----
  nixpkgs.config.allowUnfree = true;
  services.xserver.videoDrivers = [ "nvidia" ];   # selects the driver; no X server is started
  hardware.graphics.enable = true;                 # /run/opengl-driver (libcuda, OpenCL ICD)
  hardware.nvidia = {
    open = true;                                   # open kernel module, recommended for Ada
    package = config.boot.kernelPackages.nvidiaPackages.stable;
    modesetting.enable = false;                    # console stays on the EFI framebuffer (nomodeset)
    nvidiaSettings = false;
    nvidiaPersistenced = true;                     # keep the GPU initialised between jobs
  };

  # Frame-paced work (30 fps) runs ~2x slower when cores clock down between frames.
  powerManagement.cpuFreqGovernor = "performance";

  # ---- Kinect v2 ----
  services.udev.packages = [ libfreenect2 ];
  # Large isochronous USB transfers for two Kinects.
  boot.kernelParams = [ "usbcore.usbfs_memory_mb=1024" ];

  # ---- Python runtime for the pose stack (pip CUDA wheels via nix-ld) ----
  programs.nix-ld = {
    enable = true;
    libraries = with pkgs; [
      stdenv.cc.cc.lib zlib zstd glib libGL libGLU xorg.libX11 xorg.libXext
      xorg.libSM xorg.libICE xorg.libxcb ocl-icd
    ];
  };
  # libcuda/OpenCL live in /run/opengl-driver/lib; services set LD_LIBRARY_PATH.

  environment.systemPackages = with pkgs; [
    libfreenect2
    python312 uv git htop pciutils usbutils   # nvidia-smi comes with the driver (nvtop pulls all of CUDA)
    clinfo tcpdump iw
  ];

  # libfreenect2 + the bridge for other modules.
  _module.args.libfreenect2 = libfreenect2;
}
