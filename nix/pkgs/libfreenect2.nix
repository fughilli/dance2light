# libfreenect2 from upstream master (the 0.2.0 release lacks the colour-camera
# exposure controls the bridge uses). OpenCL depth decode (NVIDIA ICD); no
# OpenGL viewer, no CUDA pipeline (its build targets ancient CUDA).
{ lib, stdenv, fetchFromGitHub, cmake, pkg-config, patchelf, libusb1, libjpeg_turbo
, ocl-icd, opencl-headers }:

stdenv.mkDerivation {
  pname = "libfreenect2";
  version = "0.2.1-unstable-fd64c5d";

  src = fetchFromGitHub {
    owner = "OpenKinect";
    repo = "libfreenect2";
    rev = "fd64c5d9b214df6f6a55b4419357e51083f15d93";
    hash = "sha256-v+NQiR9LTQOwr1kgVpGmFSSemiPw4rmdQE/B6ycoLpU=";
  };

  # OpenCL headers >= 2023 define CL_ICDL_VERSION as a macro, which collides
  # with libfreenect2's local constant of the same name.
  postPatch = ''
    substituteInPlace src/opencl_depth_packet_processor.cpp src/opencl_kde_depth_packet_processor.cpp \
      --replace-fail CL_ICDL_VERSION LFN2_CL_ICDL_VERSION
    # Colour JPEG decode is the bridge's biggest per-frame cost (~15 ms at 1080p): the fast
    # integer DCT and plain chroma upsampling cut it by about a third (pose can't tell).
    substituteInPlace src/turbo_jpeg_rgb_packet_processor.cpp \
      --replace-fail '1080, TJPF_BGRX, 0);' '1080, TJPF_BGRX, TJFLAG_FASTDCT | TJFLAG_FASTUPSAMPLE);'
  '';

  nativeBuildInputs = [ cmake pkg-config patchelf ];
  buildInputs = [ libusb1 libjpeg_turbo ocl-icd opencl-headers ];

  cmakeFlags = [
    "-DENABLE_OPENGL=OFF"
    "-DENABLE_OPENCL=ON"
    "-DENABLE_CUDA=OFF"
    "-DENABLE_VAAPI=OFF"
    "-DENABLE_TEGRAJPEG=OFF"
    "-DBUILD_EXAMPLES=ON"
    "-DBUILD_OPENNI2_DRIVER=OFF"
    "-DENABLE_CXX11=ON"
    "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"
  ];

  postInstall = ''
    install -Dm644 ../platform/linux/udev/90-kinect2.rules $out/lib/udev/rules.d/90-kinect2.rules
    install -Dm755 bin/Protonect $out/bin/Protonect
    patchelf --set-rpath "$out/lib:${lib.makeLibraryPath [ libusb1 libjpeg_turbo ocl-icd ]}" $out/bin/Protonect
  '';

  meta = {
    description = "Driver for the Kinect for Windows v2 / Kinect for Xbox One";
    homepage = "https://github.com/OpenKinect/libfreenect2";
    license = with lib.licenses; [ asl20 gpl2Only ];
    platforms = lib.platforms.linux;
  };
}
