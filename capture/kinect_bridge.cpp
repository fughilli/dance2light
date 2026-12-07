// kinect_bridge - streams Kinect v2 (libfreenect2) frames into a shared-memory
// file that TouchDesigner Script TOPs read. Lossless: depth/IR stay float32.
//
// Depth/IR and color are received independently. Depth is published at the
// sensor's full 30 fps, paired with the most recent color frame. (Waiting for
// all three together ties depth to the color camera, which drops to 15 fps
// when its auto exposure lengthens in dim light.)
//
// Layout (all little-endian):
//   0   u32  magic 'K2TD'          4  u32 version (2)
//   8   u64  seq (odd = writing)   16 u64 depth frame count
//   24  f64  unix timestamp        32 u32 status (0 start,1 streaming,2 no device,3 error)
//   36  u32  pid                   40 f32 depth fps
//   44  f32  fx, fy, cx, cy (depth camera intrinsics)
//   60  u32  color pixel format (libfreenect2::Frame::Format)
//   64  char serial[32]            96 char pipeline[16]
//   112 f32  color fps             116 u32 color frame count
//   120 u32  color map present (1: the colormap block below is written)
//   124 u32  ir undistorted (1: the ir block is on the same undistorted grid as
//            depth points, registered and colormap; 0: raw sensor image)
//   128 f64  unix time the current color frame arrived
//   136 u32  depth frame device timestamp   140 u32 color frame device timestamp
//            (the Kinect's clock, ~0.1 ms ticks: color age = (136 - 140) * 1e-4 s)
//   144 f64  unix time libfreenect2 handed over the current depth/IR frame, decoded
//            (24 is when it was published here, after registration and the copies)
//   256 color      1920x1080 x4 u8   (BGRX or RGBX, see format)
//       depth      512x424  f32      (millimetres, 0 = invalid)
//       ir         512x424  f32      (IR 0..65535, undistorted like the points; see 124)
//       registered 512x424 x4 u8     (latest color mapped onto depth pixels)
//       points     512x424 x4 f32    (x, y, z in metres, w = 1 valid / 0 invalid)
//       colormap   512x424 i32       (index y * 1920 + x of the color pixel each depth pixel
//                                     maps to, -1 = none; from Registration::apply)
//
// Options:
//   --file PATH  --pipeline cl|gl|cpu  --serial SN  --watch-pid PID
//   --color-exposure auto|manual|semi   auto may drop color (not depth) to 15 fps in dim light;
//                                       manual can fail to take after a cold boot, semi holds 30
//   --color-integration MS         manual shutter time, default 25 (flicker-free at 60 Hz; <= 33 keeps 30 fps)
//   --color-gain G                 manual analog gain 1..4, default 2

#include <libfreenect2/libfreenect2.hpp>
#include <libfreenect2/frame_listener_impl.h>
#include <libfreenect2/registration.h>
#include <libfreenect2/packet_pipeline.h>
#include <libfreenect2/logger.h>

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <signal.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static const int CW = 1920, CH = 1080, DW = 512, DH = 424;
static const size_t HDR = 256;
static const size_t COLOR_OFF = HDR;
static const size_t DEPTH_OFF = COLOR_OFF + size_t(CW) * CH * 4;
static const size_t IR_OFF    = DEPTH_OFF + size_t(DW) * DH * 4;
static const size_t REG_OFF   = IR_OFF    + size_t(DW) * DH * 4;
static const size_t PTS_OFF   = REG_OFF   + size_t(DW) * DH * 4;
static const size_t MAP_OFF   = PTS_OFF   + size_t(DW) * DH * 16;
static const size_t TOTAL     = MAP_OFF   + size_t(DW) * DH * 4;

static std::atomic<bool> g_stop(false);
static void on_signal(int) { g_stop = true; }

template <typename T> static T* at(uint8_t* base, size_t off) { return reinterpret_cast<T*>(base + off); }

static double now_s() {
  using namespace std::chrono;
  return duration<double>(system_clock::now().time_since_epoch()).count();
}

static libfreenect2::PacketPipeline* make_pipeline(const std::string& name) {
#ifdef LIBFREENECT2_WITH_OPENCL_SUPPORT
  if (name == "cl")  return new libfreenect2::OpenCLPacketPipeline();
#endif
#ifdef LIBFREENECT2_WITH_OPENGL_SUPPORT
  if (name == "gl")  return new libfreenect2::OpenGLPacketPipeline();
#endif
  if (name != "cpu") fprintf(stderr, "kinect_bridge: pipeline '%s' not built in; using cpu\n", name.c_str());
  return new libfreenect2::CpuPacketPipeline();
}

int main(int argc, char** argv) {
  std::string path = "/tmp/kinect/k2td.shm", pipe_name = "cl", serial, color_mode = "auto";
  float color_integration = 25.f, color_gain = 2.f;
  float color_frame_rate = -1.f;   // COLOR_SETTING_SET_FRAME_RATE (fps, sent as float), < 0 = leave as is
  pid_t watch_pid = 0;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--file" && i + 1 < argc) path = argv[++i];
    else if (a == "--pipeline" && i + 1 < argc) pipe_name = argv[++i];
    else if (a == "--serial" && i + 1 < argc) serial = argv[++i];
    else if (a == "--watch-pid" && i + 1 < argc) watch_pid = (pid_t)atoi(argv[++i]);
    else if (a == "--color-exposure" && i + 1 < argc) color_mode = argv[++i];
    else if (a == "--color-integration" && i + 1 < argc) color_integration = (float)atof(argv[++i]);
    else if (a == "--color-gain" && i + 1 < argc) color_gain = (float)atof(argv[++i]);
    else if (a == "--color-frame-rate" && i + 1 < argc) color_frame_rate = (float)atof(argv[++i]);
  }
  signal(SIGINT, on_signal);
  signal(SIGTERM, on_signal);
  signal(SIGHUP, on_signal);

  int fd = open(path.c_str(), O_RDWR | O_CREAT, 0644);
  if (fd < 0) { perror("open"); return 1; }
  if (ftruncate(fd, TOTAL) != 0) { perror("ftruncate"); return 1; }
  uint8_t* m = (uint8_t*)mmap(nullptr, TOTAL, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (m == MAP_FAILED) { perror("mmap"); return 1; }
  memset(m, 0, HDR);
  memcpy(m, "K2TD", 4);
  *at<uint32_t>(m, 4) = 2;
  *at<uint32_t>(m, 36) = (uint32_t)getpid();
  strncpy(at<char>(m, 96), pipe_name.c_str(), 15);
  auto set_status = [&](uint32_t s) { __atomic_store_n(at<uint32_t>(m, 32), s, __ATOMIC_RELEASE); };
  auto parent_gone = [&]() { return watch_pid > 0 && kill(watch_pid, 0) != 0; };

  libfreenect2::setGlobalLogger(libfreenect2::createConsoleLogger(libfreenect2::Logger::Warning));
  libfreenect2::Freenect2 fn;

  while (!g_stop) {
    if (parent_gone()) break;
    if (fn.enumerateDevices() == 0) {
      set_status(2);
      std::this_thread::sleep_for(std::chrono::seconds(2));
      continue;
    }
    std::string sn = serial.empty() ? fn.getDefaultDeviceSerialNumber() : serial;
    libfreenect2::Freenect2Device* dev = fn.openDevice(sn, make_pipeline(pipe_name));
    if (!dev) { set_status(3); std::this_thread::sleep_for(std::chrono::seconds(2)); continue; }

    libfreenect2::SyncMultiFrameListener colorListener(libfreenect2::Frame::Color);
    libfreenect2::SyncMultiFrameListener depthListener(libfreenect2::Frame::Ir | libfreenect2::Frame::Depth);
    dev->setColorFrameListener(&colorListener);
    dev->setIrAndDepthFrameListener(&depthListener);
    if (!dev->start()) { set_status(3); dev->close(); delete dev; std::this_thread::sleep_for(std::chrono::seconds(2)); continue; }

    if (color_mode == "manual") dev->setColorManualExposure(color_integration, color_gain);
    else if (color_mode == "semi") dev->setColorSemiAutoExposure(color_integration);
    else dev->setColorAutoExposure(0.f);
    if (color_frame_rate >= 0.f)
      dev->setColorSetting(libfreenect2::COLOR_SETTING_SET_FRAME_RATE, color_frame_rate);
    fprintf(stderr, "kinect_bridge: color frame-rate setting %.2f, exposure mode %u, exposure %.2f ms\n",
            dev->getColorSettingFloat(libfreenect2::COLOR_SETTING_GET_FRAME_RATE),
            dev->getColorSetting(libfreenect2::COLOR_SETTING_GET_EXPOSURE_MODE),
            dev->getColorSettingFloat(libfreenect2::COLOR_SETTING_GET_EXPOSURE_TIME_MS));

    strncpy(at<char>(m, 64), sn.c_str(), 31);
    auto ir = dev->getIrCameraParams();
    at<float>(m, 44)[0] = ir.fx; at<float>(m, 44)[1] = ir.fy;
    at<float>(m, 44)[2] = ir.cx; at<float>(m, 44)[3] = ir.cy;
    libfreenect2::Registration reg(dev->getIrCameraParams(), dev->getColorCameraParams());
    {
      libfreenect2::Freenect2Device::IrCameraParams ip = dev->getIrCameraParams();
      fprintf(stderr, "kinect_bridge: ir fx %.2f fy %.2f cx %.2f cy %.2f k1 %.5f k2 %.5f k3 %.5f p1 %.5f p2 %.5f\n",
              ip.fx, ip.fy, ip.cx, ip.cy, ip.k1, ip.k2, ip.k3, ip.p1, ip.p2);
    }
    libfreenect2::Frame undist(DW, DH, 4), regd(DW, DH, 4), lastColor(CW, CH, 4), irUndist(DW, DH, 4);
    uint32_t colorTs = 0;
    double colorArrival = 0.0;
    std::vector<int> colorMap(size_t(DW) * DH, -1);
    memset(regd.data, 0, size_t(DW) * DH * 4);
    bool haveColor = false;
    libfreenect2::FrameMap dframes, cframes;
    fprintf(stderr, "kinect_bridge: streaming %s via %s, color exposure %s -> %s\n",
            sn.c_str(), pipe_name.c_str(), color_mode.c_str(), path.c_str());

    double last_exposure_fix = 0.0;
    uint64_t count = 0;
    uint32_t colorCount = 0, lastColorSeq = 0, colorSeqSteps = 0;
    double t_last = now_s(), tc_last = t_last;
    int misses = 0;
    // Ray tables for the point cloud (see the points loop).
    std::vector<float> ray_x(DW), ray_y(DH);
    for (int c = 0; c < DW; ++c) ray_x[c] = float((c + 0.5 - ir.cx) / ir.fx);
    for (int r = 0; r < DH; ++r) ray_y[r] = float((r + 0.5 - ir.cy) / ir.fy);
    // Stage timing, printed every 300 depth frames.
    double t_wait = 0, t_work = 0, t_reg = 0, t_copy = 0, t_points = 0;
    int timed = 0;
    while (!g_stop && !parent_gone()) {
      // Wait for the next depth frame, publishing every colour frame the moment it
      // arrives (not on the next depth frame: that held colour back by up to a frame).
      const double t_wait0 = now_s();
      bool gotDepth = false;
      while (!g_stop) {
        if (colorListener.hasNewFrame() && colorListener.waitForNewFrame(cframes, 10)) {
          libfreenect2::Frame* rgb = cframes[libfreenect2::Frame::Color];
          if (rgb->width == (size_t)CW && rgb->height == (size_t)CH && rgb->bytes_per_pixel == 4) {
            memcpy(lastColor.data, rgb->data, size_t(CW) * CH * 4);
            lastColor.format = rgb->format;
            colorTs = rgb->timestamp;
            colorArrival = now_s();
            if (colorCount > 0) colorSeqSteps += rgb->sequence - lastColorSeq;
            lastColorSeq = rgb->sequence;
            haveColor = true;
            uint64_t* cseq = at<uint64_t>(m, 8);
            __atomic_add_fetch(cseq, 1, __ATOMIC_ACQ_REL);  // odd: writing
            memcpy(m + COLOR_OFF, rgb->data, size_t(CW) * CH * 4);
            *at<uint32_t>(m, 60) = (uint32_t)rgb->format;
            *at<double>(m, 128) = colorArrival;
            *at<uint32_t>(m, 140) = colorTs;
            ++colorCount;
            *at<uint32_t>(m, 116) = colorCount;
            __atomic_add_fetch(cseq, 1, __ATOMIC_ACQ_REL);  // even: complete
            if (colorCount % 15 == 0) {
              double tc = now_s();
              float cfps = float(15.0 / (tc - tc_last));
              *at<float>(m, 112) = cfps;
              // The camera can ignore exposure commands sent right after start (seen
              // after a cold boot: manual set, exposure read back 75-290 ms, 15 fps).
              // Re-send until the frame rate shows it took (at most every 2 s).
              if (color_mode != "auto" && cfps < 25.f && tc - last_exposure_fix > 2.0) {
                if (color_mode == "semi") dev->setColorSemiAutoExposure(color_integration);
                else dev->setColorManualExposure(color_integration, color_gain);
                last_exposure_fix = tc;
                fprintf(stderr, "kinect_bridge: color %.1f fps under %s exposure: re-sent (%.1f ms, gain %.1f), reads %.2f ms\n",
                        cfps, color_mode.c_str(), color_integration, color_gain,
                        dev->getColorSettingFloat(libfreenect2::COLOR_SETTING_GET_EXPOSURE_TIME_MS));
              }
              if (colorCount % 60 == 0) {
                fprintf(stderr, "kinect_bridge: color %.1f fps, camera sequence step %.2f\n",
                        cfps, colorSeqSteps / 59.0);
                colorSeqSteps = 0;
              }
              tc_last = tc;
            }
          }
          colorListener.release(cframes);
        }
        if (depthListener.hasNewFrame() && depthListener.waitForNewFrame(dframes, 10)) { gotDepth = true; break; }
        if (now_s() - t_wait0 > 2.0) break;
        std::this_thread::sleep_for(std::chrono::microseconds(500));
      }
      if (!gotDepth) {
        if (g_stop) break;
        if (++misses >= 3) { set_status(2); break; }  // device unplugged or stalled: reopen
        continue;
      }
      const double t_work0 = now_s();
      t_wait += t_work0 - t_wait0;
      misses = 0;
      libfreenect2::Frame* irf = dframes[libfreenect2::Frame::Ir];
      libfreenect2::Frame* dep = dframes[libfreenect2::Frame::Depth];

      const double t_reg0 = now_s();
      if (haveColor) reg.apply(&lastColor, dep, &undist, &regd, true, nullptr, colorMap.data());
      else reg.undistortDepth(dep, &undist);
      // The IR image on the undistorted grid, so IR pixel coordinates (the pose and
      // hand detectors run on IR) index the same points as depth, registered color
      // and the color map. undistortDepth is a per-pixel lookup, so it works on IR.
      reg.undistortDepth(irf, &irUndist);
      const double t_copy0 = now_s();
      t_reg += t_copy0 - t_reg0;

      uint64_t* seq = at<uint64_t>(m, 8);
      __atomic_add_fetch(seq, 1, __ATOMIC_ACQ_REL);  // odd: writing

      memcpy(m + DEPTH_OFF, dep->data, size_t(DW) * DH * 4);
      memcpy(m + IR_OFF, irUndist.data, size_t(DW) * DH * 4);
      *at<uint32_t>(m, 124) = 1;
      *at<uint32_t>(m, 136) = dep->timestamp;
      *at<double>(m, 144) = t_work0;
      memcpy(m + REG_OFF, regd.data, size_t(DW) * DH * 4);
      if (haveColor) {
        memcpy(m + MAP_OFF, colorMap.data(), size_t(DW) * DH * 4);
        *at<uint32_t>(m, 120) = 1;
      }
      t_copy += now_s() - t_copy0;

      // Points: libfreenect2's Registration::getPointXYZ, inlined with per-column/row ray
      // tables (x = (c + 0.5 - cx) / fx * z, y likewise, z = depth / 1000; depth <= 1 mm
      // or NaN is invalid). Same values, without 217k out-of-line calls.
      const double t_pts0 = now_s();
      float* pts = at<float>(m, PTS_OFF);
      const float* ud = reinterpret_cast<const float*>(undist.data);
      for (int r = 0; r < DH; ++r) {
        const float ry = ray_y[r];
        const float* row = ud + size_t(r) * DW;
        float* p = pts + size_t(r) * DW * 4;
        for (int c = 0; c < DW; ++c, p += 4) {
          const float z = row[c] * 0.001f;
          const bool ok = z > 0.001f;            // false for NaN too
          // flip y so +Y is up, matching TouchDesigner's convention
          p[0] = ok ? ray_x[c] * z : 0.f; p[1] = ok ? -ry * z : 0.f; p[2] = ok ? z : 0.f; p[3] = ok ? 1.f : 0.f;
        }
      }
      t_points += now_s() - t_pts0;
      t_work += now_s() - t_work0;
      if (++timed == 300) {
        fprintf(stderr, "kinect_bridge: per depth frame: wait %.2f ms, work %.2f ms (registration %.2f, shm copies %.2f, points %.2f)\n",
                t_wait / timed * 1e3, t_work / timed * 1e3, t_reg / timed * 1e3, t_copy / timed * 1e3, t_points / timed * 1e3);
        timed = 0; t_wait = t_work = t_reg = t_copy = t_points = 0.0;
      }

      ++count;
      double t = now_s();
      *at<uint64_t>(m, 16) = count;
      *at<double>(m, 24) = t;
      if (count % 30 == 0) { *at<float>(m, 40) = float(30.0 / (t - t_last)); t_last = t; }
      __atomic_add_fetch(seq, 1, __ATOMIC_ACQ_REL);  // even: complete
      set_status(1);
      depthListener.release(dframes);
    }
    dev->stop();
    dev->close();
    delete dev;
  }
  set_status(0);
  munmap(m, TOTAL);
  close(fd);
  return 0;
}
