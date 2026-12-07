#!/usr/bin/env python3
"""Live pose service (one or more Kinects): bridge shared memory -> GPU whole-body pose
-> 3D keypoints (Kinect camera frame, metres) -> one OSC message per person.

Per new colour frame:
  1. colour 1920x1080 BGRX from the bridge -> 960x540 BGR
  2. GpuPose (RTMW, TensorRT, all cameras batched, background detector)
  3. 3D: each keypoint's colour pixel -> the nearest depth pixel that maps there (the
     bridge's depth->colour map, inverted onto a coarse colour grid) -> its 3D point
  4. OSC: /pose/<cam>/<slot> ,f... = [present, then x y z conf for the 23 body+feet joints
     and 2 x 21 hand joints] to --osc host:port (one datagram per person)

Timing (printed every --report s): per-stage ms and latency from the colour frame's
arrival in the bridge (host clock, header @128) to the OSC send.

    pose_service.py --shm /run/kinect/A.shm [--shm /run/kinect/B.shm] --osc 127.0.0.1:9100
"""
import argparse, json, os, socket, struct, sys, time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_pose import GpuPose  # noqa: E402

CW, CH, DW, DH, HDR = 1920, 1080, 512, 424, 256
PTS_OFF = HDR + CW * CH * 4 + DW * DH * 12
MAP_OFF = PTS_OFF + DW * DH * 16
IR_OFF = HDR + CW * CH * 4 + DW * DH * 4                  # f32 IR on the undistorted depth grid
IR_UP = 2                                                 # IR image fed to the model at 2x (1024x848)
# IR keypoints are depth-grid pixels x IR_UP; lift() doubles its input, so this B maps them back
IR_B = np.array([[1.0 / (2 * IR_UP), 0.0], [0.0, 1.0 / (2 * IR_UP)], [0.0, 0.0]])
JOINTS = list(range(0, 23)) + list(range(91, 133))        # body+feet, left hand, right hand


class Camera:
    def __init__(self, path, source='colour'):
        self.m = np.memmap(path, np.uint8, 'r')
        self.last_cc = -1
        self.last_dc = -1
        self.source = source                       # colour | ir | auto
        self.use_ir = source == 'ir'
        self.t_bright = 0.0
        self.ir_level = None
        self.name = os.path.basename(path)

    def _brightness(self):
        col = np.frombuffer(self.m, np.uint8, CW * CH * 4, HDR).reshape(CH, CW, 4)
        return float(col[::16, ::16, :3].max(-1).mean())

    def grab_ir(self):
        """New IR frame -> (bgr (DH*IR_UP, DW*IR_UP), points, None, arrival) or None. Auto-levelled
        (smoothed 99th percentile, square-root gamma) so the model sees a normal-looking image."""
        dc = self.u64(16)
        if dc == self.last_dc:
            return None
        for _ in range(10):
            s0 = self.u64(8)
            if s0 & 1:
                time.sleep(0.0005); continue
            arrival = float(np.frombuffer(self.m, np.float64, 1, 24)[0])
            decoded = float(np.frombuffer(self.m, np.float64, 1, 144)[0])
            ir = np.frombuffer(self.m, np.float32, DW * DH, IR_OFF).reshape(DH, DW).copy()
            pts = np.frombuffer(self.m, np.float32, DW * DH * 4, PTS_OFF).reshape(DH, DW, 4)
            self.ir_cmap = np.frombuffer(self.m, np.int32, DW * DH, MAP_OFF).reshape(DH, DW)
            if self.u64(8) == s0:
                self.last_dc = dc
                self.tel = (decoded, arrival, time.time())       # decoded, published, grabbed (unix s)
                lv = max(float(np.percentile(ir[::4, ::4], 99)), 50.0)
                self.ir_level = lv if self.ir_level is None else self.ir_level + (lv - self.ir_level) * 0.1
                g = (np.sqrt(np.clip(ir / self.ir_level, 0.0, 1.0)) * 255.0).astype(np.uint8)
                g = cv2.resize(g, (DW * IR_UP, DH * IR_UP), interpolation=cv2.INTER_LINEAR)
                return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), pts, None, arrival
        return None

    def u32(self, o): return int(np.frombuffer(self.m, np.uint32, 1, o)[0])
    def u64(self, o): return int(np.frombuffer(self.m, np.uint64, 1, o)[0])

    def grab(self):
        """New frame from the chosen source: colour -> (bgr 960x540, points (DH,DW,4), cmap
        (DH,DW), arrival); IR -> see grab_ir (cmap None). auto: IR while the colour image is
        dark (mean brightness < 35 of 255), colour again above 50."""
        if self.source == 'auto' and time.time() - self.t_bright > 2.0:
            self.t_bright = time.time()
            b = self._brightness()
            was = self.use_ir
            self.use_ir = b < 35.0 if not self.use_ir else b < 50.0
            if self.use_ir != was:
                print('%s: colour brightness %.0f -> pose on %s' % (self.name, b, 'IR' if self.use_ir else 'colour'), flush=True)
        if self.use_ir:
            return self.grab_ir()
        cc = self.u32(116)
        if cc == self.last_cc:
            return None
        for _ in range(10):
            s0 = self.u64(8)
            if s0 & 1:
                time.sleep(0.0005); continue
            arrival = float(np.frombuffer(self.m, np.float64, 1, 128)[0])
            col = np.frombuffer(self.m, np.uint8, CW * CH * 4, HDR).reshape(CH, CW, 4)
            small = cv2.cvtColor(cv2.resize(col, (CW // 2, CH // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGRA2BGR)
            # no copies: lifting reads only small windows of these (zero-copy views; the
            # colour frame and the depth grid are independent streams anyway)
            pts = np.frombuffer(self.m, np.float32, DW * DH * 4, PTS_OFF).reshape(DH, DW, 4)
            cmap = np.frombuffer(self.m, np.int32, DW * DH, MAP_OFF).reshape(DH, DW)
            if self.u64(8) == s0:
                self.last_cc = cc
                return small, pts, cmap, arrival
        return None


def colour_affine(cmap, step=7):
    """Least-squares affine colour px (full res) -> depth px, from a subsample of the
    bridge's depth->colour map (as pose_helper.colour_affine). None if too few points."""
    sub = cmap[::step, ::step]
    rr, cc = np.nonzero(sub >= 0)
    if len(rr) < 50:
        return None
    idx = sub[rr, cc]
    A = np.stack([idx % CW, idx // CW, np.ones(len(idx))], 1).astype(np.float64)
    Y = np.stack([cc * step, rr * step], 1).astype(np.float64)
    B, *_ = np.linalg.lstsq(A, Y, rcond=None)
    return B                                              # (3, 2): [u v 1] @ B = [col row]


_OFF = np.stack(np.meshgrid(np.arange(-3, 4), np.arange(-3, 4)), -1).reshape(-1, 2)   # 7x7 window


def lift(pts, B, kpts_half, near=0.05):
    """Keypoints (960x540 colour px) -> 3D: affine to the depth grid, then in a 7x7 depth
    window the mean of the valid points within `near` m of the nearest one (the
    surface in front, not the wall behind a thin limb). nan where nothing valid."""
    uv = np.concatenate([kpts_half * 2.0, np.ones((len(kpts_half), 1))], 1) @ B
    c = np.clip(np.rint(uv[:, 0]).astype(int)[:, None] + _OFF[None, :, 0], 0, DW - 1)
    r = np.clip(np.rint(uv[:, 1]).astype(int)[:, None] + _OFF[None, :, 1], 0, DH - 1)
    W = pts[r, c]                                         # (K, 49, 4)
    z = np.where(W[..., 3] > 0.5, W[..., 2], np.inf)
    zmin = z.min(1, keepdims=True)
    sel = z <= zmin + near
    n = sel.sum(1)
    with np.errstate(all='ignore'):
        out = (W[..., :3] * sel[..., None]).sum(1) / n[:, None]    # mean of the front surface
    out[n == 0] = np.nan
    return out


def colour_px(kpts, f, cam):
    """Keypoints -> full-resolution colour pixels (u, v), -1 where unknown: colour-mode keypoints
    are half-res colour pixels; IR-mode ones are depth-grid pixels x IR_UP, mapped through the
    bridge's depth -> colour map (nearest valid entry in a 5x5 window)."""
    if f[2] is not None:
        return kpts * 2.0
    cm = getattr(cam, 'ir_cmap', None)
    out = np.full((len(kpts), 2), -1.0)
    if cm is None:
        return out
    c = np.rint(kpts[:, 0] / IR_UP).astype(int); r = np.rint(kpts[:, 1] / IR_UP).astype(int)
    for j in range(len(kpts)):
        for dr, dc in ((0, 0), (0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1), (0, 2), (2, 0), (0, -2), (-2, 0)):
            rr, cc = r[j] + dr, c[j] + dc
            if 0 <= rr < DH and 0 <= cc < DW:
                idx = int(cm[rr, cc])
                if idx >= 0:
                    out[j] = (idx % CW, idx // CW)
                    break
    return out


def osc(addr, vals):
    def s(x):
        b = x.encode(); return b + b'\0' * (4 - len(b) % 4)
    return s(addr) + s(',' + 'f' * len(vals)) + struct.pack('>%df' % len(vals), *vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shm', action='append', required=True)
    ap.add_argument('--osc', action='append', default=None, help='host:port (repeatable): every pose datagram goes to each')
    ap.add_argument('--mode', default='balanced')
    ap.add_argument('--max-people', type=int, default=6, help='people per camera')
    ap.add_argument('--det-thr', type=float, default=0.4, help='person detector score threshold')
    ap.add_argument('--source', default='ir', choices=['colour', 'ir', 'auto'],
                    help='image the pose model runs on: IR (always use IR; colour is affected by the show lighting)')
    ap.add_argument('--report', type=float, default=10)
    ap.add_argument('--telemetry', default='127.0.0.1:9106', help='host:port for per-frame timing events (JSON; empty = off)')
    ap.add_argument('--secs', type=float, default=0, help='stop after this long (0 = run)')
    a = ap.parse_args()
    dsts = [(h, int(p_)) for h, p_ in (o.rsplit(':', 1) for o in (a.osc or ['127.0.0.1:9100']))]
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    cams = [Camera(p, a.source) for p in a.shm]
    eng = GpuPose(mode=a.mode, max_people=a.max_people, det_thr=a.det_thr)
    names = 'ABCD'
    tel = None
    if a.telemetry:
        h_, p_ = a.telemetry.rsplit(':', 1); tel = (h_, int(p_))
    stats, t_rep, t_start = [], time.time(), time.time()
    frames = [None] * len(cams)
    while not a.secs or time.time() - t_start < a.secs:
        t0 = time.perf_counter()
        got = [c.grab() for c in cams]
        if not any(got):
            time.sleep(0.001); continue
        for i, g in enumerate(got):
            if g is not None:
                frames[i] = g
        if any(f is None for f in frames):
            continue
        t1 = time.perf_counter(); w1 = time.time()
        res = eng([f[0] for f in frames])
        t2 = time.perf_counter(); w2 = time.time()
        msgs = []
        for ci, ((k, s), f) in enumerate(zip(res, frames)):
            if got[ci] is None or len(k) == 0:
                continue
            B = IR_B if f[2] is None else colour_affine(f[2])
            if B is None:
                continue
            for pi in range(len(k)):
                P = lift(f[1], B, k[pi][JOINTS])
                vals = np.concatenate([P, s[pi][JOINTS, None]], 1)
                vals = np.nan_to_num(vals, nan=0.0).ravel()
                # + the same joints as colour pixels (u, v, conf) for multi-view triangulation;
                # readers of the first 1 + 65 x 4 floats are unaffected
                uv = colour_px(k[pi][JOINTS], f, cams[ci])
                px = np.concatenate([uv, s[pi][JOINTS, None]], 1).ravel()
                msgs.append(osc('/pose/%s/%d' % (names[ci], pi), [1.0] + vals.tolist() + px.tolist()))
        t3 = time.perf_counter()
        for m in msgs:
            for dst in dsts:
                sock.sendto(m, dst)
        t4 = time.perf_counter()
        if tel is not None:                  # one timing event per pose run, for the TV preview's plot
            try:
                ev = dict(s='pose', f=[[names[ci]] + list(getattr(cams[ci], 'tel', (0, 0, 0))) for ci, g in enumerate(got) if g is not None],
                          p0=w1, p1=w2, tx=time.time(), n=len(msgs))
                with eng._lock:
                    if eng.det_events:
                        ev['det'] = [[names[c_] if isinstance(c_, int) and c_ < len(names) else str(c_), d0, d1, nb] for c_, d0, d1, nb in eng.det_events]
                        eng.det_events.clear()
                sock.sendto(json.dumps(ev).encode(), tel)
            except (OSError, ValueError):
                pass
        arrival = min(f[3] for f, g in zip(frames, got) if g is not None)
        stats.append((t1 - t0, t2 - t1, t3 - t2, t4 - t3, time.time() - arrival, len(msgs), max(len(m) for m in msgs) if msgs else 0))
        if time.time() - t_rep >= a.report and stats:
            S = np.array(stats); el = time.time() - t_rep
            p = lambda col, q: np.percentile(S[:, col], q) * 1000
            print('%.0f fps | grab %.1f  pose %.1f  lift+pack %.1f  send %.2f ms (median) | arrival->sent %.1f ms median, %.1f p95, %.1f max | %.1f msgs/frame, %d B max'
                  % (len(S) / el, p(0, 50), p(1, 50), p(2, 50), p(3, 50), p(4, 50), p(4, 95), S[:, 4].max() * 1000,
                     S[:, 5].mean(), S[:, 6].max()), flush=True)
            stats, t_rep = [], time.time()
    eng.close()


if __name__ == '__main__':
    main()
