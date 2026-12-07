#!/usr/bin/env python3
"""Standalone Kinect -> fixture survey (Gray code), for the sensing box.

Ported from TouchDesigner (kinect-splanc/splanc/td_splanc.py, vendored here unchanged
as td_splanc.py): the same pattern, decoding and registration, but driven from the
bridge's shared-memory file instead of a Script TOP.

The fixture must run the kinect_hand_light effect (deploy it first). The runner sets
mode 1, steps /scode through off, on and every Gray-code bit plus its inverse,
averages `--frames` Kinect frames per step, then decodes the LEDs (depth grid and
colour resolution, keeping the better) and registers the fixture's LED map:

    observed_kinect = s * R @ p_map + t          (metres, Kinect camera frame)

Output: <out>/<fixture>.json (same schema as kinect-splanc/calib/*.json) and
<out>/<fixture>_survey.npz (raw images, to re-solve offline). Sets mode 0 at the end
or on Ctrl-C.

    survey_runner.py --shm /run/kinect/A.shm --host 192.168.100.168 \
        --map pixielamp2_map.csv --fixture PixieLamp2 --out /var/lib/ci-sensing/calib
"""
import argparse, json, os, signal, socket, struct, sys, threading, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import td_splanc as ts  # noqa: E402


# ------------------------------------------------------------------ lighthouse poses
def osc_parse(data):
    """One OSC message -> (address, [floats/ints]) or None (bundles are not used here)."""
    try:
        def rstr(o):
            e = data.index(b'\0', o)
            return data[o:e].decode('ascii'), (e + 4) & ~3
        addr, o = rstr(0)
        tags, o = rstr(o)
        vals = []
        for c in tags[1:]:
            if c == 'f':
                vals.append(struct.unpack_from('>f', data, o)[0]); o += 4
            elif c == 'i':
                vals.append(struct.unpack_from('>i', data, o)[0]); o += 4
            else:
                return None
        return addr, vals
    except Exception:
        return None


class LighthouseListener(threading.Thread):
    """The fixture sends its tracker output to whoever last sent it OSC: /lh/pose
    (usable, p, q = T_WT) and /lh/fixture_pose (16 floats, column-major T_WF: world <-
    LED-map frame, with the mount the lamp holds). Keeps usable T_WF samples."""

    def __init__(self, sock):
        super().__init__(daemon=True)
        self.sock = sock
        self.usable = None
        self.samples = []          # (unix, 4x4 T_WF)
        self.n_pose = self.n_fx = self.n_unusable = 0
        self.recording = False

    def run(self):
        self.sock.settimeout(0.2)
        while True:
            try:
                data, _ = self.sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                return
            msg = osc_parse(data)
            if not msg:
                continue
            addr, v = msg
            if addr == '/lh/pose' and len(v) == 8:
                self.n_pose += 1
                self.usable = v[0] > 0.5
            elif addr == '/lh/fixture_pose' and len(v) == 16:
                self.n_fx += 1
                if self.usable is False:
                    self.n_unusable += 1
                elif self.recording:
                    self.samples.append((time.time(), np.array(v, np.float64).reshape(4, 4).T))


def parse_roi(txt):
    if not txt:
        return None
    x0, y0, x1, y1 = (int(float(v)) for v in txt.split(','))
    return max(x0, 0), max(y0, 0), min(x1, ts.CW), min(y1, ts.CH)


class Console(threading.Thread):
    """The P4 player's Wi-Fi console: any datagram to :9001 subscribes the sending
    socket for 2 minutes. Prints the tracker and health lines."""

    def __init__(self, host):
        super().__init__(daemon=True)
        self.host = host

    def run(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(1.0)
        last = 0.0
        while True:
            if time.time() - last > 60:
                s.sendto(b'hi', (self.host, 9001))
                last = time.time()
            try:
                data, _ = s.recvfrom(4096)
            except socket.timeout:
                continue
            for line in data.decode('utf-8', 'replace').splitlines():
                if '[tracker]' in line or '[health]' in line:
                    print('  console:', line.strip()[:160], flush=True)


def mean_pose(samples):
    """Robust mean of similarity poses [[sR, t], [0, 1]]: median translation, chordal
    mean rotation, median scale. Returns (T, spread_mm, spread_deg)."""
    Ms = np.array([m for _, m in samples])
    t = np.median(Ms[:, :3, 3], axis=0)
    s = np.median(np.cbrt(np.linalg.det(Ms[:, :3, :3])))
    Rs = Ms[:, :3, :3] / s
    U, _, Vt = np.linalg.svd(Rs.sum(0))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    T = np.eye(4); T[:3, :3] = s * R; T[:3, 3] = t
    dt = np.linalg.norm(Ms[:, :3, 3] - t, axis=1)
    ang = [np.degrees(np.arccos(np.clip((np.trace(R.T @ r) - 1) / 2, -1, 1))) for r in Rs]
    return T, float(np.percentile(dt, 95) * 1000), float(np.percentile(ang, 95))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--shm', default='/run/kinect/A.shm')
    ap.add_argument('--host', required=True, help='fixture IP (OSC)')
    ap.add_argument('--port', type=int, default=9000)
    ap.add_argument('--map', required=True, help='Splanc export_map CSV of the fixture')
    ap.add_argument('--fixture', required=True, help='name for the output files')
    ap.add_argument('--out', default='.')
    ap.add_argument('--settle', type=float, default=0.35, help='s to wait after each pattern step')
    ap.add_argument('--frames', type=int, default=4, help='Kinect frames averaged per step')
    ap.add_argument('--level', type=float, default=1.0, help='survey brightness 0..1')
    ap.add_argument('--threshold', type=float, default=20.0)
    ap.add_argument('--minscore', type=float, default=0.35)
    ap.add_argument('--margin', type=float, default=0.04)
    ap.add_argument('--minpix', type=int, default=4)
    ap.add_argument('--spread', type=float, default=0.03)
    ap.add_argument('--inlier', type=float, default=0.02, help='m')
    ap.add_argument('--resolve', action='store_true', help='re-solve the saved npz, no capture')
    ap.add_argument('--roi', help='x0,y0,x1,y1 in colour pixels (1920x1080): decode only the fixture there')
    ap.add_argument('--console', action='store_true', help="print the fixture's tracker health (UDP console on :9001)")
    a = ap.parse_args()

    m, mapped = ts.load_map(a.map, with_mapped=True)
    os.makedirs(a.out, exist_ok=True)
    npz = os.path.join(a.out, a.fixture + '_survey.npz')
    shm = ts.KinectShm()

    if a.resolve:
        z = np.load(npz)
        imgs = {k[4:]: z[k] for k in z.files if k.startswith('img_')}
        pts = z['pts']
        col = None
        if 'col_crop' in z.files:
            col = dict(imgs={k[4:]: z[k] for k in z.files if k.startswith('col_') and k not in ('col_crop', 'col_cmap')},
                       crop=tuple(int(v) for v in z['col_crop']), cmap=z['col_cmap'])
        K = tuple(float(v) for v in z['K']) if 'K' in z.files else None
    else:
        if not shm.open(a.shm):
            sys.exit('cannot open Kinect shared memory %s (is the bridge running?)' % a.shm)
        K = shm.intrinsics()
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(('0.0.0.0', 0))
        target = (a.host, a.port)
        lh = LighthouseListener(sock)
        lh.start()
        lh.recording = True

        def send(addr, vals):
            sock.sendto(ts.osc_msg(addr, vals), target)
            return True

        stop = {'v': False}
        signal.signal(signal.SIGINT, lambda *_: stop.update(v=True))
        signal.signal(signal.SIGTERM, lambda *_: stop.update(v=True))
        sv = ts.Survey(len(m), a.settle, a.frames, a.level)
        roi = parse_roi(a.roi)
        if roi:
            x0, y0, x1, y1 = roi
            sv.crop = (y0, y1, x0, x1)          # colour decode only inside the ROI
        if a.console:
            Console(a.host).start()
        t0 = time.time()
        last = -1
        try:
            while not (sv.done or sv.error or stop['v']):
                sv.step(time.time(), shm, send)
                if sv.i != last:
                    last = sv.i
                    if 0 <= sv.i < len(sv.steps):
                        print('  step %2d/%d %s' % (sv.i + 1, len(sv.steps), sv.steps[sv.i][0]), flush=True)
                time.sleep(0.002)
        finally:
            send('/mode', [0])
            lh.recording = False
        print('lighthouse: %d /lh/pose, %d /lh/fixture_pose (%d while unusable), %d usable fixture poses kept'
              % (lh.n_pose, lh.n_fx, lh.n_unusable, len(lh.samples)))
        if stop['v']:
            sys.exit('aborted; fixture set back to mode 0')
        if sv.error:
            sys.exit('survey failed: %s' % sv.error)
        print('captured %d steps in %.1f s' % (len(sv.steps), time.time() - t0))
        imgs, pts, col = sv.imgs, sv.points(), sv.colour()
        extra = {}
        if col is not None:
            extra = {'col_' + k: v.astype(np.float32) for k, v in col['imgs'].items()}
            extra['col_crop'] = np.array(col['crop'])
            extra['col_cmap'] = col['cmap']
        if lh.samples:
            extra['lh_t'] = np.array([t for t, _ in lh.samples])
            extra['lh_T_WF'] = np.array([m for _, m in lh.samples])
        np.savez_compressed(npz, pts=pts, K=np.array(K), **{'img_' + k: v.astype(np.float32) for k, v in imgs.items()}, **extra)
    lh_samples = []
    try:
        z = np.load(npz)
        if 'lh_T_WF' in z.files:
            lh_samples = list(zip(z['lh_t'], z['lh_T_WF']))
    except Exception:
        pass

    roi = parse_roi(a.roi)
    if roi and col is not None and col.get('cmap') is not None:
        x0, y0, x1, y1 = roi
        cm = col['cmap']
        inside = (cm >= 0) & (cm % ts.CW >= x0) & (cm % ts.CW < x1) & (cm // ts.CW >= y0) & (cm // ts.CW < y1)
        imgs = {k: (v if k == 'off' else np.where(inside, v, imgs['off'])) for k, v in imgs.items()}
    with np.errstate(all='ignore'):
        r, ids, cam, source = solve(imgs, pts, col, m, mapped, a, K)
    if r is None:
        sys.exit('registration failed (%d LEDs decoded, %s)' % (len(ids), source))
    cal = dict(R=r['R'].tolist(), t=r['t'].tolist(), s=r['s'], proper=r['proper'], rms=r['rms'],
               inliers=int(r['inliers'].sum()), leds=len(ids), scale=r['scale'],
               when=time.strftime('%Y-%m-%d %H:%M:%S'), unix=time.time(), map=os.path.abspath(a.map),
               host=a.host, source=source, K=list(K) if K else None,
               frames='observed_kinect = s R p_map + t (Kinect camera frame, metres)',
               matches=[dict(led=int(i), cam=[round(float(v), 4) for v in q],
                             residual_mm=round(float(e) * 1000, 1), inlier=bool(k))
                        for i, q, e, k in zip(ids, cam, r['residuals'], r['inliers'])])
    # Kinect -> tracker world, from the matched LEDs: each LED's Kinect position paired
    # with its world position (map point through the lamp's T_WF). A similarity fit; its
    # scale absorbs the Kinect reading translucent plastic long (the depth model).
    if lh_samples:
        T_WF, sp_mm, sp_deg = mean_pose(lh_samples)
        inl = r['inliers']
        Pm = m[ids][inl]
        Wp = (T_WF[:3, :3] @ Pm.T).T + T_WF[:3, 3]
        Kp = cam[inl]
        Rk, tk, sk = ts.fit_transform(Kp, Wp, proper=bool(r['proper']), scale=True)
        res = np.linalg.norm(sk * (Rk @ Kp.T).T + tk - Wp, axis=1)
        cal['lighthouse'] = dict(
            samples=len(lh_samples), T_WF=T_WF.tolist(), spread95_mm=sp_mm, spread95_deg=sp_deg,
            T_WK=dict(R=Rk.tolist(), t=tk.tolist(), s=float(sk), rms_mm=float(np.sqrt((res ** 2).mean()) * 1000),
                      frames='x_world = s R x_kinect + t (W: lighthouse world, +Z up, metres)'))
        print('lighthouse: lamp spread %.1f mm / %.2f deg over %d samples; Kinect->world fit rms %.1f mm, scale %.3f'
              % (sp_mm, sp_deg, len(lh_samples), cal['lighthouse']['T_WK']['rms_mm'], sk))
    else:
        print('lighthouse: no usable fixture poses received; Kinect->world not solved')
    path = os.path.join(a.out, a.fixture + '.json')
    with open(path, 'w') as f:
        json.dump(cal, f, indent=1)
    print('registered %s: %d of %d LEDs within %.0f mm, rms %.1f mm, scale %.3f, %s%s -> %s'
          % (a.fixture, cal['inliers'], len(ids), a.inlier * 1000, cal['rms'] * 1000, cal['s'], source,
             '' if cal['proper'] else ', MIRRORED', path))


def solve(imgs, pts, col, m, mapped, a, K):
    bits = ts.survey_steps(len(m))[1]
    _, ids, cam, _, _ = ts.decode_soft(imgs, bits, len(m), pts, a.threshold, a.minscore, a.margin, a.minpix, a.spread)
    source = 'depth grid'

    def fit(i_, p_):
        if len(i_) < 6:
            return None
        keep = mapped[i_]
        r = ts.register(m[i_[keep]], p_[keep], a.inlier, scale=True)
        if r is None or r['inliers'].sum() < 6:
            r = ts.register(m[i_[keep]], p_[keep], a.inlier, scale=True, smin=0.4, smax=4.0)
        return r

    def score(r):
        return (0, 0.0) if r is None else (int(r['inliers'].sum()), -float(r['rms']))

    rd = fit(ids, cam)
    if col is not None:
        cids, ccam, _, _ = ts.decode_colour(col, bits, len(m), pts, a.threshold, a.minscore, a.margin,
                                            4 * a.minpix, a.spread)
        rc = fit(cids, ccam)
        if score(rc) > score(rd):
            source = 'colour (%d LEDs agree vs %d on the depth grid)' % (score(rc)[0], score(rd)[0])
            ids, cam, rd = cids, ccam, rc
        else:
            source = 'depth grid (%d LEDs agree vs %d in colour)' % (score(rd)[0], score(rc)[0])
    if rd is None or rd['inliers'].sum() < 6:
        return None, ids, cam, source
    keep = mapped[ids]
    return rd, ids[keep], cam[keep], source


if __name__ == '__main__':
    main()
