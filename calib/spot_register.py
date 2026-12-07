#!/usr/bin/env python3
"""Register a fixture whose light is too diffuse for per-LED Gray-code decoding (every
camera pixel mixes many LEDs): light small glow spots at known places in its map, one at a
time (kinect_hand_light's glow slot over OSC), find each spot's lit patch in one Kinect's
colour image, lift it to 3D through the bridge's depth->colour map, and fit the map to the
spot centres (similarity, robust). Writes a survey-style <fixture>.json (R, t, s, map, host)
that hand_demo reads like any other.

    spot_register.py --host 192.168.100.171 --map fugwidget_map.csv --fixture FugWidget \
                     --shm /run/kinect/B.shm --out /var/lib/ci-sensing/demo/calibB [--spots 16]
"""
import argparse, json, socket, sys, time
import numpy as np
import td_splanc as ts

ap = argparse.ArgumentParser()
ap.add_argument('--host', required=True); ap.add_argument('--port', type=int, default=9000)
ap.add_argument('--map', required=True); ap.add_argument('--fixture', required=True)
ap.add_argument('--shm', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--spots', type=int, default=16)
ap.add_argument('--radius', type=float, default=0.035, help='spot radius, map units')
ap.add_argument('--thresh', type=float, default=25.0)
ap.add_argument('--settle', type=float, default=0.6)
ap.add_argument('--pnp', default='', help='cams json (pnp_joint --out): fit from spot pixels alone with this camera pose in W')
ap.add_argument('--cam', default='B', help='which camera in --pnp')
ap.add_argument('--world', default='/var/lib/ci-sensing/demo/kinect_%s_world_rigid.json', help='Kinect depth frame -> W (to write the result in this frame)')
ap.add_argument('--frame', default='A', help='write the result in this Kinect depth frame')
a = ap.parse_args()

m = np.genfromtxt(a.map, delimiter=',', skip_header=1)
P = m[:, 1:4][m[:, 4] > 0.5] if m.shape[1] > 4 else m[:, 1:4]
# spot centres: farthest-point sampling over the LEDs, so they spread over the whole fixture
rng = np.random.default_rng(0)
idx = [int(np.argmin(np.linalg.norm(P - P.mean(0), axis=1)))]
d = np.linalg.norm(P - P[idx[0]], axis=1)
while len(idx) < a.spots:
    j = int(np.argmax(d)); idx.append(j); d = np.minimum(d, np.linalg.norm(P - P[j], axis=1))
C = P[idx]

s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
send = lambda ad, v: s.sendto(ts.osc_msg(ad, [float(x) for x in v]), (a.host, a.port))
k = ts.KinectShm()
if not k.open(a.shm):
    sys.exit('no Kinect shm ' + a.shm)
mm = k.m
PTS = np.frombuffer(mm, np.float32, ts.DW * ts.DH * 4, ts.PTS_OFF).reshape(ts.DH, ts.DW, 4)
CMAP = np.frombuffer(mm, np.int32, ts.DW * ts.DH, ts.MAP_OFF).reshape(ts.DH, ts.DW)


def grab(n=5):
    fr = []
    for _ in range(n):
        g = k.grab_colour(); time.sleep(0.04)
        if g is not None:
            fr.append(g[0])
    return np.median(fr, 0)


def zero_slots():
    for j in (1, 2, 3):
        send('/p%dg' % j, [0] * 16); send('/p%dl' % j, [0] * 16)


def spot(c, on):
    g = np.zeros(16); g[0:3] = c; g[4:7] = c; g[3] = 1.0 if on else 0.0; g[7] = 0.0; g[8:11] = (1, 1, 1)
    send('/p1g', g)


send('/mode', [0]); send('/idle', [0, 0, 0]); send('/gain', [1.0])
send('/radius', [a.radius]); send('/reach', [a.radius * 0.5])
zero_slots(); time.sleep(a.settle)
pairs = []
pix = []
for i, c in enumerate(C):
    spot(c, False); time.sleep(a.settle); off = grab()
    spot(c, True); time.sleep(a.settle); on = grab()
    dlt = on - off
    pk = float(np.percentile(dlt, 99.99))
    if pk < a.thresh:
        print('spot %2d: nothing seen (peak %.0f)' % (i, pk), flush=True); continue
    import cv2
    core = (dlt > max(0.5 * pk, a.thresh)).astype(np.uint8)          # the bright core, not the spill
    n_, lab, st, cen = cv2.connectedComponentsWithStats(core)
    if n_ < 2:
        continue
    yx = np.unravel_index(int(np.argmax(np.where(core > 0, dlt, -1))), dlt.shape)
    b = lab[yx]                                                       # the blob holding the peak
    ys, xs = np.nonzero(lab == b); wv = dlt[ys, xs]
    u, v = float((xs * wv).sum() / wv.sum()), float((ys * wv).sum() / wv.sum())
    # depth pixels whose colour position falls within r of the blob centre: nearest surface
    cm = CMAP.copy(); pts = PTS.copy()
    ok = (cm >= 0) & (pts[..., 3] > 0.5)
    cu = (cm[ok] % ts.CW).astype(float); cv_ = (cm[ok] // ts.CW).astype(float)
    r_px = max(8.0, 0.6 * np.sqrt(len(ys)))
    near = (cu - u) ** 2 + (cv_ - v) ** 2 < r_px ** 2
    pix.append((c, u, v, len(ys)))
    if near.sum() < 2:
        print('spot %2d: blob %4d px at (%4.0f, %4.0f), peak %3.0f, no depth there' % (i, len(ys), u, v, pk), flush=True); continue
    X = pts[ok][near, :3]
    X = X[X[:, 2] < X[:, 2].min() + 0.05]
    x = np.median(X, 0)
    pairs.append((c, x, len(ys)))
    print('spot %2d: blob %4d px at (%4.0f, %4.0f), peak %3.0f, %3d depth px -> (%.3f, %.3f, %.3f) m' % (i, len(ys), u, v, pk, len(X), *x), flush=True)
spot(C[0], False); send('/gain', [1.2]); send('/idle', [0.02, 0.03, 0.08])
if a.pnp:
    import cv2, os
    cam = json.load(open(a.pnp))['cameras'][a.cam]
    Rc, tc, f = np.array(cam['R']), np.array(cam['t']), float(cam.get('f', 1060.0))
    Pm = np.array([p[0] for p in pix], float)
    uv = np.array([[ts.CW - 1 - p[1], p[2]] for p in pix], float)      # un-mirror (pnp_joint's convention)
    K = np.array([[f, 0, 959.5], [0, f, 539.5], [0, 0, 1]])
    ok, rv, tv, inl = cv2.solvePnPRansac(Pm, uv, K, None, reprojectionError=6.0, iterationsCount=2000, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        sys.exit('PnP failed')
    ii = inl.ravel()
    ok, rv, tv = cv2.solvePnP(Pm[ii], uv[ii], K, None, rv, tv, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    Rp = cv2.Rodrigues(rv)[0]; tp = tv.ravel()
    pr, _ = cv2.projectPoints(Pm, rv, tv, K, None); e = np.linalg.norm(pr.reshape(-1, 2) - uv, axis=1)
    cW = Rc.T @ (Rp @ Pm.mean(0) + tp - tc)
    print('PnP: %d of %d spots, reprojection median %.1f px, max %.1f px; fixture %.2f m from the camera, centre in W (%.2f, %.2f, %.2f)'
          % (len(ii), len(Pm), np.median(e[ii]), e[ii].max(), np.linalg.norm(Rp @ Pm.mean(0) + tp), *cW))
    k_ = json.load(open(a.world % a.frame)); RA, tA, sA = np.array(k_['R']), np.array(k_['t']), float(k_.get('s', 1.0))
    # map -> colour cam (Rp, tp) -> W (Rc^T (x - tc)) -> depth frame A (RA^T (x - tA) / sA)
    R = RA.T @ Rc.T @ Rp
    t = RA.T @ (Rc.T @ (tp - tc) - tA) / sA
    sc = 1.0 / sA
    out = dict(R=R.tolist(), t=(t * sc).tolist(), s=sc, rms_px=float(np.median(e[ii])), inliers=int(len(ii)), leds=len(P),
               when=time.strftime('%Y-%m-%d %H:%M:%S'), unix=time.time(),
               map=a.map if a.map.startswith('/') else '/var/lib/ci-sensing/calib/' + a.map, host=a.host,
               source='spot_register --pnp: %d glow spots seen by camera %s, carried to depth frame %s via W' % (len(Pm), a.cam, a.frame),
               spots=[dict(map=p[0].tolist(), uv=[p[1], p[2]], err_px=float(ee)) for p, ee in zip(pix, e)])
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open('%s/%s.json' % (a.out, a.fixture), 'w'), indent=1)
    print('->', '%s/%s.json (camera %s depth frame)' % (a.out, a.fixture, a.frame))
    sys.exit(0)
if len(pairs) < 4:
    sys.exit('only %d spots seen: not enough to register' % len(pairs))

Pm = np.array([p[0] for p in pairs]); X = np.array([p[1] for p in pairs])


def umeyama(A, B, w):
    W = w / w.sum(); ma, mb = W @ A, W @ B; Ac, Bc = A - ma, B - mb
    U, S, Vt = np.linalg.svd((Bc * W[:, None]).T @ Ac)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); R = U @ D @ Vt
    sc = float((S * np.diag(D)).sum() / (W @ (Ac ** 2).sum(1)))
    return sc, R, mb - sc * R @ ma


w = np.ones(len(Pm))
for _ in range(20):
    sc, R, t = umeyama(Pm, X, w)
    r = np.linalg.norm((sc * (R @ Pm.T)).T + t - X, axis=1)
    cth = max(np.median(r) * 2.0, 0.02); w = 1.0 / np.maximum(r / cth, 1.0) ** 2
inl = r < max(np.median(r) * 2.5, 0.03)
sc, R, t = umeyama(Pm[inl], X[inl], np.ones(inl.sum()))
r = np.linalg.norm((sc * (R @ Pm.T)).T + t - X, axis=1)
print('fit: %d of %d spots, scale %.3f, rms %.1f mm (inliers), median %.1f mm' % (inl.sum(), len(Pm), sc, np.sqrt((r[inl] ** 2).mean()) * 1000, np.median(r) * 1000))
# hand_demo's convention: depth model (0.8 <= s <= 1.25) q = R p + t/s; map model q = s R p + t
depth_model = 0.8 <= sc <= 1.25
out = dict(R=R.tolist(), t=(t * sc).tolist() if depth_model else t.tolist(), s=sc, rms=float(np.sqrt((r[inl] ** 2).mean())),
           inliers=int(inl.sum()), leds=len(P), scale=sc, when=time.strftime('%Y-%m-%d %H:%M:%S'), unix=time.time(),
           map=a.map if a.map.startswith('/') else '/var/lib/ci-sensing/calib/' + a.map, host=a.host,
           source='spot_register: %d glow spots lifted through depth' % len(Pm),
           spots=[dict(map=p.tolist(), cam=x.tolist(), residual_mm=float(rr * 1000)) for p, x, rr in zip(Pm, X, r)])
import os
os.makedirs(a.out, exist_ok=True)
json.dump(out, open('%s/%s.json' % (a.out, a.fixture), 'w'), indent=1)
print('->', '%s/%s.json' % (a.out, a.fixture))
