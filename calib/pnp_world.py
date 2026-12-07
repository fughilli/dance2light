#!/usr/bin/env python3
"""Kinect colour camera -> lighthouse world (W) from LED pixels alone (no depth).

Each survey (survey_runner.py: <fixture>.json + <fixture>_survey.npz) holds the Gray-code
colour images and the lamp's world pose T_WF while it was still. Every decoded LED gives
a pixel u (colour camera) and a world point x_W = T_WF . p_F (LED map). All placements
are fitted together: the camera's pose in W, and optionally its focal length and centre,
by minimising reprojection error (Gauss-Newton, Huber weights). Depth isn't used, so a
lamp beyond the Kinect's ToF range (~4.5 m) still counts, and the same fit works for any
camera that sees the lamp (a second Kinect's colour camera: run it on that camera's surveys).

    pnp_world.py --map pixielamp2_map.csv out/w1/W1_p3.json out/w1/W1_p5.json ... [--fit-intrinsics] [--out cam_A_world.json]

Validation: leave-one-placement-out, each placement's LEDs predicted from a fit to the
others (pixels, and mm at the LED's distance).
"""
import argparse, json, math, sys
import numpy as np
import td_splanc as ts

CW, CH = ts.CW, ts.CH


def load_map(path):
    a = np.genfromtxt(path, delimiter=',', skip_header=1)
    a = a[np.argsort(a[:, 0])]
    return a[:, 1:4]


def wmedian(x, w):
    o = np.argsort(x); c = np.cumsum(w[o])
    return x[o][np.searchsorted(c, c[-1] / 2)]


def decode_pixels(z, nled, thresh=20.0, tau=0.35, margin=0.04, minpix=8, power=4, blob_px=12.0):
    """LED centres in the colour image from the survey's colour crops (decode_colour's
    method without the depth lookup)."""
    bits = max(1, int(math.ceil(math.log2(max(nled, 2)))))
    imgs = {k[4:]: z[k].astype(np.float64) for k in z.files if k.startswith('col_') and k not in ('col_crop', 'col_cmap')}
    y0, y1, x0, x1 = (int(v) for v in z['col_crop'])
    c = imgs['on'] - imgs['off']
    ys, xs = np.nonzero(c > thresh)
    if len(ys) == 0:
        return np.zeros(0, int), np.zeros((0, 2))
    D = np.stack([(imgs['b%d' % k] - imgs['b%d~' % k])[ys, xs] for k in range(bits)])
    first, best, second = ts.best_two(D, nled, bits)
    good = (best > tau) & (best - second > margin)
    ids, px = [], []
    for i in np.unique(first[good]):
        m = good & (first == i)
        if m.sum() < minpix:
            continue
        mx, my = xs[m].astype(float), ys[m].astype(float)
        w = c[ys[m], xs[m]] * best[m] ** power
        keep = np.hypot(mx - wmedian(mx, w), my - wmedian(my, w)) < blob_px
        if keep.sum() < minpix:
            continue
        ww = w[keep]
        ids.append(int(i)); px.append(((mx[keep] * ww).sum() / ww.sum() + x0, (my[keep] * ww).sum() / ww.sum() + y0))
    return np.array(ids), np.array(px)


def rotvec(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def project(XW, R, t, f, cx, cy, mirror):
    Xc = XW @ R.T + t
    u = f * Xc[:, 0] / Xc[:, 2] + cx
    v = f * Xc[:, 1] / Xc[:, 2] + cy
    if mirror:
        u = CW - 1 - u
    return np.stack([u, v], 1), Xc[:, 2]


def world_points(PF, TW, D=None):
    """x_W = T_WF . (D . p_F): D a rigid correction of the mount in the LED-map frame."""
    q = PF if D is None else PF @ D[0].T + D[1]
    return np.einsum('nij,nj->ni', TW[:, :3, :3], q) + TW[:, :3, 3]


def fit(PF, TW, UV, R0, t0, f0=1060.0, cx0=959.5, cy0=539.5, intr=False, mount=False, mirror=False, iters=40, D0=None):
    """Camera pose (x_cam = R x_W + t), optionally (f, cx, cy) and a mount correction D.
    Priors: f sigma 40 px, centre 15 px (Kinect v2 colour f ~1050-1080); mount 3 cm / 5 deg
    (the stylus fit was ~9 mm rms)."""
    n = 15
    x = np.zeros(n)
    if D0 is not None:
        x[9:12], x[12:15] = D0
    act = np.r_[np.ones(6), np.full(3, intr), np.full(6, mount)].astype(bool)
    def unpack(x):
        R = rotvec(x[:3]) @ R0
        t = t0 + x[3:6]
        f, cx, cy = f0 + x[6], cx0 + x[7], cy0 + x[8]
        return R, t, f, cx, cy, (rotvec(x[9:12]), x[12:15])
    def res(x):
        R, t, f, cx, cy, D = unpack(x)
        p, _ = project(world_points(PF, TW, D), R, t, f, cx, cy, mirror)
        return p - UV
    w = np.ones(len(PF))
    for _ in range(iters):
        r0 = res(x)
        e = np.linalg.norm(r0, axis=1)
        sig = 1.4826 * np.median(e) + 1e-3
        w = np.where(e <= 2.5 * sig, 1.0, 2.5 * sig / np.maximum(e, 1e-9)); w[e > 10 * sig] = 0
        J = np.zeros((r0.size, n))
        for j in np.flatnonzero(act):
            dx = np.zeros(n); dx[j] = 1e-3 if 6 <= j < 9 else 1e-6
            J[:, j] = ((res(x + dx) - r0) / dx[j]).ravel()
        sw = np.repeat(np.sqrt(w), 2)
        rows, rhs = [J * sw[:, None]], [-(r0.ravel() * sw)]
        # priors (in px of error each): intrinsics; mount 5 deg / 3 cm; inactive params pinned
        pri = np.zeros(n)
        pri[6], pri[7:9] = 1 / 40.0, 1 / 15.0
        pri[9:12], pri[12:15] = 1 / np.radians(1), 1 / 0.005    # 1 px per deg / per 5 mm: holds a real (few cm) correction, not a runaway
        pri[~act] = 1e6
        pri[:6] = 0
        Pr = np.diag(pri)
        rows.append(Pr); rhs.append(-(Pr @ x))
        rows.append(np.eye(n) * 1e-4); rhs.append(np.zeros(n))
        step = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
        x = x + step
        if np.linalg.norm(step) < 1e-10:
            break
    R, t, f, cx, cy, D = unpack(x)
    p, zc = project(world_points(PF, TW, D), R, t, f, cx, cy, mirror)
    e = np.linalg.norm(p - UV, axis=1)
    return R, t, f, cx, cy, D, e, w, zc


def init_pose(placements):
    """From the depth-based per-survey fit (x_W = s R x_K + t): camera <- world."""
    for p in placements:
        k = p.get('T_WK')
        if k:
            R = np.array(k['R']); t = np.array(k['t'])
            return R.T, -R.T @ t
    sys.exit('no depth-based fit to start from')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('surveys', nargs='+', help='<fixture>.json (its _survey.npz alongside)')
    ap.add_argument('--map', required=True)
    ap.add_argument('--fit-intrinsics', action='store_true')
    ap.add_argument('--fit-mount', action='store_true', help='also fit a correction to the tracker->LED-map mount (T_TF)')
    ap.add_argument('--mount', default='', help='the current mount JSON (splanc-tracker-mount); with --fit-mount, the corrected one is written next to --out')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    P = load_map(a.map)
    placements = []
    for f in a.surveys:
        d = json.load(open(f))
        lh = d.get('lighthouse')
        if not lh or 'T_WF' not in lh:
            print('skip %s: no lamp pose' % f); continue
        z = np.load(f.replace('.json', '_survey.npz'))
        ids, uv = decode_pixels(z, len(P))
        T = np.array(lh['T_WF'])
        XW = P[ids] @ T[:3, :3].T + T[:3, 3]
        placements.append(dict(name=f.split('/')[-1], XW=XW, UV=uv, PF=P[ids], T=T, T_WK=lh.get('T_WK'),
                               spread=(lh['spread95_mm'], lh['spread95_deg'])))
        print('%-28s %3d LEDs in colour, lamp still to %.1f mm / %.2f deg' % (placements[-1]['name'], len(ids), *placements[-1]['spread']))
    XW = np.concatenate([p['XW'] for p in placements]); UV = np.concatenate([p['UV'] for p in placements])
    PF = np.concatenate([p['PF'] for p in placements])
    TW = np.concatenate([np.repeat(p['T'][None], len(p['PF']), 0) for p in placements])
    def stack(ps):
        return (np.concatenate([q['PF'] for q in ps]), np.concatenate([np.repeat(q['T'][None], len(q['PF']), 0) for q in ps]),
                np.concatenate([q['UV'] for q in ps]))
    import cv2
    Kc = np.array([[1060.0, 0, 959.5], [0, 1060.0, 539.5], [0, 0, 1]])
    best = None
    for mirror in (False, True):
        uv = UV.copy()
        if mirror:
            uv[:, 0] = CW - 1 - uv[:, 0]
        ok, rv, tv, inl = cv2.solvePnPRansac(XW.astype(np.float64), uv.astype(np.float64), Kc, None,
                                             reprojectionError=12.0, iterationsCount=2000, flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            print('  %s image: PnP found nothing' % ('mirrored' if mirror else 'plain')); continue
        R0 = cv2.Rodrigues(rv)[0]; t0 = tv.ravel()
        print('  %s image: RANSAC PnP %d/%d inliers' % ('mirrored' if mirror else 'plain', len(inl), len(XW)))
        r = fit(PF, TW, UV, R0, t0, intr=a.fit_intrinsics, mirror=mirror)
        if a.fit_mount:
            r = fit(PF, TW, UV, r[0], r[1], r[2], r[3], r[4], intr=a.fit_intrinsics, mount=True, mirror=mirror)
        rms = np.sqrt((r[6][r[7] > 0] ** 2).mean())
        print('  %s image: reprojection rms %.2f px' % ('mirrored' if mirror else 'plain', rms))
        if best is None or rms < best[0]:
            best = (rms, mirror, r)
    rms, mirror, (R, t, f, cx, cy, D, e, w, zc) = best
    print('\njoint fit, %d placements, %d LEDs: rms %.2f px, median %.2f px (~%.1f mm at %.1f m), %d outliers; f %.1f, centre (%.1f, %.1f)%s'
          % (len(placements), len(XW), rms, np.median(e), 1000 * np.median(e * zc / f), np.median(zc), int((w == 0).sum()),
             f, cx, cy, ', mirrored' if mirror else ''))
    if len(placements) >= 3:
        print('leave-one-placement-out:')
        for i, p in enumerate(placements):
            rest = [q for j, q in enumerate(placements) if j != i]
            Ro, to, fo, cxo, cyo, Do, _, _, _ = fit(*stack(rest), R, t, f, cx, cy, intr=a.fit_intrinsics, mount=a.fit_mount, mirror=mirror)
            pp, zz = project(world_points(p['PF'], np.repeat(p['T'][None], len(p['PF']), 0), Do), Ro, to, fo, cxo, cyo, mirror)
            ee = np.linalg.norm(pp - p['UV'], axis=1)
            print('  %-28s median %.2f px (%.1f mm at %.1f m), p90 %.2f px' % (p['name'], np.median(ee), 1000 * np.median(ee * zz / fo), np.median(zz), np.percentile(ee, 90)))
    if a.fit_mount:
        ang = np.degrees(np.arccos(np.clip((np.trace(D[0]) - 1) / 2, -1, 1)))
        print('mount correction: %.1f mm, %.2f deg (in the LED-map frame)' % (1000 * np.linalg.norm(D[1]), ang))
        if a.mount:
            m = json.load(open(a.mount))
            Dm = np.eye(4); Dm[:3, :3] = D[0]; Dm[:3, 3] = D[1]
            T_TF = np.array(m['T_TF']) @ Dm
            m['previous_T_TF'] = m['T_TF']; m['T_TF'] = T_TF.tolist()
            sc = np.cbrt(np.linalg.det(T_TF[:3, :3])); m['R_TF'] = (T_TF[:3, :3] / sc).tolist(); m['t_TF'] = T_TF[:3, 3].tolist()
            m.pop('q_TF_wxyz', None)
            m['method'] = 'kinect-pnp (corrected from %s)' % m.get('method', '?')
            m['kinect_refinement'] = dict(placements=[p['name'] for p in placements], rms_px=float(rms),
                                          correction_mm=float(1000 * np.linalg.norm(D[1])), correction_deg=float(ang))
            out = (a.out or 'cam.json').replace('.json', '') + '_mount.json'
            json.dump(m, open(out, 'w'), indent=1)
            print('corrected mount ->', out, '; /lh/mount (16 floats, column-major):', ' '.join('%.6f' % v for v in T_TF.T.ravel()))
    C = -R.T @ t
    print('colour camera in W: position (%.3f, %.3f, %.3f) m, looking along (%.2f, %.2f, %.2f)' % (*C, *R[2]))
    if a.out:
        json.dump(dict(frames='x_cam = R x_W + t (colour camera, px = f x/z + c%s; W: lighthouse world, +Z up, m)' % (', u mirrored' if mirror else ''),
                       R=R.tolist(), t=t.tolist(), f=f, cx=cx, cy=cy, mirror=mirror, position=C.tolist(),
                       rms_px=float(rms), placements=[p['name'] for p in placements]), open(a.out, 'w'), indent=1)
        print('->', a.out)


if __name__ == '__main__':
    main()
