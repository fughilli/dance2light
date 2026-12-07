#!/usr/bin/env python3
"""Joint Kinect -> Vive world (W) registration from several lamp placements.

Each survey_runner.py output (<fixture>.json) holds, for one placement of a tracked
lamp: the matched LEDs (led index, Kinect camera position, inlier flag) and the lamp's
world pose T_WF averaged over the survey (`lighthouse.T_WF`, a similarity, from the
lamp's /lh/fixture_pose). Each inlier LED gives a pair (x_K, x_W = T_WF . p_F).

All pairs from all placements are fitted together, x_W = s R x_K + t, by weighted
Umeyama with iterative outlier rejection (Huber-like reweighting on residuals). The
scale s is reported: Kinect v2 time of flight reads translucent plastic a few % long,
so s < 1 is expected; --rigid fixes s = 1.

Validation: leave-one-placement-out. Each placement is predicted from a fit to the
others; its LED residuals say how well the registration generalises across the room.

    solve_kinect_world.py --map pixielamp.csv out/PixieLamp2_s*.json [--out kinect_A_world.json]

The design doc's acceptance target is ~3 cm between cameras; the Vive side is ~2.4 mm
tracker sigma plus a few mm of mount fit; LED spacing is ~20 mm.
"""
import argparse, json, sys
import numpy as np


def load_map(path):
    a = np.genfromtxt(path, delimiter=',', skip_header=1)
    a = a[np.argsort(a[:, 0])]
    return a[:, 1:4]


def umeyama(X, Y, w=None, scale=True):
    """Weighted least-squares Y ~ s R X + t (R proper)."""
    w = np.ones(len(X)) if w is None else w
    W = w / w.sum()
    mx, my = W @ X, W @ Y
    Xc, Yc = X - mx, Y - my
    C = (Yc * W[:, None]).T @ Xc
    U, S, Vt = np.linalg.svd(C)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float((S * np.diag(D)).sum() / (W @ (Xc ** 2).sum(1))) if scale else 1.0
    return s, R, my - s * R @ mx


def robust_fit(X, Y, scale=True, iters=10, k=2.5):
    w = np.ones(len(X))
    for _ in range(iters):
        s, R, t = umeyama(X, Y, w, scale)
        r = np.linalg.norm(s * X @ R.T + t - Y, axis=1)
        sig = 1.4826 * np.median(r) + 1e-6
        w = np.where(r <= k * sig, 1.0, k * sig / r)          # Huber weights
        w[r > 4 * k * sig] = 0.0                              # hard outliers out
    return s, R, t, r, w


def rotvec(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def fit_with_mount(placements, P, s0, R0, t0, iters=30, scale=True):
    """Joint fit of x_W = s R x_K + t AND a rigid correction D of the lamp's mount:
    x_W = T_WF_i . D . p_F. 13 unknowns, Gauss-Newton (numeric Jacobian), Huber weights.
    Needs placements at different lamp orientations to separate D from T_WK."""
    Xk = np.concatenate([p['K'] for p in placements])
    PF = np.concatenate([p['PF'] for p in placements])
    TW = np.concatenate([np.repeat(p['T'][None], len(p['K']), 0) for p in placements])
    x = np.zeros(13); x[0] = np.log(s0)
    def unpack(x):
        return np.exp(x[0]) if scale else 1.0, R0 @ rotvec(x[1:4]), t0 + x[4:7], rotvec(x[7:10]), x[10:13]
    def res(x):
        s, R, t, Dr, Dt = unpack(x)
        pf = PF @ Dr.T + Dt
        yw = np.einsum('nij,nj->ni', TW[:, :3, :3], pf) + TW[:, :3, 3]
        return (s * Xk @ R.T + t - yw)
    w = np.ones(len(Xk))
    for it in range(iters):
        r0 = res(x)
        n = np.linalg.norm(r0, axis=1)
        sig = 1.4826 * np.median(n) + 1e-6
        w = np.where(n <= 2.5 * sig, 1.0, 2.5 * sig / np.maximum(n, 1e-9)); w[n > 10 * sig] = 0
        J = np.zeros((r0.size, 13))
        for j in range(13):
            if j == 0 and not scale:
                continue
            dx = np.zeros(13); dx[j] = 1e-6
            J[:, j] = ((res(x + dx) - r0) / 1e-6).ravel()
        sw = np.repeat(np.sqrt(w), 3)
        # prior: the mount was fitted to a few mm / degrees (sigma 2 cm, 3 deg), against
        # ~8 mm per LED; it keeps the mount from trading off with T_WK when the placements
        # don't pin it, plus Levenberg damping
        noise = 0.008
        Pr = np.zeros((6, 13)); Pr[:3, 7:10] = np.eye(3) * noise / np.radians(3); Pr[3:, 10:13] = np.eye(3) * noise / 0.02
        A = np.vstack([J * sw[:, None], Pr, np.eye(13) * 1e-3])
        b = np.concatenate([-(r0.ravel() * sw), -(Pr @ x), np.zeros(13)])
        step = np.linalg.lstsq(A, b, rcond=None)[0]
        x = x + step
        if np.linalg.norm(step) < 1e-9:
            break
    s, R, t, Dr, Dt = unpack(x)
    n = np.linalg.norm(res(x), axis=1)
    return s, R, t, Dr, Dt, n, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('surveys', nargs='+')
    ap.add_argument('--map', required=True)
    ap.add_argument('--rigid', action='store_true', help='fix scale = 1')
    ap.add_argument('--out', default='')
    ap.add_argument('--fit-mount', action='store_true', help='also fit a rigid correction to the lamp mount (T_TF)')
    a = ap.parse_args()
    P = load_map(a.map)
    placements = []
    for f in a.surveys:
        d = json.load(open(f))
        lh = d.get('lighthouse')
        if not lh:
            print('skip %s: no lighthouse pose' % f); continue
        T = np.array(lh['T_WF'])
        m = [x for x in d['matches'] if x['inlier']]
        led = np.array([x['led'] for x in m]); K = np.array([x['cam'] for x in m])
        Wp = P[led] @ T[:3, :3].T + T[:3, 3]
        placements.append(dict(name=f, K=K, W=Wp, PF=P[led], T=T, spread=(lh['spread95_mm'], lh['spread95_deg'])))
        print('%-40s %3d LEDs, lamp still to %.1f mm / %.2f deg (95%%)' % (f, len(K), *placements[-1]['spread']))
    if len(placements) < 1:
        sys.exit('no usable surveys')
    X = np.concatenate([p['K'] for p in placements]); Y = np.concatenate([p['W'] for p in placements])
    s, R, t, r, w = robust_fit(X, Y, scale=not a.rigid)
    print('\njoint fit over %d placements, %d LEDs: scale %.4f, rms %.1f mm, median %.1f mm, %d outliers'
          % (len(placements), len(X), s, 1000 * np.sqrt((r[w > 0] ** 2).mean()), 1000 * np.median(r), int((w == 0).sum())))
    if len(placements) >= 2:
        print('leave-one-placement-out (predict each placement from the others):')
        for i, p in enumerate(placements):
            Xo = np.concatenate([q['K'] for j, q in enumerate(placements) if j != i])
            Yo = np.concatenate([q['W'] for j, q in enumerate(placements) if j != i])
            so, Ro, to, _, _ = robust_fit(Xo, Yo, scale=not a.rigid)
            e = np.linalg.norm(so * p['K'] @ Ro.T + to - p['W'], axis=1)
            print('  %-40s median %.1f mm, p90 %.1f mm' % (p['name'], 1000 * np.median(e), 1000 * np.percentile(e, 90)))
    else:
        print('one placement only: rotation is weakly constrained; add 3+ placements in different spots/orientations')
    if a.fit_mount:
        s, R, t, Dr, Dt, r, w = fit_with_mount(placements, P, s, R, t, scale=not a.rigid)
        ang = np.degrees(np.arccos(np.clip((np.trace(Dr) - 1) / 2, -1, 1)))
        print('with a mount correction: scale %.4f, rms %.1f mm, median %.1f mm; mount off by %.1f mm, %.2f deg'
              % (s, 1000 * np.sqrt((r[w > 0] ** 2).mean()), 1000 * np.median(r), 1000 * np.linalg.norm(Dt), ang))
        if len(placements) >= 3:
            print('leave-one-placement-out with the mount fitted:')
            for i, p in enumerate(placements):
                rest = [q for j, q in enumerate(placements) if j != i]
                Xo = np.concatenate([q['K'] for q in rest]); Yo = np.concatenate([q['W'] for q in rest])
                s0, R0, t0, _, _ = robust_fit(Xo, Yo, scale=not a.rigid)
                so, Ro, to, Dro, Dto, _, _ = fit_with_mount(rest, P, s0, R0, t0, scale=not a.rigid)
                yw = (p['PF'] @ Dro.T + Dto) @ p['T'][:3, :3].T + p['T'][:3, 3]
                e = np.linalg.norm(so * p['K'] @ Ro.T + to - yw, axis=1)
                print('  %-40s median %.1f mm, p90 %.1f mm' % (p['name'], 1000 * np.median(e), 1000 * np.percentile(e, 90)))
    cam_W = t                                                  # Kinect origin in W
    print('Kinect A in W: position (%.3f, %.3f, %.3f) m; looking along (%.2f, %.2f, %.2f)'
          % (*cam_W, *(R @ np.array([0, 0, 1.0]))))
    if a.out:
        json.dump(dict(frames='x_W = s R x_K + t (W: lighthouse world, +Z up, m; K: Kinect camera, +Y up, m)',
                       s=s, R=R.tolist(), t=t.tolist(), placements=[p['name'] for p in placements],
                       leds=int(len(X)), rms_mm=float(1000 * np.sqrt((r[w > 0] ** 2).mean()))),
                  open(a.out, 'w'), indent=1)
        print('->', a.out)


if __name__ == '__main__':
    main()
