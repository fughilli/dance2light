#!/usr/bin/env python3
"""Where in the room do Kinect A's and Kinect B's skeletons disagree, and what model explains it?

    reg_map.py REC [--h H_BA.json] [--also REC2 ...]

Pairs each of A's skeletons with B's nearest in time (moved into A's frame by H), then:
  1. the gap (median body-joint distance, no ankles/feet) binned by angle off each camera's axis
     and by distance from each camera;
  2. the mean gap VECTOR per bin (a bias that grows towards the edges = a model error);
  3. fits, scored on held-out frames: rigid (Kabsch), similarity (+ scale), and rigid + a radial
     correction per camera (z' = z * (1 + k1 r^2 + k2 r^4), r = angle off axis: lens / depth
     distortion), and reports which removes the edge error.
"""
import argparse, json, os, struct, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay import read_pcap  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

J15 = np.arange(15)


def frames(rec):
    fr = {'A': [], 'B': []}
    for t, s, sp, d, dp, p in read_pcap(os.path.join(rec, 'lo.pcap')):
        if dp != 9100:
            continue
        try:
            e = p.index(b'\0'); addr = p[:e].decode(); o = (e + 4) & ~3
            e2 = p.index(b'\0', o); n = e2 - o - 2; o2 = (e2 + 4) & ~3
            v = np.array(struct.unpack_from('>%df' % n, p, o2))
        except (ValueError, struct.error):
            continue
        parts = addr.split('/')
        if len(parts) == 4 and v[0] > 0.5 and len(v) >= 261:
            fr[parts[2]].append((t, v[1:261].reshape(65, 4)[:17]))
    return fr


def valid(J, c=0.5):
    return (J[:, 3] > c) & (J[:, 2] > 0.3) & np.isfinite(J[:, :3]).all(1)


def tf(H, X):
    return X @ H[:3, :3].T + H[:3, 3]


def pairs_of(fr, H):
    tb = np.array([t for t, _ in fr['B']]); out = []
    for t, Ja in fr['A']:
        i = np.searchsorted(tb, t); best = None
        for k in range(max(0, i - 6), min(len(tb), i + 6)):
            if abs(tb[k] - t) > 0.02:
                continue
            Jb = fr['B'][k][1]
            m = valid(Ja) & valid(Jb); m[15:] = False
            if m.sum() < 6:
                continue
            g = np.median(np.linalg.norm(Ja[m, :3] - tf(H, Jb[m, :3]), axis=1))
            if best is None or g < best[0]:
                best = (g, Jb)
        if best and best[0] < 2.0:
            out.append((Ja, best[1]))
    return out


def radial(X, k):
    """scale each point along its camera ray: (1 + k1 r^2 + k2 r^4), r = tan(angle off +z)."""
    r2 = (X[:, 0] ** 2 + X[:, 1] ** 2) / np.maximum(X[:, 2] ** 2, 1e-6)
    return X * (1 + k[0] * r2 + k[1] * r2 ** 2)[:, None]


def stack(pairs):
    P, Q, F = [], [], []
    for f, (Ja, Jb) in enumerate(pairs):
        m = valid(Ja, 0.6) & valid(Jb, 0.6); m[15:] = False
        P.append(Jb[m, :3]); Q.append(Ja[m, :3]); F.append(np.full(m.sum(), f))
    return np.concatenate(P), np.concatenate(Q), np.concatenate(F)


def rot(v):
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def model(params, kind, H0):
    R = rot(params[:3]) @ H0[:3, :3]; t = H0[:3, 3] + params[3:6]
    s = np.exp(params[6]) if kind in ('sim', 'radial+sim') else 1.0
    ka = params[7:9] if kind.startswith('radial') else (0, 0)
    kb = params[9:11] if kind.startswith('radial') else (0, 0)
    return R, t, s, ka, kb


def apply(params, kind, H0, P, Q):
    R, t, s, ka, kb = model(params, kind, H0)
    Pb = radial(P, kb); Qa = radial(Q, ka)
    return s * Pb @ R.T + t, Qa


def fit(kind, H0, P, Q):
    x0 = np.zeros(11)
    f = lambda x: (lambda a, b: (a - b).ravel())(*apply(x, kind, H0, P, Q))
    r = least_squares(f, x0, loss='huber', f_scale=0.05, max_nfev=200)
    return r.x


def per_frame_gap(params, kind, H0, pairs):
    g = []
    for Ja, Jb in pairs:
        m = valid(Ja) & valid(Jb); m[15:] = False
        if m.sum() < 4:
            g.append(np.nan); continue
        a, b = apply(params, kind, H0, Jb[m, :3], Ja[m, :3])
        g.append(np.median(np.linalg.norm(a - b, axis=1)))
    return np.array(g)


def where(J):
    m = valid(J); m[15:] = False
    c = np.median(J[m, :3], axis=0)
    ang = np.degrees(np.arctan2(np.hypot(c[0], c[1]), c[2])); hang = np.degrees(np.arctan2(c[0], c[2]))
    return c, ang, hang, np.linalg.norm(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec', nargs='+')
    ap.add_argument('--h', default='/var/lib/ci-sensing/demo/H_BA_fixed.json')
    a = ap.parse_args()
    H0 = np.array(json.load(open(a.h))['H'], float).reshape(4, 4)
    pairs = []
    for r in a.rec:
        fr = frames(r)
        p = pairs_of(fr, H0)
        print('%s: A %d, B %d skeletons, %d paired' % (os.path.basename(r), len(fr['A']), len(fr['B']), len(p)))
        pairs += p
    if not pairs:
        return
    # 1. gap and its vector by where the person is in each camera's view
    gaps = []; info = []
    for Ja, Jb in pairs:
        m = valid(Ja) & valid(Jb); m[15:] = False
        d = Ja[m, :3] - tf(H0, Jb[m, :3])
        gaps.append(np.median(np.linalg.norm(d, axis=1)));
        ca, anga, hanga, da = where(Ja); cb, angb, hangb, db = where(Jb)
        info.append((anga, hanga, da, angb, hangb, db, np.median(d, axis=0)))
    g = np.array(gaps) * 100
    I = np.array([x[:6] for x in info]); V = np.array([x[6] for x in info]) * 100
    print('\ngap with the current fixed transform: median %.1f cm, p90 %.1f, max %.1f' % (np.median(g), np.percentile(g, 90), g.max()))
    for name, col, edges in (('A horizontal angle (deg, + = right of A)', 1, [-40, -25, -15, -5, 5, 15, 25, 40]),
                             ('A distance (m)', 2, [1.5, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.5]),
                             ('B horizontal angle (deg)', 4, [-40, -25, -15, -5, 5, 15, 25, 40]),
                             ('B distance (m)', 5, [1.5, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.5])):
        print('\n  by %s:' % name)
        for lo, hi in zip(edges, edges[1:]):
            m = (I[:, col] >= lo) & (I[:, col] < hi)
            if m.sum() < 15:
                continue
            v = np.median(V[m], axis=0)
            print('    %6.1f .. %5.1f: n %5d  gap median %5.1f cm  p90 %5.1f  bias (A frame) x %+5.1f y %+5.1f z %+5.1f' % (
                lo, hi, m.sum(), np.median(g[m]), np.percentile(g[m], 90), v[0], v[1], v[2]))
    # 2. models, fitted on even frames, scored on odd
    P, Q, F = stack(pairs)
    tr = F % 2 == 0
    print('\nmodels (fit on half the frames, scored on the other half):')
    edge = (np.abs(I[:, 1]) > 20) | (np.abs(I[:, 4]) > 20)
    odd = np.arange(len(pairs)) % 2 == 1
    for kind in ('rigid', 'sim', 'radial', 'radial+sim'):
        x = fit(kind, H0, P[tr], Q[tr])
        gg = per_frame_gap(x, kind, H0, pairs) * 100
        R, t, s, ka, kb = model(x, kind, H0)
        print('  %-11s held-out gap median %5.1f p90 %5.1f | edges (>20 deg) median %5.1f p90 %5.1f | centre %5.1f   scale %.4f  kA %s kB %s  dR %.2f deg dt %.1f cm' % (
            kind, np.nanmedian(gg[odd]), np.nanpercentile(gg[odd], 90), np.nanmedian(gg[odd & edge]) if (odd & edge).any() else np.nan,
            np.nanpercentile(gg[odd & edge], 90) if (odd & edge).any() else np.nan, np.nanmedian(gg[odd & ~edge]), s,
            np.round(ka, 4).tolist(), np.round(kb, 4).tolist(), np.degrees(np.linalg.norm(x[:3])), 100 * np.linalg.norm(x[3:6])))
        json.dump(dict(kind=kind, x=x.tolist(), H0=H0.tolist()), open('/tmp/regmodel_%s.json' % kind.replace('+', '_'), 'w'))


if __name__ == '__main__':
    main()
