#!/usr/bin/env python3
"""Fit the Kinect B -> Kinect A depth-frame transform from a recording (record.py), robustly,
from every frame where both cameras saw the same person, and save it for multiview.py.

    fit_hba.py REC [--init /run/demo/status.json] [--out /var/lib/ci-sensing/demo/H_BA_fixed.json]

Pairs: each of A's pose datagrams (udp 9100 in lo.pcap) with B's nearest one in time (< 20 ms)
whose skeleton, moved by the initial transform, is the closest (median body-joint distance < 1 m).
Fit: Kabsch on the body joints both saw confidently (ankles excluded: poor keypoints), with
Huber-like reweighting, then the pairing is redone with the new transform and the fit repeated.
Why a fixed fit: multiview.py's live solve learnt only from people it had already matched, and
matching uses the transform, so an error fed itself (rec/20261204-214844: 8 deg / 25 cm off,
every frame's two skeletons of one person 20-35 cm apart, so the tracker kept two ids).
"""
import argparse, json, os, struct, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay import read_pcap  # noqa: E402

BODY = np.arange(17)
NO_ANKLE = np.array([j for j in range(17) if j not in (15, 16)])


def pose_frames(rec):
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
        if len(parts) != 4 or v[0] < 0.5 or len(v) < 261:
            continue
        fr[parts[2]].append((t, v[1:261].reshape(65, 4)[:17]))
    return fr


def valid(J, c=0.5):
    return (J[:, 3] > c) & (J[:, 2] > 0.3)


def pair_up(fr, H):
    tb = np.array([t for t, _ in fr['B']])
    out = []
    for t, Ja in fr['A']:
        i = np.searchsorted(tb, t); best = None
        for k in range(max(0, i - 6), min(len(tb), i + 6)):
            if abs(tb[k] - t) > 0.02:
                continue
            Jb = fr['B'][k][1]
            m = valid(Ja) & valid(Jb)
            if m.sum() < 6:
                continue
            g = np.median(np.linalg.norm(Ja[m, :3] - (Jb[m, :3] @ H[:3, :3].T + H[:3, 3]), axis=1))
            if best is None or g < best[0]:
                best = (g, Jb)
        if best and best[0] < 1.0:
            out.append((Ja, best[1]))
    return out


def kabsch(P, Q, w):
    W = w / w.sum(); mp = W @ P; mq = W @ Q
    U, S, Vt = np.linalg.svd(((Q - mq) * W[:, None]).T @ (P - mp))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); R = U @ D @ Vt
    return R, mq - R @ mp


def region(Ja):
    """a coarse cell of where the person is in A's view (10 deg x 0.5 m): for balancing."""
    m = valid(Ja); m[15:] = False
    c = np.median(Ja[m, :3], axis=0)
    return (int(np.degrees(np.arctan2(c[0], c[2])) // 10), int(c[2] // 0.5))


def fit(pairs):
    # Balanced: each region of the view weighs the same in total, so the thousands of frames of
    # someone standing in the middle don't decide the rotation alone (a fit from them alone was
    # off by ~10 cm at the edges: rec/20261204-231209)
    cnt = {}
    for Ja, _ in pairs:
        r = region(Ja); cnt[r] = cnt.get(r, 0) + 1
    P, Q, W0 = [], [], []
    for Ja, Jb in pairs:
        m = valid(Ja, 0.6) & valid(Jb, 0.6); m[15:] = False
        P.append(Jb[m, :3]); Q.append(Ja[m, :3]); W0.append(np.full(m.sum(), 1.0 / cnt[region(Ja)]))
    P = np.concatenate(P); Q = np.concatenate(Q); W0 = np.concatenate(W0); w = W0.copy()
    for _ in range(12):
        R, t = kabsch(P, Q, w)
        r = np.linalg.norm(P @ R.T + t - Q, axis=1); c = max(np.median(r) * 2, 0.03); w = W0 / np.maximum(r / c, 1)
    H = np.eye(4); H[:3, :3] = R; H[:3, 3] = t
    return H, len(P)


def gaps(pairs, H):
    g = []
    for Ja, Jb in pairs:
        m = valid(Ja) & valid(Jb); m[15:] = False
        if m.sum() >= 4:
            g.append(np.median(np.linalg.norm(Ja[m, :3] - (Jb[m, :3] @ H[:3, :3].T + H[:3, 3]), axis=1)))
    return np.array(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec', nargs='+')
    ap.add_argument('--init', default='/run/demo/status.json', help='status.json with H_BA, or a JSON with H (4x4)')
    ap.add_argument('--out', default='/var/lib/ci-sensing/demo/H_BA_fixed.json')
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    j = json.load(open(a.init))
    H0 = np.array(j.get('H_BA') or j.get('H'), float).reshape(4, 4)
    frs = [pose_frames(r) for r in a.rec]
    H = H0
    for it in range(3):
        pairs = sum((pair_up(fr, H) for fr in frs), [])
        H, n = fit(pairs)
    per_rec = {}
    for r, fr in zip(a.rec, frs):
        pr = pair_up(fr, H)
        g0_, g1_ = gaps(pr, H0) * 100, gaps(pr, H) * 100
        per_rec[os.path.basename(r)] = dict(pairs=len(pr), before=round(float(np.median(g0_)), 1), after=round(float(np.median(g1_)), 1),
                                            after_p90=round(float(np.percentile(g1_, 90)), 1))
    g0 = gaps(pairs, H0) * 100; g1 = gaps(pairs, H) * 100
    rot = np.degrees(np.arccos(np.clip((np.trace(H[:3, :3].T @ H0[:3, :3]) - 1) / 2, -1, 1)))
    rep = dict(rec=a.rec, pairs=len(pairs), joints=n, change_deg=round(float(rot), 2),
               change_cm=round(float(100 * np.linalg.norm(H[:3, 3] - H0[:3, 3])), 1),
               gap_before_cm=dict(median=round(float(np.median(g0)), 1), p90=round(float(np.percentile(g0, 90)), 1)),
               gap_after_cm=dict(median=round(float(np.median(g1)), 1), p90=round(float(np.percentile(g1, 90)), 1),
                                 over15=round(float((g1 > 15).mean()), 3)), per_recording=per_rec)
    print(json.dumps(rep, indent=1))
    if not a.dry:
        json.dump(dict(H=H.tolist(), t=time.time(), report=rep), open(a.out + '.tmp', 'w'), indent=1)
        os.replace(a.out + '.tmp', a.out)
        print('->', a.out)


if __name__ == '__main__':
    main()
