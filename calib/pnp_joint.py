#!/usr/bin/env python3
"""All Kinect colour cameras and the lamp's mount, solved together in the lighthouse world.

Unknowns: each camera's pose in W (6 each), optionally each camera's focal length, and ONE
rigid correction D of the lamp's tracker->LED-map mount, shared by every camera. LED pixels
come from the surveys (pnp_world.decode_pixels); x_W = T_WF . D . p_F per placement.

    pnp_joint.py --map pixielamp2_map.csv --cam A out/P1_A.json out/P9_A.json ... --cam B out/P1_B.json ...
                 [--fit-mount] [--fit-f] [--mount p4-pixielamp-stylus.json] [--out cams.json]

Validation: leave-one-SPOT-out (a spot's surveys in every camera dropped together; spots are
grouped by lamp pose, so repeated placements at one spot count once).
"""
import argparse, json, sys
import numpy as np
import cv2
from pnp_world import load_map, decode_pixels, rotvec, project, world_points, CW

ap = argparse.ArgumentParser()
ap.add_argument('--map', required=True)
ap.add_argument('--cam', nargs='+', action='append', required=True, help='NAME survey.json ...')
ap.add_argument('--fit-mount', action='store_true')
ap.add_argument('--fit-f', action='store_true', help='fit each camera focal length (prior 1060 +- 30 px)')
ap.add_argument('--mount', default='')
ap.add_argument('--out', default='')
a = ap.parse_args()
P = load_map(a.map)

# ---- data
obs = []          # per camera: dict(name, items=[(spot, PF, T, UV)])
spots = []        # lamp origins, to group repeated placements
def spot_of(T):
    for i, s in enumerate(spots):
        if np.linalg.norm(s[:3, 3] - T[:3, 3]) < 0.02:
            return i
    spots.append(T); return len(spots) - 1

for c in a.cam:
    name, files = c[0], c[1:]
    items = []
    for f in files:
        d = json.load(open(f)); T = np.array(d['lighthouse']['T_WF'])
        ids, uv = decode_pixels(np.load(f.replace('.json', '_survey.npz')), len(P))
        items.append((spot_of(T), f.split('/')[-1], P[ids], T, uv))
        print('%s %-22s spot %d, %3d LEDs' % (name, f.split('/')[-1], items[-1][0], len(ids)))
    obs.append(dict(name=name, items=items))
print('%d distinct spots' % len(spots))


def init_cam(items):
    XW = np.concatenate([world_points(PF, np.repeat(T[None], len(PF), 0)) for _, _, PF, T, _ in items])
    UV = np.concatenate([uv for *_, uv in items]).copy()
    UV[:, 0] = CW - 1 - UV[:, 0]                      # the Kinect colour image is mirrored
    K = np.array([[1060.0, 0, 959.5], [0, 1060.0, 539.5], [0, 0, 1]])
    ok, rv, tv, _ = cv2.solvePnPRansac(XW, UV, K, None, reprojectionError=12.0, iterationsCount=2000, flags=cv2.SOLVEPNP_EPNP)
    return cv2.Rodrigues(rv)[0], tv.ravel()


def solve(obs, skip_spot=None, iters=40):
    cams = [o for o in obs if any(it[0] != skip_spot for it in o['items'])]
    nc = len(cams)
    R0 = []; t0 = []
    for o in cams:
        R, t = init_cam([it for it in o['items'] if it[0] != skip_spot]); R0.append(R); t0.append(t)
    n = 7 * nc + 6
    x = np.zeros(n)
    act = np.ones(n, bool)
    for k in range(nc):
        act[7 * k + 6] = a.fit_f
    act[7 * nc:] = a.fit_mount
    data = []
    for k, o in enumerate(cams):
        for sp, nm, PF, T, UV in o['items']:
            if sp != skip_spot:
                data.append((k, PF, np.repeat(T[None], len(PF), 0), UV))
    def unpack(x):
        D = (rotvec(x[7 * nc:7 * nc + 3]), x[7 * nc + 3:])
        cs = [(rotvec(x[7 * k:7 * k + 3]) @ R0[k], t0[k] + x[7 * k + 3:7 * k + 6], 1060.0 + x[7 * k + 6]) for k in range(nc)]
        return cs, D
    def res(x):
        cs, D = unpack(x)
        out = []
        for k, PF, TW, UV in data:
            R, t, f = cs[k]
            p, _ = project(world_points(PF, TW, D), R, t, f, 959.5, 539.5, True)
            out.append(p - UV)
        return np.concatenate(out)
    for _ in range(iters):
        r0 = res(x); e = np.linalg.norm(r0, axis=1)
        sig = 1.4826 * np.median(e) + 1e-3
        w = np.where(e <= 2.5 * sig, 1.0, 2.5 * sig / np.maximum(e, 1e-9)); w[e > 10 * sig] = 0
        J = np.zeros((r0.size, n))
        for j in np.flatnonzero(act):
            dx = np.zeros(n); dx[j] = 1e-3 if j < 7 * nc and j % 7 == 6 else 1e-6
            J[:, j] = ((res(x + dx) - r0) / dx[j]).ravel()
        sw = np.repeat(np.sqrt(w), 2)
        pri = np.zeros(n)
        for k in range(nc):
            pri[7 * k + 6] = 1 / 30.0
        pri[7 * nc:7 * nc + 3] = 1 / np.radians(2); pri[7 * nc + 3:] = 1 / 0.01      # mount: 2 deg / 1 cm per px
        pri[~act] = 1e6
        A = np.vstack([J * sw[:, None], np.diag(pri), np.eye(n) * 1e-4])
        b = np.concatenate([-(r0.ravel() * sw), -(pri * x), np.zeros(n)])
        step = np.linalg.lstsq(A, b, rcond=None)[0]
        x += step
        if np.linalg.norm(step) < 1e-10:
            break
    cs, D = unpack(x)
    e = np.linalg.norm(res(x), axis=1)
    return cams, cs, D, e, w


cams, cs, D, e, w = solve(obs)
print('\njoint: %d cameras, %d LEDs: rms %.2f px, median %.2f px, %d outliers' % (len(cams), len(e), np.sqrt((e[w > 0] ** 2).mean()), np.median(e), int((w == 0).sum())))
for o, (R, t, f) in zip(cams, cs):
    C = -R.T @ t
    print('  Kinect %s at (%.3f, %.3f, %.3f), looking (%.2f, %.2f, %.2f), f %.1f' % (o['name'], *C, *R[2], f))
ang = np.degrees(np.arccos(np.clip((np.trace(D[0]) - 1) / 2, -1, 1)))
if a.fit_mount:
    print('  shared mount correction: %.1f mm, %.2f deg' % (1000 * np.linalg.norm(D[1]), ang))
print('leave-one-spot-out (each spot predicted in every camera from the other spots):')
for sp in range(len(spots)):
    ccams, ccs, cD, _, _ = solve(obs, skip_spot=sp)
    rows = []
    for o in obs:
        for s2, nm, PF, T, UV in o['items']:
            if s2 != sp:
                continue
            k = [c['name'] for c in ccams].index(o['name']) if o['name'] in [c['name'] for c in ccams] else None
            if k is None:
                continue
            R, t, f = ccs[k]
            p, z = project(world_points(PF, np.repeat(T[None], len(PF), 0), cD), R, t, f, 959.5, 539.5, True)
            ee = np.linalg.norm(p - UV, axis=1)
            rows.append('%s %.1f px = %.1f mm' % (nm, np.median(ee), 1000 * np.median(ee * z / f)))
    print('  spot %d: %s' % (sp, ';  '.join(rows)))
if a.out:
    out = dict(frames='x_cam = R x_W + t; pixel u mirrored: u = W-1-(f x/z + 959.5), v = f y/z + 539.5; W: lighthouse world (W\'), +Z up, m',
               cameras={o['name']: dict(R=R.tolist(), t=t.tolist(), f=f, position=(-R.T @ t).tolist()) for o, (R, t, f) in zip(cams, cs)},
               mount_correction=dict(R=D[0].tolist(), t=D[1].tolist(), mm=float(1000 * np.linalg.norm(D[1])), deg=float(ang)) if a.fit_mount else None,
               rms_px=float(np.sqrt((e[w > 0] ** 2).mean())))
    json.dump(out, open(a.out, 'w'), indent=1)
    print('->', a.out)
