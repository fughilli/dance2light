#!/usr/bin/env python3
"""The cube's pose in the room from one surveyed face: the face's LED pixels in every Kinect
colour camera (Gray-code survey of just that face, face_survey.fx), with each camera's pose
in W known (pnp_joint --out), fitted jointly (pixels only: thin strands give no depth).
The whole map then follows rigidly. Writes the cube as a hand_demo fixture in a Kinect depth
frame (map model: q = s R p + t, p in the player's own map units).

    cube_face_fit.py --face A:faceA/CubeFace_survey.npz --face B:faceB/CubeFace_survey.npz \
        --face-map cube_face19_3m.csv --map cube_map.csv --unit 3.0 --cams cams_w3b.json \
        --host 192.168.100.170 --out calibA/Cube.json
"""
import argparse, json, time
import numpy as np, cv2
from scipy.optimize import least_squares
import pnp_world as pw

ap = argparse.ArgumentParser()
ap.add_argument('--face', action='append', required=True, help='CAM:survey.npz')
ap.add_argument('--face-map', required=True, help='the face LEDs, metres (indices 0..n-1 as surveyed)')
ap.add_argument('--map', required=True, help="the player's full map (its own units)")
ap.add_argument('--unit', type=float, default=3.0, help='metres per map unit')
ap.add_argument('--cams', required=True)
ap.add_argument('--frame', default='A'); ap.add_argument('--world', default='/var/lib/ci-sensing/demo/kinect_%s_world_rigid.json')
ap.add_argument('--host', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args()

F = pw.load_map(a.face_map)
cams = json.load(open(a.cams))['cameras']
K = lambda f: np.array([[f, 0, 959.5], [0, f, 539.5], [0, 0, 1]])
obs = []
for spec in a.face:
    c, path = spec.split(':', 1)
    ids, uv = pw.decode_pixels(np.load(path), len(F))
    u = uv.astype(float).copy(); u[:, 0] = pw.CW - 1 - u[:, 0]            # un-mirror
    Rc, tc, f = np.array(cams[c]['R']), np.array(cams[c]['t']), float(cams[c].get('f', 1060.0))
    obs.append(dict(c=c, X=F[ids], u=u, R=Rc, t=tc, f=f))
    print('%s: %d face LEDs' % (c, len(ids)))
# initial pose from the camera with most LEDs (RANSAC PnP), carried into W
o0 = max(obs, key=lambda o: len(o['X']))
ok, rv, tv, inl = cv2.solvePnPRansac(o0['X'], o0['u'], K(o0['f']), None, reprojectionError=8.0, iterationsCount=5000, flags=cv2.SOLVEPNP_IPPE)
Rp = cv2.Rodrigues(rv)[0]; tp = tv.ravel()
R0 = o0['R'].T @ Rp; t0 = o0['R'].T @ (tp - o0['t'])                     # face map -> W


def resid(x, robust_px=None):
    R = cv2.Rodrigues(x[:3])[0]; t = x[3:]
    out = []
    for o in obs:
        Xc = (o['X'] @ R.T + t) @ o['R'].T + o['t']
        p = o['f'] * Xc[:, :2] / Xc[:, 2:3] + 539.5
        p[:, 0] += 959.5 - 539.5
        out.append((p - o['u']).ravel())
    return np.concatenate(out)


x0 = np.concatenate([cv2.Rodrigues(R0)[0].ravel(), t0])
sol = least_squares(resid, x0, loss='huber', f_scale=3.0)
r = resid(sol.x).reshape(-1, 2); e = np.linalg.norm(r, axis=1)
R = cv2.Rodrigues(sol.x[:3])[0]; t = sol.x[3:]
k = 0
for o in obs:
    n = len(o['X']); eo = e[k:k + n]; k += n
    print('%s: reprojection median %.2f px, p90 %.2f px, inliers(<5px) %d/%d' % (o['c'], np.median(eo), np.percentile(eo, 90), (eo < 5).sum(), n))
# leave-one-camera-out: fit from one camera, predict the other
if len(obs) == 2:
    for i in range(2):
        keep = obs[i]; other = obs[1 - i]
        save = obs[:]; obs[:] = [keep]
        s1 = least_squares(resid, sol.x, loss='huber', f_scale=3.0)
        obs[:] = [other]; ee = np.linalg.norm(resid(s1.x).reshape(-1, 2), axis=1); obs[:] = save
        print('fit on %s only -> %s: median %.1f px' % (keep['c'], other['c'], np.median(ee)))
cW = (F @ R.T + t).mean(0)
print('face centre in W (%.2f, %.2f, %.2f); face normal in W %s' % (*cW, np.round(R[:, 2], 3)))
# full map (player units) -> W: x_W = R (unit * p) + t ; then -> depth frame A
k_ = json.load(open(a.world % a.frame)); RA, tA, sA = np.array(k_['R']), np.array(k_['t']), float(k_.get('s', 1.0))
Rf = RA.T @ R
sf = a.unit / sA
tf = RA.T @ (t - tA) / sA
M = pw.load_map(a.map)
cAll = ((M * a.unit) @ R.T + t).mean(0)
print('whole cube centre in W (%.2f, %.2f, %.2f)' % tuple(cAll))
json.dump(dict(R=Rf.tolist(), t=tf.tolist(), s=sf, host=a.host, map=a.map, rms_px=float(np.median(e)), leds=len(M),
               when=time.strftime('%Y-%m-%d %H:%M:%S'), unix=time.time(),
               source='cube_face_fit: face of %d LEDs seen by %s, whole map placed rigidly' % (len(F), '+'.join(o['c'] for o in obs))),
          open(a.out, 'w'), indent=1)
print('->', a.out, '(map model, %.3f m per map unit)' % sf)
