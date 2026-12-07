#!/usr/bin/env python3
"""Register a fixture from a Gray-code survey's colour pixels alone (no depth: e.g. a
fixture beyond the depth camera's field or range), using one Kinect colour camera whose
pose in the room (W) is known (pnp_joint --out). The result is written in a Kinect DEPTH
frame (through that Kinect's room fit), as a survey-style <fixture>.json for hand_demo.

    fixture_pnp.py --npz calibB/FugWidget_survey.npz --map fugwidget_map.csv --cams cams_w3b.json \
                   --cam B --frame A --host 192.168.100.171 --out calibA/FugWidget.json
"""
import argparse, json, os, time
import numpy as np
import cv2
import pnp_world as pw

ap = argparse.ArgumentParser()
ap.add_argument('--npz', required=True); ap.add_argument('--map', required=True)
ap.add_argument('--cams', required=True); ap.add_argument('--cam', default='B')
ap.add_argument('--frame', default='A'); ap.add_argument('--world', default='/var/lib/ci-sensing/demo/kinect_%s_world_rigid.json')
ap.add_argument('--host', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args()

P = pw.load_map(a.map)
ids, uv = pw.decode_pixels(np.load(a.npz), len(P))
print('%d LEDs decoded in colour' % len(ids))
cam = json.load(open(a.cams))['cameras'][a.cam]
Rc, tc, f = np.array(cam['R']), np.array(cam['t']), float(cam.get('f', 1060.0))
u = uv.astype(float).copy(); u[:, 0] = pw.CW - 1 - u[:, 0]            # un-mirror (pnp_joint's convention)
K = np.array([[f, 0, 959.5], [0, f, 539.5], [0, 0, 1]])
X = P[ids].astype(float)
ok, rv, tv, inl = cv2.solvePnPRansac(X, u, K, None, reprojectionError=4.0, iterationsCount=5000, flags=cv2.SOLVEPNP_SQPNP)
ii = inl.ravel()
ok, rv, tv = cv2.solvePnP(X[ii], u[ii], K, None, rv, tv, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
pr, _ = cv2.projectPoints(X, rv, tv, K, None); e = np.linalg.norm(pr.reshape(-1, 2) - u, axis=1)
Rp = cv2.Rodrigues(rv)[0]; tp = tv.ravel()
dist = float(np.linalg.norm(Rp @ X.mean(0) + tp))
cW = Rc.T @ (Rp @ P.mean(0) + tp - tc)
# leave-some-out check: fit to half, predict the other half (px and mm at this distance)
rng = np.random.default_rng(0); half = rng.permutation(ii)[:len(ii) // 2]; rest = np.setdiff1d(ii, half)
_, rv2, tv2 = cv2.solvePnP(X[half], u[half], K, None, rv.copy(), tv.copy(), useExtrinsicGuess=True)
pr2, _ = cv2.projectPoints(X[rest], rv2, tv2, K, None); e2 = np.linalg.norm(pr2.reshape(-1, 2) - u[rest], axis=1)
print('PnP: %d of %d LEDs inliers, reprojection median %.2f px; held-out half median %.2f px (~%.1f mm at %.2f m); centre in W (%.2f, %.2f, %.2f)'
      % (len(ii), len(ids), np.median(e[ii]), np.median(e2), np.median(e2) / f * dist * 1000, dist, *cW))
k_ = json.load(open(a.world % a.frame)); RA, tA, sA = np.array(k_['R']), np.array(k_['t']), float(k_.get('s', 1.0))
R = RA.T @ Rc.T @ Rp                                    # map -> colour cam -> W -> depth frame
t = RA.T @ (Rc.T @ (tp - tc) - tA) / sA
sc = 1.0 / sA
out = dict(R=R.tolist(), t=(t * sc).tolist(), s=sc, rms_px=float(np.median(e[ii])), inliers=int(len(ii)), leds=len(P),
           when=time.strftime('%Y-%m-%d %H:%M:%S'), unix=time.time(), host=a.host,
           map=os.path.abspath(a.map), source='fixture_pnp: %d LEDs from camera %s colour, carried to depth frame %s via W' % (len(ii), a.cam, a.frame))
json.dump(out, open(a.out, 'w'), indent=1)
print('->', a.out)
