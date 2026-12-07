#!/usr/bin/env python3
"""Register a fixture seen by one Kinect's colour camera only (no depth), with the prior that it is
mounted on the same wall as another Kinect.

A single-view PnP pins the fixture's direction from the camera and its orientation well, but its
distance only through the map's scale (a map off by 20% puts the fixture 20% too far or near).
Scaling the whole solution about the camera centre leaves every LED's pixel unchanged, so the
images can't tell; the wall decides: the scale is chosen so the fixture's centre lies on the wall
plane through the wall-mounted Kinect (normal: that Kinect's viewing direction, levelled).

    fixture_wall.py --npz calibB/FugWidget_survey.npz --map camptherapy_map.csv --cams cams_w3b.json \
        --cam B --wall-cam A --frame A --host 192.168.100.20 --out calibA/FugWidget.json [--behind 0.05]

--behind: how far the fixture's LEDs sit behind the Kinect's optical centre, along the wall normal
(a Kinect's lens is a few cm proud of its mount; a sign's LEDs nearly flush with the wall).
"""
import argparse, json, os, time
import numpy as np
import cv2
import pnp_world as pw

ap = argparse.ArgumentParser()
ap.add_argument('--npz', required=True); ap.add_argument('--map', required=True)
ap.add_argument('--cams', required=True); ap.add_argument('--cam', default='B')
ap.add_argument('--wall-cam', default='A'); ap.add_argument('--frame', default='A')
ap.add_argument('--world', default='/var/lib/ci-sensing/demo/kinect_%s_world_rigid.json')
ap.add_argument('--behind', type=float, default=0.05)
ap.add_argument('--host', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--dry', action='store_true')
a = ap.parse_args()

P = pw.load_map(a.map)
ids, uv = pw.decode_pixels(np.load(a.npz), len(P))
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

C = -Rc.T @ tc                                                          # the colour camera's centre in W
XW = (Rc.T @ (Rp @ P.T + tp[:, None] - tc[:, None])).T                  # every LED in W, PnP scale
cW = XW.mean(0)

kw = json.load(open(a.world % a.wall_cam)); RW_, tW_, sW_ = np.array(kw['R']), np.array(kw['t']), float(kw.get('s', 1.0))
n = RW_[:, 2].copy(); n[2] = 0.0; n /= np.linalg.norm(n)               # wall normal: the Kinect's view, levelled (into the room)
# scale about C so that n . (centre - kinect) = -behind
k = (n @ (tW_ - C) - a.behind) / (n @ (cW - C))
XW2 = C + k * (XW - C)
cW2 = XW2.mean(0)
# sanity: is the fixture's own plane parallel to the wall?
U, S, Vt = np.linalg.svd(P - P.mean(0)); nm = Vt[2]                    # map plane normal
nW = Rc.T @ Rp @ nm
ang = np.degrees(np.arccos(min(1.0, abs(nW @ n))))
flat = S[2] / S[0]
print('PnP: %d of %d LEDs inliers, reprojection median %.2f px' % (len(ii), len(ids), np.median(e[ii])))
print('PnP alone: centre in W (%.2f, %.2f, %.2f), %.2f m from camera %s, %.2f m in front of the %s wall'
      % (*cW, np.linalg.norm(cW - C), a.cam, n @ (cW - tW_), a.wall_cam))
print('wall prior: scale x%.3f -> centre in W (%.2f, %.2f, %.2f), %.2f m from camera %s (moved %.2f m along its ray)'
      % (k, *cW2, np.linalg.norm(cW2 - C), a.cam, np.linalg.norm(cW2 - cW)))
print('check: fixture plane vs wall %.1f deg (flatness %.2f: < 0.2 means the map is planar enough to tell)' % (ang, flat))
for b in (0.0, 0.10):
    kb = (n @ (tW_ - C) - b) / (n @ (cW - C))
    print('  sensitivity: --behind %.2f -> scale x%.3f, centre moves %.2f m' % (b, kb, np.linalg.norm((C + kb * (cW - C)) - cW2)))
kA = json.load(open(a.world % a.frame)); RA, tA, sA = np.array(kA['R']), np.array(kA['t']), float(kA.get('s', 1.0))
t0 = C + k * (Rc.T @ (tp - tc) - C)
R = RA.T @ Rc.T @ Rp
t = RA.T @ (t0 - tA) / sA
out = dict(R=R.tolist(), t=t.tolist(), s=float(k / sA), rms_px=float(np.median(e[ii])), inliers=int(len(ii)), leds=len(P),
           when=time.strftime('%Y-%m-%d %H:%M:%S'), unix=time.time(), host=a.host, map=os.path.abspath(a.map),
           wall=dict(cam=a.wall_cam, behind=a.behind, scale=float(k), plane_angle_deg=float(ang)),
           source='fixture_wall: %d LEDs from camera %s colour; depth from the %s wall prior; depth frame %s' % (len(ii), a.cam, a.wall_cam, a.frame))
# check the composition: q = s R p + t equals W -> frame of the scaled LEDs
q = (out['s'] * (R @ P.T)).T + t
qW = (sA * (RA @ q.T)).T + tA
assert np.allclose(qW, XW2, atol=1e-6), 'composition'
if not a.dry:
    json.dump(out, open(a.out, 'w'), indent=1)
    print('->', a.out)
