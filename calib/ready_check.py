#!/usr/bin/env python3
"""Pre-registration check: is the lamp's tracker usable, how still is it, where is it in W,
and (optionally) a Kinect colour snapshot to see whether the lamp is in view.

    ready_check.py --host 192.168.100.168 [--secs 8] [--snap out/snap.jpg]
"""
import argparse, socket, sys, threading, time
import numpy as np
import td_splanc as ts
from survey_runner import LighthouseListener, mean_pose

ap = argparse.ArgumentParser()
ap.add_argument('--host', required=True)
ap.add_argument('--secs', type=float, default=8)
ap.add_argument('--snap', default='')
ap.add_argument('--shm', default='/run/kinect/A.shm')
ap.add_argument('--via', default='', help='host:port of the lh_world relay (e.g. 127.0.0.1:9200)')
a = ap.parse_args()

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); sock.bind(('0.0.0.0', 0))
lh = LighthouseListener(sock); lh.start(); lh.recording = True

con = []
def console():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.settimeout(0.5)
    s.sendto(b'hi', (a.host, 9001)); t0 = time.time()
    while time.time() - t0 < a.secs + 6:
        try:
            d, _ = s.recvfrom(4096)
        except socket.timeout:
            continue
        for line in d.decode('utf-8', 'replace').splitlines():
            if '[tracker]' in line or '[health]' in line:
                con.append(line.strip()[:170])
threading.Thread(target=console, daemon=True).start()

t0 = time.time()
while time.time() - t0 < a.secs:
    sock.sendto(ts.osc_msg('/radius', [0.08]), (a.via.split(':')[0], int(a.via.split(':')[1])) if a.via else (a.host, 9000))   # harmless uniform: subscribes us
    time.sleep(0.5)
time.sleep(6 - min(6, a.secs)) if a.secs < 6 else None

print('pose msgs %d, fixture_pose msgs %d (%d unusable), usable now: %s'
      % (lh.n_pose, lh.n_fx, lh.n_unusable, lh.usable))
if len(lh.samples) > 10:
    T, mm, deg = mean_pose(lh.samples)
    s = np.cbrt(np.linalg.det(T[:3, :3]))
    print('T_WF: lamp map origin at (%.3f, %.3f, %.3f) m in W, scale %.4f; still to %.1f mm / %.2f deg (95%%)'
          % (*T[:3, 3], s, mm, deg))
for l in con[-4:]:
    print('console:', l)

if a.snap:
    shm = ts.KinectShm()
    if shm.open(a.shm):
        import cv2
        img = np.frombuffer(shm.m, np.uint8, ts.CW * ts.CH * 4, ts.HDR).reshape(ts.CH, ts.CW, 4).copy()
        if img is not None:
            img = np.asarray(img)
            cv2.imwrite(a.snap, cv2.resize(img[..., :3], (960, 540)))
            print('snapshot ->', a.snap)
        else:
            print('no colour accessor on KinectShm:', [n for n in dir(shm) if not n.startswith('_')])
