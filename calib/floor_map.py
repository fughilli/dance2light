#!/usr/bin/env python3
"""Top-down IR map of the floor in the room frame W, from both Kinects, to find the tape that marks
the performance area.

    floor_map.py [--out /tmp/floor.png] [--frames 15] [--res 0.01]

Each camera's point cloud goes to W through the same transforms the tracker uses (A: its rigid
room fit; B: the fixed B->A transform, then A's fit). The floor is the dominant horizontal plane
(lowest big cluster in W z); points within 4 cm of it are splatted top-down with their IR
intensity (averaged over --frames frames, normalised per camera), at --res m per pixel. Writes
the image, a grid every 0.5 m labelled in W metres, and floor.json (plane height, image -> W).
"""
import argparse, json, os, time
import numpy as np
import cv2

CW, CH, DW, DH, HDR = 1920, 1080, 512, 424, 256
IR_OFF = HDR + CW * CH * 4 + DW * DH * 4
PTS_OFF = HDR + CW * CH * 4 + DW * DH * 12
MAP_OFF = PTS_OFF + DW * DH * 16


def grab(cam, n):
    m = np.memmap('/run/kinect/%s.shm' % cam, np.uint8, 'r')
    u64 = lambda o: int(np.frombuffer(m, np.uint64, 1, o)[0])
    irs, pts, cols = [], [], []
    last = -1
    while len(irs) < n:
        dc = u64(16)
        if dc == last:
            time.sleep(0.003); continue
        s0 = u64(8)
        if s0 & 1:
            continue
        ir = np.frombuffer(m, np.float32, DW * DH, IR_OFF).reshape(DH, DW).copy()
        P = np.frombuffer(m, np.float32, DW * DH * 4, PTS_OFF).reshape(DH, DW, 4).copy()
        cm = np.frombuffer(m, np.int32, DW * DH, MAP_OFF).reshape(DH, DW).copy()
        col = np.frombuffer(m, np.uint8, CW * CH * 4, HDR).reshape(CH * CW, 4)
        c = np.zeros((DH, DW, 3), np.float32)
        okc = cm >= 0
        c[okc] = col[cm[okc], :3]                 # BGR(X) colour at each depth pixel (tape finding only)
        if u64(8) == s0:
            irs.append(ir); pts.append(P); cols.append(c); last = dc
    ir = np.median(np.stack(irs), 0)
    P = np.median(np.stack(pts), 0)
    return ir, P, np.median(np.stack(cols), 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/tmp/floor.png')
    ap.add_argument('--frames', type=int, default=15)
    ap.add_argument('--res', type=float, default=0.01)
    ap.add_argument('--rigid', default='/var/lib/ci-sensing/demo/kinect_A_world_rigid.json')
    ap.add_argument('--hba', default='/var/lib/ci-sensing/demo/H_BA_fixed.json')
    a = ap.parse_args()
    k = json.load(open(a.rigid)); R = np.array(k['R']); t = np.array(k['t']); s = float(k.get('s', 1.0))
    H = np.array(json.load(open(a.hba))['H']).reshape(4, 4)
    layers = []; colours = []
    for cam in ('A', 'B'):
        ir, P, C = grab(cam, a.frames)
        ok = (P[..., 3] > 0.5) & (P[..., 2] > 0.3)
        colours.append(C[ok])
        X = P[ok][:, :3].astype(np.float64)
        if cam == 'B':
            X = X @ H[:3, :3].T + H[:3, 3]
        W = s * X @ R.T + t
        v = ir[ok]
        lv = np.percentile(v, 99)
        layers.append((cam, W, np.sqrt(np.clip(v / max(lv, 1), 0, 1))))
    Z = np.concatenate([L[1][:, 2] for L in layers])
    hist, edges = np.histogram(Z, bins=np.arange(Z.min(), Z.max() + 0.02, 0.02))
    low = edges[np.argmax(hist[:max(10, len(hist) // 3)])] + 0.01                 # floor: biggest low cluster
    sel = np.abs(Z - low) < 0.15
    floor_z = float(np.median(Z[sel]))
    allxy = np.concatenate([L[1][np.abs(L[1][:, 2] - floor_z) < 0.04][:, :2] for L in layers])
    x0, y0 = np.percentile(allxy, 0.5, axis=0) - 0.3; x1, y1 = np.percentile(allxy, 99.5, axis=0) + 0.3
    Wpx = int((x1 - x0) / a.res) + 1; Hpx = int((y1 - y0) / a.res) + 1
    img = np.zeros((Hpx, Wpx, 3), np.float32); cnt = np.zeros((Hpx, Wpx, 1), np.float32)
    col = {'A': np.array([1.0, 0.85, 0.6]), 'B': np.array([0.6, 0.85, 1.0])}      # BGR tint per camera
    for cam, W, v in layers:
        f = np.abs(W[:, 2] - floor_z) < 0.04
        px = ((W[f, 0] - x0) / a.res).astype(int); py = ((y1 - W[f, 1]) / a.res).astype(int)   # +y up in the image
        np.add.at(img, (py, px), v[f][:, None] * col[cam]); np.add.at(cnt, (py, px), 1)
    img = np.where(cnt > 0, img / np.maximum(cnt, 1), 0)
    out = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    out = cv2.dilate(out, np.ones((3, 3), np.uint8))
    for gx in np.arange(np.ceil(x0 * 2) / 2, x1, 0.5):
        X = int((gx - x0) / a.res); cv2.line(out, (X, 0), (X, Hpx - 1), (0, 90, 0) if gx % 1 else (0, 160, 0), 1)
        cv2.putText(out, '%.1f' % gx, (X + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 220, 0), 1)
    for gy in np.arange(np.ceil(y0 * 2) / 2, y1, 0.5):
        Y = int((y1 - gy) / a.res); cv2.line(out, (0, Y), (Wpx - 1, Y), (0, 90, 0) if gy % 1 else (0, 160, 0), 1)
        cv2.putText(out, '%.1f' % gy, (2, Y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 220, 0), 1)
    cv2.imwrite(a.out, out)
    # local contrast: brightness minus its 30 cm surroundings, so a strip of tape stands out from
    # the slow falloff of the IR illumination across the floor
    g = np.where(cnt[..., 0] > 0, img.mean(-1) / np.maximum(1e-6, 1.0), 0).astype(np.float32)
    msk = (cnt[..., 0] > 0).astype(np.float32)
    bl = cv2.GaussianBlur(g, (0, 0), 15) / np.maximum(cv2.GaussianBlur(msk, (0, 0), 15), 1e-3)
    hp = np.where(msk > 0, g - bl, 0)
    sd = np.std(hp[msk > 0]) if (msk > 0).any() else 1
    hp8 = (np.clip(hp / (4 * sd) + 0.5, 0, 1) * 255).astype(np.uint8)
    hp8 = cv2.cvtColor(cv2.dilate(hp8, np.ones((3, 3), np.uint8)), cv2.COLOR_GRAY2BGR)
    hp8[out[..., 1] > 0] = np.maximum(hp8[out[..., 1] > 0], 0)
    for gx in np.arange(np.ceil(x0 * 2) / 2, x1, 0.5):
        X = int((gx - x0) / a.res); cv2.line(hp8, (X, 0), (X, Hpx - 1), (0, 120, 0), 1)
        cv2.putText(hp8, '%.1f' % gx, (X + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 220, 0), 1)
    for gy in np.arange(np.ceil(y0 * 2) / 2, y1, 0.5):
        Y = int((y1 - gy) / a.res); cv2.line(hp8, (0, Y), (Wpx - 1, Y), (0, 120, 0), 1)
        cv2.putText(hp8, '%.1f' % gy, (2, Y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 220, 0), 1)
    cv2.imwrite(os.path.splitext(a.out)[0] + '_contrast.png', hp8)
    # colour (used ONLY to find the tape): top-down floor colour, and a blue-tape mask
    cimg = np.zeros((Hpx, Wpx, 3), np.float32); ccnt = np.zeros((Hpx, Wpx, 1), np.float32)
    for (cam, W, v), C in zip(layers, colours):
        f = (np.abs(W[:, 2] - floor_z) < 0.04) & (C.sum(1) > 0)
        px = ((W[f, 0] - x0) / a.res).astype(int); py = ((y1 - W[f, 1]) / a.res).astype(int)
        np.add.at(cimg, (py, px), C[f]); np.add.at(ccnt, (py, px), 1)
    cimg = np.where(ccnt > 0, cimg / np.maximum(ccnt, 1), 0).astype(np.uint8)
    cimg = cv2.dilate(cimg, np.ones((3, 3), np.uint8))
    hsv = cv2.cvtColor(cimg, cv2.COLOR_BGR2HSV)
    blue = ((hsv[..., 0] >= 95) & (hsv[..., 0] <= 130) & (hsv[..., 1] >= 70) & (hsv[..., 2] >= 40)).astype(np.uint8) * 255
    cv2.imwrite(os.path.splitext(a.out)[0] + '_colour.png', cimg)
    cv2.imwrite(os.path.splitext(a.out)[0] + '_blue.png', blue)
    meta = dict(floor_z=floor_z, res=a.res, x0=float(x0), y1=float(y1), w=Wpx, h=Hpx, note='px = (x - x0)/res, py = (y1 - y)/res')
    json.dump(meta, open(os.path.splitext(a.out)[0] + '.json', 'w'), indent=1)
    print(json.dumps(meta))


if __name__ == '__main__':
    main()
