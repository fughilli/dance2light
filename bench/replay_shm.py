#!/usr/bin/env python3
"""Replay a recorded clip (kinect-splanc clip*.npz) into a bridge-format shared-memory
file at the clip's own pace, so the live services can be tested with people in view.

Writes what the pose service reads: colour (the clip's 960x540 JPEG, upscaled to
1920x1080 BGRX), colour count + arrival time (@116, @128), the point cloud (from the
clip's depth with the live Kinect's intrinsics, or --intrinsics), and the depth->colour
map (the clip stores every 15th; the nearest is used). Loops the clip.

    replay_shm.py clip4.npz /run/kinect/R1.shm [--intrinsics-from /run/kinect/A.shm]
"""
import argparse, os, struct, time
import numpy as np
import cv2

CW, CH, DW, DH, HDR = 1920, 1080, 512, 424, 256
COLOR_OFF = HDR
DEPTH_OFF = COLOR_OFF + CW * CH * 4
IR_OFF = DEPTH_OFF + DW * DH * 4
REG_OFF = IR_OFF + DW * DH * 4
PTS_OFF = REG_OFF + DW * DH * 4
MAP_OFF = PTS_OFF + DW * DH * 16
TOTAL = MAP_OFF + DW * DH * 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('clip')
    ap.add_argument('out')
    ap.add_argument('--intrinsics-from', default='/run/kinect/A.shm')
    ap.add_argument('--secs', type=float, default=0)
    a = ap.parse_args()
    z = np.load(a.clip)
    jpg, jl, cc, depth, t = z['jpg'], z['jpg_len'], z['colour_count'], z['depth'], z['t']
    offs = np.concatenate([[0], np.cumsum(jl)])
    cmap_i, cmaps = z['cmap_i'], z['cmap']
    K = np.frombuffer(open(a.intrinsics_from, 'rb').read(60)[44:60], np.float32)
    fx, fy, cx, cy = [float(v) for v in K]
    c, r = np.meshgrid(np.arange(DW, dtype=np.float32), np.arange(DH, dtype=np.float32))
    rx, ry = (c + 0.5 - cx) / fx, (r + 0.5 - cy) / fy

    fd = os.open(a.out, os.O_RDWR | os.O_CREAT, 0o644)
    os.ftruncate(fd, TOTAL)
    m = np.memmap(a.out, np.uint8, 'r+', shape=(TOTAL,))
    m[:HDR] = 0
    m[0:4] = np.frombuffer(b'K2TD', np.uint8)
    struct.pack_into('<I', m, 4, 2)
    m[44:60] = np.frombuffer(K.tobytes(), np.uint8)
    struct.pack_into('<I', m, 120, 1)
    seq, count, colours = 0, 0, 0
    t0 = time.time(); i = 0; t_clip0 = t[0]; loop_t = t0
    while not a.secs or time.time() - t0 < a.secs:
        if i >= len(t):
            i = 0; t_clip0 = t[0]; loop_t = time.time()
        due = loop_t + (t[i] - t_clip0)
        while time.time() < due:
            time.sleep(0.0005)
        new_colour = i == 0 or cc[i] != cc[i - 1]
        seq += 1; struct.pack_into('<Q', m, 8, seq)
        if new_colour:
            small = cv2.imdecode(jpg[offs[i]:offs[i + 1]], cv2.IMREAD_COLOR)
            big = cv2.cvtColor(cv2.resize(small, (CW, CH), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2BGRA)
            m[COLOR_OFF:COLOR_OFF + CW * CH * 4] = big.reshape(-1)
            colours += 1
            struct.pack_into('<I', m, 116, colours)
            struct.pack_into('<d', m, 128, time.time())
        zm = depth[i].astype(np.float32) * 0.001
        ok = zm > 0.001
        P = np.stack([np.where(ok, rx * zm, 0), np.where(ok, -ry * zm, 0), np.where(ok, zm, 0), ok.astype(np.float32)], -1)
        m[PTS_OFF:PTS_OFF + DW * DH * 16] = np.frombuffer(P.astype(np.float32).tobytes(), np.uint8)
        k = int(np.searchsorted(cmap_i, i, side='right') - 1)
        if k >= 0:
            m[MAP_OFF:MAP_OFF + DW * DH * 4] = np.frombuffer(cmaps[k].astype(np.int32).tobytes(), np.uint8)
        count += 1
        struct.pack_into('<Q', m, 16, count)
        seq += 1; struct.pack_into('<Q', m, 8, seq)
        i += 1


if __name__ == '__main__':
    main()
