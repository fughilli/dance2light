#!/usr/bin/env python3
"""End-to-end GPU pose benchmark: two clips stand in for camera A and camera B
(two people each), run frame by frame through pose/gpu_pose.GpuPose.

Also times the step the live pipeline adds before pose: the bridge's raw 1920x1080
BGRX colour frame to the 960x540 BGR image pose sees.

    bench_gpu_pose.py clipA.npz clipB.npz [--mode balanced] [--det-every 3] [--frames N]
"""
import argparse, os, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'pose'))
sys.path.insert(0, HERE)
from bench_pose import load_frames  # noqa: E402
from gpu_pose import GpuPose  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('clips', nargs='+')
    ap.add_argument('--mode', default='balanced')
    ap.add_argument('--det-every', type=int, default=3)
    ap.add_argument('--frames', type=int, default=0)
    ap.add_argument('--cuda', action='store_true', help='CUDA FP32 instead of TensorRT FP16')
    ap.add_argument('--sync-det', action='store_true', help='detector on the frame path (no background thread)')
    ap.add_argument('--fps', type=float, default=30.0, help='pace frames like live cameras (0 = flat out)')
    a = ap.parse_args()
    cams = [[f[..., ::-1].copy() for f in load_frames(c, a.frames)[0]] for c in a.clips]   # BGR
    n = min(len(c) for c in cams)
    eng = GpuPose(mode=a.mode, det_every=a.det_every, backend_trt=not a.cuda, async_det=not a.sync_det)
    for i in range(10):
        eng([c[i % n] for c in cams])
    eng.n = 0; eng.tracks = {}
    T, found = [], []
    d0 = eng.det_runs
    t_start = time.perf_counter()
    for i in range(n):
        if a.fps > 0:
            wait = t_start + i / a.fps - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        out = eng([c[i] for c in cams])
        T.append(dict(eng.last_timing))
        found.append([int(((s[:, COCO] > 0.3).sum(1) >= 6).sum()) if len(s) else 0 for _, s in out])
    tot = np.array([t['total'] for t in T]); found = np.array(found)
    print('%s, %d cameras x %d frames, mode %s, det every %d, %s'
          % (' + '.join(os.path.basename(c) for c in a.clips), len(cams), n, a.mode, a.det_every,
             'CUDA fp32' if a.cuda else 'TensorRT fp16'))
    print('  per frame (all cameras): %.1f ms median, %.1f p95, %.1f max -> %.0f fps sustained'
          % (np.median(tot), np.percentile(tot, 95), tot.max(), 1000 / tot.mean()))
    el = time.perf_counter() - t_start
    print('  background detector: %.1f runs/s (each camera re-detected every %.2f s)' % ((eng.det_runs - d0) / el, len(cams) * el / max(eng.det_runs - d0, 1)))
    print('  stages (median ms): ' + '  '.join('%s %.2f' % (k, np.median([t[k] for t in T])) for k in ('det', 'prep', 'pose', 'post')))
    for ci in range(len(cams)):
        f = found[:, ci]
        print('  camera %d: people 0/1/2+: %.0f%% %.0f%% %.0f%%' % (ci, 100 * (f == 0).mean(), 100 * (f == 1).mean(), 100 * (f >= 2).mean()))
    eng.close()
    raw = np.random.randint(0, 255, (1080, 1920, 4), np.uint8)
    t0 = time.perf_counter()
    for _ in range(50):
        cv2.cvtColor(cv2.resize(raw, (960, 540), interpolation=cv2.INTER_AREA), cv2.COLOR_BGRA2BGR)
    print('  live colour prep (1920x1080 BGRX -> 960x540 BGR), per camera: %.2f ms' % ((time.perf_counter() - t0) / 50 * 1000))


COCO = slice(0, 17)

if __name__ == '__main__':
    main()
