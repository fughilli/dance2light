#!/usr/bin/env python3
"""Pose benchmark on recorded clips (kinect-splanc clip*.npz): today's MediaPipe CPU
pose vs RTMW whole-body on the GPU (rtmlib, ONNX Runtime CUDA / TensorRT).

Input is what the live pipeline saw: each new colour frame, 960x540 (the clip's
JPEG), padded to 960x960 for MediaPipe exactly as pose_helper.colour_square does;
rtmlib gets the 960x540 frame directly.

Per engine: ms per frame (median, p95), frames per second it could sustain, and how
often it found 0 / 1 / 2+ people.

    bench_pose.py CLIP.npz [--engines mp-lite,mp-full,rtmw-l,rtmw-m,...] [--frames N]
"""
import argparse, json, os, sys, time
import numpy as np
import cv2


def load_frames(path, limit):
    z = np.load(path)
    jpg, jl, cc = z['jpg'], z['jpg_len'], z['colour_count']
    offs = np.concatenate([[0], np.cumsum(jl)])
    keep = np.flatnonzero(np.diff(np.concatenate([[-1], cc])) != 0)      # new colour frames only
    keep = keep[:limit] if limit else keep
    frames = [cv2.imdecode(jpg[offs[i]:offs[i + 1]], cv2.IMREAD_COLOR)[..., ::-1].copy() for i in keep]  # RGB
    dur = float(z['t'][-1] - z['t'][0])
    return frames, dur, len(z['t'])


def pad_square(rgb):
    buf = np.zeros((960, 960, 3), np.uint8)
    buf[:rgb.shape[0]] = rgb
    return buf


def run(name, fn, frames, warm=10):
    for f in frames[:warm]:
        fn(f)
    ts, counts, parts = [], [], []
    for f in frames:
        t0 = time.perf_counter()
        n, part = fn(f)
        ts.append((time.perf_counter() - t0) * 1000)
        counts.append(n)
        parts.append(part)
    ts = np.array(ts); counts = np.array(counts)
    r = dict(engine=name, frames=len(frames), ms_median=float(np.median(ts)), ms_p95=float(np.percentile(ts, 95)),
             fps_sustained=float(1000 / np.mean(ts)), people0=float((counts == 0).mean()),
             people1=float((counts == 1).mean()), people2plus=float((counts >= 2).mean()))
    if parts and parts[0]:
        for k in parts[0]:
            r['ms_' + k] = float(np.median([p[k] for p in parts]))
    print('%-14s %6.1f ms median  %6.1f p95  %6.1f fps   people 0/1/2+: %3.0f%% %3.0f%% %3.0f%%  %s'
          % (name, r['ms_median'], r['ms_p95'], r['fps_sustained'], 100 * r['people0'], 100 * r['people1'],
             100 * r['people2plus'], ' '.join('%s %.1f' % (k[3:], v) for k, v in r.items() if k.startswith('ms_') and k not in ('ms_median', 'ms_p95'))),
          flush=True)
    return r


def mediapipe_engine(model):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision
    lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=model),
        running_mode=vision.RunningMode.IMAGE, num_poses=2,
        min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5, min_tracking_confidence=0.5))

    def fn(rgb):
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=pad_square(rgb)))
        return len(res.pose_landmarks or []), {}
    return fn


def rtmw_engine(mode, backend, device):
    import onnxruntime as ort
    ort.preload_dlls()                       # CUDA/cuDNN from the nvidia-* wheels
    assert 'CUDAExecutionProvider' in ort.get_available_providers()
    from rtmlib import Wholebody
    wb = Wholebody(mode=mode, backend=backend, device=device, to_openpose=False)

    def fn(rgb):
        bgr = rgb[..., ::-1]
        t0 = time.perf_counter()
        boxes = wb.det_model(bgr)
        t1 = time.perf_counter()
        n = 0
        if len(boxes):
            kpts, scores = wb.pose_model(bgr, bboxes=boxes)
            n = int(((scores[:, :17] > 0.3).sum(1) >= 6).sum())          # a body with >= 6 confident body joints
        t2 = time.perf_counter()
        return n, dict(det=(t1 - t0) * 1000, pose=(t2 - t1) * 1000)
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('clip')
    ap.add_argument('--engines', default='mp-lite,mp-full,rtmw-lightweight,rtmw-balanced,rtmw-performance')
    ap.add_argument('--frames', type=int, default=0)
    ap.add_argument('--models', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models'))
    ap.add_argument('--json', default='')
    a = ap.parse_args()
    frames, dur, n_depth = load_frames(a.clip, a.frames)
    print('%s: %d colour frames (%d depth frames, %.1f s; colour %.1f fps when recorded)'
          % (os.path.basename(a.clip), len(frames), n_depth, dur, len(frames) / max(dur, 1e-6)))
    out = []
    for e in a.engines.split(','):
        try:
            if e.startswith('mp-'):
                fn = mediapipe_engine(os.path.join(a.models, 'pose_landmarker_%s.task' % e[3:]))
            elif e.startswith('rtmw-'):
                parts = e.split('-')
                backend_dev = ('onnxruntime', 'cuda')
                fn = rtmw_engine(parts[1], *backend_dev)
            else:
                continue
            out.append(run(e, fn, frames))
        except Exception as ex:
            print('%-14s FAILED: %s' % (e, ex), flush=True)
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
