"""GPU whole-body pose for the sensing box: RTMW (rtmlib's models and its exact pre- and
post-processing) on TensorRT FP16, with every person crop from every camera in ONE pose
batch, and a person detector that runs only every few frames (boxes are tracked from
the previous keypoints in between, the RTMPose "det_frequency" scheme).

    eng = GpuPose(mode='balanced', det_every=3, max_people=2)
    results = eng([img_a, img_b])      # BGR frames -> per camera: (keypoints (P,133,2), scores (P,133))
    eng.last_timing                    # ms per stage of the last call

TensorRT engines are built once (a few minutes each) and cached in `cache`.
"""
import os, threading, time
import numpy as np

COCO_BODY = slice(0, 23)          # body + feet keypoints used for tracking boxes


def dedupe(k, s, thr, same_px=0.12):
    """Indices of the people to keep: when two skeletons put their confident body joints
    on top of each other (median joint distance < same_px of the body's size), they are
    one person seen through two boxes; the one with the higher mean score stays."""
    n = len(k)
    if n < 2:
        return np.arange(n)
    order = np.argsort(-s[:, COCO_BODY].mean(1))
    keep = []
    for i in order:
        dup = False
        for j in keep:
            ok = (s[i, COCO_BODY] > thr) & (s[j, COCO_BODY] > thr)
            if ok.sum() < 4:
                continue
            pi, pj = k[i, COCO_BODY][ok], k[j, COCO_BODY][ok]
            size = max(np.ptp(pj[:, 0]), np.ptp(pj[:, 1]), 1.0)
            if np.median(np.linalg.norm(pi - pj, axis=1)) < same_px * size:
                dup = True; break
        if not dup:
            keep.append(i)
    return np.array(sorted(keep), int)


def _ort():
    import onnxruntime as ort
    if hasattr(ort, 'preload_dlls') and 'CUDAExecutionProvider' in ort.get_available_providers():
        ort.preload_dlls()
    return ort


_MM = 'https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/'
# Small whole-body models for CPU boxes (same 133-keypoint COCO-WholeBody layout as RTMW).
# On a Ryzen 5 3500U, 3 threads: DWPose-s 62 ms per person (RTMW-l-m 249), yolox-nano 79 ms (tiny 219).
SMALL_MODES = {
    'dw-s': dict(det=_MM + 'yolox_nano_8xb8-300e_humanart-40f6f0d0.zip', det_input_size=(416, 416),
                 pose=_MM + 'rtmpose-s_simcc-ucoco_dw-ucoco_270e-256x192-3fd922c8_20230728.zip', pose_input_size=(192, 256)),
    'dw-t': dict(det=_MM + 'yolox_nano_8xb8-300e_humanart-40f6f0d0.zip', det_input_size=(416, 416),
                 pose=_MM + 'rtmpose-t_simcc-ucoco_dw-ucoco_270e-256x192-dcf277bf_20230728.zip', pose_input_size=(192, 256)),
}


POSE_BATCH = 8               # = the pose engine's trt_profile_max_shapes batch (crop_u8:8x...)


def trt_session(path, cache, batch_input=None, exclude=None, fp16=True):
    ort = _ort()
    opts = {'trt_fp16_enable': fp16, 'trt_engine_cache_enable': True, 'trt_engine_cache_path': cache,
            'trt_timing_cache_enable': True, 'trt_max_workspace_size': str(4 << 30)}
    if batch_input:
        name, h, w, lo, opt, hi = batch_input
        d = '%s:%dx3x%dx%d'
        opts.update(trt_profile_min_shapes=d % (name, lo, h, w), trt_profile_opt_shapes=d % (name, opt, h, w),
                    trt_profile_max_shapes=d % (name, hi, h, w))
    if exclude:
        opts['trt_op_types_to_exclude'] = exclude
    return ort.InferenceSession(path, providers=[('TensorrtExecutionProvider', opts), 'CUDAExecutionProvider'])


def u8_input_model(path, mean, std, out_dir):
    """A copy of an RTMPose ONNX model that takes uint8 HWC crops (N, H, W, 3) and does the
    float conversion, (x - mean) / std and HWC->CHW on the GPU (cached next to out_dir)."""
    import onnx
    from onnx import helper, TensorProto, numpy_helper
    dst = os.path.join(out_dir, os.path.basename(path).replace('.onnx', '.u8.onnx'))
    if os.path.exists(dst):
        return dst
    m = onnx.load(path)
    g = m.graph
    inp = g.input[0]
    old = inp.name
    dims = [d.dim_value if d.HasField('dim_value') else d.dim_param for d in inp.type.tensor_type.shape.dim]
    _, c, h, w = dims
    new_in = helper.make_tensor_value_info('crop_u8', TensorProto.UINT8, ['batch', h, w, c])
    g.initializer.extend([numpy_helper.from_array(np.asarray(mean, np.float32).reshape(1, 1, 1, 3), 'u8_mean'),
                          numpy_helper.from_array((1.0 / np.asarray(std, np.float32)).reshape(1, 1, 1, 3), 'u8_istd')])
    nodes = [helper.make_node('Cast', ['crop_u8'], ['u8_f'], to=TensorProto.FLOAT),
             helper.make_node('Sub', ['u8_f', 'u8_mean'], ['u8_c']),
             helper.make_node('Mul', ['u8_c', 'u8_istd'], ['u8_n']),
             helper.make_node('Transpose', ['u8_n'], [old], perm=[0, 3, 1, 2])]
    for n in reversed(nodes):
        g.node.insert(0, n)
    g.input.remove(inp)
    g.input.insert(0, new_in)
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    return dst


class GpuPose:
    def __init__(self, mode='balanced', det_every=3, max_people=2, cache='/var/lib/ci-sensing/trt_cache',
                 det_thr=0.5, kpt_thr=0.3, backend_trt=True, async_det=True, det_hz=10.0, device='cuda'):
        _ort()
        from rtmlib import Wholebody
        # device 'cpu': plain onnxruntime on the CPU, no TensorRT (boxes without an NVIDIA GPU)
        backend_trt = backend_trt and device == 'cuda'
        extra = SMALL_MODES.get(mode, {})
        wb = Wholebody(mode='balanced' if extra else mode, backend='onnxruntime', device=device, to_openpose=False, **extra)
        self.det, self.pose = wb.det_model, wb.pose_model
        self.det.score_thr = det_thr                     # (was: kept rtmlib's own default)
        if device == 'cpu':
            # rtmlib's sessions each take every core and spin while idle; with the detector thread,
            # the pose loop and the Kinect bridge all on one CPU that thrashes (~0.6 s per pose run).
            # Fixed budgets, no spinning: POSE_THREADS for the pose model, DET_THREADS for the detector.
            ort = _ort()
            def cpu_session(path, n):
                so = ort.SessionOptions()
                so.intra_op_num_threads, so.inter_op_num_threads = n, 1
                so.add_session_config_entry('session.intra_op.allow_spinning', '0')
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                return ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
            self.det.session = cpu_session(self.det.onnx_model, int(os.environ.get('DET_THREADS', 2)))
            self.pose.session = cpu_session(self.pose.onnx_model, int(os.environ.get('POSE_THREADS', 3)))
        self.u8 = False
        if backend_trt:
            os.makedirs(cache, exist_ok=True)
            self.det.session = trt_session(self.det.onnx_model, cache, exclude='TopK,NonMaxSuppression')
            h, w = self.pose.model_input_size[1], self.pose.model_input_size[0]
            u8 = u8_input_model(self.pose.onnx_model, self.pose.mean, self.pose.std, cache)
            ort = _ort()
            opts = {'trt_fp16_enable': True, 'trt_engine_cache_enable': True, 'trt_engine_cache_path': cache,
                    'trt_timing_cache_enable': True, 'trt_max_workspace_size': str(4 << 30),
                    'trt_profile_min_shapes': 'crop_u8:1x%dx%dx3' % (h, w),
                    'trt_profile_opt_shapes': 'crop_u8:4x%dx%dx3' % (h, w),
                    'trt_profile_max_shapes': 'crop_u8:8x%dx%dx3' % (h, w)}
            self.pose.session = ort.InferenceSession(u8, providers=[('TensorrtExecutionProvider', opts), 'CUDAExecutionProvider'])
            self.u8 = True
        self.pose_in = self.pose.session.get_inputs()[0].name
        self.pose_out = [o.name for o in self.pose.session.get_outputs()]
        self.det_every, self.max_people, self.kpt_thr = det_every, max_people, kpt_thr
        self.tracks = {}            # camera index -> list of xyxy boxes from the last keypoints
        self.mean = np.asarray(self.pose.mean, np.float32).reshape(1, 1, 3) if self.pose.mean is not None else None
        self.istd = (1.0 / np.asarray(self.pose.std, np.float32)).reshape(1, 1, 3) if self.pose.std is not None else None
        self.n = 0
        self.last_timing = {}
        # async detector: a background thread re-detects each camera in turn from its
        # latest frame; the pose loop picks the boxes up when they arrive
        self.async_det = async_det
        self._latest = {}           # camera -> latest frame handed in
        self._fresh = {}            # camera -> boxes from the detector not yet used
        self._lock = threading.Lock()
        self.det_events = []
        self._wake = threading.Event()
        self.det_runs = 0
        self.det_hz = det_hz
        self._stop = threading.Event()
        self._thread = None
        if async_det:
            self._thread = threading.Thread(target=self._det_loop, daemon=True)
            self._thread.start()

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def _det_loop(self):
        ci = 0
        nxt = time.perf_counter()
        while not self._stop.is_set():
            # at most det_hz detector runs per second in total (cameras take turns)
            nxt += 1.0 / self.det_hz
            delay = nxt - time.perf_counter()
            if delay > 0:
                self._stop.wait(delay)
            else:
                nxt = time.perf_counter()
            self._wake.wait(0.1)
            with self._lock:
                cams = sorted(self._latest)
                if not cams:
                    continue
                ci = cams[(cams.index(ci) + 1) % len(cams)] if ci in cams else cams[0]
                img = self._latest[ci]
            d0 = time.time()
            boxes = self._detect(img)
            with self._lock:
                self._fresh[ci] = boxes
                self.det_runs += 1
                self.det_events.append((ci, d0, time.time(), len(boxes)))   # for timing plots (drained by the caller)
                del self.det_events[:-50]

    # ---------------------------------------------------------------- stages
    def _detect(self, img):
        x, ratio = self.det.preprocess(img)
        out = self.det.inference(x)[0]
        boxes = self.det.postprocess(out, ratio)
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        if len(boxes) > self.max_people:            # keep the largest (closest) people
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            boxes = boxes[np.argsort(-area)[:self.max_people]]
        return list(boxes)

    def _boxes_from_kpts(self, kpts, scores, shape):
        boxes = []
        H, W = shape[:2]
        for k, s in zip(kpts, scores):
            ok = s[COCO_BODY] > self.kpt_thr
            if ok.sum() < 6:
                continue
            p = k[COCO_BODY][ok]
            x0, y0 = p.min(0); x1, y1 = p.max(0)
            cx, cy, bw, bh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * 1.15, (y1 - y0) * 1.15
            boxes.append(np.array([max(cx - bw / 2, 0), max(cy - bh / 2, 0), min(cx + bw / 2, W), min(cy + bh / 2, H)], np.float32))
        return boxes

    def _prep(self, img, bbox):
        """rtmlib's RTMPose.preprocess (same affine crop), normalised in float32, CHW."""
        from rtmlib.tools.pose_estimation.pre_processings import bbox_xyxy2cs, top_down_affine
        center, scale = bbox_xyxy2cs(np.asarray(bbox), padding=1.25)
        crop, scale = top_down_affine(self.pose.model_input_size, scale, center, img)
        if self.u8:                          # the model normalises on the GPU
            return np.ascontiguousarray(crop, np.uint8), center, scale
        x = crop.astype(np.float32)
        if self.mean is not None:
            x -= self.mean
            x *= self.istd
        return x.transpose(2, 0, 1), center, scale

    def __call__(self, images):
        t = {'det': 0.0, 'prep': 0.0, 'pose': 0.0, 'post': 0.0}
        crops, meta = [], []
        for ci, img in enumerate(images):
            boxes = self.tracks.get(ci, [])
            if self.async_det:
                with self._lock:
                    self._latest[ci] = img
                    fresh = self._fresh.pop(ci, None)
                self._wake.set()
                if fresh is not None and len(fresh) >= len(boxes):
                    boxes = fresh                     # re-seed from the detector
                if not boxes and self.n == 0:         # very first frame only: wait for a detection
                    t0 = time.perf_counter()
                    boxes = self._detect(img)
                    t['det'] += (time.perf_counter() - t0) * 1000
                # otherwise never block: a person first seen by the detector thread enters
                # on the next frame (<= 1 frame late), and an empty room costs nothing here
            elif (self.n + ci) % self.det_every == 0 or len(boxes) < self.max_people:
                t0 = time.perf_counter()
                boxes = self._detect(img)
                t['det'] += (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            for b in boxes:
                x, center, scale = self._prep(img, b)
                crops.append(x)
                meta.append((ci, center, scale))
            t['prep'] += (time.perf_counter() - t0) * 1000
        results = {ci: ([], []) for ci in range(len(images))}
        if crops:
            t0 = time.perf_counter()
            batch = np.stack(crops) if self.u8 else np.ascontiguousarray(np.stack(crops), np.float32)
            # The TensorRT engine's profile takes at most POSE_BATCH crops per run; two Kinects with up
            # to 6 people each make up to 12, and 9+ used to kill the service (setInputShape:
            # satisfyProfile, [9,256,192,3] vs max 8). Run it in chunks instead of rebuilding the engine.
            outs = [self.pose.session.run(self.pose_out, {self.pose_in: batch[i:i + POSE_BATCH]})
                    for i in range(0, len(batch), POSE_BATCH)]
            sx = np.concatenate([o[0] for o in outs]); sy = np.concatenate([o[1] for o in outs])
            t['pose'] = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            for j, (ci, center, scale) in enumerate(meta):
                k, s = self.pose.postprocess([sx[j:j + 1], sy[j:j + 1]], center, scale)
                results[ci][0].append(k[0]); results[ci][1].append(s[0])
            t['post'] = (time.perf_counter() - t0) * 1000
        out = []
        for ci, img in enumerate(images):
            k = np.array(results[ci][0]).reshape(-1, 133, 2)
            s = np.array(results[ci][1]).reshape(-1, 133)
            keep = dedupe(k, s, self.kpt_thr)          # two boxes that converged on one person
            k, s = k[keep], s[keep]
            self.tracks[ci] = self._boxes_from_kpts(k, s, img.shape)
            out.append((k, s))
        self.n += 1
        t['total'] = sum(t.values())
        self.last_timing = t
        return out
