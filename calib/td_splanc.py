# /project1/splanc (kinect-splanc): registers a Splanc fixture's LED map to the Kinect,
# then lights the fixture from your hands.
#
# Survey: the fixture runs kinect_hand_light.fx in mode 1 and blinks every LED's index
# as a Gray code, each bit followed by its inverse (the Splanc mapping pattern), one
# step per OSC message. The Kinect stays still. At every pixel the fixture lights,
# the bits name an LED and the point cloud gives its 3D position. The fixture's
# existing map (exported from Splanc) is registered to those points with a RANSAC
# fit: the map isn't re-solved, only its pose in the Kinect's frame.
#
# Decoding is soft because a diffuser spreads each LED over many pixels and mixes
# neighbours: every lit pixel's bit vector is matched against every LED's code and
# goes to the best match (when it clearly beats the runner-up). The fit allows one
# uniform scale: Kinect v2 time of flight reads translucent plastic too far, which
# looks like the fixture being a few percent larger. Scalemodel says how to read it.
#
# Light: every frame the pose component's palms (Kinect camera space) are moved into
# the map's frame and sent to the fixture as /a and /b (one OSC message per datagram;
# the firmware ignores bundles). The fixture shades the capsule between them itself.
#
# File-synced into the COMP's 'splanc' Text DAT. Pure functions (OSC, decode, fit)
# don't touch TouchDesigner, so they can be tested outside it.
import json, math, os, socket, struct, subprocess, threading, time, traceback
import numpy as np

# TouchDesigner's numpy uses Apple Accelerate for `@`, which has raised spurious
# floating-point flags here and once returned NaN. Everything below multiplies with
# einsum (no BLAS) instead.


def _mm(a, b):
    """a @ b for 2-D a, b without BLAS."""
    return np.einsum('ij,jk->ik', np.asarray(a, np.float64), np.asarray(b, np.float64))


def _apply(P, R):
    """Rows of P times R^T (each point rotated by R), without BLAS."""
    return np.einsum('...j,ij->...i', np.asarray(P, np.float64), np.asarray(R, np.float64))


def _apply_t(P, R):
    """Rows of P times R (each point rotated by R^T), without BLAS."""
    return np.einsum('...j,ji->...i', np.asarray(P, np.float64), np.asarray(R, np.float64))

DW, DH = 512, 424
HDR = 256
CW, CH = 1920, 1080
REG_OFF = HDR + CW * CH * 4 + 2 * DW * DH * 4
PTS_OFF = REG_OFF + DW * DH * 4
SHM_TOTAL = PTS_OFF + DW * DH * 16
MAP_OFF = SHM_TOTAL                       # bridge v3+: depth -> colour pixel index (int32), flag @120


# ------------------------------------------------------------------ OSC
def _ostr(s):
    b = s.encode('ascii')
    return b + b'\0' * (4 - len(b) % 4)


def osc_msg(addr, vals):
    vals = [float(v) for v in vals]
    return _ostr(addr) + _ostr(',' + 'f' * len(vals)) + struct.pack('>%df' % len(vals), *vals)


# ------------------------------------------------------------------ map
def load_map(path, with_mapped=False):
    """Splanc export_map CSV -> (N, 3) positions in metres, in LED index order (and,
    with_mapped, whether each LED was really mapped rather than interpolated)."""
    a = np.genfromtxt(path, delimiter=',', skip_header=1)
    a = a[np.argsort(a[:, 0])]
    P = a[:, 1:4].astype(np.float64)
    if with_mapped:
        return P, (a[:, 4] > 0.5) if a.shape[1] > 4 else np.ones(len(a), bool)
    return P


# ------------------------------------------------------------------ survey pattern
def survey_steps(nled):
    """(name, scode) per step. scode = (h = 2^bit, invert, solid (0 code, 1 on, 2 off), 0)."""
    bits = max(1, int(math.ceil(math.log2(max(nled, 2)))))
    steps = [('off', (1, 0, 2, 0)), ('on', (1, 0, 1, 0))]
    for k in range(bits - 1, -1, -1):
        h = float(2 ** k)
        steps += [('b%d' % k, (h, 0, 0, 0)), ('b%d~' % k, (h, 1, 0, 0))]
    return steps, bits


def gray_bit(idx, k):
    """What the effect shows for LED idx at bit k (its Gray code's bit k)."""
    h = 2.0 ** k
    return (((idx + h) / (4.0 * h)) % 1.0) >= 0.5


def gray_to_index(g):
    """g: (B, ...) bool with g[k] = Gray bit k -> binary index."""
    B = g.shape[0]
    b = g[B - 1].copy()
    idx = b.astype(np.int64) << (B - 1)
    for k in range(B - 2, -1, -1):
        b = b ^ g[k]
        idx |= b.astype(np.int64) << k
    return idx


def decode(imgs, bits, nled, thresh, minconf):
    """imgs: name -> (H, W) brightness. Returns (index map, -1 where undecided), contrast."""
    on, off = imgs['on'], imgs['off']
    contrast = on - off
    g = np.zeros((bits,) + on.shape, bool)
    conf = np.full(on.shape, np.inf, np.float32)
    for k in range(bits):
        d = imgs['b%d' % k] - imgs['b%d~' % k]
        g[k] = d > 0
        conf = np.minimum(conf, np.abs(d) / np.maximum(contrast, 1.0))
    idx = gray_to_index(g)
    ok = (contrast > thresh) & (conf >= minconf) & (idx < nled)
    return np.where(ok, idx, -1), contrast


def led_codes(nled, bits):
    return np.array([[1.0 if gray_bit(i, k) else -1.0 for k in range(bits)] for i in range(nled)])


def _wmedian(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return x[o][min(int(np.searchsorted(c, c[-1] * 0.5)), len(x) - 1)]


def best_two(D, nled, bits):
    """Per pixel (columns of D, bits x npix): the best-matching LED, its score and the
    runner-up's score (score = code . d / |d|_1). Small fixtures: exhaustive. Large ones
    (thousands of LEDs, where nled x npix doesn't fit in memory): the best code is the sign
    pattern of d itself (score 1) when that pattern is an LED's code, and the runner-up is
    one bit flip away, the weakest bit (score 1 - 2 min|d_k| / |d|_1)."""
    if nled * D.shape[1] <= 40_000_000:
        score = np.einsum('lk,kp->lp', led_codes(nled, bits), D) / (np.abs(D).sum(0) + 1e-6)
        top = np.argpartition(-score, 1, axis=0)[:2]
        a = np.arange(score.shape[1])
        s0, s1 = score[top[0], a], score[top[1], a]
        return np.where(s0 >= s1, top[0], top[1]), np.maximum(s0, s1), np.minimum(s0, s1)
    w = (1 << np.arange(bits)).astype(np.int64)
    codes = (led_codes(nled, bits) > 0).astype(np.int64) @ w
    lut = np.full(1 << bits, -1, np.int64); lut[codes] = np.arange(nled)
    first = lut[(D > 0).astype(np.int64).T @ w]
    A = np.abs(D); n1 = A.sum(0) + 1e-6
    best = np.where(first >= 0, A.sum(0) / n1, -1.0)
    second = 1.0 - 2.0 * A.min(0) / n1
    return np.maximum(first, 0), best, second


def decode_soft(imgs, bits, nled, pts, thresh=20.0, tau=0.35, margin=0.04, minpix=4, spread=0.03, power=4):
    """Each lit pixel goes to the LED whose code best matches its bit vector (score =
    code . d / |d|_1, 1 = perfect) if the score beats tau and the runner-up by margin.
    Per LED: contrast- and score-weighted 3D centre and pixel centroid.
    Returns idxmap (H, W; -1 = none), ids, cam (N, 3), pix (N, 2), npix."""
    on, off = imgs['on'], imgs['off']
    c = on - off
    lit = (c > thresh) & (pts[..., 3] > 0.5)
    ys, xs = np.nonzero(lit)
    idxmap = np.full(on.shape, -1, np.int64)
    empty = (idxmap, np.zeros(0, int), np.zeros((0, 3)), np.zeros((0, 2)), np.zeros(0, int))
    if len(ys) == 0:
        return empty
    D = np.stack([(imgs['b%d' % k] - imgs['b%d~' % k])[ys, xs] for k in range(bits)])
    D = D.astype(np.float64)
    first, best, second = best_two(D, nled, bits)
    good = (best > tau) & (best - second > margin)
    idxmap[ys[good], xs[good]] = first[good]
    P3 = pts[ys, xs, :3].astype(np.float64)
    out_id, out_p, out_px, out_n = [], [], [], []
    for i in np.unique(first[good]):
        m = good & (first == i)
        if m.sum() < minpix:
            continue
        w = c[ys[m], xs[m]] * best[m] ** power
        q = P3[m]
        med = np.array([_wmedian(q[:, k], w) for k in range(3)])
        keep = np.linalg.norm(q - med, axis=1) < spread
        if keep.sum() < minpix:
            continue
        ww = w[keep]
        out_id.append(int(i))
        out_p.append((q[keep] * ww[:, None]).sum(0) / ww.sum())
        out_px.append(((xs[m][keep] * ww).sum() / ww.sum(), (ys[m][keep] * ww).sum() / ww.sum()))
        out_n.append(int(keep.sum()))
    if not out_id:
        return empty
    return idxmap, np.array(out_id), np.array(out_p), np.array(out_px), np.array(out_n)


def decode_colour(col, bits, nled, pts, thresh=20.0, tau=0.35, margin=0.04, minpix=4, spread=0.03,
                  power=4, blob_px=12.0, r_px=6.0):
    """decode_soft at the colour camera's resolution, about 3x finer than the depth
    grid: at 1.5 m or more the LEDs of a diffused fixture sit 3 to 4 depth pixels apart
    and every depth pixel mixes several of them. Each LED is decoded and centred in the
    full-resolution colour crop; its 3D position comes from the depth pixels whose
    bridge colour-map position falls within r_px of that centre (nearest surface).
    col = dict(imgs={name: crop}, crop=(y0, y1, x0, x1), cmap=(DH, DW) int32).
    Returns ids, cam (N, 3), pix (N, 2 colour px), npix."""
    empty = (np.zeros(0, int), np.zeros((0, 3)), np.zeros((0, 2)), np.zeros(0, int))
    imgs, cmap = col.get('imgs') or {}, col.get('cmap')
    need = ['on', 'off'] + ['b%d' % k for k in range(bits)] + ['b%d~' % k for k in range(bits)]
    if cmap is None or any(k not in imgs for k in need):
        return empty                    # a pattern got no colour frame: use the depth decode
    y0, y1, x0, x1 = col['crop']
    c = imgs['on'] - imgs['off']
    lit = c > thresh
    ys, xs = np.nonzero(lit)
    if len(ys) == 0:
        return empty
    D = np.stack([(imgs['b%d' % k] - imgs['b%d~' % k])[ys, xs] for k in range(bits)]).astype(np.float64)
    first, best, second = best_two(D, nled, bits)
    good = (best > tau) & (best - second > margin)
    # depth pixels that land in (or near) the crop, by their colour-map position
    valid = (cmap >= 0) & (pts[..., 3] > 0.5)
    di = np.flatnonzero(valid)
    cm = cmap.ravel()[di]
    cu = (cm % CW).astype(np.float64) - x0
    cv = (cm // CW).astype(np.float64) - y0
    inside = (cu > -20) & (cu < x1 - x0 + 20) & (cv > -20) & (cv < y1 - y0 + 20)
    cu, cv = cu[inside], cv[inside]
    P3 = pts.reshape(-1, 4)[di[inside], :3].astype(np.float64)
    out_id, out_p, out_px, out_n = [], [], [], []
    for i in np.unique(first[good]):
        m = good & (first == i)
        if m.sum() < minpix:
            continue
        mx, my = xs[m].astype(np.float64), ys[m].astype(np.float64)
        w = c[ys[m], xs[m]] * best[m] ** power
        keep = np.hypot(mx - _wmedian(mx, w), my - _wmedian(my, w)) < blob_px
        if keep.sum() < minpix:
            continue
        ww = w[keep]
        u, v = (mx[keep] * ww).sum() / ww.sum(), (my[keep] * ww).sum() / ww.sum()
        d2 = (cu - u) ** 2 + (cv - v) ** 2
        near = d2 < r_px ** 2
        if not near.any():
            near = d2 < (2.5 * r_px) ** 2
            if not near.any():
                continue
        q = P3[near]
        q = q[q[:, 2] < q[:, 2].min() + spread]
        out_id.append(int(i))
        out_p.append(np.median(q, axis=0))
        out_px.append((u + x0, v + y0))
        out_n.append(int(keep.sum()))
    if not out_id:
        return empty
    return np.array(out_id), np.array(out_p), np.array(out_px), np.array(out_n)


def colour_crop(on, off, thresh=15.0, pad=80):
    """(y0, y1, x0, x1) around the lit fixture in a full colour frame, or None."""
    d = on - off
    if not np.isfinite(d).all() or d.max() < thresh:
        return None
    ys, xs = np.nonzero(d > max(thresh, 0.3 * float(d.max())))
    if len(ys) < 10:
        return None
    y0, y1 = np.percentile(ys, [1, 99]).astype(int)
    x0, x1 = np.percentile(xs, [1, 99]).astype(int)
    return (max(y0 - pad, 0), min(y1 + pad, CH), max(x0 - pad, 0), min(x1 + pad, CW))


def led_points(idxmap, pts, minpix=3, spread=0.03):
    """Per decoded LED: the median camera-space position of its pixels (after
    dropping pixels more than `spread` m from the first median) and its pixel centroid.
    Returns ids (N,), cam (N, 3), pix (N, 2), npix (N,)."""
    ys, xs = np.nonzero(idxmap >= 0)
    ids = idxmap[ys, xs]
    P = pts[ys, xs]
    good = P[:, 3] > 0.5
    ys, xs, ids, P = ys[good], xs[good], ids[good], P[good, :3].astype(np.float64)
    order = np.argsort(ids, kind='stable')
    ys, xs, ids, P = ys[order], xs[order], ids[order], P[order]
    uniq, start, count = np.unique(ids, return_index=True, return_counts=True)
    out_id, out_p, out_px, out_n = [], [], [], []
    for u, s, n in zip(uniq, start, count):
        if n < minpix:
            continue
        q = P[s:s + n]
        med = np.median(q, axis=0)
        keep = np.linalg.norm(q - med, axis=1) < spread
        if keep.sum() < minpix:
            continue
        out_id.append(int(u))
        out_p.append(np.median(q[keep], axis=0))
        out_px.append((float(xs[s:s + n][keep].mean()), float(ys[s:s + n][keep].mean())))
        out_n.append(int(keep.sum()))
    if not out_id:
        return np.zeros(0, int), np.zeros((0, 3)), np.zeros((0, 2)), np.zeros(0, int)
    return np.array(out_id), np.array(out_p), np.array(out_px), np.array(out_n)


# ------------------------------------------------------------------ registration
def fit_transform(P, Q, proper=True, scale=False):
    """Least squares Q ~ s R P + t with R orthogonal, det(R) = +1 (proper) or -1."""
    mp, mq = P.mean(0), Q.mean(0)
    X, Y = P - mp, Q - mq
    U, S, Vt = np.linalg.svd(_mm(X.T, Y))
    V = Vt.T
    d = np.sign(np.linalg.det(_mm(V, U.T))) or 1.0
    D = np.diag([1.0, 1.0, (1.0 if proper else -1.0) * d])
    R = _mm(_mm(V, D), U.T)
    s = float((S * np.diag(D)).sum() / max(float((X ** 2).sum()), 1e-12)) if scale else 1.0
    t = mq - s * _apply(mp, R)
    return R, t, s


def register(P, Q, thr=0.02, iters=1500, seed=0, scale=True, smin=0.8, smax=1.25):
    """Robust map (P) -> camera (Q) fit, Q ~ s R P + t (s = 1 unless scale). Both
    handednesses are tried: the Kinect's point cloud may be mirrored relative to the map."""
    n = len(P)
    if n < 4:
        return None
    rng = np.random.default_rng(seed)
    best = None
    for proper in (True, False):
        for _ in range(iters):
            i = rng.choice(n, 4, replace=False)
            R, t, sc = fit_transform(P[i], Q[i], proper, scale)
            if not (smin < sc < smax):
                continue
            res = np.linalg.norm(sc * _apply(P, R) + t - Q, axis=1)
            inl = res < thr
            c = int(inl.sum())
            m = float(res[inl].mean()) if c else 1e9
            if best is None or c > best[0] or (c == best[0] and m < best[1]):
                best = (c, m, proper, inl)
    if best is None or best[0] < 4:
        return None
    c, _, proper, inl = best
    for _ in range(6):
        R, t, sc = fit_transform(P[inl], Q[inl], proper, scale)
        res = np.linalg.norm(sc * _apply(P, R) + t - Q, axis=1)
        new = res < thr
        if new.sum() < 4 or np.array_equal(new, inl):
            break
        inl = new
    R, t, sc = fit_transform(P[inl], Q[inl], proper, scale)
    res = np.linalg.norm(sc * _apply(P, R) + t - Q, axis=1)
    return dict(R=R, t=t, s=sc, proper=bool(proper), inliers=inl, residuals=res,
                rms=float(np.sqrt((res[inl] ** 2).mean())), scale=sc)


def cam_to_map(R, t, q, s=1.0, model='depth'):
    """Kinect camera point -> map frame. The fit says observed = s R map + t.
    model 'depth': the Kinect reads the fixture too far (translucent plastic), so the
      fixture really sits at R map + t / s and true points (hands) map back rigidly;
    model 'map': the map's scale is off, so map = R^T (q - t) / s."""
    q = np.asarray(q, np.float64)
    if model == 'map':
        return _apply_t(q - t, R) / s
    return _apply_t(q - t / s, R)                         # R^T (q - t/s), R orthogonal


def map_to_cam(R, t, p, s=1.0):
    """Map points -> where the Kinect observes them (for drawing)."""
    return s * _apply(p, R) + t


def project(q, K):
    """Camera points (X, Y up, Z) -> depth image pixels (col, row), libfreenect2's model."""
    fx, fy, cx, cy = K
    z = np.maximum(q[..., 2], 1e-6)
    return np.stack([q[..., 0] * fx / z + cx - 0.5, -q[..., 1] * fy / z + cy - 0.5], -1)


# ------------------------------------------------------------------ Kinect shared memory
class KinectShm:
    def __init__(self):
        self.m = None
        self.path = None
        self.has_map = False

    def open(self, path):
        if self.m is not None and self.path == path:
            return True
        try:
            size = os.path.getsize(path)
            if size < SHM_TOTAL:
                return False
            n = SHM_TOTAL + DW * DH * 4 if size >= SHM_TOTAL + DW * DH * 4 else SHM_TOTAL
            m = np.memmap(path, dtype=np.uint8, mode='r', shape=(n,))
            self.has_map = n > SHM_TOTAL
            if bytes(m[0:4]) != b'K2TD':
                return False
            self.m, self.path = m, path
            return True
        except Exception:
            return False

    def u32(self, off):
        return int(np.frombuffer(self.m, np.uint32, 1, off)[0])

    def u64(self, off):
        return int(np.frombuffer(self.m, np.uint64, 1, off)[0])

    def colour_count(self):
        return self.u32(116)

    def depth_count(self):
        return self.u64(16)

    def intrinsics(self):
        return tuple(float(v) for v in np.frombuffer(self.m, np.float32, 4, 44))

    def grab_colour(self, crop=None):
        """(full-resolution brightness (CH, CW) f32, depth->colour map (DH, DW) i32 or
        None) or None."""
        for _ in range(20):
            s0 = self.u64(8)
            if s0 & 1:
                time.sleep(0.001)
                continue
            # copy raw first (a few ms), validate, then process: the bridge publishes
            # colour and depth separately, so the sequence moves every ~16 ms
            col = np.frombuffer(self.m, np.uint8, CW * CH * 4, HDR).reshape(CH, CW, 4)
            if crop is not None:
                y0, y1, x0, x1 = crop
                col = col[y0:y1, x0:x1]
            col = col.copy()
            cmap = None
            if self.has_map and self.u32(120) == 1:
                cmap = np.frombuffer(self.m, np.int32, DW * DH, MAP_OFF).reshape(DH, DW).copy()
            if self.u64(8) == s0:
                return col[..., :3].max(-1).astype(np.float32), cmap
        return None

    def grab(self):
        """(brightness (H, W) f32, registered (H, W, 4) u8, points (H, W, 4) f32) or None."""
        for _ in range(20):
            s0 = self.u64(8)
            if s0 & 1:
                time.sleep(0.001)
                continue
            reg = np.array(self.m[REG_OFF:REG_OFF + DW * DH * 4]).reshape(DH, DW, 4)
            pts = np.frombuffer(self.m, np.float32, DW * DH * 4, PTS_OFF).reshape(DH, DW, 4).copy()
            if self.u64(8) == s0:
                return reg[..., :3].max(-1).astype(np.float32), reg, pts
        return None


# ------------------------------------------------------------------ survey runner
class Survey:
    """Steps the fixture through the pattern and averages Kinect frames for each step."""

    def __init__(self, nled, settle, frames, level):
        self.steps, self.bits = survey_steps(nled)
        self.nled, self.settle, self.frames, self.level = nled, settle, frames, level
        self.i = -1
        self.imgs = {}
        self.acc = []
        self.pts_sum = np.zeros((DH, DW, 3), np.float64)
        self.pts_n = np.zeros((DH, DW), np.int32)
        self.t_step = 0.0
        self.resent = False
        self.last_col = -1
        self.error = None
        self.done = False
        self.use_colour = True          # also decode at colour resolution (decode_colour)
        self.col_imgs = {}
        self.col_acc = []
        self.crop = None
        self.cmap = None

    @property
    def progress(self):
        return max(self.i, 0) / float(len(self.steps))

    def points(self):
        p = np.zeros((DH, DW, 4), np.float32)
        ok = self.pts_n > 0
        p[ok, :3] = self.pts_sum[ok] / self.pts_n[ok, None]
        p[ok, 3] = 1.0
        return p

    def colour(self):
        """The colour-resolution survey for decode_colour, or None."""
        if not self.use_colour or self.crop is None or self.cmap is None:
            return None
        return dict(imgs=self.col_imgs, crop=self.crop, cmap=self.cmap)

    def _enter(self, i, now, send):
        self.i = i
        self.acc = []
        self.col_acc = []
        self.t_step = now
        self.resent = False
        send('/scode', self.steps[i][1])

    def step(self, now, shm, send):
        if self.done or self.error:
            return
        if self.i < 0:
            send('/mode', [1])
            send('/slevel', [self.level])
            self._enter(0, now, send)
            return
        name, code = self.steps[self.i]
        dt = now - self.t_step
        if not self.resent and dt > self.settle * 0.5:
            send('/scode', code)                  # in case a datagram was lost
            self.resent = True
        if dt < self.settle:
            return
        if dt > self.settle + 4.0:
            self.error = 'no Kinect colour frames during step %s' % name
            return
        col = shm.colour_count()
        if col == self.last_col:
            return
        g = shm.grab()
        if g is None:
            return
        self.last_col = col
        bright, _, pts = g
        self.acc.append(bright)
        ok = pts[..., 3] > 0.5
        self.pts_sum[ok] += pts[ok, :3]
        self.pts_n[ok] += 1
        if self.use_colour and getattr(shm, 'has_map', False):
            gc = shm.grab_colour(self.crop)
            if gc is not None:
                cg, cm = gc
                self.col_acc.append(cg)
                if cm is not None:
                    self.cmap = cm
        if len(self.acc) < self.frames:
            return
        self.imgs[name] = np.mean(self.acc, axis=0)
        if self.use_colour and self.col_acc:
            self.col_imgs[name] = np.mean(self.col_acc, axis=0)
            if name == 'on' and self.crop is None and 'off' in self.col_imgs:
                box = colour_crop(self.col_imgs['on'], self.col_imgs['off'])
                if box is None:
                    self.use_colour = False         # nothing lit in colour: depth grid only
                    self.col_imgs = {}
                else:
                    self.crop = box
                    y0, y1, x0, x1 = box
                    for k in ('on', 'off'):
                        self.col_imgs[k] = self.col_imgs[k][y0:y1, x0:x1].copy()
        if self.i + 1 < len(self.steps):
            self._enter(self.i + 1, now, send)
        else:
            self.done = True
            self.i = len(self.steps)


# ------------------------------------------------------------------ drawing
def _hue(h):
    h = (h % 1.0) * 6.0
    c = np.stack([np.abs(h - 3.0) - 1.0, 2.0 - np.abs(h - 2.0), 2.0 - np.abs(h - 4.0)], -1)
    return np.clip(c, 0.0, 1.0)


def _dots(img, px, col, r):
    if len(px) == 0:
        return
    xi = np.round(px[:, 0]).astype(int)
    yi = np.round(px[:, 1]).astype(int)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy > r * r + r:
                continue
            x, y = xi + dx, yi + dy
            m = (x >= 0) & (x < DW) & (y >= 0) & (y < DH)
            img[y[m], x[m]] = col


def _ring(img, c, r, col):
    a = np.linspace(0, 2 * np.pi, max(int(r * 8), 24), endpoint=False)
    _dots(img, np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], -1), col, 0)


def _line(img, a, b, col):
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]), 1)) + 1
    t = np.linspace(0.0, 1.0, n)[:, None]
    _dots(img, np.asarray(a) + (np.asarray(b) - np.asarray(a)) * t, col, 1)


def draw_view(reg, idxmap, nled, leds_px, map_px, palms_px, show_decode=True, rays=(), labels=()):
    """Registered colour, dimmed, with: decoded pixels tinted by LED index, decoded
    LED centres (green), the registered map projected back (magenta), and each
    person's palms (rings) and laser rays in their colour. palms_px: [(pixel, colour)],
    rays: [(pixels, colour)], labels: [(pixel, text)]. Rows flipped for TouchDesigner."""
    img = reg[..., [2, 1, 0]].astype(np.float32) * (0.55 / 255.0)          # BGRX -> RGB
    if show_decode and idxmap is not None:
        m = idxmap >= 0
        if m.any():
            img[m] = img[m] * 0.4 + _hue(idxmap[m] / float(max(nled, 1))) * 0.6
    if map_px is not None:
        # one registered map, or a list of (pixels, colour) for every fixture
        for mp, mcol in ([(map_px, (1.0, 0.2, 0.9))] if isinstance(map_px, np.ndarray) else map_px):
            _dots(img, mp, mcol, 0)
    if leds_px is not None:
        _dots(img, leds_px, (0.2, 1.0, 0.3), 1)
    for p, col in palms_px:
        _ring(img, p, 7, col)
    for seg, col in rays:
        _dots(img, seg, col, 1)
    rgba = np.concatenate([np.clip(img, 0, 1), np.ones((DH, DW, 1), np.float32)], -1)
    out = np.ascontiguousarray((rgba * 255).astype(np.uint8))
    if labels:
        import cv2
        for (x, y), txt in labels:
            if txt and 0 <= x < DW and 0 <= y < DH:
                cv2.putText(out, txt, (int(x) + 10, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0, 255), 3, cv2.LINE_AA)
                cv2.putText(out, txt, (int(x) + 10, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255, 255), 1, cv2.LINE_AA)
    return np.ascontiguousarray(out[::-1])


# ------------------------------------------------------------------ gestures
FINGERS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))   # index..pinky
GESTURES = ('point', 'open', 'fist')


def finger_shape(w):
    """w: (21, 3) MediaPipe world landmarks. Per finger (index..pinky):
    ext:  0..1, straight and reaching out from the wrist;
    curl: 0..1, folded into the palm (a relaxed, half-bent finger is neither).
    From straightness (tip-to-knuckle distance over the finger's length) and reach
    (wrist-to-tip over wrist-to-middle-joint), in metric 3D so the viewing angle
    doesn't matter."""
    w = np.asarray(w, np.float64)
    ext, curl = np.zeros(4), np.zeros(4)
    for i, (m, pj, d, t) in enumerate(FINGERS):
        chain = (np.linalg.norm(w[pj] - w[m]) + np.linalg.norm(w[d] - w[pj]) + np.linalg.norm(w[t] - w[d]))
        straight = np.linalg.norm(w[t] - w[m]) / max(chain, 1e-6)
        reach = np.linalg.norm(w[t] - w[0]) / max(np.linalg.norm(w[pj] - w[0]), 1e-6)
        ext[i] = np.clip((straight - 0.62) / 0.26, 0, 1) * np.clip((reach - 1.0) / 0.25, 0, 1)
        curl[i] = max(np.clip((0.62 - straight) / 0.2, 0, 1), np.clip((1.0 - reach) / 0.12, 0, 1))
    return ext, curl


def finger_extension(w):
    return finger_shape(w)[0]


def finger_shape_2d(xy):
    """finger_shape on the image landmarks (21 x 2 pixels). In the image, a finger
    pointing across the view is unmistakable even when the hand model's 3D world
    landmarks fold it; a finger pointing at the camera looks short here instead."""
    xy = np.asarray(xy, np.float64)
    w3 = np.c_[xy, np.zeros(len(xy))]
    return finger_shape(w3)


def gesture_evidence(w, xy=None):
    """Per-frame evidence 0..1 for point (index out, middle/ring/pinky folded), open
    (all four out) and fist (all four folded), from the metric 3D landmarks w and,
    when given, the image landmarks xy: a finger counts as out if either view says
    so, folded (for pointing) if either says so. A fist uses 3D only (fingers
    pointing at the camera look folded in the image)."""
    e, c = finger_shape(w)
    e3, c3 = e, c
    if xy is not None and np.abs(xy).sum() > 0:
        e2, c2 = finger_shape_2d(xy)
        e = np.maximum(e, e2)
        c = np.maximum(c, c2)
    point = e[0] * c[1] * np.sqrt(c[2] * c[3])
    opn = float(np.prod(e) ** 0.25)
    fist = float(np.prod(c3) ** 0.25) * (1.0 - float(e[0]))
    return dict(point=float(point), open=opn, fist=fist), e


class GestureState:
    """Evidence smoothed over time with hysteresis: a gesture starts when its smoothed
    evidence passes `on` and ends when it falls below `off`. While the hand isn't
    seen (no evidence) the state is held for `hold` seconds before it decays, so a
    hand the detector only catches every few frames still builds up a gesture."""

    def __init__(self, hold=0.6):
        self.acc = dict((g, 0.0) for g in GESTURES)
        self.state = None
        self.hold = hold
        self.unseen = 0.0

    def update(self, ev, dt, rate, on, off):
        if ev is None:
            self.unseen += max(dt, 0.0)
            if self.unseen < self.hold:
                return self.state
        else:
            self.unseen = 0.0
        a = 1.0 - math.exp(-rate * max(dt, 0.0))
        for g in GESTURES:
            self.acc[g] += ((ev.get(g, 0.0) if ev else 0.0) - self.acc[g]) * a
        if self.state is not None and self.acc[self.state] < off:
            self.state = None
        best = max(GESTURES, key=lambda g: self.acc[g])
        if self.acc[best] > on and (self.state is None or self.acc[best] > self.acc[self.state] + 0.15):
            self.state = best
        return self.state


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else None


def _pixray(px, K):
    """Camera-space direction through a depth-image pixel (libfreenect2's model, Y up)."""
    fx, fy, cx, cy = K
    return np.array([(px[0] + 0.5 - cx) / fx, -(px[1] + 0.5 - cy) / fy, 1.0])


RAY_HOLD = 0.6            # s a pointing ray is held, unchanged, while lock is lost


def finger_ray(world, xy, palm, p3, k, weights, K):
    """Pointing ray for hand k in camera space: (origin, unit direction) or None.

    The finger's direction in the image (index knuckle -> tip, from the colour-camera
    landmarks) is accurate; its tilt toward or away from the camera is not (the hand
    model's finger depth is a guess, and depth at a fingertip often hits whatever is
    behind it). So the ray is kept in the plane through the camera that contains the
    finger's image line, and its tilt within that plane comes from a coarse 3D
    direction: the hand model's wrist-to-tip, the forearm (elbow to wrist) and the
    elbow-to-palm line, weighted by weights = (model, forearm, elbow-palm). It starts
    at the index knuckle's pixel, at the palm's measured depth."""
    if palm is None:
        return None
    r5 = _pixray(xy[5], K)
    o = r5 * (float(palm[2]) / r5[2])
    cues = []
    dw = _unit(np.array([world[8, 0] - world[0, 0], -(world[8, 1] - world[0, 1]), world[8, 2] - world[0, 2]]))
    if dw is not None and np.abs(world).sum() > 0:
        cues.append((weights[0], dw))
    e, wr = (13, 15) if k == 0 else (14, 16)
    if p3[e, 3] > 0.5 and p3[wr, 3] > 0.5:
        da = _unit(p3[wr, :3].astype(np.float64) - p3[e, :3])
        if da is not None:
            cues.append((weights[1], da))
    if p3[e, 3] > 0.5:
        dp = _unit(np.asarray(palm, np.float64)[:3] - p3[e, :3])
        if dp is not None:
            cues.append((weights[2], dp))
    if not cues or sum(wt for wt, _ in cues) <= 0:
        return None
    coarse = _unit(sum(wt * v for wt, v in cues))
    if coarse is None:
        return None
    n = _unit(np.cross(_pixray(xy[5], K), _pixray(xy[8], K)))
    if n is None:                                  # finger seen end-on: no image line
        return o, coarse
    d = _unit(coarse - float(coarse @ n) * n)
    if d is None:
        return o, coarse
    ahead = r5 + d * 0.05 * float(np.linalg.norm(r5))
    img = np.array([ahead[0] / ahead[2] - r5[0] / r5[2], -(ahead[1] / ahead[2] - r5[1] / r5[2])])
    if float(img @ (np.asarray(xy[8]) - np.asarray(xy[5]))) < 0:
        d = -d                                     # point from the knuckle toward the tip
    return o, d


def aim_assist(o, d, target, cone_deg, strength):
    """Pull a ray toward `target` when it points within cone_deg of it: the angle to
    the target shrinks by `strength` (0 off, 1 locked on), so the beam still follows
    the finger but small pointing errors don't miss the fixture."""
    to = _unit(np.asarray(target, np.float64) - o)
    if to is None or strength <= 0:
        return d
    c = float(np.clip(d @ to, -1.0, 1.0))
    th = math.acos(c)
    if th >= math.radians(cone_deg) or th < 1e-6:
        return d
    # fade the assist out toward the edge of the cone so the beam doesn't jump there
    f = strength * (1.0 - (th / math.radians(cone_deg)) ** 2)
    new = th * (1.0 - f)
    axis = _unit(d - c * to)
    if axis is None:
        return d
    return _unit(to * math.cos(new) + axis * math.sin(new))


# ================================================================== TouchDesigner side
_shm = KinectShm()
_sock = None
_addr = None              # resolved (ip, port)
_resolving = False
_survey = None
_map = None
_map_mapped = None        # (N,) bool: LED position measured (not interpolated)
_map_path = None
_cal = None               # dict(R, t, ...)
_decoded = None           # dict(idxmap, ids, cam, pix)
_deploy = None            # (Popen, log path)
NSLOTS = 2                # people the fixture effect can show at once


class PersonState:
    """Live state of one tracked person (keyed by the tracker's person id)."""

    def __init__(self, pid, colour):
        self.id, self.colour = pid, colour
        self.g = [GestureState(), GestureState()]
        self.gest = [None, None]
        self.glow = [False, False]
        self.ray = [None, None]
        self.ray_seen = [0.0, 0.0]
        self.ema = [None, None]
        self.seen = [0.0, 0.0]
        self.palms = [None, None]
        self.evs = [None, None]
        self.present = False
        self.fid = 0                    # face identity (0 = not known yet)
        self.t_active = -1e9            # last time pointing or glowing (for light slots)
        self.last_ab = (np.zeros(3), np.zeros(3))

    @property
    def name(self):
        return ('F%d' % self.fid) if self.fid else ('P%d?' % self.id)


_people = {}              # person id -> PersonState
_live = dict(last=0.0, mode_sent=False, flags={}, flags_t=0.0, params={}, rr=0, t_prev=0.0,
             slots=[None] * NSLOTS, sent={}, sent_t=0.0)
_dbg = None               # open file while a decision log is being written


def debug_log(path=None):
    """Start (path) or stop (None) a per-frame JSON-lines log of every person's gesture
    and laser decisions: evidence, smoothed state, ray (camera and map frames), whether
    the beam touches any of the fixture's LEDs, and the effect slot."""
    global _dbg
    if _dbg is not None:
        _dbg.close()
        _dbg = None
    if path:
        _dbg = open(path, 'w')


def _log_frame(now, body):
    if _dbg is None:
        return
    rec = dict(t=round(now, 4), seq=None if body is None else int(body['seq']), slots=_live['slots'], people=[])
    for pid, ps in _people.items():
        pr = dict(id=pid, colour=ps.colour, present=ps.present, hands=[])
        for k in (0, 1):
            h = dict(ev=ps.evs[k], acc={g: round(v, 3) for g, v in ps.g[k].acc.items()},
                     state=ps.gest[k], glow=ps.glow[k])
            r = ps.ray[k]
            if r is not None and _cal is not None and _map is not None:
                c = _comp()
                o = cam_to_map(_cal['R'], _cal['t'], r[0], _cal['s'], c.par.Scalemodel.eval())
                d = _apply_t(r[1], _cal['R'])
                v = _map - o
                tt = v @ d
                dist = np.linalg.norm(v - np.outer(tt, d), axis=1)
                h['ray_map'] = [np.round(o, 4).tolist(), np.round(d, 4).tolist()]
                h['beam_leds'] = int(((tt > 0) & (dist < c.par.Laserwidth.eval())).sum())
                h['miss_m'] = round(float(dist[tt > 0].min()), 4) if (tt > 0).any() else None
            pr['hands'].append(h)
        rec['people'].append(pr)
    _dbg.write(json.dumps(rec) + '\n')


view = None
last_send = {}


def _comp():
    return me.parent()


def _set(name, value):
    p = getattr(_comp().par, name)
    if p.eval() != value:
        p.val = value


def _status(s):
    _set('Status', s)


def _resolve(host, port):
    global _addr, _resolving
    try:
        ip = socket.gethostbyname(host)
        _addr = (ip, port)
    except Exception:
        _addr = None
    _resolving = False


def _target():
    """(ip, port) for the fixture, resolving its name off the main thread."""
    global _resolving, _addr
    c = _comp()
    host, port = c.par.Host.eval().strip(), int(c.par.Port.eval())
    key = (host, port)
    if _target.key != key:
        _target.key = key
        _addr = None
    if _addr is None and not _resolving and host:
        _resolving = True
        threading.Thread(target=_resolve, args=(host, port), daemon=True).start()
    return _addr


_target.key = None


def send(addr, vals):
    global _sock
    vals = [float(v) for v in vals]
    if not all(math.isfinite(v) for v in vals):
        return False
    t = _target()
    if t is None:
        return False
    if _sock is None:
        _sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        _sock.sendto(osc_msg(addr, vals), t)
        last_send[addr] = [round(float(v), 4) for v in vals]
        return True
    except OSError as e:
        _status('OSC send failed: %s' % e)
        return False


# ------------------------------------------------------------------ several fixtures
# Each fixture is its own copy of this component (same module file), with its own Host,
# map, calibration and survey. They find each other as siblings that also hold a
# 'splanc' module, and coordinate two things: a survey on one keeps the others dark
# (their light would land in its images), and aim assist pulls a pointing finger toward
# whichever calibrated fixture it is aimed closest to, so every copy computes the same
# beam and only the fixture being pointed at catches it.
def _peers():
    """Sibling fixture components' modules (not this one)."""
    me_c = _comp()
    out = []
    for o in me_c.parent().children:
        if o is me_c or not o.isCOMP or not hasattr(o.par, 'Calfile'):
            continue
        d = o.op('splanc')
        if d is None:
            continue
        try:
            out.append((o, d.module))
        except Exception:
            pass
    return out


def surveying():
    return _survey is not None


FIXTURE_COLOURS = [(1.0, 0.2, 0.9), (0.2, 0.85, 1.0), (1.0, 0.75, 0.15), (0.5, 1.0, 0.3),
                   (1.0, 0.45, 0.35), (0.6, 0.5, 1.0), (0.95, 0.95, 0.95), (0.3, 1.0, 0.8)]


def map_points_cam():
    """This fixture's registered map where the Kinect sees it (N, 3), or None."""
    if _cal is None or _map is None:
        return None
    return map_to_cam(_cal['R'], _cal['t'], _map, _cal['s'])


def _all_maps_px(c, K):
    """[(pixels, colour, name)] for every calibrated fixture component (this one and its
    siblings), each in a fixed colour picked by its name so it matches across views."""
    comps = [(c, None)] + [(o, m) for o, m in _peers()]
    names = sorted(o.par.Player.eval() or o.name for o, _ in comps)
    out = []
    for o, m in comps:
        try:
            q = map_points_cam() if m is None else m.map_points_cam()
        except Exception:
            q = None
        if q is None or not o.par.Showmap.eval():
            continue
        name = o.par.Player.eval() or o.name
        out.append((project(q, K), FIXTURE_COLOURS[names.index(name) % len(FIXTURE_COLOURS)], name))
    return out


def fixture_centre_cam():
    """This fixture's map centroid in camera space, or None when uncalibrated."""
    if _cal is None or _map is None:
        return None
    return _fixture_centre(_comp())


def _peer_surveying():
    for o, m in _peers():
        try:
            if m.surveying():
                return o.name
        except Exception:
            pass
    return None


def _all_centres(c):
    cs = []
    me_centre = fixture_centre_cam()
    if me_centre is not None:
        cs.append(me_centre)
    for o, m in _peers():
        try:
            if not o.par.Live.eval():
                continue
            q = m.fixture_centre_cam()
            if q is not None:
                cs.append(np.asarray(q, np.float64))
        except Exception:
            pass
    return cs


def aim_assist_any(o, d, centres, cone_deg, strength):
    """Aim assist toward the centre the ray points closest to (by angle)."""
    best, ang = None, None
    for q in centres:
        to = _unit(q - o)
        if to is None:
            continue
        a = math.acos(float(np.clip(d @ to, -1.0, 1.0)))
        if ang is None or a < ang:
            best, ang = q, a
    return d if best is None else aim_assist(o, d, best, cone_deg, strength)


def _ensure_map():
    global _map, _map_path, _map_mapped
    path = _comp().par.Mapfile.eval()
    if _map is None or _map_path != path:
        try:
            _map, _map_mapped = load_map(path, with_mapped=True)
            _map_path = path
        except Exception as e:
            _map = None
            _status('cannot read map %s: %s' % (path, e))
    return _map


def _calfile():
    return _comp().par.Calfile.eval()


def load_calibration():
    global _cal
    try:
        with open(_calfile()) as f:
            j = json.load(f)
        _cal = dict(R=np.array(j['R']), t=np.array(j['t']), s=float(j.get('s', 1.0)), proper=j['proper'], rms=j['rms'],
                    inliers=j['inliers'], leds=j['leds'], scale=j['scale'], when=j['when'])
        _show_cal()
        return True
    except Exception:
        _cal = None
        _set('Calibrated', False)
        return False


def _show_cal():
    if _cal is None:
        _set('Calibrated', False)
        return
    _set('Calibrated', True)
    _set('Leds', int(_cal['leds']))
    _set('Inliers', int(_cal['inliers']))
    _set('Rmsmm', round(_cal['rms'] * 1000.0, 1))
    _set('Scale', round(_cal['scale'], 3))
    _set('Mirrored', not _cal['proper'])


def start_survey():
    global _survey
    c = _comp()
    m = _ensure_map()
    if m is None:
        return
    if not _shm.open(c.par.Kinectshm.eval()):
        _status('Kinect bridge not running (no %s)' % c.par.Kinectshm.eval())
        return
    if _target() is None:
        _status('resolving %s, try again in a moment' % c.par.Host.eval())
        return
    other = _peer_surveying()
    if other is not None:
        _status('%s is being surveyed: survey one fixture at a time' % other)
        return
    _survey = Survey(len(m), c.par.Settle.eval(), int(c.par.Frames.eval()), c.par.Level.eval())
    _status('surveying: keep the Kinect and the fixture still')


def abort_survey(msg='survey aborted'):
    global _survey
    if _survey is not None:
        send('/mode', [0])
        _live['mode_sent'] = False
    _survey = None
    _set('Progress', 0.0)
    _status(msg)


def _raw_path():
    return os.path.splitext(_calfile())[0] + '_survey.npz'


def _register_any(Pm, Q, c):
    """register() at the usual scale range (Kinect depth on translucent plastic reads up
    to ~5% long); failing that, a wide range, for a map recorded at the wrong scale."""
    fs = bool(c.par.Fitscale.eval())
    r = register(Pm, Q, c.par.Inlier.eval(), scale=fs)
    if (r is None or r['inliers'].sum() < 6) and fs:
        r = register(Pm, Q, c.par.Inlier.eval(), scale=True, smin=0.4, smax=4.0)
    return r


def solve(imgs=None, pts=None, col=None):
    """Decode a survey and register the map. Without arguments, re-solve the last
    saved survey with the current thresholds."""
    with np.errstate(all='ignore'):
        return _solve(imgs, pts, col)


def _solve(imgs, pts, col=None):
    global _cal, _decoded
    c = _comp()
    m = _ensure_map()
    if m is None:
        return
    if imgs is None:
        try:
            z = np.load(_raw_path())
            imgs = {k[4:]: z[k] for k in z.files if k.startswith('img_')}
            pts = z['pts']
            if 'col_crop' in z.files:
                col = dict(imgs={k[4:]: z[k] for k in z.files if k.startswith('col_') and k not in ('col_crop', 'col_cmap')},
                           crop=tuple(int(v) for v in z['col_crop']), cmap=z['col_cmap'])
        except Exception as e:
            _status('no saved survey to re-solve (%s)' % e)
            return
    bits = survey_steps(len(m))[1]
    idxmap, ids, cam, pix, npix = decode_soft(imgs, bits, len(m), pts, c.par.Threshold.eval(),
                                              c.par.Minscore.eval(), c.par.Margin.eval(),
                                              int(c.par.Minpix.eval()), c.par.Spread.eval())
    source = 'depth grid'
    if col is not None:
        cids, ccam, cpix, cn = decode_colour(col, bits, len(m), pts, c.par.Threshold.eval(),
                                             c.par.Minscore.eval(), c.par.Margin.eval(),
                                             4 * int(c.par.Minpix.eval()), c.par.Spread.eval())
        # keep whichever decode registers better: more LEDs agreeing, then lower rms
        def _fit(i_, p_):
            if len(i_) < 6:
                return (0, 0.0)
            keep_ = _map_mapped[i_] if _map_mapped is not None else np.ones(len(i_), bool)
            r_ = _register_any(m[i_[keep_]], p_[keep_], c)
            return (0, 0.0) if r_ is None else (int(r_['inliers'].sum()), -float(r_['rms']))
        fd, fc = _fit(ids, cam), _fit(cids, ccam)
        if fc > fd:
            source = 'colour (%d LEDs agree vs %d on the depth grid)' % (fc[0], fd[0])
            ids, cam = cids, ccam
            try:
                pix = project(cam, _shm.intrinsics())
            except Exception:
                pix = np.zeros((0, 2))
        else:
            source = 'depth grid (%d LEDs agree vs %d in colour)' % (fd[0], fc[0])
    _decoded = dict(idxmap=idxmap, ids=ids, cam=cam, pix=pix)
    _set('Leds', len(ids))
    if len(ids) < 6:
        _status('only %d LEDs decoded: check that the Kinect sees the fixture, '
                'then lower Threshold or raise Level' % len(ids))
        return
    if _map_mapped is not None:                 # interpolated positions only add noise
        keep = _map_mapped[ids]
        ids, cam = ids[keep], cam[keep]
    r = _register_any(m[ids], cam, c)
    if r is None or r['inliers'].sum() < 6:
        _status('registration failed: %d LEDs decoded but no consistent pose' % len(ids))
        return
    map_note = ''
    if not (0.8 <= r['s'] <= 1.25):
        # the map itself is off by this factor (not the Kinect's depth on plastic): move
        # people into the map's own frame with the map scale model
        c.par.Scalemodel = 'map'
        map_note = '; the map is off by x%.2f (fix it in the Splanc app), using the map scale model' % r['s']
    _cal = dict(R=r['R'], t=r['t'], s=r['s'], proper=r['proper'], rms=r['rms'], inliers=int(r['inliers'].sum()),
                leds=len(ids), scale=r['scale'], when=time.strftime('%Y-%m-%d %H:%M:%S'))
    os.makedirs(os.path.dirname(_calfile()), exist_ok=True)
    with open(_calfile(), 'w') as f:
        json.dump(dict(R=_cal['R'].tolist(), t=_cal['t'].tolist(), s=_cal['s'], proper=_cal['proper'],
                       rms=_cal['rms'], inliers=_cal['inliers'], leds=_cal['leds'], scale=_cal['scale'],
                       when=_cal['when'], map=_map_path, host=c.par.Host.eval(),
                       matches=[dict(led=int(i), cam=[round(float(v), 4) for v in q],
                                     residual_mm=round(float(e) * 1000, 1), inlier=bool(k))
                                for i, q, e, k in zip(ids, cam, r['residuals'], r['inliers'])]),
                  f, indent=1)
    _show_cal()
    _status('registered: %d of %d decoded LEDs agree within %.0f mm (rms %.1f mm, scale %.3f), decoded on %s%s'
            % (_cal['inliers'], len(ids), c.par.Inlier.eval() * 1000, _cal['rms'] * 1000, _cal['s'], source,
               (', mirrored camera frame' if not _cal['proper'] else '') + map_note))


def _finish_survey():
    global _survey
    s = _survey
    _survey = None
    send('/mode', [0])
    _live['mode_sent'] = False
    _set('Progress', 1.0)
    pts = s.points()
    col = s.colour()
    try:
        os.makedirs(os.path.dirname(_raw_path()), exist_ok=True)
        extra = {}
        if col is not None:
            extra = {'col_' + k: v.astype(np.float32) for k, v in col['imgs'].items()}
            extra['col_crop'] = np.array(col['crop'])
            extra['col_cmap'] = col['cmap']
        np.savez_compressed(_raw_path(), pts=pts, **{'img_' + k: v.astype(np.float32) for k, v in s.imgs.items()}, **extra)
    except Exception:
        pass
    solve(s.imgs, pts, col)


# ------------------------------------------------------------------ deploy
def deploy():
    global _deploy
    c = _comp()
    agent, fx = c.par.Agent.eval(), c.par.Effectfile.eval()
    if not os.path.isfile(agent) or not os.path.isfile(fx):
        _status('agent or effect file missing')
        return
    args = dict(effect_id='kinect-hand-light', source=open(fx).read(), activate=True,
                players=c.par.Player.eval(), name='Kinect Hand Light',
                description='A warm capsule of light between your palms, tracked by a Kinect in '
                            'TouchDesigner and streamed over OSC. Mode 1 blinks LED indices as '
                            'Gray code so a stationary Kinect can register the map.',
                tags=['interactive', 'kinect', 'osc', 'hands', 'light', 'survey', 'touchdesigner'])
    log = os.path.join(os.path.dirname(fx), 'deploy.log')
    host = _target()[0] if _target() else c.par.Host.eval()
    f = open(log, 'w')
    p = subprocess.Popen([c.par.Node.eval(), agent, '--host', host, 'call', 'deploy_effect', json.dumps(args)],
                         stdout=f, stderr=subprocess.STDOUT)
    f.close()
    _deploy = (p, log)
    _status('deploying the effect to %s' % c.par.Player.eval())


def _poll_deploy():
    global _deploy
    if _deploy is None:
        return
    p, log = _deploy
    if p.poll() is None:
        return
    _deploy = None
    _live['params'] = {}
    _live['sent'] = {}
    _live['mode_sent'] = False
    txt = open(log, errors='replace').read()
    _status('effect deployed' if p.returncode == 0 and '"ok": true' in txt
            else 'deploy failed: ' + txt[-200:].replace('\n', ' '))


# ------------------------------------------------------------------ live light
def _params(c):
    return [('/radius', [c.par.Radius.eval()]), ('/reach', [c.par.Reach.eval()]),
            ('/gain', [c.par.Gain.eval()]), ('/facing', [c.par.Facing.eval()]),
            ('/core', [c.par.Corer.eval(), c.par.Coreg.eval(), c.par.Coreb.eval()]),
            ('/idle', [c.par.Idler.eval(), c.par.Idleg.eval(), c.par.Idleb.eval()]),
            ('/lwidth', [c.par.Laserwidth.eval()]), ('/lgain', [c.par.Lasergain.eval()])]


def person_colour(c, index):
    """A person's colour (RGB 0..1) from the Light page's palette."""
    i = int(index) % 4 + 1
    return tuple(getattr(c.par, 'Colour%d%s' % (i, ch)).eval() for ch in 'rgb')


def _body():
    c = _comp()
    try:
        return op(c.par.Pose.eval()).op('pose').module.body
    except Exception:
        return None


def _update_people(c, now, body):
    """Per tracked person: smoothed palms, gestures (point / open / fist / None), sticky
    glow (open turns it on, fist off) and, while pointing, the smoothed index ray."""
    fresh = body is not None and now - body['t'] < 0.5
    people = body.get('people', []) if fresh else []
    ids = {p['id'] for p in people}
    for pid in list(_people):
        if pid not in ids:
            del _people[pid]
    dt = min(max(now - _live['t_prev'], 0.0), 0.2) if _live['t_prev'] else 0.0
    _live['t_prev'] = now
    weights = (c.par.Raymodel.eval(), c.par.Rayarm.eval(), c.par.Rayelbow.eval())
    rate, prate, hold = c.par.Raysmoothing.eval(), c.par.Smoothing.eval(), c.par.Holdtime.eval()
    K = _shm.intrinsics()
    S = np.array([DW, DH], np.float64)
    for p in people:
        ps = _people.get(p['id'])
        if ps is None:
            ps = _people[p['id']] = PersonState(p['id'], p['colour'])
        ps.colour = p['colour']
        ps.present = p['present']
        ps.fid = int(p.get('fid', 0) or 0)
        for k in (0, 1):
            # palm, smoothed
            pal = p['palms'][k]
            if p['present'] and pal[3] > 0 and np.isfinite(pal[:3]).all():
                q = np.array(pal[:3], np.float64)
                e = ps.ema[k]
                if e is None or np.linalg.norm(q - e[0]) > 0.35 or prate <= 0:
                    e = [q, now]
                else:
                    e = [e[0] + (q - e[0]) * (1.0 - math.exp(-prate * max(now - e[1], 0.0))), now]
                ps.ema[k], ps.seen[k] = e, now
            ps.palms[k] = ps.ema[k][0] if ps.ema[k] is not None and now - ps.seen[k] <= hold else None
            # gesture
            ev = None
            if p['present'] and p['hands'][k, 0] > 0.5 and np.abs(p['hand_world'][k]).sum() > 0:
                ev, _ = gesture_evidence(p['hand_world'][k], p['hands'][k, 5:].reshape(21, 2) * S)
            ps.evs[k] = {gg: round(v, 3) for gg, v in ev.items()} if ev else None
            g = ps.g[k].update(ev, dt, c.par.Gesturerate.eval(), c.par.Gestureon.eval(), c.par.Gestureoff.eval())
            ps.gest[k] = g
            if g == 'open':
                ps.glow[k] = True
            elif g == 'fist':
                ps.glow[k] = False
            # pointing ray. It is measured only on frames with lock: the body present and
            # this hand actually found, with landmarks and a palm. Without lock (pose
            # lost, hand missed, the gesture merely held) the filter PAUSES: the last ray
            # stays as it was for up to RAY_HOLD s, then lets go. Feeding it the empty
            # hand slots (zeros) is what made the beam slide off when pose lost lock.
            lock = (p['present'] and p['hands'][k, 0] > 0.5 and p['palms'][k, 3] > 0
                    and np.abs(p['hands'][k, 5:]).sum() > 0 and np.abs(p['hand_world'][k]).sum() > 0
                    and np.isfinite(p['palms'][k, :3]).all())
            ray = None
            if g == 'point' and lock:
                ray = finger_ray(p['hand_world'][k], p['hands'][k, 5:].reshape(21, 2) * S, p['palms'][k, :3],
                                 p['p3'], k, weights, K)
                if ray is not None and not (np.isfinite(ray[0]).all() and np.isfinite(ray[1]).all()):
                    ray = None
                if ray is not None and _cal is not None and _map is not None:
                    ray = (ray[0], aim_assist_any(ray[0], ray[1], _all_centres(c), c.par.Aimcone.eval(), c.par.Aimassist.eval()))
            if ray is not None:
                o, d = ray
                prev = ps.ray[k]
                if prev is None or now - ps.ray_seen[k] > RAY_HOLD or rate <= 0:
                    ps.ray[k] = (o, d)              # first sight, or back after a long gap
                else:
                    al = 1.0 - math.exp(-rate * dt)  # resumes from the held ray: no jump
                    nd = _unit(prev[1] + (d - prev[1]) * al)
                    ps.ray[k] = (prev[0] + (o - prev[0]) * al, nd if nd is not None else d)
                ps.ray_seen[k] = now
            elif g != 'point' or now - ps.ray_seen[k] > RAY_HOLD:
                ps.ray[k] = None                    # stopped pointing, or lock gone too long
            # else: no lock this frame -> hold ps.ray[k] unchanged (filter paused)
    # who the fixture shows (it has NSLOTS): keep whoever is shown; free slots go to the
    # waiting person who is active (pointing or glowing) first, then by colour order; an
    # active person waiting takes the slot of whoever shown has been idle longest (> 2 s)
    for ps in _people.values():
        if any(ps.ray[k] is not None or ps.glow[k] for k in (0, 1)):
            ps.t_active = now
    slots = [pid if pid in _people else None for pid in _live['slots']]
    waiting = sorted((q for q in _people.values() if q.id not in slots),
                     key=lambda q: (now - q.t_active > 0.5, -q.t_active, q.colour, q.id))
    for ps in waiting:
        if None in slots:
            slots[slots.index(None)] = ps.id
            continue
        if now - ps.t_active > 0.5:
            break                                   # nobody else waiting is active
        gap, j = max((now - _people[pid].t_active, j) for j, pid in enumerate(slots))
        if gap > 2.0:
            slots[j] = ps.id
    _live['slots'] = slots
    _log_frame(now, body)
    names = ('L', 'R')
    for j, parname in ((0, 'Gestureleft'), (1, 'Gestureright')):
        ps = _people.get(slots[j]) if slots[j] is not None else None
        if ps is None:
            _set(parname, '-')
            continue
        hs = []
        for k in (0, 1):
            gk = ps.gest[k]
            hs.append('%s %s' % (names[k], (gk or '-') + (' + glow' if ps.glow[k] and gk != 'point' else '')))
        _set(parname, '%s%s: %s' % (ps.name, '' if ps.present else ' (lost)', ', '.join(hs)))


def _fixture_centre(c):
    """The fixture's map centroid where it really is in camera space (see cam_to_map)."""
    p = _map.mean(0)
    if c.par.Scalemodel.eval() == 'map':
        return map_to_cam(_cal['R'], _cal['t'], p, _cal['s'])
    return map_to_cam(_cal['R'], _cal['t'] / _cal['s'], p)


def slot_matrices(c, ps):
    """A person's two packed mat4 uniforms (column-major, 16 floats each):
    g = (a.xyz, glow on), (b.xyz, present), (colour.rgb, 0), (0)
    l = (laser 1 origin, on), (laser 1 dir, 0), (laser 2 origin, on), (laser 2 dir, 0)
    Positions in the map's frame (metres)."""
    g = np.zeros(16)
    l = np.zeros(16)
    if ps is None:
        return g, l, None
    R, t, sc, model = _cal['R'], _cal['t'], _cal['s'], c.par.Scalemodel.eval()
    pointing = [ps.ray[k] is not None for k in (0, 1)]
    glowing = [ps.palms[k] for k in (0, 1) if ps.palms[k] is not None and ps.glow[k] and not pointing[k]]
    if glowing:
        a = cam_to_map(R, t, glowing[0], sc, model)
        b = cam_to_map(R, t, glowing[-1], sc, model)
        ps.last_ab = (a, b)
    a, b = ps.last_ab
    g[0:3], g[3] = a, 1.0 if glowing else 0.0
    g[4:7], g[7] = b, 1.0 if ps.present else 0.0
    g[8:11] = person_colour(c, ps.colour)
    for k in (0, 1):
        if pointing[k]:
            o, d = ps.ray[k]
            l[8 * k:8 * k + 3] = cam_to_map(R, t, o, sc, model)
            l[8 * k + 3] = 1.0
            l[8 * k + 4:8 * k + 7] = _apply_t(d, R)          # directions only rotate
    return g, l, (a if glowing else None)


def _live_step(now, body):
    c = _comp()
    if _survey is not None:
        return
    other = _peer_surveying()
    if other is not None:                       # stay dark while another fixture is surveyed
        if now - _live.get('dark_t', 0.0) > 0.5:
            send('/mode', [1])
            send('/scode', [1, 0, 2, 0])
            _live['dark_t'] = now
        _live['mode_sent'] = False
        _set('Status', 'dark while %s is surveyed' % other)
        _live['was_dark'] = True
        return
    if _live.pop('was_dark', False):
        send('/mode', [0])
        _set('Status', 'live')
    if not c.par.Live.eval() or _cal is None:
        return
    if not _live['mode_sent']:
        if send('/mode', [0]):
            _live['mode_sent'] = True
    _update_people(c, now, body)
    if now - _live['last'] < 1.0 / max(c.par.Sendrate.eval(), 1.0):
        return
    _live['last'] = now
    keep = now - _live['sent_t'] > 1.0
    for j in range(NSLOTS):
        pid = _live['slots'][j]
        ps = _people.get(pid) if pid is not None else None
        g, l, centre = slot_matrices(c, ps)
        for addr, v in (('/p%dg' % (j + 1), g), ('/p%dl' % (j + 1), l)):
            v = [round(float(x), 5) for x in v]
            # glows and lasers that are on go every tick; anything else when it changes
            # (and once a second, in case a datagram was lost)
            live = v[3] > 0 or (addr.endswith('l') and v[11] > 0)
            if keep or live or _live['sent'].get(addr) != v:
                send(addr, v)
                _live['sent'][addr] = v
        _set('Lighta' if j == 0 else 'Lightb', ('%s %+.2f %+.2f %+.2f' % ((ps.name,) + tuple(centre))) if centre is not None else '-')
    if keep:
        _live['sent_t'] = now
    # look parameters: a changed one at once, otherwise one per tick in turn
    pv = _params(c)
    sent = False
    for addr, v in pv:
        if _live['params'].get(addr) != v:
            send(addr, v)
            _live['params'][addr] = v
            sent = True
    if not sent:
        addr, v = pv[_live['rr'] % len(pv)]
        _live['rr'] += 1
        send(addr, v)


# ------------------------------------------------------------------ frame hook
_view_t = 0.0


_started = False          # False after a (re)load of this module: _poll sets up again


def start():
    global _survey, _started
    _started = True
    _survey = None
    _ensure_map()
    load_calibration()
    _live['mode_sent'] = False
    _live['params'] = {}
    _live['sent'] = {}
    _target()


_err = dict(t=0.0, last=None)


def poll():
    """Frame hook. An exception is shown in Status (once a second at most) and its
    traceback appended to splanc_errors.log next to the effect, rather than left to
    raise every frame."""
    try:
        with np.errstate(all='ignore'):
            _poll()
    except Exception as e:
        now = time.time()
        msg = '%s: %s' % (type(e).__name__, e)
        if now - _err['t'] > 1.0 or msg != _err['last']:
            _err['t'], _err['last'] = now, msg
            _status('error: ' + msg)
            try:
                path = os.path.join(os.path.dirname(_comp().par.Effectfile.eval()), 'splanc_errors.log')
                with open(path, 'a') as f:
                    f.write(time.strftime('%H:%M:%S ') + traceback.format_exc() + '\n')
            except Exception:
                pass


def _poll():
    global view, _view_t
    if not _started:
        start()                 # this module was reloaded: map, calibration and sockets
    c = _comp()
    now = time.time()
    _poll_deploy()
    if not _shm.open(c.par.Kinectshm.eval()):
        return
    if _survey is not None:
        _survey.step(now, _shm, send)
        _set('Progress', round(_survey.progress, 3))
        if _survey.error:
            abort_survey('survey stopped: ' + _survey.error)
        elif _survey.done:
            _finish_survey()
    body = _body()
    _live_step(now, body)

    if now - _view_t < 1.0 / 15.0:
        return
    _view_t = now
    g = _shm.grab()
    if g is None:
        return
    _, reg, _ = g
    K = _shm.intrinsics()
    map_px = leds_px = None
    palms_px, rays, labels = [], [], []
    maps = _all_maps_px(c, K)                       # every registered fixture, each in its colour
    if maps:
        map_px = [(mp, mcol) for mp, mcol, _ in maps]
        for mp, _, name in maps:
            inview = mp[(mp[:, 0] >= 0) & (mp[:, 0] < DW) & (mp[:, 1] >= 0) & (mp[:, 1] < DH)]
            if len(inview):
                labels.append(((float(np.median(inview[:, 0])) - 20, float(inview[:, 1].min()) - 8), name))
    if _decoded is not None and len(_decoded['pix']):
        leds_px = _decoded['pix']
    for ps in _people.values():
        col = person_colour(c, ps.colour)
        for k in (0, 1):
            if ps.palms[k] is not None:
                px = project(ps.palms[k][None], K)[0]
                palms_px.append((px, col))
                gk = ps.gest[k]
                labels.append((px, '%s %s' % (ps.name, (gk or '') + (' glow' if ps.glow[k] and gk != 'point' else ''))))
            r = ps.ray[k]
            if r is not None:
                seg = r[0][None] + r[1][None] * np.linspace(0.0, 2.0, 80)[:, None]
                seg = seg[seg[:, 2] > 0.2]
                if len(seg) > 1:
                    rays.append((project(seg, K), col))
    view = draw_view(reg, _decoded['idxmap'] if _decoded is not None and _survey is None else None,
                     len(_map) if _map is not None else 1, leds_px, map_px, palms_px,
                     c.par.Showdecode.eval(), rays, labels)
    v = c.op('view')
    if v is not None:
        v.cook(force=True)
