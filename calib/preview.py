#!/usr/bin/env python3
"""TV preview (portrait HDMI on the box): both Kinects' colour, stacked, with the tracked
skeletons drawn on, and the demo's status below.

Skeletons: pose-service OSC /pose/<cam>/<slot> ,f... = [present, then x y z conf for the
23 body+feet joints and 2 x 21 hand joints] (camera-space metres), as forwarded by the demo
to --osc (default udp 9102). Camera space -> colour pixel is a 3x4 projection fitted (DLT,
refreshed every few seconds) to the bridge's own point cloud and depth->colour map, so the
drawn joints land where the bridge would put them; nothing about intrinsics is assumed.

Status: /run/demo/status.json if present (any flat JSON object; shown as key: value).

    preview.py [--cams A,B] [--osc 9102] [--status /run/demo/status.json]
Runs under X (tv-preview.service, see nix/display.nix); q or Esc quits (the service restarts it).
"""
import argparse, json, math, os, socket, struct, threading, time
import numpy as np
import cv2

cv2.setNumThreads(2)
CW, CH, DW, DH, HDR = 1920, 1080, 512, 424, 256
PTS_OFF = HDR + CW * CH * 4 + DW * DH * 12
MAP_OFF = PTS_OFF + DW * DH * 16
IR_OFF = HDR + CW * CH * 4 + DW * DH * 4    # f32 512x424, 0..65535
IRW = 420; IRH = IRW * DH // DW           # (old IR inset size)
IR_ALPHA = 0.5                            # IR over colour
SW, SH = 1080, 1920                     # portrait screen
PW = SW; PH = SW * CH // CW             # each camera panel: 1080 x 607

BODY = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
        (12, 14), (14, 16), (15, 17), (15, 18), (15, 19), (16, 20), (16, 21), (16, 22),
        (0, 1), (0, 2), (1, 3), (2, 4)]
HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11),
        (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
COLOURS = [(80, 200, 255), (255, 140, 60), (120, 255, 120), (255, 90, 220)]   # BGR per slot


class Cam:
    def __init__(self, name):
        self.name = name
        self.path = '/run/kinect/%s.shm' % name
        self.m = None
        self.P = None
        self.t_fit = 0.0
        self.img = None
        self.cc = -1
        self.frames = []

    def _open(self):
        if self.m is None:
            try:
                self.m = np.memmap(self.path, np.uint8, 'r')
            except (OSError, ValueError):
                self.m = None
        return self.m is not None

    def u32(self, o): return int(np.frombuffer(self.m, np.uint32, 1, o)[0])
    def u64(self, o): return int(np.frombuffer(self.m, np.uint64, 1, o)[0])

    def grab_ir(self):
        """The IR frame as an 8-bit inset (auto-levelled, so a dark room still shows), or None."""
        if not self._open():
            return None
        dc = self.u64(16)
        if dc == getattr(self, 'dc', None):
            return None
        s0 = self.u64(8)
        if s0 & 1:
            return None
        ir = np.frombuffer(self.m, np.float32, DW * DH, IR_OFF).reshape(DH, DW).copy()
        cm = np.frombuffer(self.m, np.int32, DW * DH, MAP_OFF).copy()
        if self.u64(8) != s0:
            return None
        self.dc = dc
        self.ir_raw = float(np.percentile(ir[::6, ::6], 99))          # subsampled: a full percentile per frame cost a core
        g = np.sqrt(np.clip(ir / max(self.ir_raw, 50.0), 0, 1)) * 255
        # registered onto the colour panel through the bridge's depth -> colour map, so it can be
        # blended over the colour image instead of covering a corner of it
        ok = cm >= 0
        if ok.sum() > 1000:
            idx = cm[ok]
            u = (idx % CW) * PW // CW; v = (idx // CW) * PH // CH
            img = np.zeros((PH, PW), np.uint8); msk = np.zeros((PH, PW), np.uint8)
            img[v, u] = g.astype(np.uint8).ravel()[ok]; msk[v, u] = 255
            k = np.ones((3, 3), np.uint8)
            self.ir_reg = (cv2.cvtColor(cv2.dilate(img, k), cv2.COLOR_GRAY2BGR), cv2.dilate(msk, k) > 0)
        self.ir = True
        return self.ir

    def grab(self):
        """New colour frame resized to the panel, or None."""
        if not self._open():
            return None
        cc = self.u32(116)
        if cc == self.cc:
            return None
        for _ in range(5):
            s0 = self.u64(8)
            if s0 & 1:
                time.sleep(0.001); continue
            col = np.frombuffer(self.m, np.uint8, CW * CH * 4, HDR).reshape(CH, CW, 4)
            small = cv2.resize(col, (PW, PH), interpolation=cv2.INTER_LINEAR)
            if self.u64(8) == s0:
                self.cc = cc
                self.img = cv2.cvtColor(small, cv2.COLOR_BGRA2BGR)
                self.frames.append(time.time())
                return self.img
        return None

    def fit(self, now):
        """3x4 projection camera space -> full-res colour pixel, from the bridge's cloud + map."""
        if now - self.t_fit < 5.0 or not self._open():
            return
        self.t_fit = now
        try:
            pts = np.frombuffer(self.m, np.float32, DW * DH * 4, PTS_OFF).reshape(-1, 4).copy()
            cmap = np.frombuffer(self.m, np.int32, DW * DH, MAP_OFF).copy()
        except ValueError:
            return
        ok = (cmap >= 0) & (pts[:, 3] > 0.5) & np.isfinite(pts[:, :3]).all(1) & (pts[:, 2] > 0.3)
        idx = np.flatnonzero(ok)
        if len(idx) < 500:
            return
        idx = np.random.default_rng(0).choice(idx, min(4000, len(idx)), replace=False)
        X = pts[idx, :3].astype(np.float64)
        u = (cmap[idx] % CW).astype(np.float64); v = (cmap[idx] // CW).astype(np.float64)
        # normalise for a well-conditioned DLT
        mx, sx = X.mean(0), X.std() + 1e-9
        mu, su = np.array([u.mean(), v.mean()]), np.std(np.r_[u, v]) + 1e-9
        Xn = (X - mx) / sx; un = (u - mu[0]) / su; vn = (v - mu[1]) / su
        n = len(X); Xh = np.c_[Xn, np.ones(n)]; Z = np.zeros((n, 4))
        A = np.vstack([np.c_[Xh, Z, -un[:, None] * Xh], np.c_[Z, Xh, -vn[:, None] * Xh]])
        Pn = np.linalg.svd(A, full_matrices=False)[2][-1].reshape(3, 4)
        Tx = np.eye(4); Tx[:3, :3] /= sx; Tx[:3, 3] = -mx / sx
        Tu = np.array([[su, 0, mu[0]], [0, su, mu[1]], [0, 0, 1]])
        P = Tu @ Pn @ Tx
        if P[2] @ np.r_[X[0], 1] < 0:
            P = -P
        e = np.hypot(*(self.project(X, P) - np.c_[u, v]).T)
        if np.median(e) < 6:
            self.P = P
            self.fit_err = float(np.median(e))

    def project(self, X, P=None):
        P = self.P if P is None else P
        h = np.c_[X, np.ones(len(X))] @ P.T
        with np.errstate(all='ignore'):
            return h[:, :2] / h[:, 2:3]

    def fps(self, now):
        self.frames = [t for t in self.frames if now - t < 2.0]
        return len(self.frames) / 2.0


people = {}                 # (cam, slot) -> (t, array (65, 4))
plock = threading.Lock()


tracks = {}                  # tracker id -> (t, centre in camera A's frame, colour)


def osc_listener(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(('127.0.0.1', port))
    while True:
        d = s.recv(65536)
        try:
            e = d.index(b'\0'); addr = d[:e].decode()
            o = (e + 4) & ~3
            e2 = d.index(b'\0', o); tags = d[o + 1:e2].decode()
            o = (e2 + 4) & ~3
            if set(tags) != {'f'}:
                continue
            vals = np.array(struct.unpack_from('>%df' % len(tags), d, o), np.float64)
            if addr.startswith('/track/'):              # the demo's tracker: id, centre (camera A frame), colour
                with plock:
                    tracks[int(addr.split('/')[2])] = (time.time(), vals[0:3].copy(), tuple(vals[3:6]))
                continue
            if not addr.startswith('/pose/'):
                continue
            _, _, cam, slot = addr.split('/')
            if vals[0] < 0.5 or len(vals) < 1 + 65 * 4:
                continue
            with plock:
                people[(cam, int(slot))] = (time.time(), vals[1:1 + 65 * 4].reshape(65, 4))
        except (ValueError, struct.error):
            continue


# ---- pipeline plot: timing events from every stage (udp/9106, JSON, unix-time stamps) ----
#   pose service: {s: pose, f: [[cam, decoded, in shm, prepped]...], p0, p1 (pose run), tx, n,
#                  det: [[cam, t0, t1, boxes]...] (background person detector runs)}
#   demo:         {s: trk, rx, c0, c1, n}  {s: fx, c0, c1}  {s: tx, e: [[fixture, t]...]}
#   lamp console: {s: lamp, name, fps, render_ms, render_max, p2p}
import collections
LANES = [('A decoded', (60, 160, 255)), ('A in shm', (60, 160, 255)), ('B decoded', (255, 170, 60)),
         ('B in shm', (255, 170, 60)), ('IR prep', (120, 230, 120)), ('detector', (70, 190, 120)), ('pose run', (120, 230, 120)),
         ('pose sent', (120, 230, 120)), ('demo rx', (230, 110, 230)), ('tracking', (230, 110, 230)),
         ('fx uniforms', (230, 110, 230))]
TX_COL = (230, 230, 110)
lane_ev = collections.defaultdict(lambda: collections.deque(maxlen=600))   # lane -> (t0, t1)
ctr = collections.defaultdict(lambda: collections.deque(maxlen=2000))      # counter -> (t, value)
perf_lock = threading.Lock()
e2e = {'dec': 0.0, 'done': True}
TX_NAMES = []


def perf_listener(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(('127.0.0.1', port))
    while True:
        try:
            e = json.loads(s.recv(65536))
            k = e.get('s')
            with perf_lock:
                if k == 'pose':
                    decs = []
                    for cam, dec, shm, prep in e['f']:
                        if dec > 0:
                            lane_ev['%s decoded' % cam].append((dec, dec)); decs.append(dec)
                            ctr['%s fps' % cam].append((dec, 1.0))
                        lane_ev['%s in shm' % cam].append((shm, shm))
                        lane_ev['IR prep'].append((prep, prep))
                    for cam, d0, d1, nb in e.get('det', []):
                        lane_ev['detector'].append((d0, d1))
                        ctr['detector ms'].append((d1, (d1 - d0) * 1e3))
                    lane_ev['pose run'].append((e['p0'], e['p1']))
                    lane_ev['pose sent'].append((e['tx'], e['tx']))
                    ctr['pose run ms'].append((e['p1'], (e['p1'] - e['p0']) * 1e3))
                    ctr['pose fps'].append((e['p1'], 1.0))
                    if decs:
                        ctr['decode->pose sent ms'].append((e['tx'], (e['tx'] - min(decs)) * 1e3))
                        e2e['pose_dec'] = min(decs)
                elif k == 'trk':
                    lane_ev['demo rx'].append((e['rx'], e['rx']))
                    lane_ev['tracking'].append((e['c0'], e['c1']))
                    ctr['tracking ms'].append((e['c1'], (e['c1'] - e['c0']) * 1e3))
                    if e.get('n') and e2e.get('pose_dec'):   # someone tracked: time this frame to its first send
                        e2e.update(dec=e2e['pose_dec'], done=False)
                elif k == 'fx':
                    lane_ev['fx uniforms'].append((e['c0'], e['c1']))
                    ctr['fx uniforms ms'].append((e['c1'], (e['c1'] - e['c0']) * 1e3))
                elif k == 'tx':
                    for name, t in e['e']:
                        L = lane_ev['tx ' + name]
                        if not L or t - L[-1][0] > 0.002:     # one dot per burst
                            L.append((t, t))
                        if name not in TX_NAMES:
                            TX_NAMES.append(name)
                    if not e2e['done'] and e['e']:
                        ctr['decode->egress ms'].append((e['e'][0][1], (e['e'][0][1] - e2e['dec']) * 1e3))
                        e2e['done'] = True
                elif k == 'lamp':
                    t = e.get('t', time.time()); n = e.get('name', 'lamp')
                    for key in ('fps', 'p2p', 'render_ms'):
                        if key in e:
                            ctr['%s %s' % (n, {'fps': 'fps', 'p2p': 'photon->photon ms', 'render_ms': 'frame ms'}[key])].append((t, float(e[key])))
        except (ValueError, KeyError, TypeError):
            continue


def rate(q, now, win=1.0):
    return sum(1 for t, _ in q if now - t < win) / win


def draw_perf(img, x0, y0, w, h, now):
    """Scrolling lanes (dots = events, bars = work) over the last WIN s, then counter traces."""
    WIN = 1.5
    lab_w = 190
    with perf_lock:
        ev = {k: list(v) for k, v in lane_ev.items()}
        cs = {k: list(v) for k, v in ctr.items()}
        names = list(TX_NAMES)
    lanes = LANES + [('tx ' + n, TX_COL) for n in names]
    lh = 21
    px0, px1 = x0 + lab_w, x0 + w - 10
    tr = now - 0.03                                       # right edge
    X = lambda t: int(px1 - (tr - t) / WIN * (px1 - px0))
    cv2.rectangle(img, (px0, y0), (px1, y0 + lh * len(lanes)), (28, 28, 28), -1)
    for ms in range(0, int(WIN * 1000) + 1, 100):         # 100 ms grid, labelled every 500
        x = X(tr - ms / 1000.0)
        cv2.line(img, (x, y0), (x, y0 + lh * len(lanes)), (55, 55, 55) if ms % 500 else (90, 90, 90), 1)
        if ms % 500 == 0:
            cv2.putText(img, '-%.1fs' % (ms / 1000.0), (x - 22, y0 + lh * len(lanes) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
    for i, (name, col) in enumerate(lanes):
        yc = y0 + i * lh + lh // 2
        q = ev.get(name, [])
        n_rate = rate(q, now)
        cv2.putText(img, '%s' % name, (x0, yc + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        cv2.putText(img, '%3.0f/s' % n_rate, (x0 + lab_w - 52, yc + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1, cv2.LINE_AA)
        for t0, t1 in q:
            if t1 < tr - WIN or t0 > tr:
                continue
            a, b = X(t0), X(t1)
            if b - a >= 2:
                cv2.rectangle(img, (max(a, px0), yc - 6), (min(b, px1), yc + 6), col, -1)
            else:
                cv2.circle(img, (a, yc), 4, col, -1, cv2.LINE_AA)
    # counters: two charts over the last 10 s
    cy0 = y0 + lh * len(lanes) + 30
    ch = y0 + h - cy0
    if ch < 80:
        return
    cw = (w - 20) // 2
    WIN2 = 10.0
    lat = [('decode->egress ms', (255, 255, 255)), ('decode->pose sent ms', (120, 230, 120)), ('pose run ms', (60, 200, 60)), ('detector ms', (70, 190, 120)),
           ('tracking ms', (230, 110, 230)), ('fx uniforms ms', (160, 80, 200))]
    lat += [(k, (110, 230, 230)) for k in cs if k.endswith('photon->photon ms')]
    fps = [('A fps', (60, 160, 255)), ('B fps', (255, 170, 60)), ('pose fps', (120, 230, 120))]
    fps += [(k, (110, 230, 230)) for k in cs if k.endswith(' fps') and k not in ('A fps', 'B fps', 'pose fps')]

    def series(k):
        pts = cs.get(k, [])
        if k in ('A fps', 'B fps', 'pose fps'):           # event counts -> a rate over 0.5 s windows
            ts = np.array([t for t, _ in pts]) if pts else np.zeros(0)
            out = []
            for tt in np.arange(now - WIN2, now, 0.25):
                out.append((tt, float(((ts > tt - 0.5) & (ts <= tt)).sum()) / 0.5))
            return out
        return [(t, v) for t, v in pts if now - t < WIN2 + 1]

    draw_soundmap(img, x0 + cw + 20, cy0, cw, ch, now)
    for ci, (title, keys, vmax) in enumerate((('latency (ms)', lat, 60.0),)):
        bx0 = x0 + ci * (cw + 20); bx1 = bx0 + cw
        by0, by1 = cy0 + 22, cy0 + ch - 4
        cv2.rectangle(img, (bx0, by0), (bx1, by1), (28, 28, 28), -1)
        cv2.putText(img, title, (bx0, cy0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
        for g in np.arange(0, vmax + 1e-6, vmax / 4):
            y = int(by1 - g / vmax * (by1 - by0))
            cv2.line(img, (bx0, y), (bx1, y), (55, 55, 55), 1)
            cv2.putText(img, '%.0f' % g, (bx1 - 30, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (130, 130, 130), 1, cv2.LINE_AA)
        ly = by0 + 16
        for k, col in keys:
            S = series(k)
            if not S:
                continue
            P = np.array([[bx0 + (t - (now - WIN2)) / WIN2 * (bx1 - bx0), by1 - min(v, vmax) / vmax * (by1 - by0)] for t, v in S if t > now - WIN2])
            if len(P) > 1:
                cv2.polylines(img, [P.astype(np.int32)], False, col, 1, cv2.LINE_AA)
            recent = [v for t, v in S if now - t < 1.0] or [S[-1][1]]
            cv2.putText(img, '%s %.1f' % (k.replace(' ms', '').replace(' fps', ''), float(np.median(recent))), (bx0 + 6, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
            ly += 16


NOTE_NAMES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']
_music = dict(t=0.0, d=None)


def nn(midi):
    return '%s%d' % (NOTE_NAMES[int(midi) % 12], int(midi) // 12 - 1)


def draw_show_music(img, x0, y0, w, h, m):
    """show_music.py: three layers (piano trills, movement sub drone, string drone)."""
    yy = y0 + 44
    rows = [
        ('point + move an arm', 'piano trill (8ths slow, 16ths fast)',
         ('%s-%s  speed %.1f' % (nn(m['trill'][0]), nn(m['trill'][1]), m.get('trill_speed', 0))) if m.get('trill') else '', 'piano'),
        ('two arms on two fixtures', 'counterpoint line (piano, below the trill)',
         ('%s  (person %s)' % (nn(m['counter']), m.get('counter_by'))) if m.get('counter') is not None else '', 'piano'),
        ('dancers moving', 'sub drone %s%s' % (nn(m['sub_note']), ' (2nd: fixture held)' if m.get('held') else ''),
         'energy %.2f' % m.get('energy', 0) if m.get('energy', 0) > 0.05 else '', 'sub'),
        ('always', 'light strings %s' % ' '.join(nn(x) for x in m.get('strings', [])), 'on', 'strings'),
        ('hand / foot contact', 'next chord (I vi IV V): now %s  (%d/%d)' % (m.get('chord', '?'), m.get('prog', 0) + 1, m.get('prog_len', 4)),
         ('%s contact' % m['last_contact']) if m.get('last_contact') and time.time() - m.get('t_prog', 0) < 3 else '', 'strings'),
        ('most arms pointing at', 'mode: %s  %s' % (m.get('mode', '?'), ('(%s)' % m['mode_fx']) if m.get('mode_fx') else '(knob)'),
         '  '.join('%s x%d' % (k, v) for k, v in (m.get('arms') or {}).items()), 'none'),
    ]
    lv = m.get('levels', {})
    for trig, snd, act, bus in rows:
        on = bool(act)
        col = (120, 255, 160) if on else (140, 140, 140)
        cv2.circle(img, (x0 + 10, yy - 5), 6, col if on else (70, 70, 70), -1, cv2.LINE_AA)
        cv2.putText(img, trig, (x0 + 24, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
        cv2.putText(img, snd, (x0 + 24, yy + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (225, 225, 225), 1, cv2.LINE_AA)
        if act:
            cv2.putText(img, act, (x0 + 24, yy + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 255, 160), 1, cv2.LINE_AA)
        val = float(lv.get(bus, 0.0))
        bw = int(min(1.0, val / 0.1) * 120)
        cv2.rectangle(img, (x0 + w - 140, yy - 12), (x0 + w - 140 + bw, yy), (110, 200, 255), -1)
        cv2.rectangle(img, (x0 + w - 140, yy - 12), (x0 + w - 20, yy), (80, 80, 80), 1)
        yy += 58


def draw_soundmap(img, x0, y0, w, h, now):
    """What each gesture plays and what's sounding now (the music engine's /run/demo/music.json)."""
    if now - _music['t'] > 0.25:
        _music['t'] = now
        try:
            _music['d'] = json.load(open('/run/demo/music.json'))
        except (OSError, ValueError):
            _music['d'] = None
    m = _music['d']
    cv2.rectangle(img, (x0, y0 + 22), (x0 + w, y0 + h - 4), (28, 28, 28), -1)
    live = m is not None and time.time() - m.get('t', 0) < 2.0
    title = 'sound map'
    if live:
        if m.get('engine') == 'show_music':
            title += '   %s %s  %.0f bpm  (mode: controller)' % (m.get('tonic', ''), m['mode'], m['bpm'])
        else:
            title += '   %s %s  %s  %.0f bpm  bright %.2f' % (NOTE_NAMES[m['root'] % 12], m['mode'], m['style'], m['bpm'], m['bright'])
    else:
        title += '   (no live state from the music engine yet)'
    cv2.putText(img, title, (x0, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
    if m is not None and m.get('engine') == 'show_music':     # (stale: drawn, title says no live state)
        draw_show_music(img, x0, y0, w, h, m if live else dict(m, trill=None, energy=0.0, levels={}))
        return
    if m is None:                     # no live state: still show the mapping (the engine's defaults)
        m = dict(voices={'BigLamp': 'pluck', 'PixieLamp2': 'marimba'}, stylus_voice='marimba', near_voice='felt',
                 held_voice='flute', levels={})
    t = time.time()
    v = m.get('voices', {})
    rows = [
        ('point at fixture', 'melody: ' + ', '.join('%s %s' % (k[:6], v.get(k, 'pluck')) for k in ('BigLamp', 'PixieLamp2', 'FugWidget', 'Cube')),
         ', '.join(m.get('point', [])), 'melody'),
        ('stylus', '%s, 8va counterpoint' % m.get('stylus_voice'), ', '.join(m.get('stylus', [])), 'melody'),
        ('near a fixture', '%s swells, low' % m.get('near_voice'), ', '.join(m.get('near', [])), 'melody'),
        ('proximity + motion', 'low drone, portamento', ('%d on' % m['drones']) if m.get('drones') else '', 'drone'),
        ('lamp picked up', '%s line from its motion' % m.get('held_voice'), ', '.join(m.get('held') or []) if isinstance(m.get('held'), list) else '', 'held'),
        ('lamp through a plane', 'plucked bass string', 'pluck' if t - m.get('t_pluck', 0) < 2 else '', 'strings'),
        ('touch (hand/head/foot)', 'held clarinet chord (+timp: feet)', '; '.join(m.get('contacts', []))[:34], 'touch'),
        ('full spin', 'clarinet glide / bend', 'spin' if t - m.get('t_spin', 0) < 2 else '', 'touch'),
    ]
    lv = m.get('levels', {})
    yy = y0 + 42
    rh = max(16, min(24, (h - 50) // (len(rows) + 2)))
    for trig, snd, act, bus in rows:
        on = bool(act)
        col = (120, 255, 160) if on else (140, 140, 140)
        cv2.circle(img, (x0 + 10, yy - 5), 5, col if on else (70, 70, 70), -1, cv2.LINE_AA)
        cv2.putText(img, trig, (x0 + 22, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        cv2.putText(img, snd if not on else snd + '  [' + act + ']', (x0 + 190, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (230, 230, 230) if on else (150, 150, 150), 1, cv2.LINE_AA)
        yy += rh
    # mix levels per layer
    bx = x0 + 10
    for b in ('drone', 'melody', 'held', 'strings', 'touch', 'drums', 'bass'):
        val = float(lv.get(b, 0.0))
        bh = int(min(1.0, val / 0.12) * 30)
        cv2.rectangle(img, (bx, yy + 30 - bh), (bx + 40, yy + 30), (110, 200, 255), -1)
        cv2.rectangle(img, (bx, yy), (bx + 40, yy + 30), (80, 80, 80), 1)
        cv2.putText(img, b, (bx, yy + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 180, 180), 1, cv2.LINE_AA)
        bx += 62


def draw_person(img, cam, J, colour):
    ok = (J[:, 2] > 0.2) & (J[:, 3] > 0.3)
    if cam.P is None or not ok.any():
        return
    uv = cam.project(J[:, :3]) * (PW / CW)
    good = ok & np.isfinite(uv).all(1)
    pt = lambda i: (int(uv[i, 0]), int(uv[i, 1]))
    for a, b in BODY:
        if good[a] and good[b]:
            cv2.line(img, pt(a), pt(b), colour, 4, cv2.LINE_AA)
    for base in (23, 44):
        for a, b in HAND:
            if good[base + a] and good[base + b]:
                cv2.line(img, pt(base + a), pt(base + b), (255, 255, 255), 2, cv2.LINE_AA)
    for i in np.flatnonzero(good[:23]):
        cv2.circle(img, pt(i), 6, colour, -1, cv2.LINE_AA)
    for w in (9, 10):                  # wrists: big ring
        if good[w]:
            cv2.circle(img, pt(w), 16, (255, 255, 255), 3, cv2.LINE_AA)


def dotted(img, p0, p1, colour, th=3, dash=10, gap=8):
    p0 = np.array(p0, float); p1 = np.array(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    if L < 1:
        return
    u = (p1 - p0) / L
    s_ = 0.0
    while s_ < L:
        a_ = p0 + u * s_; b_ = p0 + u * min(s_ + dash, L)
        cv2.line(img, (int(a_[0]), int(a_[1])), (int(b_[0]), int(b_[1])), colour, th, cv2.LINE_AA)
        s_ += dash + gap


def draw_other(img, cam, J, colour):
    """The OTHER Kinect's skeleton (already moved into this camera's frame), dotted."""
    ok = (J[:, 2] > 0.2) & (J[:, 3] > 0.3)
    if cam.P is None or not ok.any():
        return
    uv = cam.project(J[:, :3]) * (PW / CW)
    good = ok & np.isfinite(uv).all(1) & (np.abs(uv) < 5000).all(1)
    for a_, b_ in BODY:
        if good[a_] and good[b_]:
            dotted(img, uv[a_], uv[b_], colour)
    for i in np.flatnonzero(good[:23]):
        cv2.circle(img, (int(uv[i, 0]), int(uv[i, 1])), 7, colour, 2, cv2.LINE_AA)


def xform(H, J):
    """J into another camera's frame. Joints the source didn't find are (0, 0, 0): moved, they'd
    land on the source camera's position and pass a depth test there (the stray lines to the top
    centre), so they're marked invalid (conf 0) first."""
    out = J.copy()
    bad = ~((J[:, 2] > 0.2) & (J[:, 3] > 0.3) & np.isfinite(J[:, :3]).all(1))
    out[:, :3] = J[:, :3] @ H[:3, :3].T + H[:3, 3]
    out[bad, 3] = 0.0
    return out


def skel_gap(Ja, Jb):
    """median 3D distance (m) over body joints both skeletons have."""
    m = (Ja[:17, 3] > 0.3) & (Jb[:17, 3] > 0.3) & (Ja[:17, 2] > 0.2) & (Jb[:17, 2] > 0.2)
    if m.sum() < 4:
        return None
    return float(np.median(np.linalg.norm(Ja[:17][m, :3] - Jb[:17][m, :3], axis=1)))


def draw_stage(img, cam, st):
    """The performance area (the tracker's polygon, on the floor) in this camera's view: it should
    sit on the tape. Room frame W -> camera A (the tracker's rigid fit) -> camera B (its B->A)."""
    if not isinstance(st, dict) or not st.get('stage') or not st.get('T_WA') or cam.P is None:
        return
    P = np.array(st['stage'], float); z = float(st.get('stage_floor_z') or -0.75)
    T = np.array(st['T_WA'], float); R = T[:9].reshape(3, 3); t = T[9:12]; s_ = T[12]
    pts = []
    for (x0, y0), (x1, y1) in zip(P, np.roll(P, -1, axis=0)):            # densify: straight in 3D, curved on screen
        for f in np.linspace(0, 1, 25, endpoint=False):
            pts.append((x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, z))
    Xw = np.array(pts)
    Xa = (Xw - t) @ R / s_                                                # W -> A: R^T (Xw - t) / s
    X = Xa
    if cam.name != 'A':
        if not st.get('H_BA'):
            return
        Hi = np.linalg.inv(np.array(st['H_BA'], float).reshape(4, 4))
        X = Xa @ Hi[:3, :3].T + Hi[:3, 3]
    uv = cam.project(X) * (PW / CW)
    ok = (X[:, 2] > 0.3) & np.isfinite(uv).all(1)
    for i in range(len(uv)):
        j = (i + 1) % len(uv)
        if ok[i] and ok[j] and abs(uv[i]).max() < 4000 and abs(uv[j]).max() < 4000:
            cv2.line(img, (int(uv[i, 0]), int(uv[i, 1])), (int(uv[j, 0]), int(uv[j, 1])), (0, 255, 255), 3, cv2.LINE_AA)


SRC_COL = {'A': (60, 160, 255), 'B': (255, 170, 60)}    # BGR: the source camera of a reprojected skeleton


def text(img, s, x, y, scale=1.0, colour=(235, 235, 235), th=2):
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 4, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, th, cv2.LINE_AA)


def load_rigid(cam):
    """Kinect depth frame -> room (W) rigid fit, (R, t, s) or None."""
    try:
        k = json.load(open('/var/lib/ci-sensing/demo/kinect_%s_world_rigid.json' % cam))
        return np.array(k['R']), np.array(k['t']), float(k.get('s', 1.0))
    except (OSError, ValueError, KeyError):
        return None


tag_pos = {}                 # (camera, id) -> smoothed panel position


def tag(img, c, pid, X, colour, now, dt):
    """A translucent pill '#id' above a tracked person (X in camera c's depth frame); its screen
    position is smoothed (~0.15 s) so it doesn't jitter with the skeleton."""
    if c.P is None or X is None:
        return
    uv = c.project(np.asarray(X, float)[None])[0]
    if not np.all(np.isfinite(uv)):
        return
    target = np.array([uv[0] * PW / CW, uv[1] * PH / CH - 60.0])
    key = (c.name, pid)
    prev = tag_pos.get(key)
    if prev is None or now - prev[1] > 0.5 or np.linalg.norm(prev[0] - target) > 250:
        pos = target
    else:
        pos = prev[0] + (target - prev[0]) * (1 - math.exp(-dt / 0.15))
    tag_pos[key] = (pos, now)
    x, y = int(pos[0]), int(pos[1])
    lab = '#%d' % pid
    fs = 0.85
    (w, h), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
    r = h // 2 + 9
    x0, x1, y0, y1 = x - w // 2 - 6, x + w // 2 + 6, y - r, y + r
    if x0 - r < 0 or x1 + r >= PW or y0 < 0 or y1 >= PH:
        return
    bx0, bx1 = x0 - r, x1 + r
    roi = img[y0:y1 + 1, bx0:bx1 + 1]
    over = roi.copy()
    bgr = tuple(int(255 * v) for v in colour[::-1])
    cv2.rectangle(over, (r, 0), (r + (x1 - x0), 2 * r), bgr, -1, cv2.LINE_AA)
    cv2.circle(over, (r, r), r, bgr, -1, cv2.LINE_AA)
    cv2.circle(over, (r + (x1 - x0), r), r, bgr, -1, cv2.LINE_AA)
    cv2.addWeighted(over, 0.55, roi, 0.45, 0, dst=roi)
    cv2.putText(img, lab, (x - w // 2, y + h // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2, cv2.LINE_AA)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cams', default='A,B')
    ap.add_argument('--osc', type=int, default=9102)
    ap.add_argument('--status', default='/run/demo/status.json')
    ap.add_argument('--perf', type=int, default=9106, help='udp port for the pipeline timing events')
    ap.add_argument('--window', action='store_true', help='not fullscreen (testing)')
    ap.add_argument('--snap', default='', help='write one composed frame to this JPEG and exit (no window)')
    a = ap.parse_args()
    cams = [Cam(n) for n in a.cams.split(',') if n]
    threading.Thread(target=osc_listener, args=(a.osc,), daemon=True).start()
    threading.Thread(target=perf_listener, args=(a.perf,), daemon=True).start()
    if not a.snap:
        # no window manager under tv-preview, so "fullscreen" is just a 1080x1920 window at 0,0
        cv2.namedWindow('preview', cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
        cv2.moveWindow('preview', 0, 0)
    screen = np.zeros((SH, SW, 3), np.uint8)
    t_snap = time.time() + 3.0
    status, t_status = {}, 0.0
    t_draw = 0.0
    rigid = {n: load_rigid(n) for n in ('A', 'B')}
    tags, t_tags = [], 0.0
    while True:
        now = time.time()
        new = False
        for c in cams:
            c.fit(now)
            new |= c.grab() is not None
            c.grab_ir()
        if (not new or now - t_draw < 1 / 30.0) and not a.snap and now - t_draw < 0.1:   # at most 30 redraws/s
            if cv2.waitKey(5) & 0xFF in (27, ord('q')):
                break
            continue
        t_draw = now
        with plock:
            for k in [k for k, (t, _) in people.items() if now - t > 0.4]:
                del people[k]
            ppl = dict(people)
        with plock:
            for k in [k for k, (t, _, _) in tracks.items() if now - t > 0.4]:
                del tracks[k]
            tags = [(pid, X, col) for pid, (_, X, col) in tracks.items()]
        dt_tag = min(max(now - t_tags, 0.0), 0.2); t_tags = now
        screen[:] = 18
        for i, c in enumerate(cams[:2]):
            y0 = i * (PH + 6)
            panel = screen[y0:y0 + PH]
            if c.img is not None:
                panel[:] = c.img
            else:
                text(panel, 'Kinect %s: no frames' % c.name, 40, PH // 2, 1.4)
            for (cn, slot), (_, J) in sorted(ppl.items()):
                if cn == c.name:
                    draw_person(panel, c, J, COLOURS[slot % len(COLOURS)])
            # the other Kinect's skeletons, through the transform the tracker fuses with, dotted
            H = status.get('H_BA') if isinstance(status, dict) else None
            gaps = []
            if H is not None and len(cams) >= 2:
                H = np.array(H, float).reshape(4, 4)
                Hc = H if c.name == 'A' else np.linalg.inv(H)          # other camera -> this camera
                other = 'B' if c.name == 'A' else 'A'
                mine = [J for (cn, _), (_, J) in ppl.items() if cn == c.name]
                for (cn, slot), (_, J) in sorted(ppl.items()):
                    if cn != other:
                        continue
                    Jo = xform(Hc, J)
                    draw_other(panel, c, Jo, SRC_COL[other])
                    g = [skel_gap(Jm, Jo) for Jm in mine]
                    g = [x for x in g if x is not None]
                    if g:
                        gaps.append(min(g))
            draw_stage(panel, c, status)
            if H is not None:
                other = 'B' if c.name == 'A' else 'A'
                msg = 'dotted = Kinect %s via tracker transform' % other
                if gaps:
                    msg += '   3D gap: ' + ', '.join('%.0f cm' % (x * 100) for x in gaps)
                text(panel, msg, 20, 90, 0.9, SRC_COL[other])
            for pid, X, col in tags:                 # the demo's tracker ids (its roots are in camera A's frame)
                Hs = status.get('H_BA') if isinstance(status, dict) else None
                if c.name != 'A' and Hs is not None:         # the tracker's own transform
                    Hm = np.linalg.inv(np.array(Hs, float).reshape(4, 4))
                    X = Hm[:3, :3] @ np.asarray(X) + Hm[:3, 3]
                elif c.name != 'A' and rigid.get('A') and rigid.get(c.name):
                    Ra, ta, sa = rigid['A']; Rc, tc, sc = rigid[c.name]
                    X = Rc.T @ (sa * Ra @ np.asarray(X) + ta - tc) / sc
                tag(panel, c, pid, X, col, now, dt_tag)
            if getattr(c, 'ir_reg', None) is not None:      # IR blended over colour, registered
                irb, m_ = c.ir_reg
                bl = cv2.addWeighted(panel, 1.0 - IR_ALPHA, irb, IR_ALPHA, 0.0)
                panel[m_] = bl[m_]
            n = sum(1 for (cn, _) in ppl if cn == c.name)
            text(panel, 'Kinect %s  %2.0f fps  %d %s' % (c.name, c.fps(now), n, 'person' if n == 1 else 'people'), 20, 44, 1.1)
        # status area
        if now - t_status > 0.5:
            t_status = now
            try:
                with open(a.status) as f:
                    status = json.load(f)
            except (OSError, ValueError):
                status = {}
        y = 2 * (PH + 6) + 44
        line = time.strftime('%H:%M:%S')
        if isinstance(status, dict) and status:
            line += '   %d people   pose age %s s' % (len(status.get('people') or []), status.get('pose_age'))
        else:
            line += '   demo status: (none)'
        text(screen, line, 20, y, 1.0, (255, 255, 255), 2)
        draw_perf(screen, 12, y + 16, SW - 24, SH - (y + 16) - 8, now)
        if a.snap:
            if now > t_snap:
                cv2.imwrite(a.snap, screen); print('->', a.snap, {c.name: getattr(c, 'fit_err', None) for c in cams}); return
            time.sleep(0.03); continue
        cv2.imshow('preview', screen)
        if cv2.waitKey(1) & 0xFF in (27, ord('q')):
            break


if __name__ == '__main__':
    main()
