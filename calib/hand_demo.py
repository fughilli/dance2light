#!/usr/bin/env python3
"""Body-tracking demo on the box: pose-service OSC (Kinect A) and the Vive stylus ->
light on every surveyed fixture, plus the pose shared memory the goose piano reads.

  pose-service --osc 127.0.0.1:9100  ->  hand_demo.py
      - every datagram forwarded unchanged to --forward (the TV preview)
      - people (camera --cam): a raised hand glows; a pointed arm (straight, away from the
        body) is a flashlight cone from the hand along the forearm. Two slots per fixture.
      - the Vive stylus (lh_world streams its pose on udp 9103, W'): a white flashlight
        from its tip along its axis; it takes slot 2 while it is live.
      - the people as K2PS v7 shared memory (MediaPipe-33 layout) at --shm, status json

Fixtures: --fixture NAME for each, calibrations from <calib>A/NAME.json (Kinect A frame,
used for hands) and, for the stylus, every <calib>{A,B}/NAME.json whose PixieLamp2 survey
carries the camera's pose in W (lighthouse.T_WK); the stylus beam is averaged over cameras.

    hand_demo.py --fixture PixieLamp2 --fixture BigLamp
"""
import argparse, collections, json, math, mmap, os, socket, struct, time
import numpy as np
from scipy.optimize import linear_sum_assignment   # at start-up: a lazy import stalled the first tracking frame ~0.5 s

ap = argparse.ArgumentParser()
ap.add_argument('--fixture', action='append', default=[], help='Splanc fixture to drive (repeat); none: tracking only (e.g. searchlights alone)')
ap.add_argument('--calib', default='/var/lib/ci-sensing/demo/calib', help='prefix: <calib>A/, <calib>B/')
ap.add_argument('--cam', default='A')
ap.add_argument('--world', default='/var/lib/ci-sensing/demo/kinect_%s_world.json', help='camera -> W fits (solve_kinect_world.py), %%s = camera; for the stylus on surveyed fixtures')
ap.add_argument('--world-rigid', default='/var/lib/ci-sensing/demo/kinect_%s_world_rigid.json', help='rigid camera -> W fit, for hands on tracked fixtures')
ap.add_argument('--tracked', action='append', default=[], help="fixture that tracks itself (P4 + Vive tracker): it follows its own /lh/fixture_pose, sent through the lh_world relay")
ap.add_argument('--relay', default='127.0.0.1:9200')
ap.add_argument('--features', default='127.0.0.1:9104', help='per-frame interaction features (JSON over UDP) for the music engine')
ap.add_argument('--rays', default='127.0.0.1:9107,127.0.0.1:9108', help='per-frame pointing rays (JSON over UDP), comma-separated host:port: the searchlight bridge (searchlights.py, 9107) and its browser preview (searchlight_preview.py, 9108); empty: off')
ap.add_argument('--live-calib', default='/var/lib/ci-sensing/demo/live', help='camera-A calibration files kept current for the goose piano')
ap.add_argument('--stylus-tip', default='/var/lib/ci-sensing/calib/stylus-LHR-10F97524.json')
ap.add_argument('--listen', type=int, default=9100)
ap.add_argument('--stylus-port', type=int, default=9103)
ap.add_argument('--forward', default='', help='also forward pose datagrams here (the pose service now feeds the TV preview itself)')
ap.add_argument('--port', type=int, default=9000, help="fixtures' OSC port")
ap.add_argument('--shm', default='/run/demo/pose_splanc.shm')
ap.add_argument('--status', default='/run/demo/status.json')
ap.add_argument('--rate', type=float, default=40.0)
# replay (rec/replay.py): run a second instance against recorded data without touching the live show
ap.add_argument('--kinect-shm', default='/run/kinect/%s.shm', help='Kinect bridge shm pattern (multi-view refits)')
ap.add_argument('--tel', default='127.0.0.1:9106', help='timing events for the TV plot (host:port)')
ap.add_argument('--preview', default='127.0.0.1:9102', help='TV preview: person id tags (host:port)')
ap.add_argument('--sink', default='', help='host:port: send ALL fixture datagrams here instead of to the fixtures (replay)')
ap.add_argument('--fuse-file', default='/var/lib/ci-sensing/demo/fuse_offset_%s.json')
ap.add_argument('--no-bones', action='store_true', help='turn the bone-length filter off (for comparison)')
ap.add_argument('--stage', default='/var/lib/ci-sensing/demo/stage.json',
                help='performance area: {"poly": [[x, y], ...] room frame W (m), "floor_z": z}; nobody outside it is tracked (absent: no limit)')
ap.add_argument('--h-ba', default='/var/lib/ci-sensing/demo/H_BA_fixed.json', help='fixed B -> A transform (rec/fit_hba.py); absent: solved live')
ap.add_argument('--planes', default='/var/lib/ci-sensing/demo/planes.json',
                help='virtual planes in the room (W): crossing one with a held tracked lamp lights its slice and plucks a string')
ap.add_argument('--c6', action='append', default=None,
                help='fixtures on C6 firmware (a slower render: a longer mailbox pacing window)')
ap.add_argument('--mailbox-entries', type=int, default=8,
                help='per lamp frame, at most this many of the firmware OSC mailbox\'s 12 4-float entries (see send_to)')
ap.add_argument('--point-chord', action='store_true', help='an arm counts whenever its shoulder and wrist are seen; its ray is the shoulder->wrist line (searchlights: visibility is the gesture)')
ap.add_argument('--smooth', type=float, default=18.0, help='palm smoothing rate (1/s)')
ap.add_argument('--conf', type=float, default=0.35)
a = ap.parse_args()


class Fixture:
    def __init__(self, name):
        self.name = name
        self.cal = {}
        for c in 'AB':
            f = '%s%s/%s.json' % (a.calib, c, name)
            if os.path.exists(f):
                j = json.load(open(f))
                self.cal[c] = (np.array(j['R']), np.array(j['t']), float(j.get('s', 1.0)))
                self.host = j['host']
        self.tracked = name in a.tracked
        self.T_FW = None              # live: inverse of the lamp's own T_WF
        self.T_WF = None
        self.t_pose = 0.0
        # held (picked up) state, from the lamp's own tracker
        self.hist = collections.deque()       # (t, centre in W, R)
        self.rest = None                      # (centre, R) where it last lay still
        self.held = False
        self.t_still = None                   # since when it has been still
        self.vel = np.zeros(3); self.ang_speed = 0.0
        self.side = {}                        # plane index -> last side (+1 / -1)
        self.flash = {}                       # plane index -> time of the last crossing
        self.fx_dist = None                   # surface distance to the nearest other fixture (m)
        self.usable = False
        self.map_model = not (0.8 <= self.cal[a.cam][2] <= 1.25) if a.cam in self.cal else True
        if a.cam not in self.cal:
            self.cal[a.cam] = self._via_world(a.cam)
        j = json.load(open('%s%s/%s.json' % (a.calib, a.cam if os.path.exists('%s%s/%s.json' % (a.calib, a.cam, name)) else
                                               next(c for c in 'AB' if c != a.cam), name)))
        m = np.genfromtxt(j['map'], delimiter=',', skip_header=1)
        P = m[:, 1:4][m[:, 4] > 0.5] if m.shape[1] > 4 else m[:, 1:4]
        self.c_map = P.mean(0)                                   # map units
        self.r_map = float(np.percentile(np.linalg.norm(P - self.c_map, axis=1), 90))
        self.unit = self.cal[a.cam][2] if self.map_model else 1.0   # metres per map unit

    def _via_world(self, cam):
        """A fixture surveyed only by the other camera: its survey carried into camera `cam`'s
        frame through both cameras' room fits (rigid), as a map-model similarity q = s R p + t."""
        o = next(c for c in self.cal if c != cam)
        Ro, to, so = self.cal[o]
        S1, T1 = (so, to) if not (0.8 <= so <= 1.25) else (1.0, to / so)      # q_o = S1 Ro p + T1
        Rw_o, tw_o, sw_o = T_WK_RIGID[o]; Rw_c, tw_c, sw_c = T_WK_RIGID[cam]
        R = Rw_c.T @ Rw_o @ Ro
        S = sw_o * S1 / sw_c
        T = Rw_c.T @ (sw_o * Rw_o @ T1 + tw_o - tw_c) / sw_c
        print('hand_demo: %s: no camera %s survey; using camera %s via the room fits' % (self.name, cam, o), flush=True)
        return (R, T, S)

    def live(self):
        return self.tracked and self.T_FW is not None

    def to_map(self, c, q):
        if self.live() and c in T_WK_RIGID:
            R, t, s = T_WK_RIGID[c]
            x = s * R @ np.asarray(q, float) + t
            return self.T_FW[:3, :3] @ x + self.T_FW[:3, 3]
        R, t, s = self.cal[c]
        if self.map_model:
            return R.T @ (np.asarray(q, float) - t) / s
        return R.T @ (np.asarray(q, float) - t / s)

    def centre_cam(self):
        """The fixture's centre in camera a.cam's frame (live for tracked fixtures)."""
        if self.live() and a.cam in T_WK_RIGID:
            R, t, s = T_WK_RIGID[a.cam]
            x = self.T_WF[:3, :3] @ self.c_map + self.T_WF[:3, 3]
            return R.T @ (x - t) / s
        R, t, s = self.cal[a.cam]
        if self.map_model:
            return s * R @ self.c_map + t
        return R @ self.c_map + t / s

    def dir_to_map(self, c, d):
        if self.live() and c in T_WK_RIGID:
            v = self.T_FW[:3, :3] @ (T_WK_RIGID[c][0] @ np.asarray(d, float))
            return v / np.linalg.norm(v)
        return self.cal[c][0].T @ np.asarray(d, float)


def load_world(pattern):
    out = {}
    for c in 'AB':
        f = pattern % c
        if os.path.exists(f):
            k = json.load(open(f))
            out[c] = (np.array(k['R']), np.array(k['t']), float(k.get('s', 1.0)))
    return out


T_WK = load_world(a.world)                 # x_W = s R x_cam + t (absorbs the LED depth bias, like the surveys)
T_WK_RIGID = load_world(a.world_rigid)     # rigid: for real surfaces (hands)
fixtures = [Fixture(n) for n in a.fixture]
tip_S = np.array(json.load(open(a.stylus_tip))['c_S']) if os.path.exists(a.stylus_tip) else None
STYLUS_REVERSED = True    # hold the stylus by its tip: the beam comes out of the tracker end
fwd = (a.forward.rsplit(':', 1)[0], int(a.forward.rsplit(':', 1)[1])) if a.forward else ('', 0)


def quat_to_mat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def ostr(x):
    b = x.encode(); return b + b'\0' * (4 - len(b) % 4)


def osc(addr, vals):
    return ostr(addr) + ostr(',' + 'f' * len(vals)) + struct.pack('>%df' % len(vals), *vals)


def parse(d):
    i = d.index(b'\0'); addr = d[:i].decode(); o = (i + 4) & ~3
    j = d.index(b'\0', o); tags = d[o + 1:j].decode(); o = (j + 4) & ~3
    return addr, np.frombuffer(d, '>f4', tags.count('f'), o).astype(np.float64)


def unit(v):
    n = np.linalg.norm(v); return v / n if n > 1e-9 else None


# ---- COCO-WholeBody (23 body+feet, 21 left hand, 21 right hand) -> MediaPipe 33
LH, RH = 23, 44
MP = {0: 0, 1: 1, 2: 1, 3: 1, 4: 2, 5: 2, 6: 2, 7: 3, 8: 4, 9: 0, 10: 0, 11: 5, 12: 6, 13: 7, 14: 8,
      15: 9, 16: 10, 17: LH + 17, 18: RH + 17, 19: LH + 5, 20: RH + 5, 21: LH + 4, 22: RH + 4,
      23: 11, 24: 12, 25: 13, 26: 14, 27: 15, 28: 16, 29: 19, 30: 22, 31: 17, 32: 20}
PERSON_OFF, PERSON_SIZE, MAXP, P_LM3 = 128, 2816, 10, 692
SHM_SIZE = PERSON_OFF + MAXP * PERSON_SIZE
os.makedirs(os.path.dirname(a.shm), exist_ok=True)
with open(a.shm, 'wb') as f:
    f.write(b'\0' * SHM_SIZE)
shm_f = open(a.shm, 'r+b'); shm = mmap.mmap(shm_f.fileno(), SHM_SIZE)
shm[0:4] = b'K2PS'; struct.pack_into('<I', shm, 4, 7)
seq = 0

# per person: the left arm (and glow) in this colour, the right arm in it with its channels rotated
# (r, g, b -> b, r, g: the effects do the same): orange / spring green, blue / rose, yellow / cyan,
# violet / gold, all eight apart
COLOURS = [(1.0, 0.35, 0.0), (0.1, 0.4, 1.0), (1.0, 1.0, 0.1), (0.7, 0.1, 1.0)]


def arm2(c):
    return (c[2], c[0], c[1])
STYLUS_COLOUR = (1.0, 0.9, 0.75)
NSLOTS = 3              # light slots per fixture (kinect_hand_light.fx generated with this many)
STYLUS_IDLE = 5.0       # s: a stylus that hasn't moved this long (lying on a table) gives up its slot
STYLUS_HOLD = 1.0       # s: hold the last stylus beam through short tracking dropouts (occlusion)


class Person:
    def __init__(self, pid):
        self.id = pid; self.seen = 0.0; self.root = None; self.J = None
        self.palm = [None, None]; self.palm_t = [0.0, 0.0]; self.up = [False, False]
        self.point = [False, False]; self.ray = [None, None]; self.env = [{}, {}]
        self.last_ab = None
        self.shin_ray = [None, None]; self.shin_t = [0.0, 0.0]; self.shin_pt = [False, False]


people = {}
next_id = [1]


def valid(J, i):
    return J[i, 3] >= a.conf and J[i, 2] > 0.1


def root_of(J):
    """A body's centre for tracking: the median of its confident body joints (0..16), so one bad
    joint (a stray depth or triangulation) can't move it; None with fewer than 4."""
    pts = np.array([J[i, :3] for i in range(17) if valid(J, i)])
    return np.median(pts, axis=0) if len(pts) >= 4 else None

def horiz(X):
    """A point (camera a.cam's frame) -> its horizontal position in the room (W x, y; W +Z is up).
    People are told apart by where they stand: a partial skeleton (legs missed for a frame) moves
    a body's centre up and down, not sideways."""
    if X is None:
        return None
    if a.cam in T_WK_RIGID:
        R, t, s_ = T_WK_RIGID[a.cam]
        return (s_ * R @ np.asarray(X, float) + t)[:2]
    return np.asarray(X, float)[[0, 2]]


BIRTH_JOINTS = 10
TRACK_GATE = 1.0          # m from a track's predicted centre (horizontal, room frame) to keep its id
DOUBLE_SKEL = 0.18        # m: a leftover skeleton whose joints lie this close to a matched person's is them seen twice
REACQUIRE_S, REACQUIRE_D = 8.0, 1.5   # s, m: a lost person gets their id back near where they were (edges: gaps of 3-4.5 s, rec/20261204-231209)
births = collections.deque(maxlen=60)   # at each new id: distance to the nearest existing person (m)


def skel_dist(J1, J2):
    """Median distance between two skeletons' corresponding body joints (both confident; at least 5
    in common), else inf. The same body seen twice: a few cm. Two people, even dancing cheek to
    cheek: heads, hands and knees apart, tens of cm."""
    # body joints 0-14 only: ankles and feet get their depth off the floor, and between the two
    # Kinects they disagree by 30 cm to over a metre; with them in, ~11% of one person's two
    # copies (A + B) scored over the limit and stayed two tracks (rec/20261204-214844: 2.9%
    # without them)
    m = [(J1[i, :3], J2[i, :3]) for i in range(15) if valid(J1, i) and valid(J2, i)]
    if len(m) < 5:
        return float('inf')
    return float(np.median([np.linalg.norm(a_ - b_) for a_, b_ in m]))


def njoints(J):
    return int(sum(1 for i in range(23) if valid(J, i)))


def associate(frame, now):
    """Skeletons -> tracked people, with temporal consistency:
      * each track predicts its centre from its recent horizontal velocity; skeletons are assigned
        optimally (not greedily) on horizontal room distance to those predictions, within TRACK_GATE
        (established tracks preferred);
      * a leftover skeleton within DOUBLE_D of a track matched this frame is that person seen twice:
        dropped, never a new person;
      * a leftover skeleton near a track lost in the last REACQUIRE_S (within REACQUIRE_D of where it
        was last seen) takes that track back: someone briefly hidden keeps their id;
      * only then a new person, which counts after 3 sightings with most of a body."""
    roots = [root_of(J) for J in frame]
    idx = [k for k, r in enumerate(roots) if r is not None]
    H = {k: horiz(roots[k]) for k in idx}
    cand = [p for p in people.values() if now - p.seen < 1.0]

    def predict(p):
        h = horiz(p.root)
        v = getattr(p, 'hvel', None)
        return h if v is None else h + v * min(now - p.seen, 0.3)

    out, taken, matched = [], set(), []
    if idx and cand:
        P_ = [predict(p) for p in cand]
        D_ = np.array([[np.linalg.norm(P_[c] - H[k]) for c in range(len(cand))] for k in idx])
        S_ = np.array([[min(skel_dist(cand[c].J, frame[k]), 1.0) for c in range(len(cand))] for k in idx])
        C = D_ + 0.6 * S_ + np.array([[0.0 if getattr(p, 'hits', 0) >= 10 else 0.25 for p in cand]])
        rows, cols = linear_sum_assignment(C)
        for r_, c_ in zip(rows, cols):
            if D_[r_, c_] <= TRACK_GATE:
                k = idx[r_]; p = cand[c_]
                dtp = max(now - p.seen, 1e-3)
                v_new = (H[k] - horiz(p.root)) / dtp
                p.hvel = v_new if getattr(p, 'hvel', None) is None else p.hvel + (v_new - p.hvel) * 0.3
                p.hvel = p.hvel * min(1.0, 3.0 / max(np.linalg.norm(p.hvel), 1e-6))   # at most 3 m/s
                p.root, p.seen, p.J = roots[k], now, frame[k]
                p.hits = getattr(p, 'hits', 0) + 1
                taken.add(k); out.append(p); matched.append(p)
    for k in idx:
        if k in taken:
            continue
        dd = [skel_dist(p.J, frame[k]) for p in matched]
        if dd and min(dd) < DOUBLE_SKEL:                    # that person's body, seen twice
            births.append(('double', round(float(min(dd)), 2)))
            continue
        lost = [p for p in people.values() if p not in out and now - p.seen < REACQUIRE_S and getattr(p, 'hits', 0) >= 3]
        dl = [(np.linalg.norm(horiz(p.root) - H[k]), p) for p in lost]
        if dl and min(dl, key=lambda x: x[0])[0] < REACQUIRE_D:
            d0, p = min(dl, key=lambda x: x[0])
            p.root, p.seen, p.J, p.hvel = roots[k], now, frame[k], None
            p.hits = getattr(p, 'hits', 0) + 1
            out.append(p); matched.append(p)
            births.append(('reacquired', round(float(d0), 2)))
            continue
        if njoints(frame[k]) < BIRTH_JOINTS:                # a new person needs most of a body
            continue
        near = [np.linalg.norm(horiz(q.root) - H[k]) for q in people.values()]
        births.append(('new', round(float(min(near)), 2) if near else None))
        p = Person(next_id[0]); next_id[0] += 1; people[p.id] = p
        p.root, p.seen, p.J, p.hits = roots[k], now, frame[k], 1
        out.append(p)
    for p in out:                                     # static, partial "people" (posters, objects)
        nj = njoints(p.J)
        p.best_nj = max(getattr(p, 'best_nj', 0), nj)
        if getattr(p, 'anchor', None) is None or np.linalg.norm(p.root - p.anchor) > 0.05:
            p.anchor = p.root.copy(); p.anchor_t = now
        p.ghost = now - p.anchor_t > 10.0 and p.best_nj < 14
    for pid in [pid for pid, p in people.items() if now - p.seen > REACQUIRE_S + 0.5 or (getattr(p, 'hits', 0) < 3 and now - p.seen > 0.3)]:
        del people[pid]
    return [p for p in out if getattr(p, 'hits', 0) >= 3 and not getattr(p, 'ghost', False)]


def update_hands(p, now, dt):
    J = p.J
    hips = [J[i, 1] for i in (11, 12) if valid(J, i)]
    sh = [J[i, 1] for i in (5, 6) if valid(J, i)]
    hip_y = np.mean(hips) if hips else (np.mean(sh) - 0.5 if sh else None)
    al = 1 - math.exp(-a.smooth * dt)
    for k, base in ((0, LH), (1, RH)):
        idx = [base + i for i in (0, 5, 9, 13, 17)]
        pts = [J[i, :3] for i in idx if valid(J, i)]
        if len(pts) < 3:
            pts = [J[9 + k, :3]] if valid(J, 9 + k) else []
        if not pts:
            continue
        q = np.mean(pts, 0)
        e = p.palm[k]
        p.palm[k] = q if e is None or now - p.palm_t[k] > 0.5 or np.linalg.norm(q - e) > 0.35 else e + (q - e) * al
        p.palm_t[k] = now
        if hip_y is not None:                     # hysteresis: up above hip+0.15, down below hip+0.05
            h = p.palm[k][1] - hip_y
            p.up[k] = h > 0.15 or (p.up[k] and h > 0.05)
        # pointing: arm out (shoulder-wrist reach) and fairly straight, or a confident index finger
        p.point[k] = pointing = is_pointing(p, J, k)
        if not pointing:
            p.ray[k] = None
            p.env[k] = {}
            continue
        o, d = point_ray(p, J, k, dt)
        if d is None:
            continue
        r = p.ray[k]
        p.ray[k] = (o, d) if r is None else (r[0] + (o - r[0]) * al, unit(r[1] + (d - r[1]) * al))


FINGER_CONF, ARM_CONF = 0.6, 0.45
USE_FINGER = False        # the index finger is too jittery at this camera distance: forearm, then shoulder->wrist
ENV_TAU = 0.35            # s: how fast a pointing source's weight follows its availability


def finger_dir(J, k):
    """Index finger MCP -> tip, when its joints are confident, straight and plausibly sized."""
    b = LH if k == 0 else RH
    mcp, pip, tip, wr = b + 5, b + 6, b + 8, b + 0
    if min(J[i, 3] for i in (mcp, pip, tip)) < FINGER_CONF or min(J[i, 2] for i in (mcp, pip, tip)) <= 0.1:
        return None
    a, m, t = J[mcp, :3], J[pip, :3], J[tip, :3]
    L = np.linalg.norm(t - a)
    if not 0.03 < L < 0.14:
        return None                                   # depth lifted onto something else
    u1, u2 = unit(m - a), unit(t - m)
    if u1 is None or u2 is None or float(u1 @ u2) < 0.75:
        return None                                   # curled
    if valid(J, wr) and np.linalg.norm(t - J[wr, :3]) > 0.25:
        return None
    return t, unit(t - a)


def arm_dirs(J, k):
    S_, E_, W_ = 5 + k, 7 + k, 9 + k
    fore = chord = None
    if J[E_, 3] >= ARM_CONF and J[W_, 3] >= ARM_CONF and J[E_, 2] > 0.1 and J[W_, 2] > 0.1:
        fore = unit(J[W_, :3] - J[E_, :3])
    if J[S_, 3] >= ARM_CONF and J[W_, 3] >= ARM_CONF and J[S_, 2] > 0.1 and J[W_, 2] > 0.1:
        chord = unit(J[W_, :3] - J[S_, :3])
    return fore, chord


def is_pointing(p, J, k):
    S_, E_, W_ = 5 + k, 7 + k, 9 + k
    if not (valid(J, S_) and valid(J, W_)):
        return False
    reach = np.linalg.norm(J[W_, :3] - J[S_, :3])
    if a.point_chord:                                  # visibility only: shoulder and wrist seen (searchlights)
        return reach > 0.12                            # (just enough for a direction)
    straight = 1.0
    if valid(J, E_):
        u1, u2 = unit(J[E_, :3] - J[S_, :3]), unit(J[W_, :3] - J[E_, :3])
        if u1 is not None and u2 is not None:
            straight = float(u1 @ u2)
    if p.point[k]:
        return straight > 0.6 and reach > 0.36
    return straight > 0.8 and reach > 0.45


def point_ray(p, J, k, dt):
    """Pointing ray: index finger if confident, else forearm, else shoulder->wrist chord.
    Each source's weight follows its availability through an envelope (time constant
    ENV_TAU), and the ray is their weighted blend, so a change of source glides instead of
    jumping. A source that drops out keeps its last direction while its weight decays."""
    fd = finger_dir(J, k) if USE_FINGER else None
    fore, chord = arm_dirs(J, k)
    if a.point_chord:                                  # shoulder -> wrist only
        fd = fore = None
    best = 'finger' if fd is not None else ('fore' if fore is not None else ('chord' if chord is not None else None))
    cur = {'finger': fd[1] if fd is not None else None, 'fore': fore, 'chord': chord}
    env = p.env[k]
    al = 1 - math.exp(-dt / ENV_TAU) if dt > 0 else 1.0
    for src in ('finger', 'fore', 'chord'):
        w, last = env.get(src, (0.0, None))
        if cur[src] is not None:
            last = cur[src]
        target = 1.0 if src == best else 0.0
        w = w + (target - w) * al if env else target           # first frame: no glide
        env[src] = (w, last)
    acc = np.zeros(3); tw = 0.0
    for src in ('finger', 'fore', 'chord'):
        w, last = env[src]
        if last is not None and w > 1e-3:
            acc += w * last; tw += w
    d = unit(acc) if tw > 0 else None
    if fd is not None:
        env['tip'] = fd[0]
    wf = env['finger'][0] / tw if tw > 0 else 0.0           # the origin glides between fingertip and palm too
    o = p.palm[k] + wf * (env['tip'] - p.palm[k]) if 'tip' in env else p.palm[k]
    return o, d


# Styluses by tracker serial. 'tip': the measured tip c_S, beam along it (reversed: out of the
# tracker end); 'axis': no tip, the beam leaves the tracker origin along this body axis.
STYLI = {
    'LHR-10F97524': dict(name='stylus', kind='tip', colour=(1.0, 0.9, 0.75)),
    'LHR-C283A4FC': dict(name='stylus2', kind='axis', axis=(0.0, 0.0, 1.0), colour=(0.7, 0.9, 1.0)),   # out of the flat face
}
styli = {sr: dict(t=0.0, o=None, d=None, serial=sr, **cfg) for sr, cfg in STYLI.items()}
stylus = styli['LHR-10F97524']          # the one the helpers act on (set per stylus before calling them)


def is_stylus(p):
    return isinstance(p, str) and p.startswith('stylus:')


def use_stylus(pid):
    global stylus
    stylus = styli[pid.split(':', 1)[1]]
    return stylus


def stylus_in(c, f):
    """Stylus beam (origin, dir) in fixture f's map frame through camera c (a tracked
    fixture: straight from W with its own pose)."""
    if f.live():
        d = f.T_FW[:3, :3] @ stylus['d']
        return f.T_FW[:3, :3] @ stylus['o'] + f.T_FW[:3, 3], d / np.linalg.norm(d)
    R, t, s = T_WK[c]
    o_c = R.T @ (stylus['o'] - t) / s
    d_c = R.T @ stylus['d']
    return f.to_map(c, o_c), f.dir_to_map(c, d_c)


STYLUS_BODY = 0.6                         # glow level around the stylus body (its side brushes fixtures)
STYLUS_HALO, HALO_W, HALO_CONE = 0.35, 0.35, 0.35   # the dim wide halo around the beam: level, m, per m
HALO_NEAR = 1.5                                      # m from the lamp: the halo only within this


def w_in(c, f, x):
    """A room (W) point in fixture f's map frame, through camera c (a tracked fixture: directly)."""
    if f.live():
        return f.T_FW[:3, :3] @ x + f.T_FW[:3, 3]
    R, t, s_ = T_WK[c]
    return f.to_map(c, R.T @ (x - t) / s_)


def slot_mats(f, p, colour, now, stylus_live):
    g = np.zeros(16); l = np.zeros(16)
    if is_stylus(p):
        use_stylus(p)
        rays = [stylus_in('W', f)] if f.live() else [stylus_in(c, f) for c in T_WK if c in f.cal]
        if rays:
            o = np.mean([r[0] for r in rays], 0); d = unit(np.mean([r[1] for r in rays], 0))
            l[0:3], l[3], l[4:7] = o, 1.0, d
            near_m = (np.linalg.norm(o - f.c_map) - f.r_map) * f.unit
            if near_m < HALO_NEAR:                                # cone 2: a wide dim halo round the beam,
                l[8:11], l[11], l[12:15] = o, STYLUS_HALO, d      # only near the lamp (it costs every LED)
            cams = ['W'] if f.live() else [c for c in T_WK if c in f.cal]
            if stylus.get('ends') is not None and cams:          # the glow: the stylus body itself
                g[0:3] = np.mean([w_in(c, f, stylus['ends'][0]) for c in cams], 0)
                g[4:7] = np.mean([w_in(c, f, stylus['ends'][1]) for c in cams], 0)
                g[3] = STYLUS_BODY
        g[7] = 1.0; g[8:11] = colour
        if f.name in POINT_ONLY:
            g[3] = 0.0
        return g, l
    if p is None:
        return g, l
    on = [p.palm[k] for k in (0, 1) if p.palm[k] is not None and p.up[k] and not p.point[k] and now - p.palm_t[k] < 0.4]
    if on:
        p.last_ab = (on[0], on[-1])
    if p.last_ab is not None:
        g[0:3], g[4:7] = f.to_map(a.cam, p.last_ab[0]), f.to_map(a.cam, p.last_ab[1])
    g[3] = 1.0 if on else 0.0
    reaches = False
    if on:                                   # does the raised-hand glow reach this fixture at all?
        a_, b_ = g[0:3], g[4:7]; ab = b_ - a_
        h = np.clip((f.c_map - a_) @ ab / max(ab @ ab, 1e-9), 0, 1)
        reaches = np.linalg.norm(a_ + ab * h - f.c_map) <= f.r_map + (GLOW_R + 2 * GLOW_REACH) / f.unit
    if not reaches and p.J is not None and now - p.seen < 0.5:
        # body proximity: a gentle glow on the side of the fixture facing the person, rising as
        # their nearest joint comes within PROX_FAR of the fixture's surface (lights only)
        c, r = f.c_map, f.r_map
        best = None
        for i in range(len(p.J)):
            if valid(p.J, i):
                x = f.to_map(a.cam, p.J[i, :3])
                dm = float(np.linalg.norm(x - c))
                if best is None or dm < best[0]:
                    best = (dm, x)
        if best is not None:
            dist = max(best[0] - r, 0.0) * f.unit
            lv = float(np.clip((PROX_FAR - dist) / (PROX_FAR - PROX_NEAR), 0.0, 1.0)) ** 2 * PROX_MAX
            if lv > 0.003:
                q = c + (best[1] - c) * (r / max(best[0], 1e-6))
                g[0:3] = q; g[4:7] = q; g[3] = lv
    g[7] = 1.0 if now - p.seen < 0.5 else 0.0
    g[8:11] = colour
    if f.name in POINT_ONLY:
        g[3] = 0.0
    # two cones per person: cone b = arm b (so each arm keeps its colour); shins fill a free cone
    rays = [p.ray[k] if p.ray[k] is not None and now - p.palm_t[k] < 0.4 else None for k in (0, 1)]
    shins = [p.shin_ray[k] for k in (0, 1) if p.shin_ray[k] is not None and now - p.shin_t[k] < 0.4]
    rays = [r_ if r_ is not None else (shins.pop(0) if shins else None) for r_ in rays]
    for b, r_ in enumerate(rays):
        if r_ is None:
            continue
        o, d = r_
        l[8 * b:8 * b + 3] = f.to_map(a.cam, o); l[8 * b + 3] = 1.0
        l[8 * b + 4:8 * b + 7] = f.dir_to_map(a.cam, d)
    return g, l


def face_dir(J):
    """Horizontal facing direction (camera frame) from nose and ears, or None."""
    if not valid(J, 0):
        return None
    ears = [J[i, :3] for i in (3, 4) if valid(J, i)]
    if not ears:
        return None
    f = J[0, :3] - np.mean(ears, 0)
    f[1] = 0.0
    return unit(f)


HELD_MOVE, HELD_TURN = 0.04, 10.0        # m / deg from where it rested: picked up
STILL_POS, STILL_TURN, STILL_FOR = 0.015, 3.0, 2.0   # put down: still to this for this long
HELD_LEVEL, HELD_COLOUR = 0.35, (1.0, 0.72, 0.42)    # the solid glow while held
PLANE_LEVEL, PLANE_W, PLANE_FLASH = 1.0, 0.05, 1.0   # slice level (full value), half-thickness (m), crossing flash


def load_planes():
    try:
        P = json.load(open(a.planes))
    except (OSError, ValueError):
        P = [dict(name='low', n=[0, 0, 1], d=0.55, colour=[0.2, 0.6, 1.0], degree=0),
             dict(name='mid', n=[0, 0, 1], d=0.95, colour=[0.3, 1.0, 0.5], degree=2),
             dict(name='high', n=[0, 0, 1], d=1.35, colour=[1.0, 0.5, 0.2], degree=4),
             dict(name='wall', n=[1, 0, 0], d=0.8, colour=[0.9, 0.3, 1.0], degree=1)]
        try:
            json.dump(P, open(a.planes, 'w'), indent=1)
        except OSError:
            pass
    for q in P:
        n = np.array(q['n'], float); L = np.linalg.norm(n)
        q['nv'] = n / L; q['dv'] = float(q['d']) / L
    return P


planes = load_planes()
t_planes = 0.0
crossings = collections.Counter()        # plane index -> number of crossings (for the music)
cross_info = {}                          # plane index -> dict(speed, dir, t)


def rot_angle(Ra, Rb):
    Ua, _, Va = np.linalg.svd(Ra); Ub, _, Vb = np.linalg.svd(Rb)
    c = (np.trace((Ua @ Va).T @ (Ub @ Vb)) - 1) / 2
    return math.degrees(math.acos(float(np.clip(c, -1, 1))))


def update_motion(f, now):
    """Held state, velocity and plane crossings of a tracked lamp, from its tracker pose."""
    if f.T_WF is None or now - f.t_pose > 0.5:
        return
    if f.hist and now - f.hist[-1][0] > 1.0:     # tracking came back after a gap: start afresh
        f.hist.clear(); f.rest = None; f.side = {}
    c = f.T_WF[:3, :3] @ f.c_map + f.T_WF[:3, 3]
    R = f.T_WF[:3, :3]
    f.hist.append((now, c, R))
    while f.hist and now - f.hist[0][0] > 1.0:
        f.hist.popleft()
    old = [h for h in f.hist if now - h[0] >= 0.08]
    if old:
        t0, c0, R0 = old[-1]
        dt = max(now - t0, 1e-3)
        f.vel += ((c - c0) / dt - f.vel) * 0.5
        f.ang_speed += (rot_angle(R0, R) / dt - f.ang_speed) * 0.5
    if f.rest is None:
        f.rest = (c, R)
    still = all(np.linalg.norm(h[1] - c) < STILL_POS and rot_angle(h[2], R) < STILL_TURN for h in f.hist) and len(f.hist) > 5
    f.t_still = (f.t_still or now) if still else None
    if f.held:
        if f.t_still is not None and now - f.t_still > STILL_FOR:
            f.held = False; f.rest = (c, R)
            print('hand_demo: %s put down' % f.name, flush=True)
    else:
        if np.linalg.norm(c - f.rest[0]) > HELD_MOVE or rot_angle(f.rest[1], R) > HELD_TURN:
            f.held = True; f.side = {}
            print('hand_demo: %s picked up' % f.name, flush=True)
        elif f.t_still is not None:
            f.rest = (c, R)
    if not f.held:
        return
    for i, q in enumerate(planes):
        sd = float(q['nv'] @ c - q['dv'])
        if abs(sd) < 0.015:
            continue
        side = 1 if sd > 0 else -1
        if f.side.get(i) is not None and side != f.side[i]:
            crossings[i] += 1
            cross_info[i] = dict(speed=round(abs(float(f.vel @ q['nv'])), 3), dir=side, t=now, fixture=f.name)
            f.flash[i] = now
        f.side[i] = side


FXP_FAR, FXP_NEAR, FXP_MAX, FXP_COLOUR = 1.0, 0.05, 0.8, (0.55, 0.85, 1.0)   # fixture-to-fixture proximity


def fixture_prox(f):
    """The nearest other fixture: (point on f's surface facing it, in f's map; glow level),
    or None. Distances surface to surface in metres (camera a.cam's frame)."""
    if (f.tracked and not f.live()) or f.name in POINT_ONLY:
        return None
    cf = f.centre_cam(); rf = f.r_map * f.unit
    best = None
    for o in fixtures:
        if o is f or (o.tracked and not o.live()) or not (f.tracked or o.tracked) or o.name in POINT_ONLY:   # fixed pairs never move
            continue
        co = o.centre_cam()
        d = float(np.linalg.norm(co - cf)) - rf - o.r_map * o.unit
        if best is None or d < best[0]:
            best = (d, co)
    if best is None:
        return None
    f.fx_dist = best[0]
    lv = float(np.clip((FXP_FAR - best[0]) / (FXP_FAR - FXP_NEAR), 0.0, 1.0)) ** 2 * FXP_MAX
    if lv < 0.003:
        return None
    c = f.c_map; toward = f.to_map(a.cam, best[1]) - c
    q = c + toward * (f.r_map / max(np.linalg.norm(toward), 1e-6))
    return q, lv, best[0]


NO_PLANE_FX = {'BigLamp', 'FugWidget'}   # PixieLamp2 runs kinect_hand_light_p4.fx (plane slices)
POINT_ONLY = {'FugWidget'}   # wall-mounted, away from the dancer: pointing beams only (no glows, no proximity)   # fixtures running the pre-plane effect (no slice support): no slices


POOL_FX = {'Cube'}         # fixtures running cube_hand_light.fx (a glow/cone pool, not 3 slots)
POOL_G, POOL_C = 4, 6


def send_pool(f, now, stylus_live):
    """Every live person and stylus -> their glow and cones for fixture f (culled and smoothed as
    for the slots), strongest first into the pool; colours through an 8-entry palette."""
    tracks = [('person', p) for p in people.values() if now - p.seen < 0.3 and getattr(p, 'hits', 0) >= 3 and not getattr(p, 'ghost', False)]
    tracks += [('stylus', 'stylus:' + sr) for sr, S_ in styli.items() if S_.get('on')]
    glows, cones, pal = [], [], []
    for kind, p in tracks:
        if kind == 'stylus':
            col = use_stylus(p)['colour']; pid = p
        else:
            col = COLOURS[(p.id - 1) % len(COLOURS)]; pid = p.id
        g, l = slot_mats(f, p, col, now, stylus_live)
        g, l = cull_smooth(f, 'pool:%s' % pid, pid, g, l, now, wide=(False, kind == 'stylus'))
        col = tuple(round(float(x), 3) for x in col)
        if g[3] > 0.003:
            glows.append((float(g[3]), g[0:3].copy(), g[4:7].copy(), col))
        for b in (0, 1):
            if l[8 * b + 3] > 0.003:
                cones.append((float(l[8 * b + 3]), l[8 * b:8 * b + 3].copy(), l[8 * b + 4:8 * b + 7].copy(), float(l[8 * b + 7]),
                              col if b == 0 else arm2(col)))
    dk = duck(now)
    glows = [(lv * dk,) + it[1:] for lv, *rest in glows for it in [(lv, *rest)]]
    cones = [(lv * dk,) + it[1:] for lv, *rest in cones for it in [(lv, *rest)]]
    glows = sorted(glows, key=lambda x: -x[0])[:POOL_G]
    cones = sorted(cones, key=lambda x: -x[0])[:POOL_C]
    for it in glows + cones:
        if it[-1] not in pal and len(pal) < 4:
            pal.append(it[-1])
    ix = lambda c: pal.index(c) if c in pal else 0
    G_ = np.zeros((2, 16)); C_ = np.zeros((3, 16)); P_ = np.zeros((2, 16))
    for n, (lv, a_, b_, c) in enumerate(glows):
        m, o = divmod(n, 2); o *= 8
        G_[m, o:o + 3] = a_; G_[m, o + 3] = min(lv, 15.0); G_[m, o + 4:o + 7] = b_; G_[m, o + 7] = ix(c)
    for n, (lv, ap, d_, w_, c) in enumerate(cones):
        m, o = divmod(n, 2); o *= 8
        C_[m, o:o + 3] = ap; C_[m, o + 3] = min(lv, 15.0) + 16 * ix(c); C_[m, o + 4:o + 7] = d_; C_[m, o + 7] = w_
    for n, c in enumerate(pal):
        m, o = divmod(n, 4); o *= 4
        P_[m, o:o + 3] = c
    for ad, m in [('/g1', G_[0]), ('/g2', G_[1]), ('/c1', C_[0]), ('/c2', C_[1]), ('/c3', C_[2]), ('/pa', P_[0])]:
        msg = osc(ad, [round(float(x), 5) for x in m])
        key = (f.name, ad)
        if last_sent.get(key, (None, 0.0))[0] != msg or now - last_sent[key][1] > 0.5:
            last_sent[key] = (msg, now)
            send_to(f, msg)
    f.pool_n = (len(tracks), len(glows), len(cones))


# ---- touch: two people's hands, feet or heads meet -> a pulse expands from the contact point
TOUCH_JOINTS = [0, 1, 2, 3, 4, 9, 10, 15, 16, 17, 18, 19, 20, 21, 22] + list(range(23, 65))   # head, wrists, feet, hands
TOUCH_D, TOUCH_REFRACT = 0.12, 1.5          # m; s before the same pair can pulse again
TOUCH_MIN_HITS = 15                         # both tracked for ~0.5 s: a fresh double can't 'touch' its original
PULSE_SPEED, PULSE_DECAY, PULSE_W = 2.5, 1.4, 0.35   # m/s, s (level e-folding), m (shell half-thickness at the start)
PULSE_LEVEL, PULSE_FLASH, DUCK = 3.5, 0.15, 0.85    # peak level; s of a filled flash first; how far everything else dims
touch_state = {}                            # (id, id) -> dict(on, t)
pulse = dict(t0=-1e9, c=None, col=(1.0, 1.0, 1.0))
touches = [0]
touch_kind = ['hand']
PULSE_COLOURS = dict(hand=(1.0, 0.5, 0.0), foot=(0.0, 1.0, 0.0), head=(0.0, 1.0, 1.0), spin=(1.0, 0.0, 1.0))   # full value + saturation
SPIN_TURN, SPIN_WINDOW, SPIN_REFRACT = 2 * math.pi, 3.0, 2.0   # a full turn, within this long; then this before another
SPIN_MAX_STEP, SPIN_STEADY, SPIN_MIN_W = math.radians(60), 1.3, 0.2   # max turn between frames; path / net turn; m of shoulder/hip width
spins = [0]


def fire_pulse(now, centre, kind, extra=None):
    """A pulse from `centre` (camera a.cam's frame), coloured by what set it off; the music gets
    the kind too."""
    reach_ = max([np.linalg.norm(f.centre_cam() - centre) + f.r_map * f.unit for f in fixtures if not (f.tracked and not f.live())] + [1.0])
    pulse.update(t0=now, c=np.asarray(centre, float), col=PULSE_COLOURS.get(kind, (1.0, 1.0, 1.0)), life=(reach_ + 1.0) / PULSE_SPEED)
    touches[0] += 1; touch_kind[0] = kind; touch_extra[0] = extra or {}


touch_extra = [{}]


def update_spin(p, now):
    """Full twirls only. The body's facing (shoulders and hips, horizontal in the room) is followed
    modulo 180 degrees (the pose model can swap left and right when someone turns their back, which
    flips it by 180). A twirl is one steady turn of 360 degrees in one direction within SPIN_WINDOW:
    a frame-to-frame jump of more than SPIN_MAX_STEP (a mislabelled skeleton, not a turn) or a gap in
    tracking starts over, shoulders and hips must agree, and back-and-forth wobble does not add up
    (the path turned may be at most SPIN_STEADY x the net turn)."""
    J = p.J
    if a.cam not in T_WK_RIGID:
        return
    R, t, s_ = T_WK_RIGID[a.cam]
    angs = []
    for a_, b in ((5, 6), (11, 12)):
        if valid(J, a_) and valid(J, b):
            v = R @ (J[b, :3] - J[a_, :3])
            if np.hypot(v[0], v[1]) >= SPIN_MIN_W:          # edge-on / too short to trust: skip
                angs.append(2.0 * math.atan2(v[1], v[0]))   # doubled: blind to a left/right swap
    if not angs:
        return
    if len(angs) == 2:
        dd = (angs[1] - angs[0] + math.pi) % (2 * math.pi) - math.pi
        if abs(dd) > math.radians(2 * 45):                    # shoulders and hips disagree by > 45 degrees
            return
        ang2 = angs[0] + dd / 2
    else:
        ang2 = angs[0]
    sp = getattr(p, 'spin', None)
    if sp is None or now - sp['t'] > 0.25:
        p.spin = dict(prev=ang2, t=now, hist=collections.deque(), t_fire=sp['t_fire'] if sp else -1e9)
        return
    d = (ang2 - sp['prev'] + math.pi) % (2 * math.pi) - math.pi
    sp['prev'] = ang2; sp['t'] = now
    if abs(d) / 2 > SPIN_MAX_STEP:                          # a jump, not a turn: start over
        sp['hist'].clear()
        return
    sp['hist'].append((now, d / 2))
    while sp['hist'] and now - sp['hist'][0][0] > SPIN_WINDOW:
        sp['hist'].popleft()
    total = sum(x[1] for x in sp['hist'])
    path = sum(abs(x[1]) for x in sp['hist'])
    if abs(total) >= SPIN_TURN and path <= SPIN_STEADY * abs(total) and now - sp['t_fire'] > SPIN_REFRACT:
        span = max(now - sp['hist'][0][0], 0.2)
        rate = abs(total) / span                       # rad/s: 0.5 turn/s slow .. 2 turns/s fast
        sp['t_fire'] = now; sp['hist'].clear()
        spins[0] += 1
        fire_pulse(now, p.root, 'spin', dict(dir=1 if total > 0 else -1, speed=round(float(np.clip((rate - math.pi) / (3 * math.pi), 0.0, 1.0)), 3),
                                             turns_s=round(rate / (2 * math.pi), 2)))
        print('hand_demo: twirl by %s (%s, %.2f turns/s)' % (p.id, 'ccw' if total > 0 else 'cw', rate / (2 * math.pi)), flush=True)


def note_touch(kind, extra):
    """A new contact: counted and passed to the music (no light pulse: only a full twirl pulses)."""
    touches[0] += 1; touch_kind[0] = kind; touch_extra[0] = extra or {}


def part_of(k):
    return 'head' if k <= 4 else ('foot' if 15 <= k <= 22 else 'hand')


PART_ORDER = ('hand', 'head', 'foot')
contacts = {}                               # (id, id, part, part) -> dict(t0, speed, last, hist): contacts being held


def check_touch(now):
    """Contacts between two people's hands / heads / feet. Each (person pair, body-part pair) is its
    own contact: it starts when the two parts come within TOUCH_D, is held while they stay within
    1.5 x that (hysteresis), and ends after 0.25 s apart. A new contact (no light: twirls only) 
    reports how fast the parts closed in; the music gets every held contact each frame."""
    live = [p for p in frame_people if p.J is not None and getattr(p, 'hits', 0) >= TOUCH_MIN_HITS]   # established people only
    for i in range(len(live)):
        for j in range(i + 1, len(live)):
            P, Q = (live[i], live[j]) if live[i].id < live[j].id else (live[j], live[i])
            ka = [k for k in TOUCH_JOINTS if valid(P.J, k)]; kb = [k for k in TOUCH_JOINTS if valid(Q.J, k)]
            if not ka or not kb:
                continue
            A_ = np.array([P.J[k, :3] for k in ka]); B_ = np.array([Q.J[k, :3] for k in kb])
            D = np.linalg.norm(A_[:, None, :] - B_[None, :, :], axis=2)
            pa = np.array([part_of(k) for k in ka]); pb = np.array([part_of(k) for k in kb])
            best = {}                                     # (parts) -> (d, centre): the closest of either orientation
            for ca in PART_ORDER:
                for cb in PART_ORDER:
                    ma = pa == ca; mb = pb == cb
                    if not ma.any() or not mb.any():
                        continue
                    sub = D[np.ix_(ma, mb)]
                    m = np.unravel_index(np.argmin(sub), sub.shape)
                    d = float(sub[m])
                    parts = tuple(sorted((ca, cb), key=PART_ORDER.index))
                    if parts not in best or d < best[parts][0]:
                        best[parts] = (d, (A_[np.flatnonzero(ma)[m[0]]] + B_[np.flatnonzero(mb)[m[1]]]) / 2)
            for parts, (d, centre) in best.items():
                key = (P.id, Q.id) + parts
                st = touch_state.setdefault(key, dict(hist=collections.deque(), t_pulse=-1e9))
                st['hist'].append((now, d))
                while st['hist'] and now - st['hist'][0][0] > 0.4:
                    st['hist'].popleft()
                c = contacts.get(key)
                if c is None and d < TOUCH_D:
                    old = [x for x in st['hist'] if now - x[0] >= 0.12] or [st['hist'][0]]
                    v_close = max(0.0, (old[-1][1] - d) / max(now - old[-1][0], 1e-3))
                    spd = float(np.clip(v_close / 2.0, 0.0, 1.0))
                    contacts[key] = dict(t0=now, last=now, speed=spd, mps=v_close)
                    if now - st['t_pulse'] > TOUCH_REFRACT:
                        st['t_pulse'] = now
                        lead = min(parts, key=lambda x: ['head', 'foot', 'hand'].index(x))
                        note_touch(lead, dict(speed=round(spd, 3), mps=round(v_close, 2), pair='-'.join(parts)))
                    print('hand_demo: contact %s-%s %s (%.1f m/s)' % (P.id, Q.id, '-'.join(parts), v_close), flush=True)
                elif c is not None and d < TOUCH_D * 1.5:
                    c['last'] = now
    for key in [k for k, c in contacts.items() if now - c['last'] > 0.25]:
        print('hand_demo: contact %s-%s %s released after %.1f s' % (key[0], key[1], '-'.join(key[2:]), now - contacts[key]['t0']), flush=True)
        del contacts[key]


def contacts_msg(now):
    """the held contacts, oldest first, for the music."""
    return [dict(pair='-'.join(k[2:]), people=[int(k[0]), int(k[1])], age=round(now - c['t0'], 3), speed=round(c['speed'], 3))
            for k, c in sorted(contacts.items(), key=lambda kv: kv[1]['t0'])]


def pulse_msgs(f, now):
    """The current pulse for fixture f: (centre, radius) in its map, colour + level, width."""
    age = now - pulse['t0']
    lv = PULSE_LEVEL * math.exp(-age / PULSE_DECAY) * pulse_tail(age) if pulse['c'] is not None else 0.0
    if lv < 0.01:
        return [('/pulsec', [0.0, 0.0, 0.0, 0.0])]
    c = f.to_map(a.cam, pulse['c'])
    R = PULSE_SPEED * age
    if age < PULSE_FLASH:                          # first a filled flash round the contact point
        rad, w = 0.0, 0.5 + 3.0 * age
    else:                                          # then a thick shell that widens as it travels
        rad, w = R, PULSE_W + 0.15 * R
    return [('/pulse', [float(c[0]), float(c[1]), float(c[2]), rad / f.unit]),
            ('/pulsec', list(map(float, pulse['col'])) + [float(lv)]),
            ('/pulsew', [w / f.unit])]


def duck(now):
    """While a pulse runs, everything else dims to give it room (1 = normal)."""
    if pulse['c'] is None:
        return 1.0
    age = now - pulse['t0']
    return 1.0 - DUCK * math.exp(-age / PULSE_DECAY) * pulse_tail(age)


def pulse_tail(age):
    """1 at the touch, 0 when the shell has passed every fixture (its lifetime): the pulse and the
    dimming of everything else end together, instead of a long invisible tail."""
    life = pulse.get('life', 3.0)
    x = min(max(age / life, 0.0), 1.0)
    return (1.0 - x) ** 0.5


def plane_slot(f, now):
    """While held: the nearest plane through (or just around) the lamp as a plane-slice
    "cone" (negative radius) in slot NSLOTS, and its colour. None if no plane is near."""
    if f.name in NO_PLANE_FX:
        return None
    c = f.T_WF[:3, :3] @ f.c_map + f.T_WF[:3, 3]
    rW = f.r_map * f.unit
    best = None
    for i, q in enumerate(planes):
        sd = abs(float(q['nv'] @ c - q['dv']))
        if sd < rW + PLANE_W and (best is None or sd < best[0]):
            best = (sd, i)
    if best is None:
        return None
    i = best[1]; q = planes[i]
    A = f.T_WF[:3, :3]
    nF = unit(A.T @ q['nv'])
    oF = f.T_FW[:3, :3] @ (q['nv'] * q['dv']) + f.T_FW[:3, 3]
    lv = PLANE_LEVEL + PLANE_FLASH * math.exp(-(now - f.flash.get(i, -1e9)) / 0.35)
    l = np.zeros(16)
    l[0:3], l[3], l[4:7], l[7] = oF, lv, nF, -PLANE_W / f.unit
    return l, q.get('colour', [1, 1, 1])


def features(now):
    """Per person: gaze alignment with each fixture; per hand: each fixture it engages,
    by pointing (the ray passes within 1.4 radii of the centre) or nearness (hand within
    NEAR_M of its surface), with the strike point on the fixture (u: left/right as seen
    along the ray / from the hand, v: up/down; both in fixture radii) and distances."""
    out = []
    for p in frame_people:
        J = p.J
        fd = face_dir(J)
        pe = dict(id=p.id, gaze={}, hands=[])
        for f in fixtures:
            if fd is not None:
                v = f.centre_cam() - J[0, :3]; v[1] = 0.0
                u = unit(v)
                if u is not None:
                    pe['gaze'][f.name] = round(float(fd @ u), 3)
        for k in (0, 1):
            if p.palm[k] is None or now - p.palm_t[k] > 0.4:
                continue
            hd = dict(k=k, fx={})
            for f in fixtures:
                if f.held:                       # a held lamp ignores pointing
                    continue
                c, r = f.c_map, f.r_map
                hand = f.to_map(a.cam, p.palm[k])
                dist_m = max(np.linalg.norm(hand - c) - r, 0.0) * f.unit
                eng = None
                if p.ray[k] is not None:
                    o, d = f.to_map(a.cam, p.ray[k][0]), f.dir_to_map(a.cam, p.ray[k][1])
                    tq = float((c - o) @ d)
                    if tq > 0:
                        q = o + d * tq
                        miss = np.linalg.norm(q - c) / r
                        if miss < 1.4:
                            side = unit(np.cross(np.array([0.0, 1.0, 0.0]), d))
                            if side is None:
                                side = np.array([1.0, 0.0, 0.0])
                            eng = dict(mode='point', u=float((q - c) @ side / r), v=float((q - c)[1] / r), miss=float(miss))
                if eng is None and MUSIC_NEAR and dist_m < NEAR_M:      # off: music follows pointing only
                    w = hand - c
                    toward = unit(c - hand)
                    side = unit(np.cross(np.array([0.0, 1.0, 0.0]), toward)) if toward is not None else None
                    eng = dict(mode='near', u=float(w @ side / r) if side is not None else 0.0, v=float(w[1] / r), miss=0.0)
                if eng is not None:
                    eng['dist_m'] = round(float(dist_m), 3)
                    eng['u'] = round(eng['u'], 3); eng['v'] = round(eng['v'], 3); eng['miss'] = round(eng['miss'], 3)
                    hd['fx'][f.name] = eng
            hd['pointing'] = bool(p.point[k])
            pe['hands'].append(hd)
        for k in (0, 1):                                 # shins point too (k = 2 left, 3 right)
            if p.shin_ray[k] is None or now - p.shin_t[k] > 0.4:
                continue
            hd = dict(k=2 + k, fx={}, pointing=True, shin=True)
            for f in fixtures:
                if f.held:
                    continue
                e = strike(f, *p.shin_ray[k])
                if e is not None:
                    hd['fx'][f.name] = e
            pe['hands'].append(hd)
        out.append(pe)
    # body proximity (lights a gentle glow; the music plays it as a low drone): nearest joint
    for p, pe in zip(frame_people, out):
        m = getattr(p, 'mv', None)
        if m is not None:
            pe['motion'] = dict(speed=round(m['speed'], 3), limb=round(m['limb'], 3), accel=round(m['accel'], 2),
                                crouch=round(m['crouch'], 3), arms_up=m['arms_up'], lat=round(m['lat'], 3))
        pe['prox'] = {}
        for f in fixtures:
            if (f.tracked and not f.live()) or f.name in POINT_ONLY:
                continue
            best = None
            for i in range(len(p.J)):
                if valid(p.J, i):
                    dm = float(np.linalg.norm(f.to_map(a.cam, p.J[i, :3]) - f.c_map))
                    best = dm if best is None or dm < best else best
            if best is not None:
                dist = max(best - f.r_map, 0.0) * f.unit
                if dist < PROX_FAR:
                    pe['prox'][f.name] = round(dist, 3)
    # the stylus: a direct strike, like pointing (the music gives it its own upper voice)
    for sid in [sr for sr, S in styli.items() if S.get('on') and S['o'] is not None]:
        use_stylus('stylus:' + sid)
        hd = dict(k=0, fx={}, pointing=True)
        for f in fixtures:
            if f.held:
                continue
            rays = [stylus_in('W', f)] if f.live() else [stylus_in(c, f) for c in T_WK if c in f.cal]
            if not rays:
                continue
            o = np.mean([r[0] for r in rays], 0); d = unit(np.mean([r[1] for r in rays], 0))
            if d is None:
                continue
            c, r = f.c_map, f.r_map
            tq = float((c - o) @ d)
            if tq <= 0:
                continue
            q = o + d * tq
            miss = np.linalg.norm(q - c) / r
            if miss < 1.4:
                side = unit(np.cross(np.array([0.0, 1.0, 0.0]), d))
                if side is None:
                    side = np.array([1.0, 0.0, 0.0])
                hd['fx'][f.name] = dict(mode='point', u=round(float((q - c) @ side / r), 3), v=round(float((q - c)[1] / r), 3),
                                        miss=round(float(miss), 3), dist_m=round(max(np.linalg.norm(o - c) - r, 0.0) * f.unit, 3))
        out.append(dict(id='stylus:' + stylus['name'], gaze={}, hands=[hd], prox={}))
    gaps = {}
    for i, f in enumerate(fixtures):
        for o in fixtures[i + 1:]:
            if (f.tracked and not f.live()) or (o.tracked and not o.live()) or not (f.tracked or o.tracked) \
                    or f.name in POINT_ONLY or o.name in POINT_ONLY:
                continue
            gaps['%s|%s' % (f.name, o.name)] = round(float(np.linalg.norm(o.centre_cam() - f.centre_cam())) - f.r_map * f.unit - o.r_map * o.unit, 3)
    lamps = {f.name: dict(held=bool(f.held), speed=round(float(np.linalg.norm(f.vel)), 3),
                          vel=[round(float(x), 3) for x in f.vel], ang=round(float(f.ang_speed), 1),
                          pos=[round(float(x), 3) for x in (f.T_WF[:3, :3] @ f.c_map + f.T_WF[:3, 3])])
             for f in fixtures if f.live()}
    pl = [dict(name=q['name'], degree=q.get('degree', i), n=crossings[i], **{k: v for k, v in cross_info.get(i, {}).items() if k != 't'})
          for i, q in enumerate(planes)]
    return dict(t=now, fixtures=[f.name for f in fixtures], people=out, lamps=lamps, planes=pl, gaps=gaps,
                touch=dict(n=touches[0], kind=touch_kind[0], extra=touch_extra[0], age=round(now - pulse['t0'], 3) if pulse['c'] is not None else None),
                contacts=contacts_msg(now))


def rays_msg(now):
    """Every pointing arm as a ray, for the searchlight bridge (searchlights.py). Origin (m) and
    unit direction are in the room frame W (+Z up) when camera a.cam has a room fit, else in
    the camera's own frame (frame='cam'), where each person's torso axis (hips -> shoulders,
    'up') lets the bridge find the vertical. Only established people (as for the light slots)."""
    world = a.cam in T_WK_RIGID
    if world:
        R, t, s_ = T_WK_RIGID[a.cam]
    pt = (lambda x: s_ * R @ np.asarray(x, float) + t) if world else (lambda x: np.asarray(x, float))
    dr = (lambda d: unit(R @ np.asarray(d, float))) if world else (lambda d: unit(np.asarray(d, float)))
    out_ = []
    for p in frame_people:
        if p.J is None or getattr(p, 'hits', 0) < 3 or getattr(p, 'ghost', False):
            continue
        arms = []
        for k in (0, 1):
            r = p.ray[k]
            if not p.point[k] or r is None or r[1] is None or now - p.palm_t[k] > 0.4:
                continue
            d = dr(r[1])
            if d is None:
                continue
            arms.append(dict(k=k, o=[round(float(x), 4) for x in pt(r[0])], d=[round(float(x), 5) for x in d]))
        J = p.J
        sh = [J[i, :3] for i in (5, 6) if valid(J, i)]
        hp = [J[i, :3] for i in (11, 12) if valid(J, i)]
        up = dr(np.mean(sh, 0) - np.mean(hp, 0)) if sh and hp else None
        out_.append(dict(id=p.id, root=[round(float(x), 3) for x in pt(p.root)] if p.root is not None else None,
                         up=[round(float(x), 4) for x in up] if up is not None else None, arms=arms))
    return dict(t=now, frame='W' if world else 'cam', people=out_)


NEAR_M = 0.35
MUSIC_NEAR = False        # a hand near a fixture (not pointing) plays music: off for now
PROX_FAR, PROX_NEAR, PROX_MAX = 2.0, 0.25, 0.55   # body proximity glow: m from the fixture's surface, peak level


def write_shm(frame_people):
    global seq
    seq += 1; struct.pack_into('<Q', shm, 8, seq * 2 + 1)
    for slot in range(MAXP):
        o = PERSON_OFF + slot * PERSON_SIZE
        if slot < len(frame_people):
            p = frame_people[slot]; J = p.J
            lm = np.zeros((33, 4), np.float32)
            for m, c in MP.items():
                if valid(J, c):
                    lm[m] = (J[c, 0], J[c, 1], J[c, 2], min(1.0, J[c, 3] + 0.3))
            struct.pack_into('<II', shm, o, 1, p.id)
            struct.pack_into('<I', shm, o + 16, 0)
            shm[o + P_LM3:o + P_LM3 + lm.nbytes] = lm.tobytes()
        else:
            struct.pack_into('<II', shm, o, 0, 0)
    struct.pack_into('<Q', shm, 8, seq * 2 + 2)


sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
sock.bind(('0.0.0.0', a.listen)); sock.setblocking(False)
ssock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
ssock.bind(('127.0.0.1', a.stylus_port)); ssock.setblocking(False)
out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)   # local traffic only (TV tags, timing, music features)
out.setblocking(False)
# One socket per fixture, non-blocking, with a small send buffer. A datagram stays charged to its
# socket until the Wi-Fi driver has sent it, so with one shared socket a backed-up link (BigLamp,
# the cube) filled the buffer and every send failed: to all fixtures and even to localhost
# (rec/20261204-214844: gaps up to ~0.4 s on the air, ~1.7 s in the timing data). Now a slow
# link only drops its own updates, and never queues more than ~100 ms of them.
FX_SNDBUF = 16384
fx_socks = {}


def fx_sock(f):
    s_ = fx_socks.get(f.name)
    if s_ is None:
        s_ = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s_.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, FX_SNDBUF)
        s_.setblocking(False)
        fx_socks[f.name] = s_
    return s_
tx_drops = collections.Counter()
PREVIEW = (a.preview.rsplit(':', 1)[0], int(a.preview.rsplit(':', 1)[1]))
SINK = (a.sink.rsplit(':', 1)[0], int(a.sink.rsplit(':', 1)[1])) if a.sink else None
rsock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)          # tracked fixtures: via the relay, which returns their poses
rsock.bind(('127.0.0.1', 0)); rsock.setblocking(False)
relay = a.relay.rsplit(':', 1); relay = (relay[0], int(relay[1]))
t_live_write = 0.0
os.makedirs(a.live_calib, exist_ok=True)


C6 = set(a.c6 or [])      # all current fixtures are P4s (CampTherapy P4 replaced FugWidget's C6, 2026-12-05)
last_sent = {}
# Mailbox pacing. A Splanc lamp keeps received OSC in a per-frame mailbox of 12 entries of 4
# floats (firmware/osc Mailbox<12>, player_app/ffi.rs), drained at each render frame; a message
# whose entries don't fit is DROPPED whole. A mat4 takes 4 entries, so a burst of more than 3
# between two frames loses the rest: replaying rec/20261204-214844 through that rule, ~10% of all
# updates were dropped, slot 3 80-90% (rec/mailbox_sim.py): the lamps' stutter. So every lamp's
# datagrams go through a latest-wins queue per address, sent oldest-first, at most
# --mailbox-entries entries per window of a bit more than one lamp frame. The cube (host
# player) has no such mailbox and is sent directly.
pend = {}                 # fixture -> OrderedDict(addr -> datagram), latest value per address
FRAME_WIN = {}            # fixture -> pacing window (s)
P4_WIN, C6_WIN = 0.010, 0.016    # 125 fps lamp frame = 8 ms (+ margin); C6 effects render slower
# measured render rates (console [ft] fps=) where not 125: the window must exceed one frame, or two
# windows' entries can land in the same drain
FIXTURE_FPS = {'FugWidget': 80.0}     # CampTherapy P4, 500 LEDs: 80 fps (12 ms frames)


def mailbox_entries(msg):
    try:
        e = msg.index(b'\0'); o = (e + 4) & ~3
        e2 = msg.index(b'\0', o)
        n = sum(1 for c in msg[o + 1:e2] if c in b'fi')
    except ValueError:
        return 4
    return max(1, -(-n // 4))


TEL = (a.tel.rsplit(':', 1)[0], int(a.tel.rsplit(':', 1)[1]))   # timing events for the TV preview's pipeline plot (JSON datagrams)
tel_tx = []                 # this loop pass's egress: [fixture, unix s]
tel_rx = [0.0]              # when the current tracking frame's first pose datagram arrived


_lap = [0.0]
prof = {}


def lap0():
    prof.clear(); _lap[0] = time.perf_counter()


def lap(k):
    t = time.perf_counter(); prof[k] = round(prof.get(k, 0.0) + (t - _lap[0]) * 1e3, 2); _lap[0] = t


def tel(ev):
    try:
        out.sendto(json.dumps(ev).encode(), TEL)
    except (OSError, ValueError):
        pass


def send_to(f, msg, paced=True):
    if paced and f.name not in POOL_FX:
        q = pend.get(f.name)
        if q is None:
            q = pend[f.name] = collections.OrderedDict()
            FRAME_WIN[f.name] = C6_WIN if f.name in C6 else max(P4_WIN, 1.25 / FIXTURE_FPS.get(f.name, 125.0))
        q[msg[:msg.index(b'\0')]] = (f, msg)          # a newer value keeps its place in line
        return
    try:
        if f.tracked:
            rsock.sendto(msg, relay)
        elif SINK is not None:            # replay: everything to one sink, tagged with the fixture
            fx_sock(f).sendto(f.name.encode() + b'\0' + msg, SINK)
        else:
            fx_sock(f).sendto(msg, (f.host, a.port))
    except OSError:                       # would block (or unreachable): drop, and resend this fixture's state next pass
        tx_drops[f.name] += 1
        for k in [k for k in last_sent if k[0] == f.name]:
            del last_sent[k]
        return
    tel_tx.append([f.name, time.time()])


def write_live_calib():
    """Camera-A calibration files for the goose piano: surveyed fixtures as surveyed, tracked
    ones from their live pose (x_cam = R p + t, s = 1, depth model)."""
    for f in fixtures:
        src = '%sA/%s.json' % (a.calib, f.name)
        j = json.load(open(src))
        if f.live() and 'A' in T_WK_RIGID:
            R, t, s = T_WK_RIGID['A']
            M = f.T_WF
            j['R'] = (R.T @ M[:3, :3] / s).tolist(); j['t'] = (R.T @ (M[:3, 3] - t) / s).tolist(); j['s'] = 1.0
            j['source'] = 'live tracker pose'
        dst = os.path.join(a.live_calib, f.name + '.json')
        old = json.load(open(dst)) if os.path.exists(dst) else None
        if old is None or np.abs(np.array(old['t']) - np.array(j['t'])).max() > 0.03 or np.abs(np.array(old['R']) - np.array(j['R'])).max() > 0.03:
            json.dump(j, open(dst + '.tmp', 'w')); os.replace(dst + '.tmp', dst)


prefix = '/pose/%s/' % a.cam
pending = {}
t_last_pkt = t_send = t_status = t_mode = t_prev = 0.0
slots = [None] * NSLOTS
smooth = {}               # (fixture, slot) -> smoothed levels
frame_people = []
print('hand_demo: %s -> %s; stylus %s via cameras %s; forwarding to %s:%d' % (
    prefix, ', '.join('%s %s%s' % (f.name, f.host, ' (map units x%.2f)' % f.unit if f.map_model else '') for f in fixtures),
    'tip known' if tip_S is not None else 'NO TIP', ''.join(T_WK), *fwd), flush=True)


KNEE, ANKLE = (13, 14), (15, 16)
SHIN_UP, SHIN_UP_HOLD = -0.5, -0.65      # shin direction's up component: not pointing steeply down
SHIN_LIFT, SHIN_LIFT_HOLD = 0.12, 0.06   # ankle above the other ankle (m): the foot is off the floor


def update_shins(p, now, dt):
    """A lifted leg points with its shin (knee -> ankle, out of the ankle), like a forearm:
    the foot must be off the floor and the shin not pointing steeply down. Smoothed with the
    same time constant as arm pointing."""
    J = p.J
    al = 1 - math.exp(-dt / ENV_TAU) if dt > 0 else 1.0
    for k in (0, 1):
        kn, an, other = KNEE[k], ANKLE[k], ANKLE[1 - k]
        if not (valid(J, kn) and valid(J, an)):
            if now - p.shin_t[k] > 0.4:
                p.shin_pt[k] = False; p.shin_ray[k] = None
            continue
        d = unit(J[an, :3] - J[kn, :3])
        if d is None:
            continue
        lift = J[an, 1] - J[other, 1] if valid(J, other) else 0.0
        held = p.shin_pt[k]
        on = (d[1] > (SHIN_UP_HOLD if held else SHIN_UP)) and (lift > (SHIN_LIFT_HOLD if held else SHIN_LIFT))
        p.shin_pt[k] = bool(on)
        if not on:
            p.shin_ray[k] = None
            continue
        o = J[an, :3]
        r = p.shin_ray[k]
        p.shin_ray[k] = (o, d) if r is None else (r[0] + (o - r[0]) * al, unit(r[1] + (d - r[1]) * al))
        p.shin_t[k] = now


def strike(f, o_cam, d_cam):
    """Where a ray (camera a.cam) strikes fixture f: the music's point engagement, or None."""
    c, r = f.c_map, f.r_map
    o, d = f.to_map(a.cam, o_cam), f.dir_to_map(a.cam, d_cam)
    tq = float((c - o) @ d)
    if tq <= 0:
        return None
    q = o + d * tq
    miss = np.linalg.norm(q - c) / r
    if miss >= 1.4:
        return None
    side = unit(np.cross(np.array([0.0, 1.0, 0.0]), d))
    if side is None:
        side = np.array([1.0, 0.0, 0.0])
    return dict(mode='point', u=round(float((q - c) @ side / r), 3), v=round(float((q - c)[1] / r), 3), miss=round(float(miss), 3),
                dist_m=round(max(np.linalg.norm(o - c) - r, 0.0) * f.unit, 3))


MOTION_JOINTS = {'root': (11, 12), 'wrists': (9, 10), 'ankles': (15, 16), 'head': (0,)}


# ---- bone lengths. A person's bones don't change length; occlusion makes the pose model snap a
# joint somewhere implausible (an elbow folded onto the chest, a knee on the floor). Each track learns
# its bone lengths (low-pass, from accepted measurements only); each frame every bone is checked from
# the torso outwards: within BONE_OK of the learned length it stands; within BONE_CLAMP the outer
# joint is pulled back along its direction to the learned length; beyond that it is dropped.
BONES = [(5, 7), (7, 9), (6, 8), (8, 10),              # arms: shoulder-elbow, elbow-wrist
         (11, 13), (12, 14),                           # thighs: hip-knee
         (5, 11), (6, 12)]                             # torso sides (the hip is the outer end)
# No shins: ankles take their depth from the floor and are off by 30 cm to over a metre, so a shin
# length can't be learned (rec/20261204-214844: knee-ankle error median 100-140%, every other bone 3-7%)
BONES_EXTRA = []
BONE_OK, BONE_CLAMP, BONE_TAU, BONE_INIT = 0.25, 0.60, 3.0, 15
HAND_OF = {9: range(23, 44), 10: range(44, 65)}         # a dropped wrist drops that hand's keypoints
bone_stats = collections.Counter()
bone_err = collections.defaultdict(lambda: collections.deque(maxlen=20000))   # relative length errors, for tuning


def check_bones(p, dt):
    J = p.J
    if J is None:
        return
    L = getattr(p, 'bones', None)
    if L is None:
        L = p.bones = {}
    for a_, b_ in BONES + BONES_EXTRA:
        if not (valid(J, a_) and valid(J, b_)):
            continue
        d = J[b_, :3] - J[a_, :3]
        ln = float(np.linalg.norm(d))
        st = L.get((a_, b_))
        if st is None or st.get('n', 0) < BONE_INIT:            # still learning: collect confident samples
            if J[a_, 3] >= 0.6 and J[b_, 3] >= 0.6 and 0.05 < ln < 1.2:
                st = L.setdefault((a_, b_), dict(n=0, samples=[]))
                st['samples'].append(ln); st['n'] += 1
                if st['n'] >= BONE_INIT:
                    st['L'] = float(np.median(st['samples'])); st['samples'] = []
            continue
        err = (ln - st['L']) / st['L']
        bone_err['%d-%d' % (a_, b_)].append(round(err, 3))
        if abs(err) <= BONE_OK:
            if J[a_, 3] >= 0.6 and J[b_, 3] >= 0.6:
                st['L'] += (ln - st['L']) * (1.0 - math.exp(-dt / BONE_TAU))
            bone_stats['ok'] += 1
        elif abs(err) <= BONE_CLAMP and (a_, b_) in BONES:       # stretched / shrunk: keep the direction
            J[b_, :3] = J[a_, :3] + d * (st['L'] / max(ln, 1e-6))
            bone_stats['clamped'] += 1
        else:                                                    # a snap: drop the outer joint
            J[b_, 3] = 0.0
            if (a_, b_) in BONES_EXTRA:                          # hip-ankle off: the knee went with it
                J[13 if a_ == 11 else 14, 3] = 0.0
            for h in HAND_OF.get(b_, ()):
                J[h, 3] = 0.0
            bone_stats['dropped'] += 1
    # shins: an ankle's own length can't be learned (its depth comes off the floor), but a shin is
    # about as long as the thigh above it: check knee-ankle against the learned thigh
    for hip, knee, ank in ((11, 13, 15), (12, 14, 16)):
        th = L.get((hip, knee))
        if th is None or 'L' not in th or not (valid(J, knee) and valid(J, ank)):
            continue
        d = J[ank, :3] - J[knee, :3]
        ln = float(np.linalg.norm(d)); err = (ln - th['L']) / th['L']
        if abs(err) <= 0.30:
            bone_stats['shin_ok'] += 1
        elif abs(err) <= BONE_CLAMP:
            J[ank, :3] = J[knee, :3] + d * (th['L'] / max(ln, 1e-6)); bone_stats['shin_clamped'] += 1
        else:
            J[ank, 3] = 0.0; bone_stats['shin_dropped'] += 1


WAVE_ON, WAVE_FULL, TRAIL_MAX = 1.2, 2.7, 0.8     # m/s wrist speed where trails start / are full; s of trail at full


def update_wave(p, now, dt):
    """How fast this person is waving: wrist speed, quick to rise, ~0.8 s to fall (so a trail outlasts
    the wave a little). Jumps over 8 m/s are tracking glitches, not waving."""
    prev = getattr(p, 'wprev', {})
    sp = 0.0
    for k in (9, 10):
        if valid(p.J, k):
            X = p.J[k, :3].copy()
            if k in prev and dt > 0.005:
                v = float(np.linalg.norm(X - prev[k]) / dt)
                if v < 8.0:
                    sp = max(sp, v)
            prev[k] = X
        else:
            prev.pop(k, None)
    p.wprev = prev
    w = getattr(p, 'wave', 0.0)
    tau = 0.08 if sp > w else 0.8
    p.wave = w + (sp - w) * (1.0 - math.exp(-dt / tau)) if dt > 0 else w


def trail_for(f, slots_, now):
    """beam persistence (s) for fixture f: from the fastest-waving person pointing a beam into it."""
    if f.held:
        return 0.0
    best = 0.0
    for pid in slots_:
        p = people.get(pid) if pid is not None and not is_stylus(pid) else None
        if p is None or not any(getattr(p, 'point', (False, False))):
            continue
        best = max(best, float(np.clip((getattr(p, 'wave', 0.0) - WAVE_ON) / (WAVE_FULL - WAVE_ON), 0.0, 1.0)))
    return round(TRAIL_MAX * best, 2)


def update_body_motion(p, now, dt):
    """Per person: body speed (hips), limb speed (wrists + ankles relative to the hips),
    acceleration spikes (sudden moves), crouch (hips below this person's standing height),
    arms up. Joints are smoothed (~80 ms) and differenced over ~150 ms, so keypoint jitter
    doesn't read as motion."""
    J = p.J
    m = getattr(p, 'mv', None)
    if m is None:
        m = p.mv = dict(speed=0.0, limb=0.0, accel=0.0, crouch=0.0, arms_up=False, lat=0.0,
                        sm={}, hist=collections.deque(), stand=None, vprev=None)
    al = 1 - math.exp(-dt / 0.08) if dt > 0 else 1.0
    for k, idx in MOTION_JOINTS.items():
        v = [J[i, :3] for i in idx if valid(J, i)]
        if v:
            q = np.mean(v, 0)
            e = m['sm'].get(k)
            if e is not None and np.linalg.norm(q - e) > 0.25:     # a jump (depth on the wall behind,
                m.setdefault('out', {})[k] = m.get('out', {}).get(k, 0) + 1     # a joint swap): ignore
                if m['out'][k] < 6:                                 # unless it persists (~0.2 s)
                    continue
            m.setdefault('out', {})[k] = 0
            m['sm'][k] = q if e is None or np.linalg.norm(q - e) > 0.25 else e + (q - e) * al
    pts = {k: v.copy() for k, v in m['sm'].items()}
    m['hist'].append((now, pts))
    while len(m['hist']) > 2 and now - m['hist'][1][0] >= 0.15:
        m['hist'].popleft()
    t0, old = m['hist'][0]
    T = now - t0
    if T > 0.08 and 'root' in pts and 'root' in old:
        vr = (pts['root'] - old['root']) / T
        lim = [np.linalg.norm((pts[k] - pts['root']) - (old[k] - old['root'])) / T for k in ('wrists', 'ankles') if k in pts and k in old]
        b = 1 - math.exp(-dt / 0.35) if dt > 0 else 1.0       # pose noise: ~0.35 s smoothing
        m['speed'] += (min(float(np.linalg.norm(vr)), 4.0) - m['speed']) * b
        m['limb'] += (min(float(np.mean(lim)) if lim else 0.0, 6.0) - m['limb']) * b
        vb = np.concatenate([vr, [np.mean(lim) if lim else 0.0]])
        if m['vprev'] is not None and dt > 0:
            acc = float(np.linalg.norm(vb - m['vprev'][0])) / max(now - m['vprev'][1], 1e-3)
            m['accel'] = max(m['accel'] * math.exp(-dt / 0.25), min(acc, 40.0))
        if m['vprev'] is None or now - m['vprev'][1] >= 0.1:
            m['vprev'] = (vb, now)
        m['lat'] = float(vr[0])
    if 'root' in pts:
        y = float(pts['root'][1])
        m['stand'] = y if m['stand'] is None else max(y, m['stand'] - 0.02 * dt)
        m['crouch'] = float(np.clip((m['stand'] - y) / 0.45, 0.0, 1.0))
    if 'wrists' in pts and 'head' in pts:
        m['arms_up'] = bool(pts['wrists'][1] > pts['head'][1] + 0.05)


FUSE = True                # fuse the other Kinect's skeletons into this camera's (both cameras' room fits)
try:                       # multi-view: triangulate joints from both colour views (multiview.py)
    import multiview
    MV = multiview.MultiView(a.kinect_shm, fixed=a.h_ba, primary=a.cam, other='B' if a.cam == 'A' else 'A')
except Exception as e_:
    print('hand_demo: no multiview (%r)' % e_, flush=True); MV = None
FUSE_MATCH, FUSE_AGREE = 0.5, 0.25
fuse_log = collections.deque(maxlen=200)    # recent B-to-A root distances (m)   # m: same person if the roots are this close; a joint agrees within this


def to_cam(J, src):
    """Skeleton J from Kinect `src` into camera a.cam's frame, through both rigid room fits."""
    Rs, ts_, ss = T_WK_RIGID[src]; Ra, ta, sa = T_WK_RIGID[a.cam]
    out = J.copy()
    X = (ss * (Rs @ J[:, :3].T)).T + ts_
    out[:, :3] = (Ra.T @ (X - ta).T).T / sa
    bad = (J[:, 3] <= 0) | (J[:, 2] <= 0.1)
    out[bad, 3] = 0.0
    return out


FUSE_FILE = a.fuse_file % a.cam
fuse_off = {'v': np.zeros(3), 'n': 0}       # learnt offset (this camera's frame) to add to the other camera's joints
try:
    _fo = json.load(open(FUSE_FILE)); fuse_off = {'v': np.array(_fo['v'], float), 'n': 30}   # converged: fine updates only
except (OSError, ValueError, KeyError):
    pass
t_fuse_save = [0.0]


def learn_offset(Ja, Jb):
    """Both cameras see the same body: the median joint disagreement (joints confident in both)
    is the cross-camera registration error here; fold it slowly into the offset."""
    m = (Ja[:, 3] >= 0.5) & (Jb[:, 3] >= 0.5)
    if m.sum() < 6:
        return
    dlt = np.median(Ja[m, :3] - Jb[m, :3], axis=0)
    if np.linalg.norm(dlt) > 0.6:            # not the same person after all
        return
    k = 0.2 if fuse_off['n'] < 30 else 0.02
    fuse_off['v'] = fuse_off['v'] + dlt * k; fuse_off['n'] += 1
    if time.time() - t_fuse_save[0] > 10.0 and fuse_off['n'] >= 30:
        t_fuse_save[0] = time.time()
        try:
            json.dump(dict(v=fuse_off['v'].tolist(), n=fuse_off['n'], t=time.time()), open(FUSE_FILE + '.tmp', 'w')); os.replace(FUSE_FILE + '.tmp', FUSE_FILE)
        except OSError:
            pass


def fuse(primary, others):
    """Merge skeletons seen by both Kinects: matched by root (FUSE_MATCH), each joint averaged by
    confidence where the views agree (FUSE_AGREE), else the more confident view's. Others' unmatched
    skeletons are added as they are (people only that camera sees)."""
    out = [J.copy() for J in primary]
    roots = [root_of(J) for J in out]
    used = set()
    for Jb in others:
        Jb = Jb.copy(); Jb[:, :3] += fuse_off['v']        # learnt cross-camera correction
        rb = root_of(Jb)
        if rb is None:
            continue
        cand = [(np.linalg.norm(r - rb), i) for i, r in enumerate(roots) if r is not None and i not in used]
        d, i = min(cand, default=(1e9, -1))
        fuse_log.append(round(float(d), 2) if d < 1e8 else None)
        if d > (FUSE_MATCH if fuse_off['n'] >= 30 else 0.8):
            out.append(Jb); continue
        used.add(i)
        Ja = out[i]
        learn_offset(Ja, Jb)
        ca, cb = Ja[:, 3], Jb[:, 3]
        va = ca >= a.conf; vb = cb >= a.conf
        both = va & vb
        agree = both & (np.linalg.norm(Ja[:, :3] - Jb[:, :3], axis=1) < FUSE_AGREE)
        w = cb / np.maximum(ca + cb, 1e-6)
        Ja[agree, :3] = Ja[agree, :3] + (Jb[agree, :3] - Ja[agree, :3]) * w[agree, None]
        takeb = (vb & ~va) | (both & ~agree & (cb > ca))
        Ja[takeb, :3] = Jb[takeb, :3]
        Ja[:, 3] = np.maximum(ca, cb)
    return out


MIN_SEP = 0.45            # m: two bodies can't be closer than this (torso centres, horizontally)
CAM_FRESH = 0.045         # s: another camera's skeletons count as "now" for this long (one 30 fps frame + slack)
last_cam = {'A': (0.0, []), 'B': (0.0, [])}
overlap_merges = [0]


def torso(J):
    pts = [J[i, :3] for i in (5, 6, 11, 12) if valid(J, i)]
    if len(pts) < 2:
        pts = [J[i, :3] for i in range(23) if valid(J, i)]
    return np.mean(pts, 0) if pts else None


BODY_Z = (-1.2, 1.6)      # m, room frame (W, +Z up, z = 0 about table height): where a torso can be
rejected = [0]


stage = dict(poly=None, mtime=None, t=0.0)
outside_stage = [0]


def stage_poly():
    """The performance area (taped on the floor), reloaded when the file changes."""
    if time.time() - stage['t'] > 2.0:
        stage['t'] = time.time()
        try:
            mt = os.path.getmtime(a.stage)
            if mt != stage['mtime']:
                stage['mtime'] = mt
                jj = json.load(open(a.stage))
                P = np.array(jj['poly'], float)
                stage['poly'] = P if len(P) >= 3 else None
                stage['floor_z'] = float(jj.get('floor_z', -0.75))
                print('hand_demo: performance area %s: %d corners' % (a.stage, len(P)), flush=True)
        except (OSError, ValueError, KeyError):
            if stage['mtime'] is not None:
                print('hand_demo: performance area gone: no limit', flush=True)
            stage['mtime'] = None; stage['poly'] = None
    return stage['poly']


def inside(P, x, y):
    """point in polygon (even-odd ray cast)."""
    n = len(P); ins = False; j = n - 1
    for i in range(n):
        xi, yi = P[i]; xj, yj = P[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            ins = not ins
        j = i
    return ins


def plausible(J):
    """A body has to be in the room: its torso at a height a person's torso can have, and
    within 8 m of the camera. Skeletons that fail are impossible (bad 3D) and are dropped.
    And it has to stand inside the performance area (stage.json, the tape on the floor)."""
    c = torso(J)
    if c is None:
        return False
    ok = 0.4 < c[2] < 8.0
    if ok and a.cam in T_WK_RIGID:
        R, t, s_ = T_WK_RIGID[a.cam]
        cW = s_ * R @ c + t
        ok = BODY_Z[0] < float(cW[2]) < BODY_Z[1]
        P = stage_poly()
        if ok and P is not None and not inside(P, float(cW[0]), float(cW[1])):
            outside_stage[0] += 1
            return False
    if not ok:
        rejected[0] += 1
    return ok


CROSS_SEP = 0.30          # m: a Kinect-A skeleton and an unpaired Kinect-B one with torsos this close (horizontally) are one person


def merge_overlaps(frame, srcs=None):
    """No two people can occupy the same space: skeletons whose torsos are within MIN_SEP of each
    other (horizontally; the camera frame is +Y up) are one person seen twice. Merge them joint by
    joint: averaged by confidence where they agree, else the more confident one."""
    out = [J.copy() for J in frame]
    srcs = list(srcs) if srcs is not None else ['?'] * len(out)
    merged = True
    while merged and len(out) > 1:
        merged = False
        cs = [torso(J) for J in out]
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                if cs[i] is None or cs[j] is None:
                    continue
                hd = np.linalg.norm(horiz(cs[i]) - horiz(cs[j]))
                # one camera's copy of a person and the other camera's, unpaired by the multi-view
                # step: one sits up to ~40 cm lower (partial / differently lifted skeleton) so the
                # skeleton test fails, but two bodies can't stand this close (rec/20261204-214844)
                cross = {srcs[i], srcs[j]} == {'A', 'B'} and hd < CROSS_SEP
                if hd < MIN_SEP and (skel_dist(out[i], out[j]) < DOUBLE_SKEL or cross):
                    A_, B_ = out[i], out[j]
                    ca, cb = A_[:, 3], B_[:, 3]
                    va = (ca >= a.conf) & (A_[:, 2] > 0.1); vb = (cb >= a.conf) & (B_[:, 2] > 0.1)
                    agree = va & vb & (np.linalg.norm(A_[:, :3] - B_[:, :3], axis=1) < 0.25)
                    w = cb / np.maximum(ca + cb, 1e-6)
                    A_[agree, :3] += (B_[agree, :3] - A_[agree, :3]) * w[agree, None]
                    takeb = (vb & ~va) | (va & vb & ~agree & (cb > ca))
                    A_[takeb, :3] = B_[takeb, :3]
                    A_[:, 3] = np.maximum(ca, cb)
                    del out[j]; del srcs[j]; overlap_merges[0] += 1
                    merged = True
                    break
            if merged:
                break
    return out


def mv_H():
    """the B depth frame -> A depth frame transform the fusion is using now (for the TV overlay)."""
    try:
        if MV is not None and T_WK_RIGID.keys() >= {'A', 'B'}:
            return [round(float(x), 5) for x in np.asarray(MV.H_BA(T_WK_RIGID, fuse_off['v'])).ravel()]
    except Exception:
        pass
    return None


_mv_thread = [None]


def mv_start():
    """MV.update (DLT / PnP / Kabsch refits, ~60 ms every few s) in a worker thread: it used to
    stall the tracking frame. NumPy / OpenCV release the GIL, so the main loop keeps running."""
    if _mv_thread[0] is not None:
        return
    import threading

    def run():
        while True:
            try:
                MV.update(time.time(), T_WK_RIGID, fuse_off['v'])
            except Exception as e_:
                print('hand_demo: multiview update failed (%r)' % e_, flush=True)
            time.sleep(0.05)
    _mv_thread[0] = threading.Thread(target=run, daemon=True)
    _mv_thread[0].start()


def finish_frame(now):
    _lp['ff'] = _lp.get('ff', 0) + 1
    c0 = time.time()
    lap0()
    _finish_frame(now)
    c1 = time.time()
    tel(dict(s='trk', rx=tel_rx[0], c0=c0, c1=c1, n=len(frame_people), sec=dict(prof)))
    if c1 - c0 > 0.025:
        print('hand_demo: slow tracking frame %.0f ms: %s' % ((c1 - c0) * 1e3, json.dumps(prof)), flush=True)


def _finish_frame(now):
    global pending, frame_people, t_prev
    mine = [pending[k] for k in sorted(pending) if k[0] == a.cam]
    theirs = [pending[k] for k in sorted(pending) if k[0] != a.cam and k[0] in T_WK_RIGID and a.cam in T_WK_RIGID]
    has = {c for c, _ in pending}
    pending = {}
    # the Kinects aren't frame-synchronised: the pose service usually sends one camera at a time.
    # Fuse each camera's newest skeletons with the other's latest (if fresh), never alone.
    if a.cam in has:
        last_cam[a.cam] = (now, mine)
    elif now - last_cam[a.cam][0] < CAM_FRESH:
        mine = last_cam[a.cam][1]
    other_c = 'B' if a.cam == 'A' else 'A'
    if other_c in has:
        last_cam[other_c] = (now, theirs)
    elif now - last_cam[other_c][0] < CAM_FRESH:
        theirs = last_cam[other_c][1]
    if MV is not None and T_WK_RIGID.keys() >= {'A', 'B'}:
        try:
            lap('pre')
            mv_start()                           # the periodic refits run in a worker thread
            lap('mv_update')
            frame = MV.fuse(mine, theirs, T_WK_RIGID, fuse_off['v'])
            lap('mv_fuse')
        except Exception as e_:                  # never lose the demo to the multi-view stage
            print('hand_demo: multiview failed (%r); depth fusion this frame' % e_, flush=True)
            frame = fuse([J for J, _ in mine], [to_cam(J, 'B') for J, _ in theirs])
    else:
        others = [to_cam(J, k_c) for (J, _), k_c in zip(theirs, ['B'] * len(theirs))]
        frame = fuse([J for J, _ in mine], others) if others else [J for J, _ in mine]
    dt = min(max(now - t_prev, 0.0), 0.2); t_prev = now
    srcs = list(getattr(MV, 'src', None) or []) if MV is not None else []
    srcs = (srcs + ['?'] * len(frame))[:len(frame)]
    keep = [k for k, J in enumerate(frame) if plausible(J)]
    frame = merge_overlaps([frame[k] for k in keep], [srcs[k] for k in keep])
    lap('plaus_merge')
    frame_people = associate(frame, now)
    for p in frame_people:                         # bone lengths: clamp stretched bones, drop snapped joints
        if not a.no_bones:
            check_bones(p, dt)
        jp = getattr(p, 'jprev', None)             # implausible jumps in what the rest of the demo sees
        if jp is not None and dt > 0:
            for k in (7, 8, 9, 10, 13, 14, 15, 16):
                if valid(p.J, k) and jp[k, 3] >= a.conf and np.linalg.norm(p.J[k, :3] - jp[k, :3]) > 0.35:
                    bone_stats['jumps_arm' if k <= 10 else 'jumps_leg'] += 1
        p.jprev = p.J.copy()
        bone_stats['frames'] += 1
    lap('associate')
    for p in frame_people:
        update_hands(p, now, dt)
        update_shins(p, now, dt)
        update_body_motion(p, now, dt)
        update_wave(p, now, dt)
    for p in frame_people:
        update_spin(p, now)
    lap('hands_shins_motion_spin')
    check_touch(now)
    lap('touch')
    for p in frame_people:                        # the TV preview's id tags, every tracking frame
        try:
            col = COLOURS[(p.id - 1) % len(COLOURS)]
            out.sendto(osc('/track/%d' % p.id, [float(x) for x in p.root] + [float(x) for x in col]), PREVIEW)
        except (OSError, ValueError, TypeError):
            pass
    lap('track_tags')
    write_shm(frame_people)
    lap('write_shm')
    try:
        out.sendto(json.dumps(features(now)).encode(), feat_addr)
        lap('features')
    except (OSError, ValueError):
        pass
    if rays_addr:
        try:
            msg_ = json.dumps(rays_msg(now)).encode()
        except (ValueError, TypeError):
            msg_ = None
        for dst_ in rays_addr if msg_ else []:
            try:
                out.sendto(msg_, dst_)
            except OSError:
                pass
        lap('rays')


GLOW_R, GLOW_REACH, BEAM_W, BEAM_CONE = 0.12, 0.3, 0.04, 0.25     # metres / per metre (as sent)


def cull_smooth(f, j, pid, g, l, now, wide=(False, False)):
    """Zero the glow / cones that can't reach fixture f (the lamp then skips them per LED),
    fold distance fading into each cone's level, put the cone's radius at the fixture into
    its direction column's w, and smooth the levels here (the effect no longer does)."""
    c, r, u = f.c_map, f.r_map, f.unit
    g = g.copy(); l = l.copy()
    tg = g[3]
    if tg > 0:
        a_, b_ = g[0:3], g[4:7]
        ab = b_ - a_
        h = np.clip((c - a_) @ ab / max(ab @ ab, 1e-9), 0, 1)
        if np.linalg.norm(a_ + ab * h - c) > r + (GLOW_R + 2 * GLOW_REACH) / u:
            tg = 0.0
    tb = []
    for b in (0, 1):
        o, d, lv = l[8 * b:8 * b + 3], l[8 * b + 4:8 * b + 7], l[8 * b + 3]
        if lv > 0:
            tc = float((c - o) @ d)
            bw, bc = (HALO_W, HALO_CONE) if wide[b] else (BEAM_W, BEAM_CONE)
            w = bw / u + max(tc, 0.0) * bc
            if tc < -r or np.linalg.norm(o + d * tc - c) > r + w:
                lv = 0.0
            else:
                tm = max(tc, 0.0) * u                     # metres
                lv = lv / (1.0 + tm * tm * 0.15)
                l[8 * b + 7] = w
        tb.append(lv)
    st = smooth.get((f.name, j))
    if st is None or st['pid'] != pid:
        st = smooth[(f.name, j)] = dict(pid=pid, g=0.0, b=[0.0, 0.0], t=now)
    dt = min(max(now - st['t'], 0.0), 0.2); st['t'] = now
    st['g'] += (tg - st['g']) * (1 - math.exp(-dt * 5.0))
    for b in (0, 1):
        st['b'][b] += (tb[b] - st['b'][b]) * (1 - math.exp(-dt * 12.0))
        if st['b'][b] < 0.004 and tb[b] == 0:
            st['b'][b] = 0.0
    if st['g'] < 0.004 and tg == 0:
        st['g'] = 0.0
    g[3] = st['g']; l[3] = st['b'][0]; l[11] = st['b'][1]
    return g, l


feat_addr = a.features.rsplit(':', 1); feat_addr = (feat_addr[0], int(feat_addr[1]))
rays_addr = [(h_, int(p_)) for h_, p_ in (x.strip().rsplit(':', 1) for x in a.rays.split(',') if x.strip())]
import select, collections
t_flush = {}


def flush_c6(now):
    """Mailbox pacing (see pend): per lamp, one window's worth of entries, oldest address first."""
    for name, q in pend.items():
        t_ = time.time()                  # the real send time: the loop's `now` can be ms stale here
        if not q or t_ - t_flush.get(name, 0.0) < FRAME_WIN[name]:
            continue
        t_flush[name] = t_
        used = 0
        while q:
            addr, (f, msg) = next(iter(q.items()))
            n = mailbox_entries(msg)
            if used + n > a.mailbox_entries:
                break
            del q[addr]
            send_to(f, msg, paced=False)
            used += n


_lp = dict(t=time.perf_counter(), t_iter=time.perf_counter(), sec={}, ff=0)


def lp(name):
    t = time.perf_counter(); _lp['sec'][name] = _lp['sec'].get(name, 0.0) + (t - _lp['t']) * 1e3; _lp['t'] = t


def loop_top():
    """the main loop's own profile: an iteration over 50 ms is logged with where it went."""
    t = time.perf_counter()
    it = (t - _lp['t_iter']) * 1e3
    if it > 50:
        sec = {k: round(v, 1) for k, v in _lp['sec'].items() if v > 0.5}
        tel(dict(s='loop', t=time.time(), ms=round(it, 1), sec=sec, ff=_lp['ff']))
        print('hand_demo: slow loop %.0f ms (%d tracking frames): %s' % (it, _lp['ff'], json.dumps(sec)), flush=True)
    _lp.update(t=t, t_iter=t, sec={}, ff=0)


while True:
    loop_top()
    select.select([sock, ssock, rsock], [], [], 0.002 if any(pend.values()) else 0.01)
    now = time.time()
    lp('select')
    # Pose datagrams. Bounded: with several people a tracking frame takes 5-15 ms, by which time
    # the next camera's datagrams are queued, so "drain until empty" never ended and starved the
    # fixture sends for up to ~1 s (seen in rec/20261204-214844). Hand back to the loop after each
    # finished frame or 10 ms; anything left is read next pass (select returns at once).
    t_rx0 = time.time()
    while time.time() - t_rx0 < 0.010:
        try:
            d = sock.recv(65536)
        except BlockingIOError:
            break
        if fwd[1]:
            try:
                out.sendto(d, fwd)
            except OSError:
                pass
        try:
            addr, v = parse(d)
        except ValueError:
            continue
        if addr.startswith('/pose/') and len(v) >= 1 + 65 * 4:
            cam_, slot_ = addr[6:].split('/', 1)
            if cam_ != a.cam and not FUSE:
                continue
            key = (cam_, int(slot_))
            now = time.time()                    # fresh: frames are timed by when they arrive
            done = key in pending
            if done:
                finish_frame(now)
            if not pending:
                tel_rx[0] = now
            pending[key] = (v[1:1 + 65 * 4].reshape(65, 4), v[261:261 + 65 * 3].reshape(65, 3) if len(v) >= 261 + 65 * 3 else None)
            t_last_pkt = now
            if done:
                break
    now = time.time()
    lp('pose_rx')
    t_rx0 = now
    while time.time() - t_rx0 < 0.005:
        try:
            e = json.loads(ssock.recv(65536))
        except BlockingIOError:
            break
        except ValueError:
            continue
        S_ = styli.get(e.get('serial'))
        if S_ is not None and e.get('p') and e.get('q'):
            Rq = quat_to_mat(e['q']); P_ = np.array(e['p'], float)
            if S_['kind'] == 'tip' and tip_S is not None:
                ends = (Rq @ tip_S + P_, P_)                            # tip, tracker end (W)
                if STYLUS_REVERSED:      # the beam leaves the tracker end, pointing away from the tip
                    S_.update(t=now, o=P_, d=unit(-(Rq @ tip_S)), ends=ends)
                else:                    # the beam leaves the tip, pointing away from the tracker
                    S_.update(t=now, o=Rq @ tip_S + P_, d=unit(Rq @ tip_S), ends=ends)
            elif S_['kind'] == 'axis':
                dW = unit(Rq @ np.array(S_['axis'], float))
                S_.update(t=now, o=P_, d=dW, ends=(P_, P_ - dW * 0.06))   # the puck: ~6 cm deep
            else:
                continue
            if S_.get('anchor') is None or np.linalg.norm(S_['o'] - S_['anchor']) > 0.03:
                S_['anchor'] = S_['o']; S_['moved_t'] = now
    lp('stylus_rx')
    t_rx0 = time.time()
    while time.time() - t_rx0 < 0.005:
        try:
            d = rsock.recv(4096)
        except BlockingIOError:
            break
        try:
            addr, v = parse(d)
        except ValueError:
            continue
        for f in fixtures:
            if not f.tracked:
                continue
            if addr == '/lh/pose' and len(v) == 8:
                f.usable = v[0] > 0.5
            elif addr == '/lh/fixture_pose' and len(v) == 16 and f.usable:
                T = np.array(v).reshape(4, 4).T
                if f.T_WF is None or np.linalg.norm(T[:3, 3] - f.T_WF[:3, 3]) > 0.15:
                    f.T_WF = T
                else:                                   # light smoothing of tracker jitter
                    f.T_WF = f.T_WF + (T - f.T_WF) * 0.3
                f.T_FW = np.linalg.inv(f.T_WF); f.t_pose = now
                update_motion(f, now)
    lp('relay_rx')
    if now - t_live_write > 1.0:
        t_live_write = now
        write_live_calib()
    lp('live_calib')
    if pending and now - t_last_pkt > 0.02:
        finish_frame(now)
    lp('pending')
    if frame_people and now - t_last_pkt > 0.5:
        frame_people = []; write_shm(frame_people)
    lp('idle')
    for S_ in styli.values():
        S_['live'] = S_['o'] is not None and now - S_['t'] < STYLUS_HOLD and bool(T_WK)
        S_['on'] = S_['live'] and now - S_.get('moved_t', 0.0) < STYLUS_IDLE   # held, not lying around
    stylus_live = any(S_['live'] for S_ in styli.values())
    live = {pid: p for pid, p in people.items() if now - p.seen < 0.3 and getattr(p, "hits", 0) >= 3 and not getattr(p, 'ghost', False)}
    on_ids = ['stylus:' + sr for sr, S_ in styli.items() if S_['on']]
    stylus_on = bool(on_ids)
    slots = [pid if (pid in live or (pid in on_ids)) else None for pid in slots]
    for k_, sid in enumerate(on_ids):                  # styluses take slots from the end
        if sid not in slots:
            slots[NSLOTS - 1 - k_] = sid
    for p in sorted(live.values(), key=lambda p: (not (any(p.up) or any(p.point)), p.id)):
        if p.id not in slots and None in slots:
            slots[slots.index(None)] = p.id
    lp('slots')
    flush_c6(now)
    lp('flush_c6')
    if now - t_send >= 1.0 / a.rate:
        t_send = now
        fx_c0 = time.time()
        lap0()
        for f in fixtures:
            dst = (f.host, a.port)
            for ad, v_ in pulse_msgs(f, now) + ([('/trail', [trail_for(f, slots, now)])] if f.name in POOL_FX else []):   # trails: the cube only
                msg = osc(ad, [round(float(x), 5) for x in v_])
                key = (f.name, ad)
                if last_sent.get(key, (None, 0.0))[0] != msg or now - last_sent[key][1] > 0.5:
                    last_sent[key] = (msg, now)
                    send_to(f, msg)
            if f.held and now - f.t_pose > 1.0:            # lost tracking: treat it as put down
                f.held = False; f.rest = None
                print('hand_demo: %s lost tracking while held: released' % f.name, flush=True)
            lap('pulse_' + f.name)
            if f.name in POOL_FX:                       # the cube: a pool fed by every track
                send_pool(f, now, stylus_live)
                lap('pool_' + f.name)
                continue
            held = f.held and f.live()
            ps = plane_slot(f, now) if held else None
            fp = fixture_prox(f)
            fx_slot = None if held or fp is None else next((j for j in range(NSLOTS) if slots[j] is None), None)
            for j in range(NSLOTS):
                if j == fx_slot:                           # near another fixture: glow on the side facing it
                    g = np.zeros(16); l = np.zeros(16)
                    g[0:3] = fp[0]; g[4:7] = fp[0]; g[3] = 1.0; g[7] = 1.0; g[8:11] = FXP_COLOUR
                    g, l = cull_smooth(f, j, 'fixture', g, l, now)
                    g[3] *= fp[1] * duck(now)
                    for ad, m in (('/p%dg' % (j + 1), g[:12]), ('/p%dl' % (j + 1), l)):   # g's 4th column is unused: 3 mailbox entries, not 4
                        msg = osc(ad, [round(float(x), 5) for x in m])
                        key = (f.name, ad)
                        if last_sent.get(key, (None, 0.0))[0] != msg or now - last_sent[key][1] > 0.5:
                            last_sent[key] = (msg, now)
                            send_to(f, msg)
                    continue
                if held:                                  # picked up: dark, only the plane slices light it
                    g = np.zeros(16); l = np.zeros(16)
                    if j == NSLOTS - 1 and ps is not None:
                        l = ps[0]; g[8:11] = ps[1]; g[7] = 1.0
                else:
                    pid = slots[j]
                    p = pid if is_stylus(pid) else (people.get(pid) if pid is not None else None)
                    col = use_stylus(p)['colour'] if is_stylus(p) else (COLOURS[(p.id - 1) % len(COLOURS)] if p else (0, 0, 0))
                    g, l = slot_mats(f, p, col, now, stylus_live)
                    g, l = cull_smooth(f, j, pid, g, l, now, wide=(False, is_stylus(p)))
                    dk = duck(now); g[3] *= dk; l[3] *= dk; l[11] *= dk
                for ad, m in (('/p%dg' % (j + 1), g[:12]), ('/p%dl' % (j + 1), l)):   # g's 4th column is unused: 3 mailbox entries, not 4
                    msg = osc(ad, [round(float(x), 5) for x in m])
                    key = (f.name, ad)
                    if last_sent.get(key, (None, 0.0))[0] != msg or now - last_sent[key][1] > 0.5:
                        last_sent[key] = (msg, now)       # unchanged (e.g. empty) slots: refresh at 2 Hz only
                        send_to(f, msg)
            lap('slots_' + f.name)
        fx_c1 = time.time()
        tel(dict(s='fx', c0=fx_c0, c1=fx_c1, sec=dict(prof), drops=dict(tx_drops)))
        if fx_c1 - fx_c0 > 0.025:
            print('hand_demo: slow uniforms pass %.0f ms: %s' % ((fx_c1 - fx_c0) * 1e3, json.dumps(prof)), flush=True)
    lp('fx')
    if tel_tx:
        tel(dict(s='tx', e=tel_tx)); tel_tx.clear()
    lp('tel')
    if now - t_mode > 1.0:
        t_mode = now
        for f in fixtures:
            dst, u = (f.host, a.port), f.unit
            for ad, v in (('/radius', [0.12 / u]), ('/reach', [0.3 / u]), ('/gain', [1.2]),
                          ('/lwidth', [0.04 / u]), ('/lgain', [1.5]), ('/idle', [0.0, 0.0, 0.0])):
                send_to(f, osc(ad, v))
    lp('mode')
    if now - t_planes > 3.0:
        t_planes = now
        planes = load_planes()
    lp('planes')
    if now - t_status > 1.0:
        t_status = now
        st = dict(t=now, fixtures=[f.name + (' (tracked %s)' % ('live, %.1fs' % (now - f.t_pose) if f.live() else 'no pose yet') if f.tracked else '') for f in fixtures],
                  lamp_at={f.name: [round(float(x), 2) for x in f.T_WF[:3, 3]] for f in fixtures if f.live()}, slots=[str(s) if s is not None else None for s in slots],
                  stylus={S_['name']: dict(live=bool(S_.get('live')), on=bool(S_.get('on')), age=round(now - S_['t'], 2) if S_['t'] else None,
                                           tip=[round(float(x), 3) for x in S_['o']] if S_['o'] is not None else None) for S_ in styli.values()},
                  people=[dict(id=p.id, root=[round(float(x), 2) for x in p.root], nj=int(sum(valid(p.J, i) for i in range(23))), glow=[bool(p.up[k]) for k in (0, 1)], point=[bool(p.point[k]) for k in (0, 1)], shin=[bool(p.shin_pt[k]) for k in (0, 1)],
                               shown=p.id in slots, colour=COLOURS[(p.id - 1) % len(COLOURS)]) for p in live.values()],
                  pose_age=round(now - t_last_pkt, 2) if t_last_pkt else None,
                  held={f.name: bool(f.held) for f in fixtures if f.tracked},
                  fuse_d=list(fuse_log)[-40:], fuse_offset=[round(float(x), 3) for x in fuse_off['v']], fuse_n=fuse_off['n'],
                  overlap_merges=overlap_merges[0], implausible=rejected[0], touches=touches[0], spins=spins[0], births=list(births)[-20:], next_id=next_id[0],
                  tx_drops=dict(tx_drops), bones=dict(bone_stats),
                  bone_err={k: [round(float(np.percentile(np.abs(v), q)), 3) for q in (50, 90, 99)] + [len(v)] for k, v in bone_err.items() if v} if bone_err else None, outside_stage=outside_stage[0],
                  stage=stage['poly'].round(3).tolist() if stage['poly'] is not None else None, stage_floor_z=stage.get('floor_z'),
                  T_WA=[float(x) for x in np.r_[np.asarray(T_WK_RIGID[a.cam][0]).ravel(), np.asarray(T_WK_RIGID[a.cam][1]).ravel(), T_WK_RIGID[a.cam][2]]] if a.cam in T_WK_RIGID else None,
                  H_BA=mv_H(),
                  cube_pool=getattr(next((f for f in fixtures if f.name in POOL_FX), None), 'pool_n', None),
                  multiview=dict(MV.stats, proj_err={c: p.err for c, p in MV.proj.items()}, pairs=len(MV.pairs)) if MV is not None else None,
                  fixture_gap={f.name: round(f.fx_dist, 2) for f in fixtures if f.fx_dist is not None},
                  crossings={q['name']: crossings[i] for i, q in enumerate(planes)})
        tmp = a.status + '.tmp'
        json.dump(st, open(tmp, 'w')); os.replace(tmp, a.status)
    lp('status')
