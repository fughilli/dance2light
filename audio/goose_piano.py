"""Goose piano: a procedural, Untitled-Goose-Game-ish piano that plays the tracked
people's movement. Reads the pose helper's shared memory (v7) and synthesises a piano
in-process (sounddevice), so nothing else in the system changes.

  - Each wrist plays on a 16th-note grid (96 bpm): the faster it moves, the more notes
    and the louder; still hands are silent, so the music breathes with the motion.
  - Hand height picks the pitch from the current chord's scale: right hand = melody
    (upper register), left hand = lower voice. A second person sits an octave apart.
  - A sudden flick fires a quick run up or down (the hand's vertical direction).
  - A soft bass note marks each bar while anyone moves; chords: Dmaj9 | Bm11 |
    Gmaj7#11 | A6sus, two bars each.

Fixture voices: each hand plays in the voice of the fixture it is engaging, i.e. pointing
its forearm at it (within cone_deg plus the fixture's own angular size, arm mostly
extended) or reaching within near_m of it. Fixture positions come from the Kinect survey
(../calib/<name>.json + its map CSV), re-read when a calibration file changes. While
engaged, the hand plays a counterpoint line in that voice (counterpoint=1): a steady
quarter-note line (eighths when the hand moves; cp_div / cp_fast_div in 16ths) that answers
the free hands' melody, or the bass when nobody else is playing: 3rds and 6ths against it,
mostly stepwise, contrary motion, no parallel 5ths/octaves, chord tones on strong beats.
The pointing hand's height steers its register. Unengaged hands, feet and the bass use idle_voice.
Voices: pluck (the original piano), felt (a mellower piano), flute, piccolo, marimba.

Live settings: goose_piano.json beside this script is re-read every second, so these can
be tuned while it plays (missing keys keep their defaults):
  min_gap    seconds between two notes from the same hand (retrigger limit)
  max_rate   notes per second from everyone together
  flick_gap  seconds between two flourish runs from the same hand
  grid       1 = 16th notes, 2 = 8th notes, 4 = quarter notes
  gain, bpm
  voices         {"BigLamp": "pluck", "SilviasLamp": "flute", "PixieLamp2": "marimba"}
  idle_voice     voice when no fixture is engaged (felt; "pluck" = the original sound)
  cone_deg, near_m, engage_s, release_s
  counterpoint (1 on, 0 = the old scattered notes), cp_div, cp_fast_div
  max_parts  how many lines each person may play at once (pointing lines first, then their
             busiest hand; feet only when they have a slot free)
  max_total  overall limit across everyone (0 = none)
  max_tail   seconds a note may ring before it fades

usage: goose_piano.py [--shm /tmp/kinect/pose_splanc.shm] [--gain 0.35] [--bpm 96]
"""
import json
import collections
import argparse, mmap, os, random, struct, sys, threading, time
import numpy as np
import sounddevice as sd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import twister

SR = 48000
BLOCK = 512
PERSON_OFF, PERSON_SIZE, MAXP, P_LM3 = 128, 2816, 10, 692
L_WR, R_WR, L_HIP, R_HIP, L_SH, R_SH, NOSE = 15, 16, 23, 24, 11, 12, 0
L_ANK, R_ANK = 27, 28
# limb key, pose landmark: wrists play melody (right) and middle voice (left); ankles
# play the low register, a note on every step (a planted foot starting to move)
LIMBS = (('lh', L_WR), ('rh', R_WR), ('lf', L_ANK), ('rf', R_ANK))

# chord: (bass root, scale pitch classes used for melody)
CHORDS = [
    (38, [2, 4, 6, 9, 11, 1]),      # Dmaj9:  D E F# A B C#
    (35, [11, 1, 2, 4, 6, 9]),      # Bm11:   B C# D E F# A
    (31, [7, 9, 11, 1, 2, 6]),      # Gmaj7#11: G A B C# D F#
    (33, [9, 11, 2, 4, 7, 6]),      # A6sus:  A B D E G F#
]


# chord tones (pitch classes) for each chord above, used for strong beats in counterpoint
CHORD_TONES = [
    {2, 6, 9, 1, 4},        # Dmaj9:  D F# A C# E
    {11, 2, 6, 9, 4},       # Bm11:   B D F# A E
    {7, 11, 2, 6, 1},       # Gmaj7#11: G B D F# C#
    {9, 2, 4, 6},           # A6sus:  A D E F#
]
IMPERFECT = {3, 4, 8, 9}    # 3rds and 6ths: the sweet, freely usable consonances
PERFECT = {0, 7}            # unison/octave, 5th: fine, but never in parallel


def cp_next(last, cantus, cantus_prev, prev_cp, scale, tones, lo, hi, target, strong, others=()):
    """Next note of a counterpoint line against the melody note `cantus` (first-species
    rules, loosely): consonant with the melody (3rds/6ths best), mostly stepwise, contrary
    motion preferred, no parallel 5ths/octaves, a leap is recovered by a step back, chord
    tones on strong beats; a gentle pull toward `target` (the hand's height) steers the
    register. `others`: notes other counterpoint lines are sounding (avoid unisons)."""
    cands = [m for m in scale_notes(scale, lo, hi) if last is None or abs(m - last) <= 7]
    if not cands:
        cands = scale_notes(scale, lo, hi)
    cmov = 0 if cantus_prev is None else int(np.sign(cantus - cantus_prev))
    best, bs = None, -1e9
    for m in cands:
        iv = abs(m - cantus) % 12
        sc = 0.0
        if iv in IMPERFECT:
            sc += 3.0
        elif iv in PERFECT:
            sc += 1.0 if m != cantus else -2.0
        else:
            sc -= 4.0 if strong else 1.5          # dissonance only as a weak-beat passing note
        if strong and m % 12 in tones:
            sc += 1.2
        if last is not None:
            mv = m - last
            a = abs(mv)
            sc += {0: -1.5, 1: 2.0, 2: 2.0, 3: 0.7, 4: 0.5}.get(a, -1.0 - 0.25 * a)
            d = int(np.sign(mv))
            if d and cmov:
                sc += 1.5 if d != cmov else -0.5   # contrary motion
            elif d == 0 and cmov:
                sc += 0.3                         # oblique
            if prev_cp is not None:
                pmv = last - prev_cp
                if abs(pmv) > 4 and (d == -np.sign(pmv)) and a <= 2:
                    sc += 2.0                     # recover a leap by step
                if abs(pmv) > 4 and d == np.sign(pmv) and a > 2:
                    sc -= 3.0                     # no two leaps the same way
                if mv == 0 and pmv == 0:
                    sc -= 4.0                     # no third repeat
            if cantus_prev is not None and d and d == cmov:
                piv = abs(last - cantus_prev) % 12
                if piv in PERFECT and iv == piv:
                    sc -= 10.0                    # parallel 5ths / octaves
        if any(abs(m - o) % 12 == 0 for o in others):
            sc -= 2.0
        if any(abs(m - o) in (1, 2) for o in others):
            sc -= 2.5
        sc -= 0.18 * abs(m - target)
        sc += random.random() * 0.6
        if sc > bs:
            best, bs = m, sc
    return best


def scale_notes(pcs, lo, hi):
    return [m for m in range(lo, hi + 1) if m % 12 in pcs]


# ------------------------------------------------------------------ synth
class Piano:
    def __init__(self, gain=0.5):
        self.gain = gain
        self.lock = threading.Lock()
        self.voices = []               # dicts: f, amp, age (samples)
        self.pending = []
        # Schroeder-ish reverb: 4 combs (delays > BLOCK so each block is vectorised)
        self.comb_d = [1557, 1617, 1491, 1422]
        self.comb_g = [0.72, 0.70, 0.71, 0.69]
        self.comb_buf = [np.zeros(d + BLOCK) for d in self.comb_d]
        self.n_hist = 0
        self.max_tail = 2.5             # seconds a note may ring
        self.levels = {}                # bus -> level (live mixer); missing = 1
        self.mutes = set()              # muted buses
        self.master_mute = False
        self.reverb = 1.0               # reverb send, x the original amount
        self._master = 1.0              # ramped master level (no clicks on mute)
        self.cap = 24                   # sounding notes; the oldest fade out beyond this

    def note(self, midi, vel, inst='pluck', dur=0.4, bus='idle'):
        if inst == 'none':
            return
        if inst in ('flute', 'piccolo'):             # keep winds in their real range
            lo = 60 if inst == 'flute' else 74
            while midi < lo:
                midi += 12
            midi = min(midi, 98)
        f = 440.0 * 2 ** ((midi - 69) / 12.0)
        with self.lock:
            self.pending.append(dict(f=f, amp=float(vel), age=0, midi=midi, inst=inst, bus=bus,
                                     dur=float(dur), ph0=random.random() * 6.28))

    def _voice_block(self, v, n):
        y = self._voice_raw(v, n)
        end = self.max_tail * SR
        a0 = v['age']                                  # age after this block
        if a0 > end - 0.3 * SR:                        # fade out the end of a long tail
            ages = a0 - n + np.arange(n)
            y *= np.clip((end - ages) / (0.3 * SR), 0.0, 1.0)
        return y

    def _voice_raw(self, v, n):
        inst = v.get('inst', 'pluck')
        if inst in ('flute', 'piccolo'):
            return self._flute(v, n, inst == 'piccolo')
        if inst == 'marimba':
            return self._marimba(v, n)
        return self._piano(v, n, felt=(inst == 'felt'))

    def _flute(self, v, n, picc):
        """Sine-ish tone with a breathy noise band around the fundamental, a chiff at the
        onset and delayed vibrato; holds for dur then releases."""
        t = (v['age'] + np.arange(n)) / SR
        f, dur = v['f'], v['dur']
        env = np.minimum(t / (0.035 if picc else 0.06), 1.0)
        env *= np.where(t < dur, 1.0, np.exp(-np.maximum(t - dur, 0) / 0.09))
        env *= 0.85 + 0.25 * np.exp(-t / 0.12)
        vr = 5.8 if picc else 5.2
        vib = np.clip((t - 0.18) / 0.3, 0.0, 1.0) * (f * 0.005 / vr)
        ph = 2 * np.pi * f * t + v['ph0'] + vib * np.sin(2 * np.pi * vr * t)
        h2, h3 = (0.12, 0.03) if picc else (0.22, 0.07)
        tone = np.sin(ph) + h2 * np.sin(2 * ph) + h3 * np.sin(3 * ph)
        # breath: a slow random wobble on the tone's own amplitude (a narrow band hugging
        # the harmonics, not broadband hiss), plus a faint, soft-edged chiff on the attack
        k = 64
        nz = np.convolve(np.random.randn(n + k - 1), np.ones(k) / np.sqrt(k), 'valid')
        tone *= 1.0 + 0.05 * nz
        chiff = 0.04 * np.convolve(np.random.randn(n + 7), np.ones(8) / 8, 'valid') * np.exp(-t / 0.015)
        out = (tone + chiff) * env * v['amp'] * 0.6
        v['age'] += n
        v['alive'] = v['age'] / SR < dur + 0.7
        return out

    def _marimba(self, v, n):
        """Bar partials 1 : 3.93 : 9.2 with fast upper decay and a soft mallet tick."""
        t = (v['age'] + np.arange(n)) / SR
        f = v['f']
        d0 = 2.0 + f / 320.0
        out = np.zeros(n)
        for r, a, dk in ((1.0, 1.0, 1.0), (3.93, 0.32, 3.5), (9.2, 0.09, 7.0)):
            if f * r < SR / 2.2:
                out += a * np.sin(2 * np.pi * f * r * t + v['ph0'] * r) * np.exp(-d0 * dk * t)
        out *= np.minimum(t / 0.0015, 1.0) * v['amp'] * 0.9
        if v['age'] < SR * 0.006:
            ht = t < 0.006
            out[ht] += v['amp'] * 0.12 * np.random.randn(int(ht.sum())) * np.exp(-t[ht] / 0.0012)
        v['age'] += n
        v['alive'] = np.exp(-d0 * v['age'] / SR) * v['amp'] > 2e-4 and v['age'] < SR * self.max_tail
        return out

    def _piano(self, v, n, felt=False):
        t = (v['age'] + np.arange(n)) / SR
        f = v['f']
        d0 = 1.1 + f / 380.0                       # higher notes die faster
        if felt:
            d0 *= 1.3
        out = np.zeros(n)
        B = 0.00035
        for k in range(1, 4 if felt else 7):
            fk = f * k * np.sqrt(1 + B * k * k)
            if fk > SR / 2.2:
                break
            out += (1.0 / k ** 1.4) * np.sin(2 * np.pi * fk * t + k) * np.exp(-d0 * (1 + 0.55 * (k - 1)) * t)
        att = np.minimum(t / (0.012 if felt else 0.004), 1.0)
        out *= att * v['amp'] * (0.8 if felt else 1.0)
        if v['age'] < SR * 0.012 and not felt:     # hammer knock
            ht = t < 0.012
            out[ht] += v['amp'] * 0.08 * np.random.randn(int(ht.sum())) * np.exp(-t[ht] / 0.003)
        v['age'] += n
        v['alive'] = np.exp(-d0 * v['age'] / SR) * v['amp'] > 2e-4 and v['age'] < SR * self.max_tail
        return out

    def callback(self, outdata, frames, time_info, status):
        with self.lock:
            self.voices.extend(self.pending)
            self.pending = []
            voices = self.voices
        dry = np.zeros(frames)
        for v in voices:
            y = self._voice_block(v, frames)
            b = v.get('bus', 'idle')
            lv = 0.0 if b in self.mutes else float(self.levels.get(b, 1.0))
            l0 = v.get('lv', lv)
            if l0 != lv or lv != 1.0:
                y *= np.linspace(l0, lv, frames) if l0 != lv else lv
            v['lv'] = lv
            if v.get('kill'):                          # stolen voice: fade over one block, no click
                y *= np.linspace(1.0, 0.0, frames)
                v['alive'] = False
            dry += y
        with self.lock:
            live = [v for v in self.voices if v.get('alive', True)]
            for v in live[:max(0, len(live) - self.cap)]:    # over the cap: fade the oldest out
                v['kill'] = True
            self.voices = live
        wet = np.zeros(frames)
        if frames <= min(self.comb_d):
            for i, (d, g) in enumerate(zip(self.comb_d, self.comb_g)):
                buf = self.comb_buf[i]                 # buf holds the last d+BLOCK outputs
                past = buf[len(buf) - d:len(buf) - d + frames]
                y = dry + g * past
                self.comb_buf[i] = np.concatenate([buf[frames:], y])
                wet += y
            wet *= 0.25 / 4 * self.reverb
        mt = 0.0 if self.master_mute else 1.0
        ramp = np.linspace(self._master, mt, frames) if self._master != mt else mt
        self._master = mt
        mix = np.tanh((dry * 0.55 + wet) * self.gain * 1.6) * ramp
        outdata[:, 0] = mix
        if outdata.shape[1] > 1:
            outdata[:, 1] = mix


# ------------------------------------------------------------------ motion -> music
class Hand:
    def __init__(self):
        self.prev = None
        self.speed = 0.0
        self.vy = 0.0
        self.t_flick = -1.0
        self.t_note = -1e9              # last note this hand played
        self.t_run = -1e9               # last flourish run
        self.armed = True               # foot: planted since its last step note
        self.fix = None                 # fixture this hand is engaging
        self.cand = None                # candidate (hysteresis)
        self.t_cand = 0.0
        self.cp = None                  # counterpoint line: last note, the one before
        self.cp_prev = None


# ------------------------------------------------------------------ fixtures
class Fixtures:
    """Surveyed fixtures in Kinect camera space (Y up, metres): name -> (centre, radius).
    Same placement rule as td_splanc: map scale model when the fit's scale is far from 1,
    else the depth model (the Kinect reads the translucent fixture slightly too far)."""

    def __init__(self, calib_dir):
        self.dir = calib_dir
        self.stamp = None
        self.fx = {}
        self.t_check = -1e9

    def refresh(self, now):
        if now - self.t_check < 2.0:
            return
        self.t_check = now
        try:
            files = sorted(f for f in os.listdir(self.dir) if f.endswith('.json'))
            stamp = [(f, os.path.getmtime(os.path.join(self.dir, f))) for f in files]
        except OSError:
            return
        if stamp == self.stamp:
            return
        self.stamp = stamp
        fx = {}
        for f, _ in stamp:
            try:
                with open(os.path.join(self.dir, f)) as fh:
                    j = json.load(fh)
                R, t, s = np.array(j['R'], float), np.array(j['t'], float), float(j.get('s', 1.0))
                a = np.genfromtxt(j['map'], delimiter=',', skip_header=1)
                P = a[:, 1:4]
                if a.shape[1] > 4:
                    P = P[a[:, 4] > 0.5]
                if 0.8 <= s <= 1.25:
                    Q = P @ R.T + t / s                 # depth model
                else:
                    Q = s * (P @ R.T) + t               # map model
                c = Q.mean(0)
                r = float(np.percentile(np.linalg.norm(Q - c, axis=1), 90))
                fx[f[:-5]] = (c, max(r, 0.05))
            except Exception as e:
                print('goose_piano: fixture %s not loaded (%s)' % (f, e), flush=True)
        self.fx = fx
        print('goose_piano: fixtures %s' % ', '.join(
            '%s @ (%.2f %.2f %.2f) r %.2f' % ((k,) + tuple(c) + (r,)) for k, (c, r) in sorted(fx.items())), flush=True)

    def target(self, p3, side, cfg):
        """The fixture this arm (side 'l' or 'r') is pointing at or touching, or None."""
        sh, el, wr = (11, 13, 15) if side == 'l' else (12, 14, 16)
        if p3[wr, 3] < 0.5 or p3[el, 3] < 0.5:
            return None
        w, e = p3[wr, :3].astype(np.float64), p3[el, :3].astype(np.float64)
        d = w - e
        if np.linalg.norm(d) < 0.08:
            return None
        d /= np.linalg.norm(d)
        extended = True
        if p3[sh, 3] > 0.5:
            s = p3[sh, :3].astype(np.float64)
            reach = np.linalg.norm(w - s) / max(np.linalg.norm(e - s) + np.linalg.norm(w - e), 1e-3)
            extended = reach > 0.8
        best, score = None, 9.0
        for name, (c, r) in self.fx.items():
            to = c - w
            dist = float(np.linalg.norm(to))
            if dist < r + cfg['near_m']:
                sc = dist / (r + cfg['near_m']) - 1.0          # touching beats pointing
            elif extended:
                ang = np.degrees(np.arccos(np.clip(d @ to / dist, -1, 1)))
                cone = cfg['cone_deg'] + np.degrees(np.arctan2(r, dist))
                if ang >= cone:
                    continue
                sc = ang / cone
            else:
                continue
            if sc < score:
                best, score = name, sc
        return best


DEFAULTS = dict(min_gap=0.45, max_rate=4.0, flick_gap=2.0, grid=2, gain=0.35, bpm=96.0,
                foot_gap=0.5, feet=1.0,    # feet: 0 off, 1 on (step notes + low voice)
                voices={'BigLamp': 'pluck', 'SilviasLamp': 'flute', 'PixieLamp2': 'marimba'},
                idle_voice='felt', cone_deg=12.0, near_m=0.2, engage_s=0.25, release_s=0.6,
                engaged_floor=0.3, counterpoint=1.0, cp_div=4, cp_fast_div=2,
                max_parts=2, max_total=0, max_tail=2.5,
                attack=0.1, release=0.1,   # movement envelope: onset / offset time constants (s)
                reverb=1.0, master_mute=0.0, mutes=[],
                levels={'idle': 1.0, 'BigLamp': 1.0, 'SilviasLamp': 1.0, 'PixieLamp2': 1.0, 'bass': 1.0, 'feet': 1.0},
                lights={'gain': 1.0, 'radius': 0.08, 'lasergain': 1.5, 'laserwidth': 0.025, 'ambient': 0.27,
                        'hue': 0.62, 'warmth': 0.5, 'smoothing': 14.0, 'blackout': 0.0})


def load_settings(path, cur):
    try:
        with open(path) as f:
            d = json.load(f)
        out = dict(cur)
        out.update({k: (dict(DEFAULTS[k], **v) if isinstance(DEFAULTS[k], dict) else type(DEFAULTS[k])(v))
                    for k, v in d.items() if k in DEFAULTS})
        return out
    except Exception:
        return cur


def read_people(m):
    if m[0:4] != b'K2PS' or struct.unpack_from('<I', m, 4)[0] != 7:
        return None
    s0 = struct.unpack_from('<Q', m, 8)[0]
    if s0 & 1:
        return None
    out = []
    for s in range(MAXP):
        o = PERSON_OFF + s * PERSON_SIZE
        pres, tid = struct.unpack_from('<II', m, o)
        if not tid or not pres:
            continue
        fid = struct.unpack_from('<I', m, o + 16)[0]   # persistent face identity, 0 = not yet known
        p3 = np.frombuffer(m, np.float32, 33 * 4, o + P_LM3).reshape(33, 4).copy()
        out.append(('F%d' % fid if fid else 'P%d' % tid, tid, p3))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shm', default='/tmp/kinect/pose_splanc.shm')
    ap.add_argument('--gain', type=float, default=0.35)
    ap.add_argument('--bpm', type=float, default=96.0)
    ap.add_argument('--device', default=None)
    ap.add_argument('--calib', default=None, help='fixture calibration folder (default ../calib)')
    args = ap.parse_args()
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'goose_piano.json')
    cfg = dict(DEFAULTS, gain=args.gain, bpm=args.bpm)
    if not os.path.exists(cfg_path):
        with open(cfg_path, 'w') as f:
            json.dump(cfg, f, indent=1)
    cfg = load_settings(cfg_path, cfg)
    t_cfg = time.monotonic()
    fixtures = Fixtures(args.calib or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'calib'))
    recent = []                         # times of recent notes (global rate cap)
    global SR
    dev = args.device
    if dev is not None and dev.isdigit():
        dev = int(dev)
    SR = int(sd.query_devices(dev, 'output')['default_samplerate'])   # e.g. 44.1 kHz Bluetooth
    piano = Piano(cfg['gain'])
    piano.max_tail = cfg['max_tail']

    def apply(cfg):
        piano.gain = cfg['gain']
        piano.max_tail = cfg['max_tail']
        piano.reverb = cfg['reverb']
        piano.levels = dict(cfg['levels'])
        piano.mutes = set(cfg['mutes'])
        piano.master_mute = cfg['master_mute'] > 0.5
    apply(cfg)
    tw = twister.Twister()
    tw.lights(cfg, force=True)
    tw.view(cfg)
    dirty, t_knob, t_write = False, -1e9, 0.0
    stream = sd.OutputStream(samplerate=SR, blocksize=BLOCK, channels=2, dtype='float32',
                             callback=piano.callback, latency='low', device=dev)
    stream.start()
    print('goose_piano: playing (%s); Ctrl-C to stop' % sd.query_devices(stream.device)['name'], flush=True)
    f = open(args.shm, 'rb')
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    hands = {}                          # (who, k) -> Hand; who = 'F<face id>' or 'P<track id>'
    order = {}                          # who -> register slot (0 or 1), kept for the session
    seen = {}                           # who -> last time seen
    def register_for(who, tid, now):
        """A stable register per person: a face keeps the slot it got first (or the one
        its track had before the face was recognised); a newcomer takes the slot fewest
        people in view are using."""
        if who in order:
            return
        pk = 'P%d' % tid
        if who != pk and pk in order:
            order[who] = order[pk]          # recognised: keep the register it already had
            return
        used = collections.Counter(order[w] for w, t in seen.items() if now - t < 3.0 and w in order)
        order[who] = min((0, 1), key=lambda r: (used[r], r))
    step = 60.0 / cfg['bpm'] / 4        # 16th note
    t_next = time.monotonic()
    tick = 0
    last_motion = -1e9
    last_poll = time.monotonic()
    cantus = dict(cur=None, prev=None, t=-1e9)   # the melody the counterpoint answers
    def sing(midi, now):
        if cantus['cur'] != midi:
            cantus['prev'], cantus['cur'] = cantus['cur'], midi
        cantus['t'] = now
    def allowed(now):
        while recent and now - recent[0] > 1.0:
            recent.pop(0)
        return len(recent) < cfg['max_rate']

    while True:
        now = time.monotonic()
        # --- Twister: knobs change cfg live; the settings file follows (and survives restarts)
        changed = tw.poll(cfg)
        if changed:
            apply(cfg)
            step = 60.0 / cfg['bpm'] / 4
            if any(k.startswith('lights') for k in changed):
                tw.lights(cfg)
            tw.view(cfg, changed)
            dirty, t_knob = True, now
        if dirty and now - t_write > 0.5:
            try:
                tmp = cfg_path + '.tmp'
                with open(tmp, 'w') as fh:
                    json.dump(cfg, fh, indent=1)
                os.replace(tmp, cfg_path)
            except OSError:
                pass
            dirty, t_write = False, now
        if now - t_cfg > 1.0 and now - t_knob > 2.0:     # hand edits of the file (not mid-twist)
            t_cfg = now
            new = load_settings(cfg_path, cfg)
            if new != cfg:
                print('goose_piano: settings %s' % json.dumps(new), flush=True)
                cfg = new
                apply(cfg)
                step = 60.0 / cfg['bpm'] / 4
                tw.rings(cfg)
                tw.lights(cfg)
                tw.view(cfg)
        fixtures.refresh(now)
        idle = cfg['idle_voice']
        # --- motion, polled at ~100 Hz
        ppl = read_people(m) if now - last_poll >= 0.01 else None
        if ppl is not None:
            dtp = max(now - last_poll, 1e-3)
            last_poll = now
            for who, tid, p3 in ppl:
                register_for(who, tid, now)
                seen[who] = now
                ank = [p3[i, 1] for i in (L_ANK, R_ANK) if p3[i, 3] > 0.5]
                floor_y = min(ank) if ank else None
                for k, wi in LIMBS:
                    h = hands.setdefault((who, k), Hand())
                    if p3[wi, 3] < 0.5:
                        h.speed *= 0.8
                        continue
                    pos = p3[wi, :3].astype(np.float64)
                    if h.prev is not None:
                        v = (pos - h.prev) / dtp
                        sp = float(np.linalg.norm(v))
                        if sp < 6.0:                       # ignore tracking jumps
                            if sp - h.speed > 1.4:
                                h.t_flick = now
                            tau = cfg['attack'] if sp > h.speed else cfg['release']
                            h.speed += (sp - h.speed) * min(dtp / max(tau, 1e-3), 1.0)
                            h.vy += (v[1] - h.vy) * min(dtp * 10, 1.0)
                    h.prev = pos
                    h.y = pos[1]
                    hips = [p3[i, 1] for i in (L_HIP, R_HIP) if p3[i, 3] > 0.5]
                    sh = [p3[i, 1] for i in (L_SH, R_SH) if p3[i, 3] > 0.5]
                    base = float(np.mean(hips)) if hips else (float(np.mean(sh)) - 0.5 if sh else pos[1] - 0.6)
                    if k in ('lf', 'rf'):
                        # foot: higher the further it is lifted above the planted foot
                        h.height = float(np.clip((pos[1] - floor_y) / 0.45, 0.0, 1.0)) if floor_y is not None else 0.0
                        if cfg['feet'] > 0.5:
                            if h.speed < 0.3:
                                h.armed = True
                            elif (h.armed and h.speed > 0.9 and now - h.t_note >= cfg['foot_gap']
                                  and allowed(now)):
                                h.armed = False                 # a step: play it now
                                chord = CHORDS[(tick // 32) % len(CHORDS)]
                                reg = order.get(who, 0) * 5
                                notes = scale_notes(chord[1] + [chord[0] % 12], 38 + reg, 57 + reg)
                                jj = int(round(h.height * (len(notes) - 1)))
                                piano.note(notes[jj], float(np.clip(0.25 + 0.35 * (h.speed - 0.5), 0.25, 0.7)), idle, bus='feet')
                                h.t_note = now
                                recent.append(now)
                    else:
                        h.height = float(np.clip((pos[1] - base + 0.2) / 1.2, 0.0, 1.0))   # ~hip-0.2 m .. head+0.4
                        # which fixture this hand engages (with hysteresis both ways)
                        tg = fixtures.target(p3, k[0], cfg)
                        if tg != h.fix:
                            if tg != h.cand:
                                h.cand, h.t_cand = tg, now
                            elif now - h.t_cand >= (cfg['engage_s'] * cfg['attack'] / 0.1 if tg
                                                    else cfg['release_s'] * cfg['release'] / 0.1):
                                print('goose_piano: %s %s hand %s %s' % (
                                    who, 'left' if k == 'lh' else 'right',
                                    'engages' if tg else 'leaves', tg or h.fix), flush=True)
                                h.fix = tg
                                h.cp = h.cp_prev = None         # a fresh counterpoint line
                                h.t_fix = now
                        else:
                            h.cand = tg
            alive = {who for who, _, _ in ppl}
            for key in [k for k in hands if k[0] not in alive]:
                hands[key].speed *= 0.9
            for key in [k for k in hands if now - seen.get(k[0], now) > 30.0]:
                del hands[key]                          # gone a while: drop its hands
            for w in [w for w, t in seen.items() if w[0] == 'P' and now - t > 600.0]:
                seen.pop(w, None)                       # unrecognised tracks: forget after 10 min
                order.pop(w, None)
        # --- music clock
        if now >= t_next:
            t_next += step
            if now - t_next > 0.5:
                t_next = now + step
            bar16 = tick % 16
            chord = CHORDS[(tick // 32) % len(CHORDS)]
            any_move = False
            # who gets to play: at most max_parts lines per person (and max_total overall, 0 =
            # no overall limit). Pointing (counterpoint) lines first, longest-held first; then
            # the free hands moving most, with a little stickiness for a hand that just played
            # so lines don't flip back and forth. Feet only use a person's spare slot.
            ranked = []
            for key, h in hands.items():
                if not hasattr(h, 'height') or key[1] in ('lf', 'rf'):
                    continue
                a = float(np.clip((h.speed - 0.12) / 1.3, 0.0, 1.0))
                if h.fix and cfg['counterpoint'] > 0.5:
                    ranked.append((10.0 + min(now - getattr(h, 't_fix', now), 30.0) / 30.0, key))
                elif a > 0.05 or (h.fix and cfg['counterpoint'] <= 0.5):
                    ranked.append((a + (0.35 if now - h.t_note < 1.5 else 0.0), key))
            ranked.sort(reverse=True)
            nparts = max(1, int(cfg['max_parts']))
            ntotal = int(cfg['max_total'])
            per = collections.Counter()
            lead = set()
            for _, key in ranked:
                if per[key[0]] < nparts and (ntotal <= 0 or len(lead) < ntotal):
                    lead.add(key)
                    per[key[0]] += 1
            if tick % 64 == 0 and len(ranked) > len(lead):
                print('goose_piano: %d lines want to play, %d playing' % (len(ranked), len(lead)), flush=True)
            for (who, k), h in list(hands.items()):
                if not hasattr(h, 'height'):
                    continue
                act = float(np.clip((h.speed - 0.12) / 1.3, 0.0, 1.0))
                if act > 0.05:
                    any_move = True
                reg = order.get(who, 0) * 12
                if k in ('lf', 'rf'):
                    if per[who] >= nparts or (ntotal > 0 and len(lead) >= ntotal):
                        continue                               # no spare slot for feet
                    # feet between steps: an occasional low note while the legs keep moving
                    if (cfg['feet'] > 0.5 and tick % 4 == 0 and act > 0.5 and now - h.t_note >= max(cfg['foot_gap'], 0.6)
                            and allowed(now) and random.random() < 0.5 * act):
                        notes = scale_notes(chord[1] + [chord[0] % 12], 38 + order.get(who, 0) * 5, 57 + order.get(who, 0) * 5)
                        piano.note(notes[int(round(h.height * (len(notes) - 1)))], 0.2 + 0.3 * act, idle, bus='feet')
                        h.t_note = now
                        recent.append(now)
                    continue
                if (who, k) not in lead:
                    continue                                   # over the part limit: rest
                inst = cfg['voices'].get(h.fix, idle) if h.fix else idle
                if h.fix and cfg['counterpoint'] <= 0.5:
                    act = max(act, cfg['engaged_floor'])     # still pointing: keeps playing softly
                dur = 0.25 + 0.55 * (1.0 - act)                # winds: slower hand, longer note
                lo, hi = (62 + reg, 86 + reg) if k == 'rh' else (50 + reg, 69 + reg)
                if h.fix and cfg['counterpoint'] > 0.5:
                    # pointing at a fixture: a steady counterpoint line in its voice, against
                    # the free hands' melody (or, with none playing, against the bass)
                    div = int(cfg['cp_fast_div'] if act > 0.45 else cfg['cp_div'])
                    if (tick % max(1, div)) == 0:
                        ch_i = (tick // 32) % len(CHORDS)
                        if now - cantus['t'] < 2.0 and cantus['cur'] is not None:
                            c_cur, c_prev = cantus['cur'], cantus['prev']
                        else:
                            c_cur, c_prev = chord[0] + 24, CHORDS[(ch_i - 1) % len(CHORDS)][0] + 24
                        others = [o.cp for kk, o in hands.items() if o is not h and o.fix and o.cp is not None]
                        target = lo + h.height * (hi - lo)
                        nxt = cp_next(h.cp, c_cur, c_prev, h.cp_prev, chord[1] + [chord[0] % 12], CHORD_TONES[ch_i],
                                      lo, hi, target, strong=(tick % 8 == 0), others=others)
                        if nxt is not None:
                            piano.note(nxt, 0.28 + 0.3 * act + (0.08 if tick % 16 == 0 else 0.0), inst,
                                       step * div * 0.92, bus=h.fix)
                            h.cp_prev, h.cp = h.cp, nxt
                            recent.append(now)                 # counts toward max_rate
                            h.t_note = now
                    continue
                notes = scale_notes(chord[1], lo, hi)
                idx = int(round(h.height * (len(notes) - 1)))
                # flick: a quick run in the hand's vertical direction (rate-limited)
                if (now - h.t_flick < step and act > 0.3 and now - h.t_run >= cfg['flick_gap']
                        and allowed(now)):
                    h.t_flick = -1.0
                    h.t_run = h.t_note = now
                    recent.append(now)
                    d = 1 if h.vy > 0 else -1
                    for j in range(random.randint(3, 5)):
                        jj = int(np.clip(idx + d * j, 0, len(notes) - 1))
                        threading.Timer(j * step, piano.note, (notes[jj], 0.22 + 0.3 * act, inst, step * 1.1, h.fix or 'idle')).start()
                    sing(notes[jj], now + j * step)
                    continue
                grid = max(1, int(cfg['grid']))
                if tick % grid:
                    continue
                if now - h.t_note < cfg['min_gap'] or not allowed(now):
                    continue                        # retrigger limit
                p = act * (0.9 if (tick // grid) % 2 == 0 else 0.5)
                if random.random() < p:
                    jitter = random.choice((0, 0, 0, 1, -1))
                    jj = int(np.clip(idx + jitter, 0, len(notes) - 1))
                    piano.note(notes[jj], 0.18 + 0.5 * act, inst, dur, bus=h.fix or 'idle')
                    sing(notes[jj], now)
                    h.t_note = now
                    recent.append(now)
            if any_move:
                last_motion = now
            if bar16 == 0 and now - last_motion < 1.0:
                bass = idle if idle in ('pluck', 'felt', 'marimba') else 'felt'
                piano.note(chord[0], 0.35, bass, bus='bass')
                if (tick // 16) % 2 == 0:
                    piano.note(chord[0] + 7, 0.2, bass, bus='bass')
            tick += 1
        time.sleep(0.002)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
