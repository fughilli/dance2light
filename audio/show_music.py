#!/usr/bin/env python3
"""The show's music, stripped down: three layers, all pytheory (theory, instruments, channels).
Less is more.

  1. Piano, at most two voices in the whole scene. Voice 2, a counterpoint line: when someone's two
     arms point at two different fixtures (and a trill is sounding), their other arm plays a slower
     stepwise line below the trill (quarters, 8ths when fast), in contrary motion where it can.
     Voice 1, piano trills: someone pointing at a fixture AND moving the pointing arm trills between a scale
     note and the step above it. Pointing height picks the note, arm speed the rate: 8ths when slow,
     16ths when fast, never faster. A still arm is silent. One trill at a time across everyone (the
     fastest-moving pointer), so the whole show never exceeds one piano onset per 16th note.
  2. Sub-bass drone: held on the key's fundamental, on the scale's second degree while a fixture is
     held (crossfaded, never glided). Loudness and brightness follow the dancers' movement energy:
     still = nearly silent.
  3. Light string drone: a soft string ensemble on the current chord's root and fifth, always
     underneath.

Contact moves the harmony on: a new contact between two people's hands and/or feet steps the
progression (PROG: I vi IV V in the current mode) to its next chord, at most once a bar. The
strings move to that chord (crossfaded) and the trills are built on its chord tones; the sub stays
on the key's fundamental (a pedal).

The mode of the progression is set by the fixture that most recently had the most arms pointing at it
(FIXTURE_MODES, settings `fixture_modes`; held for MODE_HOLD s before it counts, then kept until
another fixture wins). Until anyone points, the controller's brightness knob sets it (Midi Fighter
Twister CC 3, dark .. bright: locrian .. lydian; CC 0 = master gain). Features come from hand_demo (udp/9104, JSON per tracking frame).
Settings: show_music.json beside this script (re-read every second).

    show_music.py [--device "JBL PartyBox"] [--port 9104]
"""
import argparse, json, math, os, socket, sys, threading, time
import numpy as np
import sounddevice as sd

SR = 48000                 # the PartyBox takes only 48 kHz: pytheory (44.1 kHz) is set to it below
BLOCK = 512
LATENCY = 0.06


def pytheory_at(sr):
    """pytheory renders at a module-level SAMPLE_RATE (44.1 kHz), also bound into function defaults
    and a few class constants: set them all to sr, so pitches and envelope times are right at sr."""
    import importlib
    ptp, ptl, ptr = (importlib.import_module('pytheory.' + m) for m in ('play', 'live', 'rhythm'))
    # (the package exports a play() FUNCTION, so `import pytheory.play as x` gives the function)
    old = ptp.SAMPLE_RATE
    for mod in (ptp, ptl, ptr):
        if getattr(mod, 'SAMPLE_RATE', None) == old:
            mod.SAMPLE_RATE = sr
        objs = list(vars(mod).values())
        for o in list(objs):
            if isinstance(o, type) and o.__module__ == mod.__name__:
                objs += list(vars(o).values())
        for f in objs:
            f = getattr(f, '__func__', f)
            if callable(f) and getattr(f, '__defaults__', None):
                f.__defaults__ = tuple(sr if d == old else d for d in f.__defaults__)
            if callable(f) and getattr(f, '__kwdefaults__', None):
                f.__kwdefaults__ = {k: (sr if d == old else d) for k, d in f.__kwdefaults__.items()}
    ptl._Channel._LOOP_START = int(sr * 1.5)
    ptl._Channel._LOOP_END = int(sr * 2.75)
    for c in ('_time_cache', '_decay_cache'):
        getattr(ptp, c, {}).clear()


pytheory_at(SR)
from pytheory import TonedScale                     # noqa: E402
from pytheory.live import LiveEngine                # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dnb                                          # noqa: E402  (the Twister reader, dnb.Midi)

PROG = (0, 5, 3, 4)          # scale degrees: I vi IV V (in the current mode)
MODES = ['locrian', 'phrygian', 'aeolian', 'dorian', 'mixolydian', 'ionian', 'lydian']   # dark .. bright
DEFAULTS = dict(
    gain=0.5, tonic='D', bpm=84.0, brightness=0.45,
    piano=0.55, strings=0.16, sub=0.4,              # channel levels
    reverb=0.35,
    cc_map={'0': 'gain', '3': 'brightness'},
    fixture_modes={'PixieLamp2': 'dorian', 'BigLamp': 'aeolian', 'FugWidget': 'mixolydian', 'Cube': 'lydian'},
)
MODE_HOLD = 0.6              # s a fixture must lead the pointing before it sets the mode


def load_cfg(path):
    cfg = dict(DEFAULTS)
    try:
        cfg.update(json.load(open(path)))
    except (OSError, ValueError):
        pass
    return cfg


class Music:
    def __init__(self, cfg):
        self.cfg = cfg
        eng = LiveEngine(buffer_size=BLOCK, sample_rate=SR)
        eng.channel(1, instrument='piano', reverb=cfg['reverb'], volume=cfg['piano'])
        eng.channel(2, instrument='string_ensemble', reverb=cfg['reverb'] + 0.1, volume=cfg['strings'])
        eng.channel(3, synth='sine', envelope='pad', sub_osc=0.4, lowpass=180, volume=0.0)
        self.piano, self.strings, self.sub = eng.channels[1], eng.channels[2], eng.channels[3]
        self.lock = threading.Lock()
        self.offs = []                  # (time, channel, midi): scheduled note-offs
        self.held = {'strings': set(), 'sub': set()}
        self.t_cb = time.time()
        self.gain = cfg['gain']
        self.levels = {}
        # Render, up front, exactly the notes this show can play: pytheory synthesises a note's 3 s
        # wavetable on its first note_on, in the caller's thread, holding the GIL ~0.3 s (the audio
        # callback would stall). For any mode and chord: piano D3-F#5 (29: counterpoint + trills), strings on every
        # chord's root and fifth, the sub on the fundamental and second (3).
        # ~7 s the first time; kept on disk afterwards (keyed on pytheory's version, the rate, the
        # channel settings and the notes) and loaded in ~0.1 s.
        import hashlib, importlib.metadata
        t0 = time.time()
        r = scale_midis(cfg['tonic'], 'ionian', 3)[0]                 # the tonic, octave 3
        strs = sorted({n for md in MODES for d in PROG for n in chord_strings(cfg['tonic'], md, chord_degree(cfg['tonic'], md, d))})
        plan = (('piano', self.piano, list(range(r, r + 29))),       # counterpoint D3.., trills ..F#5
                ('strings', self.strings, strs),
                ('sub', self.sub, [r - 12, r - 11, r - 10]))
        key = hashlib.sha1(json.dumps([importlib.metadata.version('pytheory'), SR,
                                       [(n, ch.synth_name, ch.envelope_name, ch.detune, ch.sub_osc, ch.noise_mix, ns)
                                        for n, ch, ns in plan]]).encode()).hexdigest()[:12]
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pt_wavetables_%s.npz' % key)
        loaded = False
        try:
            z = np.load(path)
            for n, ch, ns in plan:
                for m in ns:
                    ls, le = int(z['%s_%d_ls' % (n, m)]), int(z['%s_%d_le' % (n, m)])
                    ch._cache[m] = (z['%s_%d' % (n, m)], ls if ls >= 0 else None, le if le >= 0 else None)
            loaded = True
        except (OSError, KeyError, ValueError):
            pass
        if not loaded:
            arrs = {}
            for n, ch, ns in plan:
                for m in ns:
                    w, ls, le = ch._get_wave(m, SR * 3)
                    arrs['%s_%d' % (n, m)] = w
                    arrs['%s_%d_ls' % (n, m)] = np.int64(-1 if ls is None else ls)
                    arrs['%s_%d_le' % (n, m)] = np.int64(-1 if le is None else le)
            try:
                np.savez(path + '.tmp.npz', **arrs); os.replace(path + '.tmp.npz', path)
            except OSError:
                pass
        print('show_music: %d wavetables %s in %.1f s' % (sum(len(ns) for _, _, ns in plan), 'loaded' if loaded else 'rendered',
                                                          time.time() - t0), flush=True)
        for ch in (self.piano, self.strings, self.sub):      # set up the effects (reverb) before audio starts
            for _ in range(3):
                ch.render_stereo(BLOCK)

    # ---- audio thread
    def callback(self, outdata, frames, time_info, status):
        self.t_cb = time.time()
        st = np.zeros((frames, 2), np.float32)
        for name, ch in (('piano', self.piano), ('strings', self.strings), ('sub', self.sub)):
            y = ch.render_stereo(frames)
            st += y
            self.levels[name] = float(np.sqrt(np.mean(y * y)))
        # the first ~1 s after the stream opens still has a few slow blocks (pytheory finishing its
        # set-up): fade in over 2 s so they can't be heard
        if not hasattr(self, 't_start'):
            self.t_start = time.time()
        fade = min(1.0, max(0.0, (time.time() - self.t_start - 0.5) / 2.0))
        outdata[:] = np.tanh(st * self.gain * 1.4) * fade

    # ---- control (main thread)
    def note(self, ch, midi, vel, dur):
        ch.note_on(int(midi), int(np.clip(vel, 1, 127)))
        with self.lock:
            self.offs.append((time.time() + dur, ch, int(midi)))

    def hold(self, name, ch, notes):
        """keep exactly `notes` sounding on a held channel: off the old, on the new (the envelopes
        crossfade them; no glides)."""
        notes = set(int(n) for n in notes)
        for n in self.held[name] - notes:
            ch.note_off(n)
        for n in notes - self.held[name]:
            ch.note_on(n, 90)
        self.held[name] = notes

    def tick(self):
        now = time.time()
        with self.lock:
            due = [o for o in self.offs if o[0] <= now]
            self.offs = [o for o in self.offs if o[0] > now]
        for _, ch, m in due:
            ch.note_off(m)


import functools


@functools.lru_cache(maxsize=256)
def scale_midis(tonic, mode, octave):
    return tuple(t.midi for t in TonedScale(tonic='%s%d' % (tonic, octave))[mode].tones[:7])


def degree(tonic, mode, i, octave=3):
    """scale degree i (0-based, may run past 7) as a midi note, from `octave`"""
    sc = scale_midis(tonic, mode, octave)
    return sc[i % 7] + 12 * (i // 7)


def chord_degree(tonic, mode, d):
    """degree d, or II where d's triad is diminished (a tritone under the drone, e.g. dorian's vi,
    lydian's #iv)"""
    if degree(tonic, mode, d + 4) - degree(tonic, mode, d) == 6 and d != 0:
        return 1
    return d


def chord_strings(tonic, mode, d):
    """the strings for the chord on degree d: its root and fifth, the root kept within D3..C4"""
    return (degree(tonic, mode, d), degree(tonic, mode, d + 4))


def counter_step(tonic, mode, d, root, prev, v, v1, v1_prev):
    """The counterpoint's next note: scale tones D3..E4 (below the trill), aimed at by the arm's
    height v (-1..1), moving by step (or a third) from `prev`, avoiding a unison/octave or fifth
    with the trill's note v1 and parallel motion with it, and preferring consonance (3rds, 6ths)
    and chord tones on the chord on degree d."""
    tones = [degree(tonic, mode, i) for i in range(0, 9)]                  # D3 .. E4
    target = float(np.clip((v + 1.0) / 2.0, 0, 1)) * (len(tones) - 1)
    if prev not in tones:
        cands = list(range(len(tones)))
    else:
        j = tones.index(prev)
        cands = [i for i in (j - 2, j - 1, j + 1, j + 2) if 0 <= i < len(tones)]
    chord = {degree(tonic, mode, d + x) % 12 for x in (0, 2, 4)}
    up1 = None if v1 is None or v1_prev is None else (v1 > v1_prev) - (v1 < v1_prev)
    best = None
    for i in cands:
        n = tones[i]
        sc = abs(i - target)
        if v1 is not None:
            iv = (v1 - n) % 12
            sc += 3.0 if iv in (0, 7) else (1.5 if iv in (1, 2, 6, 10, 11) else 0.0)
            if up1 and prev is not None and ((n > prev) - (n < prev)) == up1:
                sc += 0.75                                                      # contrary motion, please
        sc += 0.0 if n % 12 in chord else 0.6
        if best is None or sc < best[0]:
            best = (sc, n)
    return best[1]


def trill_pairs(tonic, mode, d, lo, hi):
    """(chord tone, the scale step above it) for the chord on degree d, every pair within lo..hi,
    low to high"""
    out = []
    for i in range(d + 7, d + 7 + 21):
        if (i - d) % 7 in (0, 2, 4):
            a_, b_ = degree(tonic, mode, i), degree(tonic, mode, i + 1)
            if lo <= a_ and b_ <= hi:
                out.append((a_, b_))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default=None)
    ap.add_argument('--port', type=int, default=9104)
    ap.add_argument('--settings', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'show_music.json'))
    a = ap.parse_args()
    cfg = load_cfg(a.settings)
    mus = Music(cfg)
    out = dict(stream=None, t_try=0.0)

    def open_stream():
        if out['stream'] is not None:
            try:
                out['stream'].abort(); out['stream'].close()
            except Exception:
                pass
            out['stream'] = None
        try:
            sd._terminate(); sd._initialize()
        except Exception:
            pass
        st = sd.OutputStream(samplerate=SR, blocksize=BLOCK, channels=2, dtype='float32',
                             callback=mus.callback, latency=LATENCY, device=a.device)
        st.start(); out['stream'] = st; mus.t_cb = time.time()
        print('show_music: playing on %s' % sd.query_devices(st.device)['name'], flush=True)

    def watch(now):
        st = out['stream']
        if (st is None or not st.active or now - mus.t_cb > 2.0) and now - out['t_try'] > 3.0:
            out['t_try'] = now
            try:
                open_stream()
            except Exception as e:
                print('show_music: %r not available yet (%s); retrying' % (a.device, e), flush=True)

    def on_cc(cc, val, push):                       # the Twister: brightness (mode) and gain
        if cc == '__connected__':
            return
        name = cfg['cc_map'].get(str(cc))
        if name == 'brightness':
            cfg['brightness'] = val / 127.0
        elif name == 'gain':
            cfg['gain'] = 0.9 * val / 127.0
    if not os.environ.get('SHOW_MUSIC_NO_MIDI'):     # (tests: don't grab the live controller)
        dnb.Midi(on_cc)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(('127.0.0.1', a.port)); sock.settimeout(0.01)
    trk = {}                                         # (person, hand, fixture) -> dict(u, v, t, speed)
    st = dict(next_onset=0.0, alt=0, energy=0.0, t=time.time(), t_cfg=0.0, t_pub=0.0, mode=None, trill=None,
              prog=0, t_prog=0.0, touch_n=None, last_contact='', mode_fx=None, lead_fx=None, t_lead=0.0, arms={})
    while True:
        now = time.time()
        watch(now)
        mus.tick()
        if now - st['t_cfg'] > 1.0:                  # live settings (keep the knob values)
            st['t_cfg'] = now
            new = load_cfg(a.settings)
            for k in ('piano', 'strings', 'sub', 'reverb', 'bpm', 'tonic', 'fixture_modes'):
                cfg[k] = new[k]
            mus.piano.volume = cfg['piano']; mus.strings.volume = cfg['strings']
        mus.gain = cfg['gain']
        try:
            msg = json.loads(sock.recv(65536))
        except socket.timeout:
            msg = None
        except ValueError:
            continue
        dt = min(max(now - st['t'], 0.0), 0.2); st['t'] = now
        beat = 60.0 / cfg['bpm']
        # ---- mode: the fixture with the most arms pointing at it (most recently), else the knob
        if msg is not None:
            arms = {}
            for p in msg.get('people') or []:
                for h in p.get('hands') or []:              # each arm once (not shins): its best-aimed fixture
                    if h.get('shin') or not h.get('pointing'):
                        continue
                    pts = [(ev.get('miss', 9), fx) for fx, ev in (h.get('fx') or {}).items() if ev.get('mode') == 'point']
                    if pts:
                        fx = min(pts)[1]
                        arms[fx] = arms.get(fx, 0) + 1
            st['arms'] = arms
            top = max(arms.values(), default=0)
            leaders = [fx for fx, c in arms.items() if c == top and top > 0]
            ld = st['lead_fx'] if st['lead_fx'] in leaders else (leaders[0] if len(leaders) == 1 else None)
            if ld != st['lead_fx']:
                st['lead_fx'] = ld; st['t_lead'] = now
            if ld and ld != st['mode_fx'] and now - st['t_lead'] >= MODE_HOLD and ld in cfg['fixture_modes']:
                st['mode_fx'] = ld
                print('show_music: %d arm(s) on %s -> %s' % (top, ld, cfg['fixture_modes'][ld]), flush=True)
        if st['mode_fx'] in cfg['fixture_modes']:
            mode = cfg['fixture_modes'][st['mode_fx']]
        else:
            mode = MODES[int(round(np.clip(cfg['brightness'], 0, 1) * (len(MODES) - 1)))]
        mid = scale_midis(cfg['tonic'], mode, 3)                # D3 .. C4
        root = mid[0]
        # ---- contact: a new hand / foot contact steps the progression on (at most once a bar)
        if msg is not None:
            tc = msg.get('touch') or {}
            n_ = tc.get('n')
            if n_ is not None:
                if st['touch_n'] is not None and n_ > st['touch_n']:
                    pair = (tc.get('extra') or {}).get('pair', '')
                    if pair and 'head' not in pair and now - st['t_prog'] >= 4 * beat:
                        st['prog'] = (st['prog'] + 1) % len(PROG); st['t_prog'] = now
                        st['last_contact'] = pair
                        print('show_music: %s contact -> chord %d (degree %d)' % (pair, st['prog'], PROG[st['prog']] + 1), flush=True)
                st['touch_n'] = n_
        deg = chord_degree(cfg['tonic'], mode, PROG[st['prog']])
        # ---- 3. strings: the chord's root + fifth, soft, always
        mus.hold('strings', mus.strings, chord_strings(cfg['tonic'], mode, deg))
        # ---- 2. sub: fundamental (second while a fixture is held), level = movement energy
        held = msg is not None and any(l.get('held') for l in (msg.get('lamps') or {}).values())
        if msg is not None:
            e = 0.0
            for p in msg.get('people') or []:
                m = p.get('motion') or {}
                e = max(e, float(np.clip(0.55 * m.get('limb', 0) / 1.5 + 0.45 * m.get('speed', 0) / 0.8, 0, 1)))
            st['energy'] += (e - st['energy']) * (1 - math.exp(-dt / 0.8))
            st['held'] = held
        sub_note = root - 12 + ((mid[1] - root) if st.get('held') else 0)
        mus.hold('sub', mus.sub, (sub_note,))
        en = st['energy']
        mus.sub.volume = cfg['sub'] * (0.08 + 0.92 * en)
        mus.sub.lowpass = 120 + 520 * en
        # ---- 1. piano: at most two voices for the whole scene.
        #   voice 1, the trill: the fastest-moving pointing arm.
        #   voice 2, a counterpoint line: when someone's two arms point at two different fixtures,
        #   their other arm plays a slower stepwise line below the trill (see counter_step).
        if msg is not None:
            seen = set()
            for p in msg.get('people') or []:
                for h in p.get('hands') or []:
                    if h.get('shin'):
                        continue
                    pts = [(ev.get('miss', 9), fx, ev) for fx, ev in (h.get('fx') or {}).items() if ev.get('mode') == 'point']
                    if not pts:
                        continue
                    _, fx, ev = min(pts, key=lambda x: x[0])      # each arm: its best-aimed fixture
                    k = (p['id'], h['k']); seen.add(k)
                    T = trk.get(k)
                    u, v = float(ev['u']), float(ev['v'])
                    if T is None or T['fx'] != fx:
                        trk[k] = dict(u=u, v=v, t=now, speed=T['speed'] if T else 0.0, fx=fx)
                        continue
                    d = max(now - T['t'], 1e-3)
                    sp = math.hypot(u - T['u'], v - T['v']) / d
                    T['speed'] += (sp - T['speed']) * (1 - math.exp(-d / 0.25))
                    T.update(u=u, v=v, t=now)
            for k in [k for k in trk if k not in seen]:
                del trk[k]
        lead = max(trk.items(), key=lambda kv: kv[1]['speed'], default=None)
        sp_ = lead[1]['speed'] if lead is not None else 0.0
        period = beat / 2 if sp_ < 1.0 else beat / 4             # 8ths, then 16ths: never faster
        if lead is not None and sp_ > 0.3 and time.time() - st.get('last_on', 0.0) >= period:
            sp = sp_
            pairs = trill_pairs(cfg['tonic'], mode, deg, root + 12, root + 28)   # chord tones, D4 .. F#5
            pair = pairs[int(np.clip((lead[1]['v'] + 1.0) / 2.0, 0, 0.999) * len(pairs))]
            if st['trill'] != pair:
                st['trill'] = pair; st['alt'] = 0
            n = pair[st['alt'] % 2]; st['alt'] += 1
            vel = 34 + 46 * min(sp / 2.0, 1.0)
            st['last_on'] = time.time(); st['v1_note'] = n
            mus.note(mus.piano, n, vel, period * 1.6)
        elif lead is None or lead[1]['speed'] <= 0.3:
            st['trill'] = None
        # voice 2: only beside a sounding trill, from a person whose two arms aim at two fixtures
        two = {}                                                  # person -> {arm: track} with arms on 2 fixtures
        for (pid, k), T in trk.items():
            two.setdefault(pid, {})[k] = T
        two = {pid: A for pid, A in two.items() if len(A) >= 2 and len({T['fx'] for T in A.values()}) >= 2}
        cp = None
        if st['trill'] is not None and two:
            if lead[0][0] in two:                                 # the trilling person: their other arm
                cp = next((pid, k) for (pid, k) in [(lead[0][0], k) for k in two[lead[0][0]]] if (pid, k) != lead[0])
            else:                                                 # someone else: their faster arm
                pid = max(two, key=lambda q: max(T['speed'] for T in two[q].values()))
                cp = (pid, max(two[pid], key=lambda k: two[pid][k]['speed']))
        if cp is not None:
            T = trk[cp]
            period2 = beat if T['speed'] < 1.0 else beat / 2       # quarters, 8ths when that arm moves fast
            if time.time() - st.get('last_on2', 0.0) >= period2:
                n2 = counter_step(cfg['tonic'], mode, deg, root, st.get('v2_note'), T['v'], st.get('v1_note'), st.get('v1_prev'))
                st['v1_prev'] = st.get('v1_note')
                st['last_on2'] = time.time(); st['v2_note'] = n2
                mus.note(mus.piano, n2, 30 + 30 * min(T['speed'] / 2.0, 1.0), period2 * 1.8)
            st['counter'] = cp
        else:
            st['counter'] = None; st['v2_note'] = None
        # ---- what's sounding, for the TV's sound map
        if now - st['t_pub'] > 0.25:
            st['t_pub'] = now
            try:
                pub = dict(t=time.time(), engine='show_music', mode=mode, tonic=cfg['tonic'], bpm=cfg['bpm'],
                           bright=round(cfg['brightness'], 2), energy=round(en, 2), held=bool(st.get('held')),
                           trill=list(st['trill']) if st['trill'] else None,
                           trill_speed=round(lead[1]['speed'], 2) if lead else 0.0,
                           sub_note=int(sub_note), strings=sorted(mus.held['strings']),
                           chord=['I', 'II', 'III', 'IV', 'V', 'VI', 'VII'][deg], prog=st['prog'], prog_len=len(PROG),
                           last_contact=st['last_contact'], t_prog=st['t_prog'],
                           mode_fx=st['mode_fx'], arms=st['arms'],
                           counter=st.get('v2_note'), counter_by=st['counter'][0] if st.get('counter') else None,
                           levels={k: round(v, 4) for k, v in mus.levels.items()})
                with open('/run/demo/music.json.tmp', 'w') as f_:
                    json.dump(pub, f_)
                os.replace('/run/demo/music.json.tmp', '/run/demo/music.json')
            except OSError:
                pass
        if msg is None:
            time.sleep(0.005)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
