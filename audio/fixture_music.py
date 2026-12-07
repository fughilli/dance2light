#!/usr/bin/env python3
"""Fixture music: people play the lamps. Silent until a hand engages a fixture, by
pointing a forearm at it or reaching close to it; each fixture is an instrument.

Input: hand_demo.py's per-frame interaction features (JSON on udp 9104): for every hand
and every fixture it engages, the strike point on the fixture (u left/right, v up/down,
in fixture radii), how it engages (point / near) and how far the hand is; per person, how
squarely they face each fixture.

Gestures (per hand x fixture):
  - onset (engage)      : a struck chord tone, loudness from how fast the beam came in,
                          plus the fixture's low root when it was silent
  - offset (let go)     : a falling three-note release, or a quick run up/down when the
                          beam is flicked off the fixture
  - up/down (v)         : pitch: the scale across about two octaves
  - left/right (u)      : colour: left of centre plays chord tones, right of centre the
                          extensions (9, 11, 13) and passing tones; also stereo pan
  - swish speed         : note density on the 16th grid and loudness; a still beam on
                          the fixture plays a soft pulse once a beat
  - curvature           : how sharply the swish turns: grace notes / trills
  - inflection          : the swish reverses or peaks in speed: accent, octave leap, and
                          (now and then) the chord moves on
  - nearness            : 'near' engagement plays slow, low, swelling notes; the closer,
                          the louder
Harmony: a modal progression over a fixed root. Brightness picks the mode, dark to light:
locrian, phrygian, aeolian, dorian, mixolydian, ionian, lydian. Brightness = the
`brightness` setting, moved by where people look: facing a fixture brightens, facing
away darkens (gaze_weight). Darker also adds tension tones (b9, tritone) to the colour set.

Live settings: fixture_music.json beside this script, re-read every second.
    fixture_music.py [--device "JBL PartyBox"] [--port 9104]
"""
import argparse, json, math, os, random, socket, sys, threading, time
import numpy as np
import sounddevice as sd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import goose_piano as gp
import dnb
import ks

SR = gp.SR
DELAY_S, DELAY_FB, DELAY_MIX = 60.0 / 84.0 * 0.375, 0.38, 0.45   # marimba echo: 3/8 beat at 84 bpm, ping-pong
AUDIO_LATENCY = 0.06      # s of output buffering: rides out a late callback ('low' left ~a block; it clicked)
BLOCK = gp.BLOCK
MODES = [('locrian', [0, 1, 3, 5, 6, 8, 10]), ('phrygian', [0, 1, 3, 5, 7, 8, 10]),
         ('aeolian', [0, 2, 3, 5, 7, 8, 10]), ('dorian', [0, 2, 3, 5, 7, 9, 10]),
         ('mixolydian', [0, 2, 4, 5, 7, 9, 10]), ('ionian', [0, 2, 4, 5, 7, 9, 11]),
         ('lydian', [0, 2, 4, 6, 7, 9, 11])]
DEFAULTS = dict(
    gain=0.25, bpm=84.0, root=50,                 # D3
    brightness=0.35,                              # 0 dark .. 1 bright (before gaze)
    gaze_weight=0.35,                             # how far facing towards / away moves it ('lively' feel only)
    feel='float',             # 'float': soft pad voices, few notes, no glides or hits; mode from the controller only.
                              # 'lively': plucks / marimba on a grid, accents, glides, gaze moves the mode
    progression=[0, 5, 3, 4, 0, 2, 5, 6],         # scale degrees of the chord roots
    voices={'BigLamp': 'pluck', 'PixieLamp2': 'marimba', 'SilviasLamp': 'flute'},
    near_voice='felt',
    held_voice='flute',        # a picked-up tracked lamp: its motion plays this
    held_range=(0.1, 1.9),     # lamp centre height (m, room frame) mapped onto the pitch range
    string_level=1.0,          # plane-crossing bass strings
    level_held=1.0,
    level_drone=1.0,           # proximity (bodies near fixtures, fixtures near each other): low drones
    stylus_voice='marimba',    # the stylus: counterpoint, an octave above the arms' melody
    drone_far=2.0, gap_far=1.0,
    max_rate=10.0,                                # notes per second, everyone together
    reverb=2.6, max_tail=3.0,
    master_mute=0.0,
    # drum & bass mode (also on the MIDI controller)
    mode='melodic',                               # 'melodic' or 'dnb'
    dnb_drums='BigLamp', dnb_bass='PixieLamp2',   # which fixture plays which line
    dnb_bpm=172.0, dnb_swing=0.0, dnb_cutoff=420.0, dnb_hats=0.6,
    dnb_drum_vel=0.9, dnb_bass_vel=0.9, dnb_density_bias=0.0,
    level_drums=1.0, level_bass=1.0, level_melody=1.0,
    # Midi Fighter Twister, bank 1, knobs left to right, top to bottom (CC 0-15; pushes on channel 2)
    cc_map={'0': 'gain', '1': 'mode', '2': 'dnb_bpm', '3': 'brightness',
            '4': 'level_drums', '5': 'level_bass', '6': 'level_melody', '7': 'reverb',
            '8': 'dnb_cutoff', '9': 'dnb_density_bias', '10': 'dnb_swing', '11': 'dnb_hats',
            '12': 'dnb_drums', '13': 'dnb_bass', '14': 'gaze_weight', '15': 'bpm'},
)
# knob ranges: name -> (lo, hi) for a linear map of 0..127; strings/choices handled apart
CC_RANGES = dict(gain=(0.0, 0.6), dnb_bpm=(150.0, 190.0), brightness=(0.0, 1.0), level_drums=(0.0, 2.0),
                 level_bass=(0.0, 2.0), level_melody=(0.0, 2.0), reverb=(0.0, 5.0), dnb_cutoff=(120.0, 2400.0),
                 dnb_density_bias=(-1.0, 1.0), dnb_swing=(0.0, 0.35), dnb_hats=(0.0, 1.2), gaze_weight=(0.0, 0.8),
                 bpm=(60.0, 120.0))


class StereoPiano(gp.Piano):
    """goose_piano's synth with per-note pan (v['pan'] in -1..1), mixed per bus: each layer is
    levelled towards a target loudness (mix_target), then a gentle master compressor."""
    agc = None
    mix_target = dict(drone=0.04, melody=0.06, mallet=0.05, held=0.05, strings=0.07, drums=0.09, bass=0.08, idle=0.05,
                      touch=0.05)                  # touch was 0.10: the held chords sat well above everything
    m_rms = 0.0
    m_g = 1.0

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.agc = {}

    bpm = 84.0                             # set each pass by main(); the retrigger cap below
    dnb_bpm = 172.0

    def note(self, midi, vel, inst='pluck', dur=0.4, bus='melody', pan=0.0, **extra):
        if inst == 'marimba' and bus == 'melody':
            bus = 'mallet'                 # marimba: its own layer, through the delay (callback)
        # Retrigger cap: on any layer, new onsets no faster than 16th notes at the tempo. Notes within
        # 20 ms of the last onset count as the same onset (a chord). Held voices (cont) don't retrigger.
        if not extra.get('cont'):
            now_ = time.time()
            last = self.onsets.get(bus) if hasattr(self, 'onsets') else None
            sixteenth = 60.0 / (self.dnb_bpm if bus in ('drums', 'bass') else self.bpm) / 4.0
            if last is not None and 0.02 <= now_ - last < sixteenth:
                self.capped = getattr(self, 'capped', 0) + 1
                return None
            if last is None or now_ - last >= 0.02:
                if not hasattr(self, 'onsets'):
                    self.onsets = {}
                self.onsets[bus] = now_
        n0 = len(self.pending)
        super().note(midi, vel, inst, dur, bus)
        with self.lock:
            new = self.pending[n0:]
            for v in new:
                v['pan'] = float(np.clip(pan, -1, 1))
                v.update(extra)
        for v in new:                      # plucked strings: synthesised in a worker process (ks.py)
            if v.get('inst') == 'bass_string':
                try:
                    if _KS_POOL[0] is None:
                        raise RuntimeError('no pool')
                    v['fut'] = _KS_POOL[0].submit(ks.render, v['f'], v['amp'], v['dur'], gp.SR)
                except Exception:
                    string_voice(v, 0)
        return new[0] if new else None     # the caller may steer a continuous voice (pitch, level)

    def _voice_block(self, v, n):
        if self._held(v):                  # a held contact voice: no tail fade (it ends on 'stop')
            return self._voice_raw(v, n)
        return super()._voice_block(v, n)

    @staticmethod
    def _held(v):
        return bool(v.get('cont')) and v.get('inst') in ('clarinet', 'timp_roll', 'pad')

    def _voice_raw(self, v, n):
        if v.get('inst') == 'clarinet':
            return clarinet_voice(v, n)
        if v.get('inst') == 'timp_roll':
            return timp_roll_voice(v, n)
        if v.get('inst') == 'pad':
            return pad_voice(v, n)
        if v.get('inst') == 'bass_string':
            return string_voice(v, n)
        if v.get('inst') in dnb.DRUMS:
            return dnb.drum_voice(self, v, n, SR)
        if v.get('inst') in dnb.BASSES:
            return dnb.bass_voice(self, v, n, SR)
        return super()._voice_raw(v, n)

    def callback(self, outdata, frames, time_info, status):
        self.t_cb = time.time()
        with self.lock:
            self.voices.extend(self.pending)
            self.pending = []
            voices = self.voices
        buses = {}
        for v in voices:
            y = self._voice_block(v, frames)
            if v.get('kill'):
                y *= np.linspace(1.0, 0.0, frames)
                v['alive'] = False
            a = (v.get('pan', 0.0) + 1) * math.pi / 4
            bL, bR = buses.setdefault(v.get('bus', 'melody'), (np.zeros(frames), np.zeros(frames)))
            bL += y * math.cos(a); bR += y * math.sin(a)
        # the mix: each layer (bus) is levelled slowly towards its own target loudness, so
        # tracking noise can't swing a layer's level; the fader (levels) then sets the balance
        L = np.zeros(frames); R = np.zeros(frames)
        dt = frames / float(SR)
        if 'mallet' in buses or getattr(self, 'dly', None) is not None:   # ping-pong delay on the marimba
            mL, mR = buses.get('mallet', (np.zeros(frames), np.zeros(frames)))
            D = int(SR * DELAY_S)
            if getattr(self, 'dly', None) is None or self.dly.shape[1] != D:
                self.dly = np.zeros((2, D)); self.dly_w = 0
            idx = (self.dly_w + np.arange(frames)) % D
            dL = self.dly[0, idx].copy(); dR = self.dly[1, idx].copy()
            self.dly[0, idx] = 0.5 * (mL + mR) + DELAY_FB * dR       # input on the left, the echo crosses over
            self.dly[1, idx] = DELAY_FB * dL
            self.dly_w = (self.dly_w + frames) % D
            buses['mallet'] = (mL + DELAY_MIX * dL, mR + DELAY_MIX * dR)
        for b, (bL, bR) in buses.items():
            rms = float(np.sqrt(0.5 * (np.mean(bL * bL) + np.mean(bR * bR))))
            st = self.agc.setdefault(b, dict(rms=0.0, g=1.0))
            if rms > 1e-4:                                  # only while the layer is sounding
                st['rms'] += (rms - st['rms']) * (1 - math.exp(-dt / 0.8))
                target = self.mix_target.get(b, 0.08)
                g = float(np.clip(target / max(st['rms'], 1e-5), 0.35, 2.5))
                tau = 0.15 if g < st['g'] else 1.5         # duck fast, recover slowly
                g_new = st['g'] + (g - st['g']) * (1 - math.exp(-dt / tau))
            else:
                g_new = st['g']
            ramp = np.linspace(st['g'], g_new, frames); st['g'] = g_new
            k = ramp * float(self.levels.get(b, 1.0))
            L += bL * k; R += bR * k
        # master: gentle compression (soft knee around -14 dBFS RMS, 3:1), then the soft clip below
        mrms = float(np.sqrt(0.5 * (np.mean(L * L) + np.mean(R * R)))) * self.gain * 1.6
        self.m_rms += (mrms - self.m_rms) * (1 - math.exp(-dt / 0.3))
        th = 0.2
        mg = 1.0 if self.m_rms <= th else (th * (self.m_rms / th) ** (1 / 3.0)) / self.m_rms
        self.m_g += (mg - self.m_g) * (1 - math.exp(-dt / (0.05 if mg < self.m_g else 0.6)))
        L *= self.m_g; R *= self.m_g
        with self.lock:
            live = [v for v in self.voices if v.get('alive', True)]
            other = [v for v in live if not (self._held(v) and not v.get('stop'))]   # a SOUNDING held voice never counts
            for v in other[:max(0, len(other) - self.cap)]:
                v['kill'] = True
            held = [v for v in live if self._held(v)]
            for v in [v for v in held if v.get('stop')][:max(0, len(held) - 12)]:     # never more than 12 held voices
                v['kill'] = True
            self.voices = live
        dry = (L + R) * 0.5
        wet = np.zeros(frames)
        if frames <= min(self.comb_d):
            for i, (d, g) in enumerate(zip(self.comb_d, self.comb_g)):
                buf = self.comb_buf[i]
                past = buf[len(buf) - d:len(buf) - d + frames]
                y = dry + g * past
                self.comb_buf[i] = np.concatenate([buf[frames:], y])
                wet += y
            wet *= 0.25 / 4 * self.reverb
        mt = 0.0 if self.master_mute else 1.0
        ramp = np.linspace(self._master, mt, frames) if self._master != mt else mt
        self._master = mt
        outdata[:, 0] = np.tanh((L * 0.55 + wet) * self.gain * 1.6) * ramp
        outdata[:, 1] = np.tanh((R * 0.55 + wet) * self.gain * 1.6) * ramp


CLAR_H = np.array([1.0, 0.04, 0.55, 0.03, 0.32, 0.02, 0.16, 0.015, 0.07])   # odd harmonics: the clarinet's hollow tone


def clarinet_voice(v, n):
    """A soft clarinet with a portamento into its note: the pitch starts v['glide'] semitones off
    and slides in with time constant v['port'] s (a gesture's speed: fast = a short, wide swoop).
    Odd-harmonic tone, a little breath, a gentle attack, delayed vibrato; holds for dur, releases."""
    t = (v['age'] + np.arange(n)) / SR
    f, dur = v['f'], v['dur']
    if v.get('cont'):
        return clarinet_cont(v, n, t)
    port = max(v.get('port', 0.15), 1e-3)
    semis = v.get('glide', 0.0) * np.exp(-t / port)
    vib = np.clip((t - 0.35) / 0.4, 0.0, 1.0) * 0.12 * np.sin(2 * np.pi * 4.8 * t)   # +-0.12 semitone
    fi = f * 2.0 ** ((semis + vib) / 12.0)
    ph = v.get('phs', v['ph0']) + 2 * np.pi * np.cumsum(fi) / SR
    v['phs'] = float(ph[-1])
    tone = np.zeros(n)
    for k, a_ in enumerate(CLAR_H, start=1):
        if f * k < SR / 2.3:
            tone += a_ * np.sin(k * ph)
    tone *= 1.0 / (1.0 + 0.6 * max(0.0, (f - 300.0) / 300.0))        # duller higher up, like the real thing
    k_ = 48
    nz = np.convolve(np.random.randn(n + k_ - 1), np.ones(k_) / np.sqrt(k_), 'valid')
    tone *= 1.0 + 0.04 * nz                                           # breath on the tone itself
    env = np.minimum(t / 0.07, 1.0) * (0.92 + 0.08 * np.exp(-t / 0.3))
    env *= np.where(t < dur, 1.0, np.exp(-np.maximum(t - dur, 0) / 0.18))
    out = tone * env * v['amp'] * 0.32
    v['age'] += n
    v['alive'] = v['age'] / SR < dur + 1.0
    return out


def clarinet_cont(v, n, t):
    """A held clarinet steered live (a sustained contact): v['fc'] target Hz, reached with portamento
    v['port'] s (v['fcur'] is where it is; set it lower to make the note scoop back up); v['lvl']
    target level (rises in ~0.12 s, falls in ~0.5 s), v['bright'] 0..1 (upper harmonics), v['vibd']
    vibrato depth (semitones), v['breath'] breath noise; v['stop'] releases it."""
    lvl = 0.0 if v.get('stop') else v.get('lvl', 0.0)
    fcur = v.get('fcur', v['f']); fc = v.get('fc', v['f'])
    a = 1.0 - math.exp(-1.0 / (max(v.get('port', 0.2), 1e-3) * SR))
    k = np.arange(1, n + 1)
    fi = fc + (fcur - fc) * (1.0 - a) ** k                          # exponential glide, sample by sample
    v['fcur'] = float(fi[-1])
    vib = v.get('vibd', 0.08) * np.sin(2 * np.pi * 4.8 * t + 0.7 * v['ph0'])
    fi = fi * 2.0 ** (vib / 12.0)
    ph = v.get('phs', v['ph0']) + 2 * np.pi * np.cumsum(fi) / SR
    v['phs'] = float(ph[-1])
    br = float(np.clip(v.get('bright', 0.3), 0.0, 1.0))
    tone = np.zeros(n)
    for kk, a_ in enumerate(CLAR_H, start=1):
        if fc * kk < SR / 2.3:
            tone += a_ * (1.0 if kk == 1 else (0.45 + 1.1 * br)) * np.sin(kk * ph)
    tone *= 1.0 / (1.0 + 0.6 * max(0.0, (fc - 300.0) / 300.0))
    k_ = 48
    nz = np.convolve(np.random.randn(n + k_ - 1), np.ones(k_) / np.sqrt(k_), 'valid')
    tone *= 1.0 + v.get('breath', 0.04) * nz
    acur = v.get('acur', 0.0)
    tau = v.get('atk', 0.12) if lvl > acur else (v.get('rel', 0.22) if v.get('stop') else 0.5)
    b = 1.0 - math.exp(-1.0 / (tau * SR))
    env = lvl + (acur - lvl) * (1.0 - b) ** k
    v['acur'] = float(env[-1])
    v['alive'] = not (v.get('stop') and v['acur'] < 1e-3)
    v['age'] += n
    return tone * env * 0.32


PAD_TIMBRE = [0.5]        # 0 round .. 1 bright and wide: the dancer's gaze (facing the fixtures = bright), live


def pad_voice(v, n):
    """A soft floating pad: two detuned voices of a mellow tone. Its colour follows PAD_TIMBRE live
    (upper harmonics and detune spread). One-shot: attack v['atk'] (s, default 0.45), holds for dur,
    releases ~1.2 s. Held (v['cont']): level follows v['lvl'] (rise v['atk'], fall v['rel']); v['stop']."""
    t = (v['age'] + np.arange(n)) / SR
    f, dur = v['f'], v['dur']
    ph0 = v['ph0']
    b = float(np.clip(PAD_TIMBRE[0], 0.0, 1.0))
    cents = 2.0 + 7.0 * b
    h2, h3, h4 = 0.12 + 0.3 * b, 0.03 + 0.17 * b, 0.07 * b
    out = np.zeros(n)
    for det in (2 ** (-cents / 1200.0), 2 ** (cents / 1200.0)):
        ph = 2 * np.pi * f * det * t + ph0 * det
        out += 0.5 * (np.sin(ph) + h2 * np.sin(2 * ph + 0.4) + h3 * np.sin(3 * ph + 1.1) + h4 * np.sin(4 * ph + 2.0))
    shimmer = 1.0 + 0.05 * np.sin(2 * np.pi * 0.3 * t + ph0)
    if v.get('cont'):
        lvl = 0.0 if v.get('stop') else v.get('lvl', 0.0)
        acur = v.get('acur', 0.0); kk = np.arange(1, n + 1)
        tau = v.get('atk', 0.25) if lvl > acur else v.get('rel', 1.0)
        env = lvl + (acur - lvl) * (1.0 - (1.0 - math.exp(-1.0 / (tau * SR)))) ** kk
        v['acur'] = float(env[-1])
        v['age'] += n
        v['alive'] = not (v.get('stop') and v['acur'] < 1e-3)
        return out * env * shimmer * 0.38
    env = 1.0 - np.exp(-t / v.get('atk', 0.45))
    env *= np.where(t < dur, 1.0, np.exp(-np.maximum(t - dur, 0) / 1.2))
    out *= env * shimmer * v['amp'] * 0.38
    v['age'] += n
    v['alive'] = v['age'] / SR < dur + 5.0
    return out


def timp_roll_voice(v, n):
    """A soft timpani roll: the drum head's partials (1 : 1.5 : 1.98 : 2.44) under a swelling roll,
    with the sticks' tremor on it; swells over ~0.35 s, holds for dur, dies away."""
    t = (v['age'] + np.arange(n)) / SR
    f, dur = v['f'], v['dur']
    if v.get('cont'):                                               # held: level follows v['lvl'], stop releases
        lvl = 0.0 if v.get('stop') else v.get('lvl', 0.0)
        acur = v.get('acur', 0.0); kk = np.arange(1, n + 1)
        b = 1.0 - math.exp(-1.0 / ((0.35 if lvl > acur else (0.3 if v.get('stop') else 0.8)) * SR))
        envc = lvl + (acur - lvl) * (1.0 - b) ** kk
        v['acur'] = float(envc[-1])
    out = np.zeros(n)
    for r, a_ in ((1.0, 1.0), (1.5, 0.45), (1.98, 0.3), (2.44, 0.15)):
        out += a_ * np.sin(2 * np.pi * f * r * t + v['ph0'] * r)
    roll = 0.72 + 0.28 * np.abs(np.sin(np.pi * 13.0 * t + 0.7 * np.sin(2 * np.pi * 1.3 * t)))
    k_ = 96
    nz = np.convolve(np.random.randn(n + k_ - 1), np.ones(k_) / np.sqrt(k_), 'valid')
    if v.get('cont'):
        out = (out * roll + 0.08 * nz) * envc * 0.5
        v['age'] += n
        v['alive'] = not (v.get('stop') and v['acur'] < 1e-3)
        return out
    env = np.minimum(t / 0.35, 1.0) ** 1.5
    env *= np.where(t < dur, 1.0, np.exp(-np.maximum(t - dur, 0) / 0.5))
    out = (out * roll + 0.08 * nz) * env * v['amp'] * 0.5
    v['age'] += n
    v['alive'] = v['age'] / SR < dur + 2.5
    return out


_KS_POOL = [None]


def ks_pool():
    """Two worker processes for plucked strings (see ks.py). FORKED, and created at the very start of
    main() (ks_pool_start) while the process has no other threads yet: 'spawn' would re-run the
    launcher (sdwrap.py runs this script at import, unguarded) and start a second engine per worker."""
    if _KS_POOL[0] is None:
        import concurrent.futures, multiprocessing
        _KS_POOL[0] = concurrent.futures.ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('fork'))
    return _KS_POOL[0]


def ks_pool_start():
    try:
        futs = [ks_pool().submit(ks.render, 110.0, 0.5, 0.1, 48000) for _ in range(2)]   # fork both workers now
        for f_ in futs:
            f_.result(timeout=10)
        print('fixture_music: plucked strings render in 2 worker processes', flush=True)
    except Exception as e:
        _KS_POOL[0] = None
        print('fixture_music: no string workers (%r): strings render in-process' % e, flush=True)


def string_voice(v, n):
    """Plucked bass string (Karplus-Strong in a worker process, ks.render): v['f'] Hz, v['amp'],
    v['dur'] s of ring. Until the waveform arrives (~20 ms) the voice waits, silent, at its start."""
    if 'buf' not in v:
        fut = v.get('fut')
        if fut is None:                               # (note() normally submits it already)
            v['buf'] = ks.render(v['f'], v['amp'], v['dur'], gp.SR)
        elif not fut.done():
            return np.zeros(n)
        else:
            try:
                v['buf'] = fut.result()
            except Exception:                         # a dead worker: do it here, as before
                v['buf'] = ks.render(v['f'], v['amp'], v['dur'], gp.SR)
    a0 = v['age']
    out = v['buf'][a0:a0 + n]
    if len(out) < n:
        out = np.concatenate([out, np.zeros(n - len(out))])
    v['age'] += n
    v['alive'] = v['age'] < len(v['buf'])
    return out


class Harmony:
    def __init__(self):
        self.bright = 0.35
        self.step = 0
        self.t_change = 0.0

    def mode(self):
        i = int(round(np.clip(self.bright, 0, 1) * (len(MODES) - 1)))
        return MODES[i]

    def chord(self, cfg):
        """(chord tones, colour tones) as pitch classes relative to the root."""
        name, sc = self.mode()
        prog = cfg['progression']
        deg = prog[self.step % len(prog)] % 7
        tones = [sc[(deg + 2 * i) % 7] for i in range(4)]            # 1 3 5 7 of the chord
        colour = [sc[(deg + 2 * i) % 7] for i in (4, 5, 6)]           # 9 11 13
        colour += [sc[(deg + 1) % 7], sc[(deg + 3) % 7]]              # passing tones
        if self.bright < 0.3:                                          # darkness: tension
            colour += [(tones[0] + 1) % 12, (tones[0] + 6) % 12]
        return tones, colour, sc

    def advance(self, now, min_gap=2.0):
        if now - self.t_change > min_gap:
            self.step += 1
            self.t_change = now
            return True
        return False


def pitches(pcs, root, lo, hi):
    return [m for m in range(lo, hi + 1) if (m - root) % 12 in pcs]


class Gesture:
    """One hand engaging one fixture: smoothed strike point and its motion."""

    def __init__(self, now, u, v):
        self.t0 = now; self.t = now
        self.u = u; self.v = v
        self.vel = np.zeros(2); self.speed = 0.0; self.prev_speed = 0.0
        self.heading = None; self.curv = 0.0
        self.next_grid = 0.0
        self.last_note = None
        self.mode = 'point'
        self.entry_speed = 0.0
        self.peak = 0.0

    def update(self, now, u, v, mode):
        dt = max(now - self.t, 1e-3)
        self.t = now
        al = 1 - math.exp(-dt * 14.0)
        nu, nv = self.u + (u - self.u) * al, self.v + (v - self.v) * al
        vel = np.array([nu - self.u, nv - self.v]) / dt
        self.u, self.v = nu, nv
        self.vel = self.vel + (vel - self.vel) * (1 - math.exp(-dt * 10.0))
        self.prev_speed = self.speed
        self.speed = float(np.linalg.norm(self.vel))
        self.mode = mode
        h = math.atan2(self.vel[1], self.vel[0]) if self.speed > 0.4 else None
        turn = 0.0
        if h is not None and self.heading is not None:
            turn = abs((h - self.heading + math.pi) % (2 * math.pi) - math.pi) / dt
        self.curv += (min(turn, 30.0) - self.curv) * (1 - math.exp(-dt * 6.0))
        reversal = h is not None and self.heading is not None and abs((h - self.heading + math.pi) % (2 * math.pi) - math.pi) > 2.2
        if h is not None:
            self.heading = h
        self.peak = max(self.peak * math.exp(-dt * 3.0), self.speed)
        inflect = reversal or (self.prev_speed > 2.0 and self.speed < self.prev_speed * 0.6 and self.prev_speed >= self.peak * 0.9)
        return inflect


def load_cfg(path, cur):
    try:
        d = json.load(open(path))
        out = dict(cur); out.update({k: v for k, v in d.items() if k in DEFAULTS}); return out
    except Exception:
        return cur


def main():
    ks_pool_start()                         # before any thread exists (forked workers)
    sys.setswitchinterval(0.001)            # hand the GIL to the audio callback sooner (default 5 ms)
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default=None)
    ap.add_argument('--port', type=int, default=9104)
    ap.add_argument('--settings', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixture_music.json'))
    args = ap.parse_args()
    if not os.path.exists(args.settings):
        json.dump(DEFAULTS, open(args.settings, 'w'), indent=1)
    cfg = load_cfg(args.settings, dict(DEFAULTS))
    global SR
    try:
        SR = int(sd.query_devices(args.device, 'output')['default_samplerate'])
    except Exception:                       # speaker off at startup: wait for it at 48 kHz (the PartyBox's rate)
        SR = 48000
        print('fixture_music: %r not found yet; will connect when it appears' % args.device, flush=True)
    gp.SR = SR
    piano = StereoPiano(cfg['gain'])
    out = dict(stream=None, t_try=0.0)

    def open_stream():
        """(Re)open the output on args.device by name, rescanning the devices first (a speaker
        that restarted comes back as a new ALSA device)."""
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
                             callback=piano.callback, latency=AUDIO_LATENCY, device=args.device)
        st.start()
        out['stream'] = st
        piano.t_cb = time.time()
        print('fixture_music: playing on %s' % sd.query_devices(st.device)['name'], flush=True)

    def watch_stream(now):
        """Reopen the output if the callback stopped (the speaker went away) or the stream died."""
        st = out['stream']
        dead = st is None or not st.active or now - getattr(piano, 't_cb', now) > 2.0
        if not dead or now - out['t_try'] < 3.0:
            return
        out['t_try'] = now
        print('fixture_music: audio output lost; reconnecting to %r' % args.device, flush=True)
        try:
            open_stream()
        except Exception as e:
            print('fixture_music: %s not available yet (%s); retrying' % (args.device, str(e).split(chr(10))[0][:120]), flush=True)
            out['stream'] = None

    try:
        open_stream()
    except Exception as e:
        print('fixture_music: %s not available yet (%s); retrying' % (args.device, str(e).split(chr(10))[0][:120]), flush=True)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(('127.0.0.1', args.port)); sock.settimeout(0.02)
    harm = Harmony()
    state = dict(cfg=cfg, hold_until=0.0, dirty=False, fixtures=[])
    engine = dnb.DnB(piano, lambda: state['cfg'], lambda: (state['cfg']['root'], harm.mode()[1]))

    def cc_value(name, val):
        c = state['cfg']
        if name in CC_RANGES:
            lo, hi = CC_RANGES[name]; return lo + (hi - lo) * val / 127.0
        if name == 'mode':
            return 'dnb' if val >= 64 else 'melodic'
        if name in ('dnb_drums', 'dnb_bass'):
            fx = state['fixtures'] or [c.get(name)]
            return fx[min(int(val / 128.0 * len(fx)), len(fx) - 1)]
        return None

    def cc_ring(name):
        c = state['cfg']; v = c.get(name)
        if name in CC_RANGES:
            lo, hi = CC_RANGES[name]; return int(round((float(v) - lo) / (hi - lo) * 127))
        if name == 'mode':
            return 127 if v == 'dnb' else 0
        if name in ('dnb_drums', 'dnb_bass'):
            fx = state['fixtures'] or [v]
            i = fx.index(v) if v in fx else 0
            return int((i + 0.5) / len(fx) * 127)
        return 0

    def on_cc(cc, val, push):
        c = state['cfg']
        if cc == '__connected__':
            for k, name in c['cc_map'].items():
                twister.send_cc(int(k), cc_ring(name))
            return
        name = c['cc_map'].get(str(cc))
        if name is None:
            return
        if push:
            if val < 64:
                return                                      # release
            if name == 'mode':
                val = 0 if c['mode'] == 'dnb' else 127
            elif name in ('dnb_drums', 'dnb_bass'):         # push: next fixture
                fx = state['fixtures'] or [c.get(name)]
                i = (fx.index(c.get(name)) + 1) % len(fx) if c.get(name) in fx else 0
                val = int((i + 0.5) / len(fx) * 127)
            else:
                return
        nv = cc_value(name, val)
        if nv is None:
            return
        c = dict(c); c[name] = nv
        state['cfg'] = c; state['dirty'] = True; state['hold_until'] = time.time() + 2.0
        twister.send_cc(cc, cc_ring(name))
        print('fixture_music: %s = %s' % (name, nv if isinstance(nv, str) else round(nv, 3)), flush=True)

    twister = dnb.Midi(on_cc)
    gest = {}                     # (person, hand, fixture) -> Gesture
    recent = []                   # note times (rate limit)
    t_cfg = 0.0
    held = {}                     # tracked lamp -> held-voice state
    base_levels = {}
    t_touch = [-1e9]
    touch_n = [None]
    drones = {}                   # (body|gap, fixture or pair) -> drone state
    plucks = {}                   # plane -> crossings counted so far
    fixture_last = {}             # fixture -> last time it sounded
    t_log = 0.0

    def play(now, midi, vel, inst, dur=0.5, pan=0.0, force=False, bus='melody'):
        nonlocal recent
        recent = [t for t in recent if now - t < 1.0]
        if not force and len(recent) >= cfg['max_rate']:
            return False
        recent.append(now)
        piano.note(int(midi), float(np.clip(vel, 0.03, 1.0)), inst, dur, pan=pan, bus=bus)
        return True

    # ---- the contact pad. Voicings per body-part pair (pitch classes above `mid`; t = triad tones):
    VOICING = {'hand-hand': lambda r, t3, f5: (r, t3, f5),               # close triad
               'hand-head': lambda r, t3, f5: (r, f5, t3 + 12),          # open, third on top
               'head-head': lambda r, t3, f5: (t3, f5, r + 12),          # first inversion, airy
               'hand-foot': lambda r, t3, f5: (f5 - 12, r, t3),          # second inversion, lower
               'head-foot': lambda r, t3, f5: (r - 12, f5, t3 + 12),     # wide: low root to high third
               'foot-foot': lambda r, t3, f5: (r - 12, f5 - 12, r)}      # low and open
    PAD = dict(voices=[], ext=None, timp=None, keys=set(), swell=0.0, t_last=0.0, lead=None)

    def pad_update(now, C, mid, r, t3, f5, t7, low):
        """C: the held contacts (oldest first). Start / steer / release the one held chord."""
        dt_ = max(0.0, min(now - PAD['t_last'], 0.2)) if PAD['t_last'] else 0.0
        PAD['t_last'] = now
        PAD['swell'] *= math.exp(-dt_ / (1.5 if state['cfg'].get('feel', 'float') == 'float' else 0.6))
        keys = {(c['pair'], tuple(c.get('people', ()))) for c in C}
        # contacts flicker (three people's hands and feet together): a gap under 0.6 s doesn't end the
        # chord, and a contact back within 1 s isn't new (each restart / scoop used to start voices:
        # they piled up and the audio callback overran: rec 2026-12-05 01:48)
        if not C and PAD['voices'] and now - PAD.get('t_any', now) < 0.6:
            return
        if C:
            PAD['t_any'] = now
        if not C:
            if PAD['voices']:
                for v_ in PAD['voices'] + [PAD['ext'], PAD['timp']]:
                    if v_ is not None:
                        v_['stop'] = True
                PAD.update(voices=[], ext=None, timp=None, keys=set(), lead=None, target=None, n_on=0)
            return
        seen = PAD.setdefault('seen', {})
        new = [c for c in C if now - seen.get((c['pair'], tuple(c.get('people', ()))), -1e9) > 1.0]
        for k_ in keys:
            seen[k_] = now
        for k_ in [k_ for k_, t_ in seen.items() if now - t_ > 5.0]:
            del seen[k_]
        PAD['keys'] = keys
        latest = C[-1]                                     # the newest contact sets the voicing
        pcs = VOICING.get(latest['pair'], VOICING['hand-hand'])(r, t3, f5)
        n_c = len(C)
        pairs = ' '.join(c['pair'] for c in C)
        head = 'head' in pairs; foot = 'foot' in pairs
        hz = lambda m: 440.0 * 2 ** ((m - 69) / 12.0)
        fl = state['cfg'].get('feel', 'float') == 'float'
        target = tuple(int(mid + pc) for pc in pcs)
        if fl and PAD['voices'] and PAD.get('target') != target:   # floating: crossfade to the new voicing
            for v_ in PAD['voices']:
                v_['stop'] = True
            PAD['voices'] = []
        if fl and not PAD['voices']:                       # floating: swell in at pitch, no swoop
            for pc, pn in zip(pcs, (-0.4, 0.0, 0.4)):
                f_ = hz(mid + pc)
                v_ = piano.note(int(mid + pc), 0.4, 'pad', 1e6, bus='touch', pan=pn, cont=True,
                                fcur=f_, fc=f_, lvl=0.0, atk=0.25, rel=1.0)
                if v_ is not None:
                    PAD['voices'].append(v_)
            if PAD['ext'] is None:
                PAD['ext'] = piano.note(int(mid + t7), 0.4, 'pad', 1e6, bus='touch', pan=0.2, cont=True,
                                        lvl=0.0, atk=0.4, rel=1.0)
            PAD['target'] = target
            if PAD.get('n_on', 0) == 0:
                print('fixture_music: contact pad on (%s)' % pairs, flush=True)
            PAD['n_on'] = PAD.get('n_on', 0) + 1
        elif fl and new:                                   # another contact: a gentle swell only
            PAD['swell'] = max(PAD['swell'], 0.3)
            print('fixture_music: contact pad + %s (%d held)' % (', '.join(c['pair'] for c in new), n_c), flush=True)
        if fl:
            pass
        elif not PAD['voices']:                              # first contact: the chord glides in
            spd = float(np.clip(latest.get('speed', 0.5), 0.0, 1.0))
            port = 0.32 - 0.22 * spd
            for pc, pn in zip(pcs, (-0.4, 0.0, 0.4)):
                f_ = hz(mid + pc)
                v_ = piano.note(int(mid + pc), 0.4, 'clarinet', 1e6, bus='touch', pan=pn, cont=True,
                                fcur=f_ * 2.0 ** (-(2.0 + 5.0 * spd) / 12.0), fc=f_, port=port, lvl=0.0)
                if v_ is not None:
                    PAD['voices'].append(v_)
            e_ = piano.note(int(mid + t7), 0.4, 'clarinet', 1e6, bus='touch', pan=0.2, cont=True,
                            fcur=hz(mid + t7), fc=hz(mid + t7), port=0.25, lvl=0.0)
            PAD['ext'] = e_
            PAD['swell'] = 0.6 + 0.4 * spd
            print('fixture_music: contact pad on (%s)' % pairs, flush=True)
        elif new:                                          # another contact while held: scoop + swell, no stab
            spd = float(np.clip(max(c.get('speed', 0.5) for c in new), 0.0, 1.0))
            for v_ in PAD['voices']:
                v_['fcur'] = v_.get('fcur', v_['f']) * 2.0 ** (-(1.0 + 2.5 * spd) / 12.0)
                v_['port'] = 0.25 - 0.15 * spd
            PAD['swell'] = max(PAD['swell'], 0.5 + 0.5 * spd)
            print('fixture_music: contact pad + %s (%d held)' % (', '.join(c['pair'] for c in new), n_c), flush=True)
        # steer: voicing (glides, also following the harmony), level, colour, extensions
        breathe = 0.92 + 0.08 * math.sin(now * 0.8)
        base = (0.38 + 0.06 * min(n_c - 1, 3)) * breathe * (1.0 + 0.45 * PAD['swell'])
        for v_, pc in zip(PAD['voices'], pcs):
            v_['fc'] = hz(mid + pc)
            v_['lvl'] = base
            v_['bright'] = min(1.0, 0.25 + 0.22 * (n_c - 1) + 0.35 * PAD['swell'])
            v_['vibd'] = (0.03 + 0.02 * min(n_c - 1, 3) + 0.03 * PAD['swell']) if fl else (0.06 + 0.05 * min(n_c - 1, 3) + 0.06 * PAD['swell'])
            v_['breath'] = 0.09 if head else 0.04
            if not fl:
                v_['port'] = max(v_.get('port', 0.2), 0.18) if not new else v_['port']
        e_ = PAD['ext']
        if e_ is not None:                                 # 2 contacts: the 7th; 3+: the 9th, higher
            e_['fc'] = hz(mid + (t7 if n_c == 2 else r + 14))
            e_['lvl'] = 0.0 if n_c < 2 else base * 0.7
            e_['bright'] = 0.5; e_['vibd'] = 0.1; e_['breath'] = 0.05
        if foot and PAD['timp'] is None:                   # feet involved: a held timpani roll underneath
            PAD['timp'] = piano.note(int(low + 12), 0.3, 'timp_roll', 1e6, bus='touch', cont=True, lvl=0.0)
        if PAD['timp'] is not None:
            PAD['timp']['lvl'] = (0.22 + 0.1 * PAD['swell']) if foot else 0.0

    def later(delay, *a, **k):
        threading.Timer(delay, lambda: play(time.time(), *a, **k)).start()

    t_watch = 0.0
    while True:
        now = time.time()
        if now - t_watch > 1.0:
            t_watch = now
            watch_stream(now)
        if state['dirty']:                       # MIDI changes go to the settings file
            state['dirty'] = False
            json.dump(state['cfg'], open(args.settings + '.tmp', 'w'), indent=1)
            os.replace(args.settings + '.tmp', args.settings)
        cfg = state['cfg']
        if now - t_cfg > 1.0:
            t_cfg = now
            if now > state['hold_until']:
                cfg = state['cfg'] = load_cfg(args.settings, cfg)
            base_levels.update({'drums': cfg['level_drums'], 'bass': cfg['level_bass'], 'melody': cfg['level_melody'],
                                'held': cfg['level_held'], 'strings': cfg['string_level'], 'drone': cfg['level_drone']})
        dk = 1.0 - (0.25 if state['cfg'].get('feel', 'float') == 'float' else 0.5) * math.exp(-(now - t_touch[0]) / 1.2)           # a touch: everything else makes room
        piano.levels = {k: v * dk for k, v in base_levels.items()}
        piano.levels['touch'] = 1.0
        if True:
            piano.gain = cfg['gain']; piano.reverb = cfg['reverb']; piano.max_tail = cfg['max_tail']
            piano.master_mute = bool(cfg['master_mute'])
        try:
            msg = json.loads(sock.recv(65536))
        except socket.timeout:
            msg = None
        except ValueError:
            continue
        beat = 60.0 / cfg['bpm']
        piano.bpm = float(cfg['bpm']); piano.dnb_bpm = float(cfg.get('dnb_bpm', 172.0))
        seen = set()
        gaze = []
        if msg:
            state['fixtures'] = msg.get('fixtures', state['fixtures'])
        dnb_mode = cfg['mode'] == 'dnb'
        dnb_roles = {cfg['dnb_drums']: 'drum', cfg['dnb_bass']: 'bass'} if dnb_mode else {}
        best = {'drum': None, 'bass': None}
        infl = {'drum': False, 'bass': False}
        if msg:
            for p in msg['people']:
                if p['gaze']:
                    gaze.append(max(p['gaze'].values()))
                for h in p['hands']:
                    for fx, e in h['fx'].items():
                        seen.add((p['id'], h['k'], fx, e['mode']))
        # brightness: setting, moved by gaze (facing a fixture = +1, away = -1)
        g = float(np.mean(gaze)) if gaze else 0.0
        PAD_TIMBRE[0] += (float(np.clip(0.5 + 0.5 * g, 0, 1)) - PAD_TIMBRE[0]) * 0.03     # ~1 s: facing the fixtures = brighter pads
        float_feel = cfg.get('feel', 'float') == 'float'
        target = float(np.clip(cfg['brightness'] + (0.0 if float_feel else cfg['gaze_weight'] * g), 0, 1))
        if float_feel and harm.advance(now, 32 * beat):                  # the chord drifts on every 8 bars
            pass
        harm.bright += (target - harm.bright) * 0.03
        tones, colour, sc = harm.chord(cfg)
        root = cfg['root']
        n_people = max(1, len((msg or {}).get('people') or []))
        soft = 1.0 / math.sqrt(n_people)            # floating: more people in the ring, each one quieter
        if msg:
            for p in msg['people']:
                for h in p['hands']:
                    for fx, e in h['fx'].items():
                        key = (p['id'], h['k'], fx)
                        inst = cfg['voices'].get(fx, 'pluck') if e['mode'] == 'point' else cfg['near_voice']
                        up = 0
                        if str(p['id']).startswith('stylus'):                          # counterpoint: its own voice, an octave up
                            inst = cfg['stylus_voice']; up = 12
                        if float_feel and inst != 'marimba':
                            inst = 'pad'
                        pan = float(np.clip(e['u'] * 0.7, -1, 1))
                        G = gest.get(key)
                        if G is None:                                   # ---- onset
                            G = gest[key] = Gesture(now, e['u'], e['v'])
                            G.mode = e['mode']
                            if dnb_roles.get(fx):
                                fixture_last[fx] = now
                                continue
                            rng = pitches(tones, root, root + 7 + up, root + 31 + up)
                            i = int(np.clip((e['v'] + 1) / 2, 0, 0.999) * len(rng))
                            closeness = 1.0 - min(e['dist_m'] / 0.35, 1.0) if e['mode'] == 'near' else 0.6
                            if float_feel:                      # floating: one soft long note, nothing else
                                play(now, rng[i], 0.3 * soft, inst, 3 * beat, pan, force=True)
                                G.last_note = rng[i]; G.next_grid = now + 2 * beat
                                fixture_last[fx] = now
                                continue
                            play(now, rng[i], 0.5, inst, 0.9, pan, force=True)
                            G.last_note = rng[i]
                            if now - fixture_last.get(fx, 0) > 4 * beat:
                                play(now, root - 12 + tones[0], 0.35, cfg['near_voice'], 2.5, 0.0, force=True)
                            fixture_last[fx] = now
                            continue
                        inflect = G.update(now, e['u'], e['v'], e['mode'])
                        fixture_last[fx] = now
                        role = dnb_roles.get(fx)
                        if role:                                        # drum & bass: the sequencer plays
                            cand = dict(u=G.u, v=G.v, speed=G.speed, curv=G.curv, mode=e['mode'])
                            if best[role] is None or G.speed > best[role]['speed']:
                                best[role] = cand
                            infl[role] = infl[role] or inflect
                            continue
                        if G.t - G.t0 < 0.25:
                            G.entry_speed = max(G.entry_speed, G.speed)
                        # pitch set: left = chord tones, right = colour tones
                        pcs = tones if G.u < 0.15 else colour + tones[:1]
                        lo, hi = (root - 5, root + 14) if e['mode'] == 'near' else (root + 7 + up, root + 31 + up)
                        rng = pitches(pcs, root, lo, hi)
                        idx = int(np.clip((G.v + 1.1) / 2.2, 0, 0.999) * len(rng))
                        midi = rng[idx]
                        sp = G.speed
                        if float_feel:                                  # ---- floating: slow, overlapping, soft
                            if now >= G.next_grid:
                                period = 2 * beat if sp < 0.8 else beat
                                if midi != G.last_note:                 # the same note: just let it ring on
                                    vel = (0.2 + min(sp / 12.0, 0.12)) * soft
                                    if e['mode'] == 'near':
                                        vel = (0.12 + 0.3 * (1.0 - min(e['dist_m'] / 0.35, 1.0))) * soft
                                    play(now, midi, vel, inst, period * 2.2, pan)
                                    G.last_note = midi
                                G.next_grid = now + period
                            continue
                        if inflect:                                     # ---- accent / leap / harmony
                            leap = 12 if G.vel[1] >= 0 else -12
                            play(now, midi + leap, 0.6, inst, 0.7, pan, force=True)
                            if random.random() < 0.5 and harm.advance(now, 2 * beat):
                                t2, _, _ = harm.chord(cfg)
                                for j, pc in enumerate(t2[:3]):
                                    later(0.03 * j, root - 12 + pc + (12 if j else 0), 0.28, cfg['near_voice'], 2.0, 0.0, force=True)
                            G.next_grid = now + beat / 4
                            continue
                        if e['mode'] == 'near':                         # slow swelling notes
                            closeness = 1.0 - min(e['dist_m'] / 0.35, 1.0)
                            period = beat * (2.0 if sp < 0.6 else 1.0)
                            if now >= G.next_grid:
                                play(now, midi, 0.15 + 0.5 * closeness, inst, 1.8, pan)
                                G.next_grid = now + period
                            continue
                        # pointing: density from swish speed
                        if sp < 0.35:
                            period = beat                                # still beam: a soft pulse
                            vel = 0.3
                        else:
                            period = beat / (2 if sp < 1.5 else 4)       # 8ths, then 16ths
                            vel = 0.42 + min(sp / 10.0, 0.15)
                        if now >= G.next_grid:
                            dur = 0.35 if period < beat / 2 else 0.8
                            if play(now, midi, vel, inst, dur, pan):
                                if G.curv > 6.0 and sp > 0.8:            # sharp turns: grace notes / trill
                                    nb = rng[min(idx + 1, len(rng) - 1)]
                                    later(period / 3, nb, vel * 0.6, inst, 0.2, pan)
                                    if G.curv > 12.0:
                                        later(2 * period / 3, midi, vel * 0.5, inst, 0.2, pan)
                                G.last_note = midi
                            G.next_grid = now + period
        # ---- contacts between people: ONE held clarinet chord while any contact lasts (pad_update);
        # new or extra contacts modulate it instead of stacking stabs. Spins: a one-shot chord, or a
        # bend of the held one.
        third = tones[1] if len(tones) > 1 else tones[0] + 4
        fifth = tones[min(2, len(tones) - 1)]
        seventh = tones[3] if len(tones) > 3 else tones[0] + 10
        mid = root
        while mid < 52:
            mid += 12
        while mid > 63:
            mid -= 12
        low = root - 24 + tones[0]
        while low > 40:
            low -= 12
        if msg is not None:
            PAD['t_msg'] = now
            pad_update(now, msg.get('contacts') or [], mid, tones[0], third, fifth, seventh, low)
        elif PAD['voices'] and now - PAD.get('t_msg', now) > 0.5:   # the tracker went quiet: release
            pad_update(now, [], mid, tones[0], third, fifth, seventh, low)
        if msg and msg.get('touch'):
            n_ = msg['touch'].get('n', 0)
            if touch_n[0] is not None and n_ > touch_n[0]:
                kind = msg['touch'].get('kind', 'hand')
                ex = msg['touch'].get('extra') or {}
                spd = float(np.clip(ex.get('speed', 0.5), 0.0, 1.0))         # 0 slow .. 1 fast (hand_demo)
                if kind == 'spin':
                    PAD['t_spin'] = time.time()
                    dr = float(ex.get('dir', 1))
                    if float_feel:                    # floating: a swell of what's held, or a soft pad chord
                        if PAD['voices']:
                            PAD['swell'] = max(PAD['swell'], 0.5)
                        else:
                            for pc, pn in zip((tones[0], third, fifth), (-0.5, 0.0, 0.5)):
                                piano.note(int(mid + pc), 0.28, 'pad', 3.0, bus='touch', pan=float(np.clip(dr * pn, -1, 1)), atk=0.25)
                    elif PAD['voices']:               # something is held: bend it the turn's way, it settles back
                        for v_ in PAD['voices']:
                            v_['fcur'] = v_.get('fcur', v_['f']) * 2.0 ** (-dr * (1.5 + 3.0 * spd) / 12.0)
                        PAD['swell'] = 1.0
                    else:                             # one held-then-released chord, sliding the turn's way
                        t_touch[0] = now
                        glide = 2.0 + 5.0 * spd; port = 0.32 - 0.22 * spd; vel = 0.32 + 0.22 * spd
                        for pc, pn in zip((tones[0], third, fifth), (-0.6, 0.0, 0.6)):
                            piano.note(int(mid + pc), vel, 'clarinet', 1.4 + 0.8 * (1 - spd), bus='touch',
                                       pan=float(np.clip(dr * pn, -1, 1)), glide=-dr * glide, port=port)
                else:
                    t_touch[0] = now                  # a new contact: the rest of the music makes room
                print('fixture_music: touch (%s)' % kind, flush=True)
            touch_n[0] = n_
        # ---- proximity, low register, shaped by motion. Near a fixture, the nearest dancer's
        # motion plays a low bass line under it: still = (almost) silent; moving = a pulse whose
        # rate, loudness and brightness follow body + limb speed; crouching drops an octave,
        # arms up moves to the fifth; a sudden move hits an accented low note. Two fixtures
        # near each other: the fifth, pulsed by the moving lamp's speed.
        if msg:
            src = {}
            for p in msg['people']:
                m = p.get('motion') or {}
                for fx, d in (p.get('prox') or {}).items():
                    x = float(np.clip((cfg['drone_far'] - d) / (cfg['drone_far'] - 0.25), 0, 1)) ** 2
                    if x > src.get(('body', fx), (0.0,))[0]:
                        e = float(np.clip(0.55 * m.get('limb', 0) / 1.5 + 0.45 * m.get('speed', 0) / 0.8, 0, 1))
                        src[('body', fx)] = (x, e, m)
            lamp_sp = max([L['speed'] for L in (msg.get('lamps') or {}).values()] + [0.0])
            for pair, d in (msg.get('gaps') or {}).items():
                x = float(np.clip((cfg['gap_far'] - d) / (cfg['gap_far'] - 0.05), 0, 1)) ** 2
                src[('gap', pair)] = (x, float(np.clip(lamp_sp / 0.8, 0, 1)), {})
            for k in list(drones):                       # sources that went away fade their level to 0
                if k not in src:
                    src[k] = (0.0, 0.0, {})
            for k, (x_raw, e_raw, m) in src.items():
                D = drones.setdefault(k, dict(next=0.0, step=0, hit=0.0, x=0.0, e=0.0, tier=-1, t=now, v=None, on=False))
                dtd = min(max(now - D['t'], 0.0), 0.3); D['t'] = now
                D['x'] += (x_raw - D['x']) * (1 - math.exp(-dtd / 0.6))     # proximity: ~0.6 s
                D['e'] += (e_raw - D['e']) * (1 - math.exp(-dtd / 1.0))     # motion energy: ~1 s
                x, e = D['x'], D['e']
                V = D['v']
                if V is not None and not V.get('alive', True):
                    V = D['v'] = None
                D['on'] = x > (0.04 if D['on'] else 0.08)                    # near: on/off with hysteresis
                if not D['on']:
                    if V is not None:
                        V['amp'] = 0.0; V['atau'] = 0.8; V['stop'] = True; D['v'] = None
                    continue
                base = root - 24 + (tones[0] if k[0] == 'body' else tones[min(2, len(tones) - 1)])
                while base > 40:
                    base -= 12
                fpan = 0.0 if k[0] == 'gap' else (-0.35 if k[1] == 'BigLamp' else 0.35)
                pan = float(np.clip(fpan + 0.3 * np.tanh(m.get('lat', 0.0) / 0.6), -1, 1))
                hz = lambda mi: 440.0 * 2 ** ((mi - 69) / 12.0)
                if V is None:                                                 # fade in one sustained voice
                    V = D['v'] = piano.note(int(base), 0.0, 'bass', 1e6, bus='drone', pan=pan, cont=True,
                                            port=0.3, atau=0.6, tone=0.15, cut=200.0, wob=1.5, wd=0.0)
                    D['next'] = now
                if V is None:
                    continue
                V['pan'] = pan
                # timbre follows motion slowly (no jumps)
                V['tone'] += (0.1 + 0.4 * e - V['tone']) * 0.1
                V['cut'] += (160.0 + 700.0 * e - V['cut']) * 0.1
                V['wd'] += (0.25 * e - V['wd']) * 0.1; V['wob'] = 1.0 + 2.5 * e
                if float_feel:                                                # floating: a held tone that breathes with motion
                    # the key's fundamental, whatever the chord; a fixture held: the scale's second.
                    # Changes crossfade (below), never glide.
                    midi = root - 24
                    while midi > 40:
                        midi -= 12
                    if any(l.get('held') for l in ((msg or {}).get('lamps') or {}).values()):
                        midi += sc[1]
                    if abs(V['f'] / hz(midi) - 1.0) > 0.01:                    # a new pitch: crossfade, no glide
                        V['amp'] = 0.0; V['atau'] = 1.2; V['stop'] = True
                        V = D['v'] = piano.note(int(midi), 0.0, 'bass', 1e6, bus='drone', pan=pan, cont=True,
                                                port=0.05, atau=1.2, tone=V.get('tone', 0.15), cut=V.get('cut', 200.0),
                                                wob=1.5, wd=0.0)
                        if V is None:
                            continue
                    V['amp'] = (0.08 + 0.32 * e) * (0.6 + 0.4 * x); V['atau'] = 1.2
                    continue
                if m.get('accel', 0) > 30 and e_raw > e + 0.15 and now - D['hit'] > 1.5:   # a sudden move: a swoop
                    D['hit'] = now
                    V['fcur'] = hz(base + 12); V['f'] = hz(base - 12 if base - 12 >= 23 else base); V['port'] = 0.25
                    D['next'] = now + beat
                    continue
                if now < D['next']:
                    continue
                # tempo tier with hysteresis (0 still, 1 half notes, 2 quarters, 3 eighths), one step at a time
                edges = [0.12, 0.32, 0.58]
                tier = D['tier'] if D['tier'] >= 0 else int(np.searchsorted(edges, e))
                if tier < 3 and e > edges[tier] + 0.06:
                    tier += 1
                elif tier > 0 and e < edges[tier - 1] - 0.06:
                    tier -= 1
                D['tier'] = tier
                if tier == 0:                                                 # still: a quiet held tone, close only
                    V['amp'] = 0.16 if x > 0.5 else 0.0; V['atau'] = 1.2
                    V['f'] = hz(base); V['port'] = 0.8
                    D['next'] = now + 2 * beat
                    continue
                period = {1: 2 * beat, 2: beat, 3: beat / 2}[tier]
                midi = base
                if m.get('crouch', 0) > 0.5 and base - 12 >= 23:
                    midi = base - 12
                if m.get('arms_up'):
                    midi = midi + (tones[min(2, len(tones) - 1)] - tones[0])
                if tier >= 2:                                                 # moving: glide along a line
                    walk = [0, tones[min(2, len(tones) - 1)] - tones[0], 12, tones[min(1, len(tones) - 1)] - tones[0]]
                    midi += walk[D['step'] % 4]; D['step'] += 1
                V['f'] = hz(midi)
                V['port'] = period * (0.45 if tier < 3 else 0.3)             # glide over part of the step
                V['amp'] = 0.42 + 0.08 * e; V['atau'] = 0.5
                D['next'] = now + period
        # ---- a picked-up tracked lamp: its motion plays the held voice (pointing at it is ignored)
        if msg:
            for name, L in (msg.get('lamps') or {}).items():
                H = held.setdefault(name, dict(on=False, next=0.0, last=None))
                if L['held'] and not H['on']:                           # picked up: a soft swell
                    H['on'] = True; H['next'] = now + 0.2
                    for j, pc in enumerate(tones[:3]):
                        later(0.04 * j, root + pc, 0.22, cfg['near_voice'], 1.6, 0.0, force=True, bus='held')
                elif not L['held'] and H['on']:                         # put down: a falling release
                    H['on'] = False
                    base = H['last'] if H['last'] is not None else root + 12
                    rng = pitches(tones, root, root, root + 31)
                    i = min(range(len(rng)), key=lambda j: abs(rng[j] - base))
                    for j in range(3):
                        later(0.18 * j, rng[max(i - j, 0)], 0.25 - 0.06 * j, cfg['held_voice'], 1.0, 0.0, force=True, bus='held')
                if not H['on']:
                    continue
                sp = L['speed']
                if sp < 0.12 or now < H['next']:
                    continue
                lo, hi = cfg['held_range']
                hgt = float(np.clip((L['pos'][2] - lo) / (hi - lo), 0, 0.999))
                pcs = tones if sp < 0.9 else tones + colour
                rng = pitches(pcs, root, root - 5, root + 26)
                midi = rng[int(hgt * len(rng))]
                period = beat if sp < 0.4 else (beat / 2 if sp < 0.9 else beat / 4)
                vel = 0.38 + 0.12 * min(sp / 1.5, 1.0)
                pan = float(np.clip(L['vel'][0] / max(sp, 1e-3), -1, 1)) * 0.6
                if play(now, midi, vel, cfg['held_voice'], period * 1.6, pan, bus='held'):
                    if L['ang'] > 200:                                  # fast turns: an ornament
                        nb = rng[min(rng.index(midi) + 1, len(rng) - 1)]
                        later(period / 3, nb, vel * 0.6, cfg['held_voice'], 0.15, pan, bus='held')
                    H['last'] = midi
                H['next'] = now + period
            # ---- plane crossings: pluck that plane's bass string (pitch from the current chord)
            for q in msg.get('planes') or []:
                n0 = plucks.get(q['name'])
                plucks[q['name']] = q['n']
                if n0 is None or q['n'] <= n0:
                    continue
                deg = int(q.get('degree', 0))
                midi = root - 24 + tones[deg % len(tones)] + 12 * (deg // len(tones))
                vel = 0.5 + 0.2 * min(q.get('speed', 0.5) / 1.2, 1.0)
                piano.note(int(midi), float(vel), 'bass_string', 2.2 + 1.5 * vel, bus='strings',
                           pan=-0.3 if q.get('dir', 1) < 0 else 0.3)
                print('fixture_music: pluck %s (midi %d, vel %.2f)' % (q['name'], midi, vel), flush=True)
                state['t_pluck'] = time.time()
        # ---- what's sounding, for the TV preview's sound map (/run/demo/music.json, 4 Hz)
        if now - state.get('t_pub', 0.0) > 0.25:
            state['t_pub'] = now
            try:
                held_now = [k for k, l in ((msg or {}).get('lamps') or {}).items() if l.get('held')]
                pub = dict(t=time.time(), mode=harm.mode()[0], bright=round(harm.bright, 2), root=int(root),
                           tones=[int(x) for x in tones], bpm=cfg['bpm'], style=cfg['mode'],
                           voices=dict(cfg['voices']), near_voice=cfg['near_voice'], held_voice=cfg['held_voice'],
                           stylus_voice=cfg['stylus_voice'],
                           levels={b: round(float(st_['rms'] * st_['g'] * piano.levels.get(b, 1.0)), 4) for b, st_ in piano.agc.items()},
                           point=sorted({str(k[2]) for k in seen if k[3] == 'point' and not str(k[0]).startswith('stylus')}),
                           stylus=sorted({str(k[2]) for k in seen if str(k[0]).startswith('stylus')}),
                           near=sorted({str(k[2]) for k in seen if k[3] == 'near'}),
                           drones=len([1 for D_ in drones.values() if D_.get('on')]),
                           held=held_now, contacts=sorted('-'.join(map(str, k[1])) + ' ' + k[0] for k in PAD['keys']),
                           t_spin=PAD.get('t_spin', 0.0), t_pluck=state.get('t_pluck', 0.0))
                with open('/run/demo/music.json.tmp', 'w') as f_:
                    json.dump(pub, f_)
                os.replace('/run/demo/music.json.tmp', '/run/demo/music.json')
            except Exception as e_:
                if not state.get('pub_err'):
                    state['pub_err'] = True
                    print('fixture_music: sound map state not written (%r)' % e_, flush=True)
        # ---- offsets
        flicked = False
        for key in list(gest):
            if now - gest[key].t < 0.3:          # debounce: a dropped frame is not a release
                continue
            G = gest.pop(key)
            if dnb_roles.get(key[2]):
                flicked = flicked or (dnb_roles[key[2]] == 'drum' and G.speed > 2.0)
                continue
            if float_feel:                       # floating: letting go plays nothing; the pad notes ring out
                continue
            inst = cfg['voices'].get(key[2], 'pluck') if G.mode == 'point' else cfg['near_voice']
            pan = float(np.clip(G.u * 0.7, -1, 1))
            rng = pitches(tones, root, root + 2, root + 31)
            base = G.last_note if G.last_note is not None else rng[len(rng) // 2]
            i = min(range(len(rng)), key=lambda j: abs(rng[j] - base))
            if G.speed > 2.0:                                           # flicked off: a run
                step = 1 if G.vel[1] >= 0 else -1
                for j in range(5):
                    jj = int(np.clip(i + step * j, 0, len(rng) - 1))
                    later(0.045 * j, rng[jj], 0.5 - 0.07 * j, inst, 0.3, pan, force=True)
            else:                                                        # let go: falling release
                for j in range(3):
                    jj = max(i - j, 0)
                    later(0.16 * j, rng[jj], 0.32 - 0.08 * j, inst, 1.2, pan, force=True)
        if dnb_mode and msg is not None:
            live = {r: any(dnb_roles.get(k[2]) == r for k in gest) for r in ('drum', 'bass')}
            engine.engage(best['drum'] if live['drum'] else None, best['bass'] if live['bass'] else None,
                          infl['drum'], infl['bass'], flicked_off=flicked)
        elif not dnb_mode:
            engine.engage(None, None)
        if now - t_log > 5.0:
            t_log = now
            print('fixture_music: %s, brightness %.2f, chord step %d, %d engaged' % (harm.mode()[0], harm.bright, harm.step, len(gest)), flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
