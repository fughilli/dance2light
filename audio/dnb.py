"""Drum & bass mode for fixture_music.py: one fixture plays the drumline, another the
bassline, driven by how hands engage them (the same features as the melodic mode).

Drums (the fixture in `dnb_drums`):
  - engaging it starts the beat on the next beat; letting go stops it at the end of the bar
    (a fast flick off ends it at once with a crash)
  - up/down on the fixture: the pattern, sparse to busy: two-step, two-step + ghosts,
    break (Amen-ish), roller
  - left/right: the hats, closed and straight (left) to open and swung (right)
  - swish speed: fills; a fast swish rolls the snare through the bar's last beat
  - inflection (a reversal or a sudden stop): a crash plus a kick accent on the next step
  - near (a hand close to it rather than pointing): half time
Bass (the fixture in `dnb_bass`):
  - engaging it plays; up/down picks the note from the current mode (root, 3rd, 4th, 5th, 7th
    over two octaves); left/right the timbre, a clean sub (left) to a detuned Reese (right)
  - swish speed: the rhythm, held notes (still), 8ths, then 16ths, and the wobble rate
  - curvature: filter wobble depth; inflection: an octave drop / slide
The tempo, swing, levels, filter and which fixture does what come from fixture_music.json
and the MIDI controller (a Midi Fighter Twister, raw ALSA MIDI, see Midi below).
"""
import glob, json, math, os, random, threading, time
import numpy as np
from scipy.signal import lfilter

PATTERNS = [   # (kick steps, snare steps, ghost snare steps) over 16 steps
    ((0, 10), (4, 12), ()),                                  # two-step
    ((0, 10), (4, 12), (7, 9, 15)),                          # two-step + ghosts
    ((0, 2, 10, 11), (4, 12), (7, 9, 14, 15)),               # break
    ((0, 6, 10), (4, 12), (3, 7, 9, 11, 14, 15)),            # roller
]


# ------------------------------------------------------------------ voices
def drum_voice(piano, v, n, SR):
    """kick / snare / hat / ohat / crash; v['amp'] is the velocity."""
    t = (v['age'] + np.arange(n)) / SR
    inst = v['inst']
    if inst == 'kick':
        f = 48 + 110 * np.exp(-t / 0.035)
        ph = 2 * np.pi * np.cumsum(f) / SR + v.get('kph', 0.0)
        v['kph'] = float(ph[-1])
        out = np.sin(ph) * np.exp(-t / 0.28) * 1.3
        out += 0.25 * np.random.randn(n) * np.exp(-t / 0.004)
        life = 0.6
    elif inst == 'snare':
        nz = np.random.randn(n)
        nz = lfilter([1, -0.6], [1], nz)
        out = 0.55 * nz * np.exp(-t / 0.11) + 0.5 * np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.05)
        life = 0.4
    elif inst in ('hat', 'ohat'):
        nz = np.diff(np.random.randn(n + 1))                      # crude high-pass
        out = 0.35 * nz * np.exp(-t / (0.035 if inst == 'hat' else 0.22))
        life = 0.08 if inst == 'hat' else 0.5
    else:                                                      # crash
        nz = np.diff(np.random.randn(n + 1))
        out = 0.4 * nz * np.exp(-t / 1.1)
        life = 2.0
    out *= v['amp']
    v['age'] += n
    v['alive'] = v['age'] / SR < life
    return out


def bass_voice(piano, v, n, SR):
    """sub / reese: v['f'] Hz, v['dur'] s, v['tone'] 0 (sub) .. 1 (Reese), v['cut'] Hz
    filter cutoff, v['wob'] Hz wobble rate, v['wd'] wobble depth (0..1)."""
    t = (v['age'] + np.arange(n)) / SR
    f, tone = v['f'], v.get('tone', 0.5)
    glide = v.get('glide')                                       # (from Hz, time constant)
    if glide:
        f = f + (glide[0] - f) * np.exp(-t / glide[1])
    if v.get('cont'):                                            # continuous: live portamento + level
        tt = np.arange(1, n + 1) / SR
        fc = v.setdefault('fcur', v['f'])
        f = v['f'] + (fc - v['f']) * np.exp(-tt / max(v.get('port', 0.1), 1e-3))
        v['fcur'] = float(f[-1])
        ac = v.setdefault('acur', 0.0)
        amp = v['amp'] + (ac - v['amp']) * np.exp(-tt / max(v.get('atau', 0.2), 1e-3))
        v['acur'] = float(amp[-1])
    ph = 2 * np.pi * np.cumsum(np.broadcast_to(f, t.shape)) / SR + v.get('bph', 0.0)
    v['bph'] = float(ph[-1])
    sub = np.sin(ph)
    if tone > 0.02:
        saw = lambda p: 2.0 * ((p / (2 * np.pi)) % 1.0) - 1.0
        reese = 0.5 * (saw(ph * 1.006 + 1.3) + saw(ph * 0.994))
        lfo = 0.5 + 0.5 * np.sin(2 * np.pi * v.get('wob', 0.0) * (v['age'] / SR + np.arange(n) / SR))
        cut = v.get('cut', 400.0) * (1.0 - v.get('wd', 0.0) * 0.85 * lfo)
        a = np.exp(-2 * np.pi * np.clip(cut, 40, 8000) / SR)
        # one-pole low-pass with a per-block coefficient (mean), twice (12 dB/oct)
        aa = float(np.mean(a))
        y, v['z1'] = lfilter([1 - aa], [1, -aa], reese, zi=v.get('z1', np.zeros(1)))
        y, v['z2'] = lfilter([1 - aa], [1, -aa], y, zi=v.get('z2', np.zeros(1)))
        out = (1 - tone) * sub + tone * (0.55 * sub + 1.4 * np.tanh(2.0 * y))
    else:
        out = sub
    if v.get('cont'):
        out = out * amp * 0.8
        v['age'] += n
        v['alive'] = not (v.get('stop') and v['acur'] < 1e-3)
        return out
    dur = v['dur']
    att, rel = v.get('att', 0.006), v.get('rel', 0.04)            # drones: soft attack / release
    env = np.minimum(t / att, 1.0) * np.where(t < dur, 1.0, np.exp(-np.maximum(t - dur, 0) / rel))
    out = out * env * v['amp'] * 0.8
    v['age'] += n
    v['alive'] = v['age'] / SR < dur + max(0.25, 6 * v.get('rel', 0.04))
    return out


DRUMS = ('kick', 'snare', 'hat', 'ohat', 'crash')
BASSES = ('sub', 'reese', 'bass')


# ------------------------------------------------------------------ sequencer
class DnB:
    """16-step sequencer thread. The music loop calls engage() every frame with the current
    drum / bass engagement (or None), and the thread turns it into notes on the grid."""

    def __init__(self, piano, cfg_get, scale_get):
        self.piano = piano
        self.cfg = cfg_get
        self.scale = scale_get          # -> (root midi, scale pitch classes)
        self.lock = threading.Lock()
        self.drum = None                # dict(u, v, speed, curv, mode, inflect, t)
        self.bass = None
        self.drums_on = False
        self.drum_stop_at_bar = False
        self.crash_next = False
        self.accent_next = False
        self.bass_note = None
        self.bass_last_step = -1
        self.t0 = time.time()
        self.step_dur = 60.0 / 172 / 4
        self.cur_step = -1
        threading.Thread(target=self.run, daemon=True).start()

    def engage(self, drum, bass, inflect_drum=False, inflect_bass=False, flicked_off=False):
        with self.lock:
            if drum is not None:
                if not self.drums_on:
                    self.drums_on = True
                self.drum_stop_at_bar = False
                if inflect_drum:
                    self.crash_next = True; self.accent_next = True
            elif self.drums_on:
                if flicked_off:
                    self.drums_on = False
                    self.play('crash', 0.7)
                else:
                    self.drum_stop_at_bar = True
            self.drum = drum
            if inflect_bass and bass is not None:
                self.bass_note = None                # retrigger with a drop
                bass = dict(bass, drop=True)
            self.bass = bass

    def play(self, inst, vel, midi=60, dur=0.3, pan=0.0, bus='drums', **extra):
        self.piano.note(midi, vel, inst, dur, bus=bus, pan=pan, **extra)

    def run(self):
        while True:
            cfg = self.cfg()
            bpm = float(cfg.get('dnb_bpm', 172))
            self.step_dur = 60.0 / bpm / 4
            swing = float(cfg.get('dnb_swing', 0.0))
            now = time.time()
            s = int((now - self.t0) / self.step_dur)
            if s != self.cur_step:
                self.cur_step = s
                if cfg.get('mode') == 'dnb':
                    step = s % 16
                    # swing: delay the off 16ths
                    if step % 2 == 1 and swing > 0:
                        time.sleep(min(swing, 0.4) * self.step_dur)
                    try:
                        self.tick(step, cfg)
                    except Exception as e:
                        print('dnb tick error:', e, flush=True)
            time.sleep(0.001)

    def tick(self, step, cfg):
        with self.lock:
            d, b = self.drum, self.bass
            if step == 0 and self.drum_stop_at_bar:
                self.drums_on = False; self.drum_stop_at_bar = False
            drums_on = self.drums_on
            crash, accent = self.crash_next, self.accent_next
        lv = float(cfg.get('dnb_density_bias', 0.0))
        if drums_on:
            u = d['u'] if d else 0.0
            v = (d['v'] if d else 0.0) + lv
            idx = int(np.clip((v + 1.0) / 2.0, 0, 0.999) * len(PATTERNS))
            kick, snare, ghost = PATTERNS[idx]
            half = d is not None and d.get('mode') == 'near'
            if half:
                kick, snare, ghost = (0,), (8,), ()
            vel = float(cfg.get('dnb_drum_vel', 0.9))
            if crash and step % 4 == 0:
                self.play('crash', 0.6 * vel); self.play('kick', 1.0 * vel)
                with self.lock:
                    self.crash_next = False; self.accent_next = False
            elif step in kick:
                self.play('kick', (1.0 if step == 0 else 0.85) * vel)
            fill = d is not None and d.get('speed', 0) > 3.0 and step >= 12
            if step in snare:
                self.play('snare', 0.9 * vel, pan=0.1)
            elif fill:
                self.play('snare', (0.35 + 0.05 * (step - 12)) * vel, pan=0.1)
                self.piano_later(self.step_dur / 2, 'snare', 0.3 * vel)
            elif step in ghost:
                self.play('snare', 0.28 * vel, pan=0.1)
            hat_level = float(cfg.get('dnb_hats', 0.6)) * vel
            openness = np.clip((u + 1.0) / 2.0, 0, 1)
            if step % 2 == 0 or idx >= 2:
                inst = 'ohat' if (openness > 0.6 and step % 4 == 2) else 'hat'
                self.play(inst, hat_level * (0.9 if step % 4 == 2 else 0.55), pan=-0.3 + 0.6 * openness)
        # bass
        if b is not None:
            root, pcs = self.scale()
            sel = [pcs[i] for i in (0, 2, 3, 4, 6) if i < len(pcs)]
            notes = [root - 24 + pc for pc in sel] + [root - 12 + pc for pc in sel]
            n = notes[int(np.clip((b['v'] + 1.1) / 2.2, 0, 0.999) * len(notes))]
            sp = b.get('speed', 0.0)
            period = 16 if sp < 0.4 else (2 if sp < 1.8 else 1)     # steps
            tone = float(np.clip((b['u'] + 1.0) / 2.0, 0, 1))
            cut = float(cfg.get('dnb_cutoff', 420.0)) * (0.6 + 1.2 * tone)
            wob_div = 2 if sp < 1.5 else (1 if sp < 3.5 else 0.5)
            wob = 1.0 / (self.step_dur * 4 * wob_div)
            wd = float(np.clip(b.get('curv', 0.0) / 10.0, 0.0, 0.9))
            vel = float(cfg.get('dnb_bass_vel', 0.9))
            retrig = (self.bass_note is None or n != self.bass_note or step % period == 0)
            if retrig and (step % min(period, 4) == 0 or self.bass_note is None or n != self.bass_note):
                glide = None
                if b.get('drop') and self.bass_note is not None:
                    glide = (440.0 * 2 ** ((self.bass_note - 69) / 12.0), 0.06)
                    n -= 12
                dur = self.step_dur * (period if period > 1 else 0.8)
                self.play('reese' if tone > 0.02 else 'sub', vel, midi=n, dur=dur, pan=0.0, bus='bass',
                          tone=tone, cut=cut, wob=wob, wd=wd, glide=glide)
                self.bass_note = n
                with self.lock:
                    if self.bass is not None:
                        self.bass.pop('drop', None)
        else:
            self.bass_note = None

    def piano_later(self, delay, inst, vel):
        threading.Timer(delay, lambda: self.play(inst, vel, pan=0.1)).start()


# ------------------------------------------------------------------ MIDI controller
class Midi:
    """Raw ALSA MIDI (no libraries): reads CC messages from the first /dev/snd/midiC*D0
    whose card name matches `match` (Midi Fighter Twister by default) and writes CCs back
    so the knob rings show the current values. cc_map in fixture_music.json says which CC
    drives which setting; `on_cc(name, value 0..127, push)` applies it."""

    def __init__(self, on_cc, match='Twister'):
        self.on_cc = on_cc
        self.match = match
        self.fd = None
        self.dev = None
        threading.Thread(target=self.run, daemon=True).start()

    def find(self):
        for path in sorted(glob.glob('/dev/snd/midiC*D0')):
            card = path.split('midiC')[1].split('D')[0]
            try:
                name = open('/proc/asound/card%s/id' % card).read().strip()
            except OSError:
                name = ''
            if self.match.lower() in name.lower() or not self.match:
                return path
        return None

    def send_cc(self, cc, value, channel=0):
        if self.fd is not None:
            try:
                os.write(self.fd, bytes([0xB0 | channel, cc & 0x7F, int(np.clip(value, 0, 127))]))
            except OSError:
                pass

    def run(self):
        while True:
            path = self.find()
            if path is None:
                time.sleep(3.0); continue
            try:
                self.fd = os.open(path, os.O_RDWR)
                self.dev = path
                print('dnb: MIDI controller on %s' % path, flush=True)
                self.on_cc('__connected__', 0, False)
                status = 0; data = []
                while True:
                    b = os.read(self.fd, 64)
                    if not b:
                        raise OSError('closed')
                    for x in b:
                        if x & 0x80:
                            status = x; data = []
                            continue
                        data.append(x)
                        if (status & 0xF0) == 0xB0 and len(data) == 2:
                            try:
                                self.on_cc(data[0], data[1], (status & 0x0F) == 1)    # channel 2 = pushes
                            except Exception as e:                  # a handler bug must not kill the reader
                                print('dnb: CC %d handler error: %r' % (data[0], e), flush=True)
                            data = []
            except OSError as e:
                print('dnb: MIDI controller lost (%s)' % e, flush=True)
                try:
                    os.close(self.fd)
                except (OSError, TypeError):
                    pass
                self.fd = None
                time.sleep(2.0)
