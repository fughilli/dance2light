"""Midi Fighter Twister -> goose piano mixer + Splanc lighting.

Factory settings: knobs send CC 0-15 (bank 1) / 16-31 (bank 2) on channel 1, pushes the
same numbers on channel 2. Laid out top-left to bottom-right:

Bank 1 (performance)
  row 1  sound    0 volume        1 reverb         2 onset           3 offset
  row 2  voices   4 free hands    5 BigLamp pluck  6 SilviasLamp     7 PixieLamp2 marimba
                                                     flute
  row 3  light    8 brightness    9 glow size     10 beam brightness 11 beam width
  row 4  light   12 ambient level 13 ambient hue  14 glow warmth     15 smoothing
Bank 2 (setup)
  row 1          16 tempo        17 density       18 bass level      19 feet level
  row 2          20 grid         21 retrigger gap 22 lines/person    23 counterpoint speed

onset / offset: how fast a voice responds when movement starts / stops (the movement
envelope's attack and release, 0.02-1.5 s); pointing engages/lets go in proportion.
Pushes: 0 mutes everything, 4-7 / 18-19 mute that voice, 8 blacks out the lights.

The rings show the current value of each control (sent at start and whenever the settings
file changes), so the knobs always pick up where the sound and light actually are.
Lighting goes to TouchDesigner as OSC on 127.0.0.1:9101 (/light/<Parameter> value, or
r g b for colours); a listener there applies it to every Splanc fixture component.
"""
import colorsys
import socket
import struct
import time

try:
    import mido
except Exception:                      # no MIDI library: the piano runs without the Twister
    mido = None

# cc -> (settings key, low, high, curve): 'lin', 'exp' (even feel over a wide range), or a
# list of discrete choices spread across the knob's travel
KNOBS = {
    0: ('gain', 0.0, 0.8, 'lin'), 1: ('reverb', 0.0, 3.0, 'lin'),
    2: ('attack', 0.02, 1.5, 'exp'), 3: ('release', 0.02, 1.5, 'exp'),
    4: ('levels.idle', 0.0, 1.5, 'lin'), 5: ('levels.BigLamp', 0.0, 1.5, 'lin'),
    6: ('levels.SilviasLamp', 0.0, 1.5, 'lin'), 7: ('levels.PixieLamp2', 0.0, 1.5, 'lin'),
    8: ('lights.gain', 0.0, 2.0, 'lin'), 9: ('lights.radius', 0.02, 0.4, 'lin'),
    10: ('lights.lasergain', 0.0, 3.0, 'lin'), 11: ('lights.laserwidth', 0.005, 0.12, 'lin'),
    12: ('lights.ambient', 0.0, 1.0, 'lin'), 13: ('lights.hue', 0.0, 1.0, 'lin'),
    14: ('lights.warmth', 0.0, 1.0, 'lin'), 15: ('lights.smoothing', 2.0, 30.0, 'lin'),
    16: ('bpm', 60.0, 140.0, 'lin'), 17: ('max_rate', 1.0, 10.0, 'lin'),
    18: ('levels.bass', 0.0, 1.5, 'lin'), 19: ('levels.feet', 0.0, 1.5, 'lin'),
    20: ('grid', 0, 0, [1, 2, 4]), 21: ('min_gap', 0.08, 1.2, 'exp'),
    22: ('max_parts', 0, 0, [1, 2, 3]), 23: ('cp_div', 0, 0, [2, 4, 8]),
}
PUSH = {0: 'master_mute', 4: 'mute.idle', 5: 'mute.BigLamp', 6: 'mute.SilviasLamp',
        7: 'mute.PixieLamp2', 8: 'lights.blackout', 18: 'mute.bass', 19: 'mute.feet'}
LABELS = {0: 'volume', 1: 'reverb', 2: 'onset', 3: 'offset', 4: 'free hands', 5: 'BigLamp',
          6: 'SilviasLamp', 7: 'PixieLamp2', 8: 'brightness', 9: 'glow size', 10: 'beam',
          11: 'beam width', 12: 'ambient', 13: 'ambient hue', 14: 'warmth', 15: 'smoothing',
          16: 'tempo', 17: 'density', 18: 'bass', 19: 'feet', 20: 'grid', 21: 'retrigger',
          22: 'lines/person', 23: 'counterpoint'}


def value_text(cc, v):
    key = KNOBS[cc][0]
    if key in ('attack', 'release', 'min_gap'):
        return '%d ms' % round(v * 1000)
    if key == 'bpm':
        return '%d bpm' % round(v)
    if key == 'max_rate':
        return '%.1f/s' % v
    if key == 'grid':
        return {1: '16ths', 2: '8ths', 4: 'quarters'}.get(int(v), str(v))
    if key == 'cp_div':
        return {2: '8ths', 4: 'quarters', 8: 'halves'}.get(int(v), str(v))
    if key == 'max_parts':
        return '%d' % v
    if key == 'lights.hue':
        return '%d deg' % round(v * 360)
    if key == 'lights.smoothing':
        return '%.0f' % v
    if key == 'lights.laserwidth' or key == 'lights.radius':
        return '%.0f cm' % (v * 100)
    return '%d%%' % round(v * 100)


# ring colours (Twister colour values, 1-126 around the hue wheel), by row
COLOUR = {cc: (25, 45, 70, 90)[(cc % 16) // 4] for cc in KNOBS}


def to_value(spec, x):
    """Knob position 0..1 -> setting."""
    lo, hi, curve = spec[1], spec[2], spec[3]
    if isinstance(curve, list):
        return curve[min(int(x * len(curve)), len(curve) - 1)]
    if curve == 'exp':
        return lo * (hi / lo) ** x
    return lo + (hi - lo) * x


def to_knob(spec, v):
    """Setting -> knob position 0..1 (for the ring)."""
    lo, hi, curve = spec[1], spec[2], spec[3]
    if isinstance(curve, list):
        i = min(range(len(curve)), key=lambda j: abs(curve[j] - v))
        return (i + 0.5) / len(curve)
    if curve == 'exp':
        import math
        return math.log(max(v, lo) / lo) / math.log(hi / lo)
    return (v - lo) / (hi - lo)


def get(cfg, key):
    if key.startswith('mute.'):
        return 1.0 if key[5:] in cfg.get('mutes', []) else 0.0
    d = cfg
    *path, last = key.split('.')
    for p in path:
        d = d[p]
    return float(d[last])


def put(cfg, key, value):
    if key.startswith('mute.'):
        mutes = [b for b in cfg.get('mutes', []) if b != key[5:]]
        if value > 0.5:
            mutes.append(key[5:])
        cfg['mutes'] = mutes
        return
    d = cfg
    *path, last = key.split('.')
    for p in path:
        d[p] = dict(d[p])               # copy: never mutate the shared defaults
        d = d[p]
    d[last] = value


def core_colour(w):
    """Hand-glow colour: 0 cool white, 0.5 warm white (the original), 1 amber."""
    pts = [(0.0, (0.70, 0.85, 1.00)), (0.5, (1.00, 0.93, 0.80)), (1.0, (1.00, 0.50, 0.15))]
    for (a, ca), (b, cb) in zip(pts, pts[1:]):
        if w <= b:
            f = (w - a) / (b - a)
            return tuple(x + (y - x) * f for x, y in zip(ca, cb))
    return pts[-1][1]


def light_params(cfg):
    L = cfg['lights']
    idle = colorsys.hsv_to_rgb(L['hue'] % 1.0, 0.75, L['ambient'] * 0.3)
    return [('Gain', [0.0 if L['blackout'] > 0.5 else L['gain']]), ('Radius', [L['radius']]),
            ('Lasergain', [L['lasergain']]), ('Laserwidth', [L['laserwidth']]),
            ('Smoothing', [L['smoothing']]), ('Idle', list(idle)), ('Core', list(core_colour(L['warmth'])))]


def _ostr(s):
    b = s.encode() + b'\0'
    return b + b'\0' * (-len(b) % 4)


def osc(addr, vals):
    tags, body = ',', b''
    for v in vals:
        if isinstance(v, str):
            tags += 's'
            body += _ostr(v)
        else:
            tags += 'f'
            body += struct.pack('>f', float(v))
    return _ostr(addr) + _ostr(tags) + body


class Twister:
    def __init__(self, light_port=9101, name='Twister'):
        self.name = name
        self.inp = self.out = None
        self.t_try = -1e9
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.light_addr = ('127.0.0.1', light_port)
        self.sent_lights = {}
        self.bank = 0

    def _connect(self, cfg):
        now = time.monotonic()
        if mido is None or now - self.t_try < 3.0:
            return False
        self.t_try = now
        try:
            ins = [n for n in mido.get_input_names() if self.name in n]
            outs = [n for n in mido.get_output_names() if self.name in n]
            if not ins:
                return False
            self.inp = mido.open_input(ins[0])
            self.out = mido.open_output(outs[0]) if outs else None
            print('goose_piano: Twister connected (%s)' % ins[0], flush=True)
            self.rings(cfg)
            self.view(cfg)
            return True
        except Exception as e:
            print('goose_piano: Twister not opened (%s)' % e, flush=True)
            self.inp = self.out = None
            return False

    def _send(self, msg):
        if self.out is not None:
            try:
                self.out.send(msg)
            except Exception:
                self.out = None

    def rings(self, cfg):
        """Show every control's current value (and mute state) on the Twister."""
        if self.out is None:
            return
        for cc, spec in KNOBS.items():
            v = to_knob(spec, get(cfg, spec[0]))
            self._send(mido.Message('control_change', channel=0, control=cc, value=int(round(max(0, min(1, v)) * 127))))
            self._send(mido.Message('control_change', channel=1, control=cc, value=COLOUR[cc]))
            off = cc in PUSH and get(cfg, PUSH[cc]) > 0.5
            self._send(mido.Message('control_change', channel=2, control=cc, value=20 if off else 47))

    def poll(self, cfg):
        """Apply pending knob/button events to cfg; returns the set of keys changed."""
        if self.inp is None and not self._connect(cfg):
            return set()
        changed = set()
        try:
            msgs = list(self.inp.iter_pending())
        except Exception:
            print('goose_piano: Twister disconnected', flush=True)
            self.inp = self.out = None
            return changed
        for m in msgs:
            if m.type != 'control_change':
                continue
            if m.channel == 0 and m.control in KNOBS:
                spec = KNOBS[m.control]
                v = to_value(spec, m.value / 127.0)
                if v != get(cfg, spec[0]):
                    put(cfg, spec[0], v)
                    changed.add(spec[0])
            elif m.channel == 1 and m.value > 0 and m.control in PUSH:
                key = PUSH[m.control]
                put(cfg, key, 0.0 if get(cfg, key) > 0.5 else 1.0)
                changed.add(key)
                self._send(mido.Message('control_change', channel=2, control=m.control,
                                        value=20 if get(cfg, key) > 0.5 else 47))
        return changed

    def view(self, cfg, changed=None):
        """Knob states for the TouchDesigner preview: /twister/knob cc pos label value muted,
        and /twister/bank (the bank last touched). changed=None sends everything."""
        ccs = [cc for cc, sp in KNOBS.items() if changed is None or sp[0] in changed
               or (cc in PUSH and PUSH[cc] in changed)]
        if changed:
            self.bank = ccs[-1] // 16 if ccs else self.bank
        for cc in ccs:
            spec = KNOBS[cc]
            v = get(cfg, spec[0])
            muted = 1.0 if cc in PUSH and get(cfg, PUSH[cc]) > 0.5 else 0.0
            self._osc(osc('/twister/knob', [float(cc), max(0.0, min(1.0, to_knob(spec, v))), LABELS[cc],
                                             value_text(cc, v), muted]))
        self._osc(osc('/twister/bank', [float(self.bank), 1.0 if self.inp is not None else 0.0]))

    def _osc(self, data):
        try:
            self.sock.sendto(data, self.light_addr)
        except OSError:
            pass

    def lights(self, cfg, force=False):
        for name, vals in light_params(cfg):
            if force or self.sent_lights.get(name) != vals:
                try:
                    self.sock.sendto(osc('/light/' + name, vals), self.light_addr)
                    self.sent_lights[name] = vals
                except OSError:
                    pass
