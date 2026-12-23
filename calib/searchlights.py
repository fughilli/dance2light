#!/usr/bin/env python3
"""Searchlights from pointing: hand_demo.py's arm rays -> Project Flashlight OSC.

  hand_demo.py --rays 127.0.0.1:9107  ->  searchlights.py  ->  OSC 224.0.0.1:8888 (multicast)
      /<light>/raw_azimuth  f 0..1        (github.com/robgaunt/flashlight, searchlight.py)
      /<light>/raw_elevation f 0..1
  or, with "endpoints": "direct" in --config (Neal's newer addresses, not rescaled by TouchOSC's limits):
      /<light>/raw_azimuth_direct180  f 0..1   0 = 90 deg CCW, 0.5 = heading, 1 = 90 deg CW  (az_span -180)
      /<light>/raw_elevation_direct   f 0..1   0 = horizontal, 0.5 = vertical, 1 = over the top (el_span 180)

Stand in view of the camera, torso and both hands visible, for --debounce s, and every searchlight
swivels to aim where you point. One person drives at a time: whoever points first keeps the
lights until they stop for --release seconds. Nobody pointing: nothing is sent, so a TouchOSC
operator can take over.

Geometry. A ray arrives in the room frame W (+Z up; the lighthouse fit), or in the Kinect's frame
when there is no room fit (then "up" is learned from people's torsos). Its direction becomes an
azimuth (deg, counter-clockwise from +X) and an elevation (deg above the horizon). Each light maps
those to its raw 0..1 values:

    raw_azimuth   = az_center + wrap(az - heading) / az_span
    raw_elevation = el_zero + el / el_span

  heading    W azimuth the light faces at raw_azimuth = az_center (calibrate: --calibrate)
  az_span    degrees swept by raw_azimuth 0 -> 1 (default 360: raw 0..1 is -180..+180 deg); negative if
             the motor turns the other way.
             Rob's config: [-90, 90] deg over the motor's -1..1, so +-180 (sign to be measured)
  el_zero, el_span: raw_elevation at the horizon, degrees swept by 0 -> 1 (his config: 0, 90)

By default every light beams parallel to your arm ("aim at the stars"). With --dome H and each
light's position in W ("pos"), the lights instead converge on the point where your ray crosses
the height H (metres in W), so their beams cross where you point.

Limits: the light controller scales raw 0..1 into the limits set from TouchOSC (elevation_limit,
azimuth_*_limit), and that is the safety limit (Neal: "don't limit on your side"). So by default
only raw is clamped to 0..1; --el-min/--el-max (and a light's own el_min/el_max) are optional extra
clamps. Changing the TouchOSC limits changes the raw mapping: calibrate after setting them.

    searchlights.py --lights 1,2                       # run
    searchlights.py --lights 1,2 --dry-run -v          # print what would be sent
    searchlights.py --measure                          # print the pointing az/el live
    searchlights.py --lights 1,2 --calibrate           # walk through calibration, save it
    searchlights.py --osc 192.168.1.50:8888 ...        # unicast to the light controller instead
"""
import argparse, ipaddress, json, math, os, select, socket, struct, sys, time

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--rays', default='127.0.0.1:9107', help="listen for hand_demo.py's rays here")
ap.add_argument('--osc', default='224.0.0.1:8888',
                help='searchlight controller(s): multicast group or a host, :port; comma-separated for several '
                     '(add 127.0.0.1:8888 for searchlight_preview.py on this host if the firewall eats looped multicast)')
ap.add_argument('--mcast-if', default='', help='local IPv4 address of the interface to send multicast from (e.g. the wired one)')
ap.add_argument('--config', default='/var/lib/ci-sensing/demo/searchlights.json', help='per-light calibration (JSON); --calibrate writes it')
ap.add_argument('--lights', default='', help='comma-separated light names (default: those in --config, else 1,2: the two lights)')
ap.add_argument('--mode', choices=('both', 'any', 'split'), default='split',
                help='split: each light follows one arm (its "arm" in --config, else lights alternate left, right, ...); '
                     'both: every light follows the two arms averaged; any: as both, or one arm alone')
ap.add_argument('--debounce', type=float, default=1.0, help='s a person must stay visible (torso and hands) before taking over: passers-by never do')
ap.add_argument('--release', type=float, default=0.8, help='s without the gesture before another person can take over')
ap.add_argument('--hold', type=float, default=0.4, help='s to keep the last aim through a tracking dropout')
ap.add_argument('--el-min', type=float, default=-90.0, help="deg: optional floor (default none: the controller's TouchOSC elevation_limit is the limit)")
ap.add_argument('--el-max', type=float, default=90.0, help='deg: optional ceiling (default none)')
ap.add_argument('--tau', type=float, default=0.25, help='s: smoothing time constant of the aim')
ap.add_argument('--slew', type=float, default=90.0, help='deg/s: fastest the aim may move')
ap.add_argument('--dome', type=float, default=0.0, help='m: converge on the point at this height in W (lights need "pos"); 0: parallel beams')
ap.add_argument('--home', default='up', help="where to park after --home-after s with nobody pointing: 'up' (each light straight up, azimuth unchanged; only the light's own el_max applies) or az,el (deg in W)")
ap.add_argument('--home-after', type=float, default=2.0, help='s; 0: never park, just stop sending (TouchOSC can take over)')
ap.add_argument('--rate', type=float, default=20.0, help='Hz: OSC update rate while someone is pointing')
ap.add_argument('--debug', default='127.0.0.1:9109', help="host:port: each person's gesture verdict (JSON, 5 Hz) for searchlight_preview.py's camera panel; empty: off")
ap.add_argument('--el-offset', type=float, default=None, help='deg added to every arm\'s elevation (point lower, beams higher). Default: the saved value (--tune), else 0. Live-tunable from searchlight_preview.py')
ap.add_argument('--tune', default='', help='file for live-tuned settings (el_offset); default: <config dir>/searchlights_tune.json')
ap.add_argument('--dry-run', action='store_true', help="don't send OSC")
ap.add_argument('-v', '--verbose', action='store_true')
ap.add_argument('--measure', action='store_true', help='print every pointing arm az/el (W) and exit on Ctrl-C')
ap.add_argument('--calibrate', action='store_true', help='interactive: move each light, point at its beam, fit heading and spans')
a = ap.parse_args()

DEFAULT_LIGHT = dict(heading=0.0, az_center=0.5, az_span=360.0, el_zero=0.0, el_span=90.0,
                     el_min=None, el_max=None, pos=None, arm=None)


# ---- small helpers (no numpy: this runs on anything with python3)
def hostport(s):
    h, p = s.rsplit(':', 1); return h, int(p)


def ostr(x):
    b = x.encode(); return b + b'\0' * (4 - len(b) % 4)


def osc(addr, *vals):
    return ostr(addr) + ostr(',' + 'f' * len(vals)) + struct.pack('>%df' % len(vals), *vals)


def norm(v):
    n = math.sqrt(sum(x * x for x in v)); return [x / n for x in v] if n > 1e-9 else None


def dot(u, v):
    return sum(x * y for x, y in zip(u, v))


def cross(u, v):
    return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def az_el(d):
    """unit direction (W, +Z up) -> (azimuth deg CCW from +X, elevation deg)"""
    return math.degrees(math.atan2(d[1], d[0])), math.degrees(math.asin(clamp(d[2], -1.0, 1.0)))


def from_az_el(az, el):
    az, el = math.radians(az), math.radians(el)
    return [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]


def angle(u, v):
    return math.degrees(math.acos(clamp(dot(u, v), -1.0, 1.0)))


# ---- lights
def load_config():
    if os.path.exists(a.config):
        return json.load(open(a.config))
    return {}


cfg = load_config()
ENDPOINTS = cfg.get('endpoints', 'raw')
if ENDPOINTS not in ('raw', 'direct'):
    sys.exit('searchlights: "endpoints" must be "raw" or "direct", not %r' % ENDPOINTS)
AZ_ADDR, EL_ADDR = ('raw_azimuth_direct180', 'raw_elevation_direct') if ENDPOINTS == 'direct' else ('raw_azimuth', 'raw_elevation')
ENDPOINT_DEFAULTS = dict(az_span=-180.0, el_span=180.0) if ENDPOINTS == 'direct' else {}
TUNE_PATH = a.tune or os.path.join(os.path.dirname(os.path.abspath(a.config)), 'searchlights_tune.json')
tune = dict(el_offset=0.0, swap=False, flip_az=False, az_offset={})   # swap: lights take the other arm (split mode); flip_az: reverse every light's yaw
try:
    tune.update({k: (bool(v) if k in ('swap', 'flip_az') else {str(n): float(o) for n, o in v.items()} if k == 'az_offset' else float(v))
                 for k, v in json.load(open(TUNE_PATH)).items() if k in tune})
except (OSError, ValueError, TypeError, AttributeError):
    pass
if a.el_offset is not None:
    tune['el_offset'] = a.el_offset


def set_tune(t):
    """Apply and save live-tuned settings (so they survive a restart)."""
    changed = False
    for k, v in t.items():
        if k == 'el_offset':
            try:
                v = clamp(float(v), -30.0, 60.0)
            except (TypeError, ValueError):
                continue
            if v != tune[k]:
                tune[k] = v; changed = True
        elif k in ('swap', 'flip_az'):
            v = bool(v)
            if v != tune[k]:
                tune[k] = v; changed = True
        elif k == 'az_offset' and isinstance(v, dict):   # per light: {"1": deg, ...}, merged
            for n, o in v.items():
                try:
                    o = clamp(float(o), -180.0, 180.0)
                except (TypeError, ValueError):
                    continue
                if tune['az_offset'].get(str(n), 0.0) != o:
                    tune['az_offset'][str(n)] = o; changed = True
    if changed:
        print('searchlights: elevation offset %+.1f deg, lights %s, yaw %s' % (tune['el_offset'], 'swapped' if tune['swap'] else 'not swapped', 'flipped' if tune['flip_az'] else 'normal')
              + ''.join(', light %s yaw offset %+.0f' % (n, o) for n, o in sorted(tune['az_offset'].items()) if o), flush=True)
        try:
            tmp = TUNE_PATH + '.tmp'
            json.dump(tune, open(tmp, 'w')); os.replace(tmp, TUNE_PATH)
        except OSError as e:
            print('searchlights: could not save %s: %s' % (TUNE_PATH, e), flush=True)


def hd(L):
    """Azimuth the light's raw 0.5 points at: its heading turned by its live yaw offset (+ = counter-clockwise)."""
    return L['heading'] - tune['az_offset'].get(L['name'], 0.0)


def az_span(L):
    """The light's az_span, reversed while the flip-yaw toggle is on."""
    return -L['az_span'] if tune['flip_az'] else L['az_span']


def raise_el(d, off):
    """Direction d with its elevation raised by off degrees (azimuth kept; capped just short of the zenith)."""
    if not off:
        return d
    az, el = az_el(d)
    el = clamp(el + off, -89.9, 89.9)
    ca = math.cos(math.radians(el))
    return [ca * math.cos(math.radians(az)), ca * math.sin(math.radians(az)), math.sin(math.radians(el))]
names = [n.strip() for n in a.lights.split(',') if n.strip()] or sorted(cfg.get('lights', {})) or ['1', '2']
lights = {}
for n in names:
    L = dict(DEFAULT_LIGHT); L.update(ENDPOINT_DEFAULTS); L.update(cfg.get('lights', {}).get(n, {}))
    L.update(name=n, az=None, el=None, sent=(None, None), t_sent=0.0)
    if L['arm'] is None:                          # not set in --config: alternate left, right, ...
        L['arm'] = ('left', 'right')[len(lights) % 2] if a.mode == 'split' else 'both'
    lights[n] = L
if 'all' in lights:
    sys.exit('searchlights: "all" is the broadcast name, not a light')


def to_raw(L, az, el, park=False):
    lo = max(a.el_min, L['el_min'] if L['el_min'] is not None else -90.0)
    hi = min(90.0 if park else a.el_max, L['el_max'] if L['el_max'] is not None else 90.0)   # park: past the tracking cap
    el = clamp(el, lo, hi)
    ra = clamp(L['az_center'] + wrap(az - hd(L)) / az_span(L), 0.0, 1.0)
    re = clamp(L['el_zero'] + el / L['el_span'], 0.0, 1.0)
    return round(ra, 4), round(re, 4)


# ---- network
rsock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
rsock.bind(hostport(a.rays)); rsock.setblocking(False)
osock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
osc_dsts = [(socket.gethostbyname(h), p) for h, p in (hostport(x.strip()) for x in a.osc.split(',') if x.strip())]
if any(ipaddress.ip_address(h).is_multicast for h, _ in osc_dsts):
    osock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 1)
    osock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)    # a monitor on this box sees it too
    if a.mcast_if:
        osock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(a.mcast_if))


def send(addr, *vals):
    if a.verbose:
        print('  -> %s %s' % (addr, ' '.join('%.4f' % v for v in vals)), flush=True)
    if a.dry_run:
        return
    m = osc(addr, *[float(v) for v in vals])
    for dst in osc_dsts:
        try:
            osock.sendto(m, dst)
        except OSError as e:
            print('searchlights: send to %s:%d failed: %s' % (dst[0], dst[1], e), flush=True)


def aim(L, az, el, now, force=False, park=False):
    """Send light L to (az, el) if it moved enough, or as a keepalive (multicast over Wi-Fi drops)."""
    ra, re = to_raw(L, az, el, park)
    pa, pe = L['sent']
    if force or pa is None or abs(ra - pa) > 0.002 or abs(re - pe) > 0.002 or now - L['t_sent'] > 1.0:
        send('/%s/%s' % (L['name'], AZ_ADDR), ra)
        send('/%s/%s' % (L['name'], EL_ADDR), re)
        L['sent'] = (ra, re); L['t_sent'] = now


# ---- rays in: people -> arms in W
up_cam = [0.0, 1.0, 0.0]       # pose camera frame: +Y is up (hand_demo's convention; measured torsos agree), refined from torsos


def cam_basis():
    """Camera-space rays -> a room-like frame W for people facing the camera: z = up (learned from
    torsos), x = TOWARD the camera, made level (a person's front, like the preview's figure facing +X),
    y = z cross x (a rotation). The Kinect image is mirrored (libfreenect2), so this puts the person's
    real left on +y; the pose model's arm labels are swapped to match in read_rays."""
    z = norm(up_cam)
    f = [0.0, 0.0, -1.0]
    x = norm([c - dot(f, z) * zc for c, zc in zip(f, z)]) or [1.0, 0.0, 0.0]
    return x, cross(z, x), z


def to_w(v, B):
    return [dot(v, B[0]), dot(v, B[1]), dot(v, B[2])]


sources = {}                   # sender address -> its newest message (hand_demo, the preview's virtual person, ...)


def read_rays(latest):
    """Drain the socket. Every sender's newest message is kept and the fresh ones are merged,
    so the Kinect's people and a virtual one (searchlight_preview.py) can share the lights.
    Returns the merged message (or the previous one when nothing is fresh)."""
    global up_cam
    while True:
        try:
            d, src = rsock.recvfrom(65536)
            m = json.loads(d)
        except BlockingIOError:
            break
        except ValueError:
            continue
        if isinstance(m.get('tune'), dict):          # live tuning from the preview page
            set_tune(m['tune'])
            continue
        m['rx'] = time.time()
        if m.get('frame') == 'cam':
            ups = [norm(p['up']) for p in m['people'] if p.get('up')]
            for u in ups:
                if u is not None and dot(u, up_cam) > 0.7:      # people stand up: torso ~ vertical
                    up_cam = norm([c + (x - c) * 0.02 for c, x in zip(up_cam, u)])
            B = cam_basis()
            for p in m['people']:
                for r in p['arms']:
                    r['o'] = to_w(r['o'], B); r['d'] = norm(to_w(r['d'], B))
                    r['k'] = 1 - r['k']         # mirrored image: the pose model's left arm is the person's right
        sources[src] = m
    now = time.time()
    fresh = [m for m in sources.values() if now - m['rx'] < 0.5]
    if not fresh:
        return latest
    newest = max(fresh, key=lambda m: m['rx'])
    return dict(rx=newest['rx'], frame=newest.get('frame'), people=[p for m in fresh for p in m['people']])


def visible(p):
    """(torso seen, arms seen {k: (o, d)}). hand_demo sends a person's 'up' only when both shoulders
    and both hips have depth, and an arm whenever its shoulder and wrist do (--point-chord)."""
    return p.get('up') is not None, {r['k']: (r['o'], r['d']) for r in p['arms'] if r.get('d')}


def gesture(p):
    """A person's aim(s), by visibility alone: torso and hands seen -> the lights follow the
    shoulder->wrist direction (no elevation or parallel test; aims past a light's reach saturate).
    {'both': (o, d)} (both arms averaged), or in split mode also {'left': .., 'right': ..}."""
    torso, arms = visible(p)
    if not torso or not arms:
        return {}
    both = mean_ray(arms[0], arms[1]) if 0 in arms and 1 in arms else None
    if a.mode == 'split':
        g = {}
        if 0 in arms:
            g['left'] = arms[0]
        if 1 in arms:
            g['right'] = arms[1]
        g['both'] = both or next(iter(arms.values()))
        return g
    if both:
        return {'both': both}
    if a.mode == 'any':
        return {'both': next(iter(arms.values()))}
    return {}


def verdict(p, wait=None, owner=None):
    """Why a person does or doesn't drive (for the preview's debug panel). wait: s of debounce left."""
    torso, arms_ = visible(p)
    arms = [dict(k=k, az=round(az_el(d)[0], 1), el=round(az_el(d)[1], 1), ok=True) for k, (o, d) in sorted(arms_.items())]
    sep = round(angle(arms_[0][1], arms_[1][1]), 1) if 0 in arms_ and 1 in arms_ else None
    if not torso:
        why = 'torso not visible (shoulders and hips need depth)'
    elif not arms:
        why = 'hands not visible'
    elif a.mode == 'both' and len(arms) < 2:
        why = 'only the %s hand is visible (mode both needs two)' % ('left' if arms[0]['k'] == 0 else 'right')
    elif wait is not None and wait > 0:
        why = 'visible: takes over in %.1f s (debounce)' % wait
    else:
        why = 'visible: drives' if p['id'] == owner else 'visible: ready (someone else drives)' if wait is not None else 'visible'
    return dict(id=p['id'], arms=arms, sep=sep, why=why, gesture=bool(gesture(p)) and (wait is None or wait <= 0))


def mean_ray(r0, r1):
    return [(x + y) / 2 for x, y in zip(r0[0], r1[0])], norm([x + y for x, y in zip(r0[1], r1[1])])


def reach_az(L):
    """Azimuths (deg relative to the heading) at raw_azimuth 0 and 1, low first."""
    a0, a1 = -L['az_center'] * az_span(L), (1.0 - L['az_center']) * az_span(L)
    return min(a0, a1), max(a0, a1)


def reach_el(L):
    """Elevations (deg) at raw_elevation 0 and 1, low first."""
    e0, e1 = -L['el_zero'] * L['el_span'], (1.0 - L['el_zero']) * L['el_span']
    return min(e0, e1), max(e0, e1)


def light_dir(L, ray):
    """The direction light L should point for a person's ray (o, d), both in W."""
    o, d = ray
    if a.dome > 0 and L.get('pos'):
        if d[2] > 0.05:
            t = (a.dome - o[2]) / d[2]
        else:
            t = 1000.0
        T = [oc + dc * max(t, 1.0) for oc, dc in zip(o, d)]
        return norm([tc - pc for tc, pc in zip(T, L['pos'])]) or d
    return d


# ---- modes
def measure():
    latest = None; t_print = 0.0
    print('searchlights: pointing az/el in W (deg); frame from hand_demo. Ctrl-C to stop.', flush=True)
    while True:
        select.select([rsock], [], [], 0.1)
        latest = read_rays(latest)
        now = time.time()
        if latest is None or now - t_print < 0.2:
            continue
        t_print = now
        parts = []
        if now - latest['rx'] > 0.5:
            parts.append('(no rays for %.1f s)' % (now - latest['rx']))
        for p in latest['people']:
            arms = ' '.join('%s az %+6.1f el %+5.1f' % ('L' if r['k'] == 0 else 'R', *az_el(r['d'])) for r in p['arms'] if r.get('d'))
            g = gesture(p).get('both')
            parts.append('#%s [%s] %s%s' % (p['id'], latest['frame'], arms or 'not pointing',
                                            ('  => aim az %+6.1f el %+5.1f' % az_el(g[1])) if g else ''))
        print(' | '.join(parts) or 'nobody', flush=True)


def calibrate():
    """For each light: two azimuth settings and two elevation settings; at each, point (both arms,
    or one with --mode any) at the beam high in the sky and press Enter. Fits heading/az_span and
    el_zero/el_span. Type s + Enter to skip a step (keeps the old value)."""
    out = load_config(); out.setdefault('lights', {})
    latest = [None]
    samples = []

    def wait_point(prompt):
        print(prompt + '\n    hold it, then press Enter (s + Enter: skip)', flush=True)
        samples.clear()
        while True:
            r, _, _ = select.select([rsock, sys.stdin], [], [], 0.1)
            latest[0] = read_rays(latest[0])
            m = latest[0]
            if m is not None and time.time() - m['rx'] < 0.3:
                for p in m['people']:
                    g = gesture(p).get('both')
                    if g:
                        samples.append((time.time(), g[1]))
                        break
            if sys.stdin in r:
                line = sys.stdin.readline().strip().lower()
                if line == 's':
                    return None
                recent = [d for t, d in samples if time.time() - t < 0.7]
                if len(recent) < 3:
                    print('    no steady pointing seen in the last 0.7 s; point (both arms) and press Enter again', flush=True)
                    continue
                d = norm([sum(c) for c in zip(*recent)])
                print('    got az %+.1f el %+.1f (%d samples)' % (*az_el(d), len(recent)), flush=True)
                return d

    for n, L in lights.items():
        print('\n== light %s' % n, flush=True)
        A0, A1, E0, E1, EC = 0.35, 0.65, 0.35, 0.7, 0.35
        send('/%s/%s' % (n, EL_ADDR), EC); send('/%s/%s' % (n, AZ_ADDR), A0)
        d0 = wait_point('  light %s -> raw_azimuth %.2f: point at its beam' % (n, A0))
        send('/%s/%s' % (n, AZ_ADDR), A1)
        d1 = wait_point('  light %s -> raw_azimuth %.2f: point at its beam' % (n, A1)) if d0 else None
        if d0 and d1:
            span = wrap(az_el(d1)[0] - az_el(d0)[0]) / (A1 - A0)
            if abs(span) < 20:
                print('  the beam barely moved (span %.0f deg): not saved' % span, flush=True)
            else:
                L['az_span'] = round(span, 2)
                L['heading'] = round(wrap(az_el(d0)[0] + (L['az_center'] - A0) * span), 2)
                print('  azimuth: heading %.1f deg at raw %.2f, %.1f deg per 0..1' % (L['heading'], L['az_center'], L['az_span']), flush=True)
        send('/%s/%s' % (n, AZ_ADDR), L['az_center']); send('/%s/%s' % (n, EL_ADDR), E0)
        e0 = wait_point('  light %s -> raw_elevation %.2f: point at its beam' % (n, E0))
        send('/%s/%s' % (n, EL_ADDR), E1)
        e1 = wait_point('  light %s -> raw_elevation %.2f: point at its beam' % (n, E1)) if e0 else None
        if e0 and e1:
            de = az_el(e1)[1] - az_el(e0)[1]
            if abs(de) < 5:
                print('  the beam barely rose (%.0f deg): not saved' % de, flush=True)
            else:
                L['el_span'] = round(de / (E1 - E0), 2)
                L['el_zero'] = round(E0 - az_el(e0)[1] / L['el_span'], 4)
                print('  elevation: horizon at raw %.3f, %.1f deg per 0..1' % (L['el_zero'], L['el_span']), flush=True)
        keep = {k: L[k] for k in DEFAULT_LIGHT if L[k] is not None}
        out['lights'].setdefault(n, {}).update(keep)
        os.makedirs(os.path.dirname(os.path.abspath(a.config)), exist_ok=True)
        json.dump(out, open(a.config, 'w'), indent=2)
        print('  saved to %s' % a.config, flush=True)


def run():
    latest = None
    owner = None; t_owner = 0.0           # who drives, when they were last visible
    t_vis, t_ok = {}, {}                  # person -> visible since / last visible (debounce)
    aims = {}                             # group ('both' / 'left' / 'right') -> (o, d) last seen
    t_aim = {}
    t_any = 0.0                           # last time any light was aimed
    parked = False                        # park once at start-up too (after --home-after)
    t_tick = 0.0; t_log = 0.0
    t_dbg = 0.0; dbg_dst = hostport(a.debug) if a.debug else None
    home = 'up' if a.home == 'up' else ([float(x) for x in a.home.split(',')] if a.home else None)
    print('searchlights: lights %s, mode %s, OSC -> %s%s; rays on %s' % (
        ','.join(lights), a.mode, ', '.join('%s:%d' % d for d in osc_dsts), ' (dry run)' if a.dry_run else '', a.rays), flush=True)
    for L in lights.values():
        print('  light %s: heading %.1f, az_span %.1f, el_zero %.3f, el_span %.1f, arm %s%s' % (
            L['name'], L['heading'], L['az_span'], L['el_zero'], L['el_span'], L['arm'],
            ', pos %s' % L['pos'] if L.get('pos') else ''), flush=True)
    while True:
        select.select([rsock], [], [], 0.01)
        latest = read_rays(latest)
        now = time.time()
        if now - t_tick < 1.0 / a.rate:
            continue
        dt = min(now - t_tick, 0.2); t_tick = now

        # who drives
        people = latest['people'] if latest is not None and now - latest['rx'] < 0.5 else []
        gs = {p['id']: gesture(p) for p in people}
        for pid, g_ in gs.items():                     # debounce: continuously visible since t_vis[pid]
            if g_:
                t_vis.setdefault(pid, now); t_ok[pid] = now
        for pid in list(t_vis):
            if now - t_ok.get(pid, 0.0) > a.hold:      # gone (or not visible) longer than a dropout
                t_vis.pop(pid, None); t_ok.pop(pid, None)
        ready = {pid for pid in gs if gs[pid] and now - t_vis[pid] >= a.debounce}
        if owner is not None and gs.get(owner):
            t_owner = now
        elif owner is None or now - t_owner > a.release:
            cand = [pid for pid in sorted(gs, key=str) if pid in ready]
            new = cand[0] if cand else None
            if new != owner:
                print('searchlights: %s' % ('person %s drives' % new if new is not None else 'released'), flush=True)
            owner = new; t_owner = now if new is not None else t_owner
        g = gs.get(owner, {}) if owner is not None else {}
        if dbg_dst and now - t_dbg > 0.2:
            t_dbg = now
            try:
                osock.sendto(json.dumps(dict(t=now, frame=latest.get('frame') if latest else None, up_cam=[round(x, 3) for x in up_cam],
                                             owner=owner, mode=a.mode, el_offset=tune['el_offset'], swap=tune['swap'], flip_az=tune['flip_az'], az_offset=tune['az_offset'], people=[verdict(p, max(0.0, a.debounce - (now - t_vis[p['id']])) if p['id'] in t_vis else None, owner) for p in people])).encode(), dbg_dst)
            except OSError:
                pass
        for k, r in g.items():
            if r[1] is not None:
                aims[k] = r; t_aim[k] = now

        # each light: its target (held through dropouts), smoothed and slew-limited
        moved = False
        for L in lights.values():
            grp = L['arm'] if a.mode == 'split' else 'both'
            if tune['swap']:
                grp = {'left': 'right', 'right': 'left'}.get(grp, grp)
            if grp not in t_aim or now - t_aim[grp] > a.hold:
                continue
            o_, d_ = aims[grp]
            taz, tel = az_el(light_dir(L, (o_, raise_el(d_, tune['el_offset']))))
            # saturate at the light's reach BEFORE smoothing (raw 0..1, which the controller maps into
            # its TouchOSC limits), so an aim beyond the limit holds the light at the limit and coming
            # back has no dead zone. Azimuth works relative to the heading, inside the range: it never
            # takes the short way round through the unreachable sector behind the light.
            elo, ehi = reach_el(L)
            tel = clamp(clamp(tel, a.el_min, a.el_max), elo, ehi)
            rlo, rhi = reach_az(L)
            if L['az'] is None:
                L['az'], L['el'] = hd(L) + clamp(wrap(taz - hd(L)), rlo, rhi), tel
            cur = clamp(wrap(L['az'] - hd(L)), rlo, rhi)
            rt = wrap(taz - hd(L))
            if rhi - rlo > 270.0 and abs(rt - cur) > 270.0:   # full-turn light, target just past the seam behind it:
                rt = rlo + 0.5 if abs(cur - rlo) <= abs(cur - rhi) else rhi - 0.5   # hold just inside this end
                                                                    # (not on the seam, where +180 wraps to -180)
            if not (rlo <= rt <= rhi):                    # out of range: hold at an edge
                if abs(cur - rlo) < 5.0 or abs(cur - rhi) < 5.0:   # already at one: stay there (no flip across)
                    rt = rlo if abs(cur - rlo) <= abs(cur - rhi) else rhi
                else:                                        # else go to the edge nearer the target
                    rt = rlo if abs(wrap(rt - rlo)) <= abs(wrap(rt - rhi)) else rhi
            if tel > 80.0:                         # near the zenith azimuth is noise: hold it
                rt = cur
            al = 1.0 - math.exp(-dt / a.tau) if a.tau > 0 else 1.0
            step = a.slew * dt
            L['az'] = wrap(hd(L) + cur + clamp((rt - cur) * al, -step, step))
            L['el'] = L['el'] + clamp((tel - L['el']) * al, -step, step)
            aim(L, L['az'], L['el'], now)
            moved = True
        if moved:
            t_any = now; parked = False
        elif home and a.home_after > 0 and not parked and now - t_any > a.home_after:
            print('searchlights: nobody visible for %.1f s: parking %s' % (
                a.home_after, 'straight up' if home == 'up' else 'at az %.0f el %.0f' % tuple(home)), flush=True)
            for L in lights.values():
                L['az'], L['el'] = (L['az'] if L['az'] is not None else hd(L), 90.0) if home == 'up' else home
                aim(L, L['az'], L['el'], now, force=True, park=True)
            parked = True

        if a.verbose and now - t_log > 0.5 and moved:
            t_log = now
            print('searchlights: owner %s  %s' % (owner, '  '.join(
                '%s az %+.0f el %.0f raw %s' % (L['name'], L['az'], L['el'], L['sent']) for L in lights.values() if L['az'] is not None)), flush=True)


if __name__ == '__main__':
    try:
        measure() if a.measure else calibrate() if a.calibrate else run()
    except KeyboardInterrupt:
        pass
