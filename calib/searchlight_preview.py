#!/usr/bin/env python3
"""Browser preview of the searchlights: http://<box>:8090/

It shows what the lights are told to do: it listens to the same OSC the searchlight controller
does (224.0.0.1:8888, and unicast to this host on that port) and draws each light's beam, with
the motors simulated in the page (top speed and acceleration are sliders there). Live Kinect
people come from hand_demo.py's rays (udp 9108).

The page also has a virtual person, pointed with the mouse. Their arms are sent as rays to
searchlights.py (udp 9107), so the real bridge (gesture, smoothing, calibration) drives the
preview, alongside anyone the Kinect sees.

    searchlight_preview.py                     # on the box, next to hand-demo and searchlights
    # anywhere without the lights, keeping the OSC off the network:
    searchlights.py --osc 127.0.0.1:8888 --config my.json &
    searchlight_preview.py --config my.json --no-multicast

Stdlib only; the page draws with a plain canvas (no CDN), so it works offline.
"""
import argparse, base64, hashlib, hmac, html, ipaddress, json, math, os, secrets, shutil, socket, struct, subprocess, sys, threading, time
from urllib.parse import parse_qs, urlsplit, quote
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--http', default='0.0.0.0:8090', help='serve the page here')
ap.add_argument('--osc-port', type=int, default=8888, help="the searchlight controller's OSC port")
ap.add_argument('--group', default='224.0.0.1')
ap.add_argument('--mcast-if', default='0.0.0.0', help='local address of the interface to join the group on')
ap.add_argument('--no-multicast', action='store_true', help="only unicast OSC to this host (don't watch the real lights' traffic)")
ap.add_argument('--rays-in', type=int, default=9108, help="hand_demo.py's rays (live people)")
ap.add_argument('--rays-out', default='127.0.0.1:9107', help="searchlights.py's rays port: the virtual person goes there")
ap.add_argument('--debug-in', type=int, default=9109, help="debug feeds: pose_service.py --debug (camera JPEGs) and searchlights.py --debug (gesture verdicts)")
ap.add_argument('--pose-in', type=int, default=9110, help="pose_service.py's raw 3D joints (add --osc 127.0.0.1:9110 there): drawn unfiltered")
ap.add_argument('--status', default='/run/demo/status.json', help="hand_demo.py's status file (per-arm pointing state)")
ap.add_argument('--config', default='/var/lib/ci-sensing/demo/searchlights.json', help="searchlights.py's calibration (light headings, spans, positions)")
ap.add_argument('--env', default='/var/lib/ci-sensing/demo/searchlights.env',
                help="searchlights.py's network settings (D2L_CONTROLLER, D2L_PORT, D2L_MCAST), edited on /settings")
ap.add_argument('--restart', default='systemctl restart d2l-searchlights.service',
                help='command run after /settings saves, so searchlights.py picks the change up ("" for none)')
ap.add_argument('--auth', default='/var/lib/ci-sensing/demo/auth.json',
                help='login for /settings and anything that changes the lights (salted hash; no file = no login)')
ap.add_argument('--set-login', metavar='USER', help='write --auth for USER, reading the password from stdin, and exit')
a = ap.parse_args()


# ---- login: PBKDF2 hash + an HMAC-signed session cookie (survives restarts; no server-side sessions)
def set_login(user):
    pw = sys.stdin.readline().rstrip('\n')
    if not user or not pw:
        sys.exit('--set-login: need a user and a password on stdin')
    salt = secrets.token_bytes(16); it = 200000
    rec = dict(user=user, salt=salt.hex(), iterations=it, secret=secrets.token_hex(32),
               hash=hashlib.pbkdf2_hmac('sha256', pw.encode(), salt, it).hex())
    os.makedirs(os.path.dirname(os.path.abspath(a.auth)), exist_ok=True)
    fd = os.open(a.auth + '.tmp', os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(rec, f)
    os.replace(a.auth + '.tmp', a.auth)
    print('login set for %s in %s' % (user, a.auth))
    sys.exit(0)


if a.set_login:
    set_login(a.set_login)
SESSION_S = 30 * 86400


def auth_rec():
    try:
        return json.load(open(a.auth))
    except (OSError, ValueError):
        return None


def check_password(user, pw):
    r = auth_rec()
    if not r:
        return True
    h = hashlib.pbkdf2_hmac('sha256', pw.encode(), bytes.fromhex(r['salt']), int(r['iterations'])).hex()
    return hmac.compare_digest(user, r['user']) & hmac.compare_digest(h, r['hash'])


def make_cookie():
    r = auth_rec(); exp = str(int(time.time()) + SESSION_S)
    sig = hmac.new(bytes.fromhex(r['secret']), exp.encode(), 'sha256').hexdigest()
    return 'd2l_session=%s.%s; Path=/; Max-Age=%d; HttpOnly; SameSite=Lax' % (exp, sig, SESSION_S)


def logged_in(headers):
    r = auth_rec()
    if not r:
        return True                                   # no login configured
    for part in (headers.get('Cookie') or '').split(';'):
        k, _, v = part.strip().partition('=')
        if k == 'd2l_session' and '.' in v:
            exp, sig = v.split('.', 1)
            good = hmac.new(bytes.fromhex(r['secret']), exp.encode(), 'sha256').hexdigest()
            if hmac.compare_digest(sig, good) and exp.isdigit() and int(exp) > time.time():
                return True
    return False


LOGIN_PAGE = '''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Searchlights: log in</title><style>
body{margin:0;background:#04060c;color:#cdd5e3;font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;display:flex;min-height:100vh;align-items:center;justify-content:center}
form{background:#0b101c;border:1px solid #1c2436;border-radius:12px;padding:22px;width:min(340px,92vw)}
h1{font-size:18px;margin:0 0 4px}p{color:#7c879c;font-size:13px;margin:0 0 16px}
label{display:block;color:#7c879c;font-size:12px;margin:10px 0 4px}
input{width:100%%;box-sizing:border-box;background:#070b14;color:#cdd5e3;border:1px solid #1c2436;border-radius:6px;padding:10px;font:inherit}
button{margin-top:16px;width:100%%;background:#23407a;color:#fff;border:1px solid #2f5aa8;border-radius:6px;padding:10px;font:inherit}
.err{color:#ff7a7a;font-size:13px;margin-top:10px}a{color:#8fb4ff;font-size:13px}</style></head><body>
<form method="post" action="/login"><h1>Searchlights %(host)s</h1><p>Log in to change settings.</p>
<input type="hidden" name="next" value="%(next)s">
<label for="u">Username</label><input id="u" name="user" autocomplete="username" autocapitalize="none" required autofocus>
<label for="p">Password</label><input id="p" name="password" type="password" autocomplete="current-password" required>
<button>Log in</button>%(err)s<p style="margin:14px 0 0"><a href="/">View status without logging in</a></p></form></body></html>'''

HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'searchlight_preview.html')
SETTINGS_HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'searchlight_settings.html')

# ---- /settings: searchlights.py's config file and network env, edited from the page
ENV_DEFAULTS = dict(D2L_CONTROLLER='192.168.207.31', D2L_PORT='8888', D2L_MCAST='224.0.0.1')
LIGHT_NUM = dict(heading=(-360.0, 360.0), az_center=(0.0, 1.0), az_span=(-720.0, 720.0), el_zero=(-1.0, 1.0), el_span=(-360.0, 360.0))


def read_env():
    env = dict(ENV_DEFAULTS)
    try:
        for line in open(a.env):
            k, _, v = line.strip().partition('=')
            if k in env and v:
                env[k] = v
    except OSError:
        pass
    return env


def read_config():
    try:
        return json.load(open(a.config))
    except (OSError, ValueError):
        return {}


def write_atomic(path, text):
    if os.path.exists(path):
        shutil.copy2(path, path + '.bak')               # one step of undo
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        f.write(text)
    os.replace(tmp, path)


def check_settings(body):
    """Validate a /settings save: returns (new config dict, new env dict); raises ValueError with a message."""
    net = body.get('network') or {}
    ctl = str(net.get('controller', '')).strip()
    try:
        ipaddress.IPv4Address(ctl)
    except ValueError:
        raise ValueError('controller IP %r is not an IPv4 address' % ctl)
    try:
        port = int(net.get('port'))
    except (TypeError, ValueError):
        raise ValueError('port must be a number')
    if not 1 <= port <= 65535:
        raise ValueError('port must be 1..65535')
    mc = str(net.get('mcast', '')).strip()
    try:
        if not ipaddress.IPv4Address(mc).is_multicast:
            raise ValueError
    except ValueError:
        raise ValueError('multicast group %r is not a 224.0.0.0/4 address' % mc)
    ep = body.get('endpoints')
    if ep not in ('raw', 'direct'):
        raise ValueError('OSC addresses must be "raw" or "direct"')
    lights_in = body.get('lights')
    if not isinstance(lights_in, dict) or not lights_in:
        raise ValueError('at least one light is needed')
    old = read_config()
    cfg = dict(old); cfg['endpoints'] = ep
    lights = {}
    for name, L in lights_in.items():
        name = str(name).strip()
        if not name or not name.replace('-', '').replace('_', '').isalnum() or name == 'all':
            raise ValueError('light name %r: use letters/digits (and not "all")' % name)
        out = dict((old.get('lights') or {}).get(name, {}))   # keep what the page doesn't edit (pos, ...)
        for k, (lo, hi) in LIGHT_NUM.items():
            if L.get(k) in (None, ''):
                out.pop(k, None)                         # blank: searchlights.py's default
                continue
            try:
                v = float(L[k])
            except (TypeError, ValueError):
                raise ValueError('light %s: %s must be a number' % (name, k))
            if not (lo <= v <= hi) or not math.isfinite(v):
                raise ValueError('light %s: %s must be within %g..%g' % (name, k, lo, hi))
            if k in ('az_span', 'el_span') and v == 0:
                raise ValueError('light %s: %s can\'t be 0' % (name, k))
            out[k] = v
        arm = L.get('arm') or None
        if arm not in (None, 'left', 'right', 'both'):
            raise ValueError('light %s: arm must be left, right or both' % name)
        if arm:
            out['arm'] = arm
        else:
            out.pop('arm', None)
        lights[name] = out
    cfg['lights'] = lights
    env = dict(D2L_CONTROLLER=ctl, D2L_PORT=str(port), D2L_MCAST=mc)
    return cfg, env


def save_settings(body):
    cfg, env = check_settings(body)
    write_atomic(a.config, json.dumps(cfg, indent=1) + '\n')
    write_atomic(a.env, ''.join('%s=%s\n' % kv for kv in env.items()))
    msg = 'saved'
    if a.restart:
        r = subprocess.run(a.restart, shell=True, capture_output=True, text=True, timeout=30)
        msg = 'saved; searchlights restarted' if r.returncode == 0 else 'saved, but restarting failed: %s' % (r.stderr or r.stdout).strip()[:200]
    print('searchlight_preview: settings %s (controller %s:%s, %s, lights %s)' % (
        msg, env['D2L_CONTROLLER'], env['D2L_PORT'], cfg['endpoints'], ','.join(cfg['lights'])), flush=True)
    return msg


def settings_json():
    cfg = read_config(); env = read_env()
    with lock:
        sl = state['sl'] if state['sl_t'] and time.time() - state['sl_t'] < 3 else None
    return dict(network=dict(controller=env['D2L_CONTROLLER'], port=int(env['D2L_PORT']), mcast=env['D2L_MCAST']),
                endpoints=cfg.get('endpoints', 'raw'), lights=cfg.get('lights', {}),
                tune=None if not sl else {k: sl.get(k) for k in ('el_offset', 'swap', 'flip_az', 'az_offset')},
                hostname=socket.gethostname(), editable=os.access(os.path.dirname(os.path.abspath(a.config)), os.W_OK))

DEFAULT_LIGHT = dict(heading=0.0, az_center=0.5, az_span=360.0, el_zero=0.0, el_span=90.0, pos=None, arm='both')

lock = threading.Lock()
state = dict(lights={}, osc_src=None, osc_t=None, live=None, live_t=None, jpg=None, jpg_t=None, sl=None, sl_t=None, pose={})
cfg_cache = dict(mtime=None, lights={}, endpoints='raw')


def config():
    try:
        mt = os.path.getmtime(a.config)
        if mt != cfg_cache['mtime']:
            j = json.load(open(a.config))
            cfg_cache['lights'] = j.get('lights', {}); cfg_cache['endpoints'] = j.get('endpoints', 'raw')
            cfg_cache['mtime'] = mt
    except (OSError, ValueError):
        cfg_cache['mtime'] = None; cfg_cache['lights'] = {}
    return cfg_cache['lights']


def parse_osc(d):
    i = d.index(b'\0'); addr = d[:i].decode(); o = (i + 4) & ~3
    j = d.index(b'\0', o); tags = d[o + 1:j].decode(); o = (j + 4) & ~3
    vals = []
    for t in tags:
        if t == 'f':
            vals.append(struct.unpack_from('>f', d, o)[0]); o += 4
        elif t == 'i':
            vals.append(float(struct.unpack_from('>i', d, o)[0])); o += 4
        else:
            break
    return addr, vals


def osc_rx():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if hasattr(socket, 'SO_REUSEPORT'):
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    s.bind(('', a.osc_port))
    if not a.no_multicast:
        try:
            s.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, socket.inet_aton(a.group) + socket.inet_aton(a.mcast_if))
            print('searchlight_preview: watching OSC on %s:%d (and unicast)' % (a.group, a.osc_port), flush=True)
        except OSError as e:
            print('searchlight_preview: could not join %s (%s): unicast OSC only' % (a.group, e), flush=True)
    while True:
        d, src = s.recvfrom(65536)
        try:
            addr, vals = parse_osc(d)
        except (ValueError, struct.error, UnicodeDecodeError):
            continue
        parts = addr.strip('/').split('/')
        if len(parts) != 2 or not vals:
            continue
        parts[1] = {'raw_azimuth_direct180': 'raw_azimuth', 'raw_elevation_direct': 'raw_elevation'}.get(parts[1], parts[1])
        if parts[1] not in ('raw_azimuth', 'raw_elevation'):
            continue
        with lock:
            names = list(set(state['lights']) | set(config())) if parts[0] == 'all' else [parts[0]]
            for n in names:
                L = state['lights'].setdefault(n, {})
                L[parts[1]] = vals[0]; L['t'] = time.time()
            state['osc_src'] = src[0]; state['osc_t'] = time.time()


def rays_rx():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(('127.0.0.1', a.rays_in))
    while True:
        d = s.recv(65536)
        try:
            m = json.loads(d)
        except ValueError:
            continue
        with lock:
            state['live'] = m; state['live_t'] = time.time()


def debug_rx():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(('127.0.0.1', a.debug_in))
    while True:
        d = s.recv(65536)
        with lock:
            if d[:2] == b'\xff\xd8':                     # JPEG: the camera view
                state['jpg'] = d; state['jpg_t'] = time.time()
            else:
                try:
                    state['sl'] = json.loads(d); state['sl_t'] = time.time()
                except ValueError:
                    pass


def pose_rx():
    """Raw pose datagrams (/pose/<cam>/<i>: 1, then 65 joints x (x, y, z, conf) in the camera
    frame, +Y up): the body joints, kept per person slot, for drawing before any filtering."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(('127.0.0.1', a.pose_in))
    while True:
        d = s.recv(65536)
        try:
            addr, vals = parse_osc(d)
        except (ValueError, struct.error, UnicodeDecodeError):
            continue
        if not addr.startswith('/pose/') or len(vals) < 1 + 17 * 4:
            continue
        J = [[round(v, 4) for v in vals[1 + 4 * i:5 + 4 * i]] for i in range(17)]
        with lock:
            state['pose'][addr] = dict(J=J, t=time.time())


def hand_status():
    try:
        st = json.load(open(a.status))
        if time.time() - st.get('t', 0) > 2:
            return None
        return dict(pose_age=st.get('pose_age'),
                    people=[dict(id=p['id'], nj=p.get('nj'), point=p.get('point'), up=p.get('glow')) for p in st.get('people', [])])
    except (OSError, ValueError, KeyError):
        return None


rays_out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
rays_dst = (a.rays_out.rsplit(':', 1)[0], int(a.rays_out.rsplit(':', 1)[1]))


def snapshot():
    now = time.time()
    with lock:
        cfg = config()
        names = sorted(set(cfg) | set(state['lights']), key=lambda n: (len(n), n))
        lights = {}
        for n in names:
            c = dict(DEFAULT_LIGHT)
            if cfg_cache['endpoints'] == 'direct':      # Neal's direct addresses (searchlights.py: ENDPOINT_DEFAULTS)
                c.update(az_span=-180.0, el_span=180.0)
            c.update(cfg.get(n, {}))
            lights[n] = dict(cfg=c, **state['lights'].get(n, {}))
        live = state['live'] if state['live_t'] and now - state['live_t'] < 0.5 else None
        dbg = dict(cam_age=now - state['jpg_t'] if state['jpg_t'] else None,
                   sl=state['sl'] if state['sl_t'] and now - state['sl_t'] < 1.0 else None,
                   rays=live, hand=None,
                   pose=[v['J'] for v in state['pose'].values() if now - v['t'] < 0.3])
    dbg['hand'] = hand_status()
    with lock:
        return dict(t=now, lights=lights, osc_src=state['osc_src'], debug=dbg,
                    osc_age=now - state['osc_t'] if state['osc_t'] else None,
                    live=live['people'] if live else [], live_frame=live.get('frame') if live else None)


class H(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == '/login':
            nxt = (parse_qs(urlsplit(self.path).query).get('next') or ['/settings'])[0]
            return self.login_page(nxt if nxt.startswith('/') else '/settings')
        if path == '/logout':
            self.send_response(303); self.send_header('Location', '/')
            self.send_header('Set-Cookie', 'd2l_session=; Path=/; Max-Age=0'); self.send_header('Content-Length', '0'); self.end_headers()
            return
        if path == '/api/whoami':
            return self.reply_json(200, dict(login_required=auth_rec() is not None, logged_in=logged_in(self.headers)))
        if path == '/settings' and not logged_in(self.headers):
            self.send_response(303); self.send_header('Location', '/login?next=/settings'); self.send_header('Content-Length', '0'); self.end_headers()
            return
        if self.path in ('/', '/index.html', '/settings'):
            body = open(SETTINGS_HTML if self.path == '/settings' else HTML, 'rb').read()
            self.send_response(200); self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
        elif self.path.startswith('/cam.jpg'):
            with lock:
                body = state['jpg']
            if not body:
                return self.send_error(404)
            self.send_response(200); self.send_header('Content-Type', 'image/jpeg'); self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
        elif self.path == '/api/settings':
            self.reply_json(200, settings_json())
        elif self.path == '/events':
            self.send_response(200); self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-cache'); self.end_headers()
            try:
                while True:
                    self.wfile.write(b'data: ' + json.dumps(snapshot()).encode() + b'\n\n'); self.wfile.flush()
                    time.sleep(1 / 30)
            except (BrokenPipeError, ConnectionResetError):
                pass
        elif self.client_address[0].startswith('192.168.4.'):
            # a phone on the setup access point (wifi_fallback.sh) checking for internet: send it to
            # the settings page, which makes it show the captive-portal sign-in
            self.send_response(302); self.send_header('Location', 'http://192.168.4.1/settings')
            self.send_header('Cache-Control', 'no-store'); self.send_header('Content-Length', '0'); self.end_headers()
        else:
            self.send_error(404)

    def reply_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code); self.send_header('Content-Type', 'application/json'); self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)

    def login_page(self, nxt, err=''):
        body = (LOGIN_PAGE % dict(host=html.escape(socket.gethostname()), next=html.escape(nxt, quote=True),
                                  err='<div class="err">%s</div>' % html.escape(err) if err else '')).encode()
        self.send_response(401 if err else 200); self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Cache-Control', 'no-store'); self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_POST(self):
        if self.path == '/login':
            f = parse_qs(self.rfile.read(min(int(self.headers.get('Content-Length', 0)), 4096)).decode('utf-8', 'replace'))
            nxt = (f.get('next') or ['/settings'])[0]
            nxt = nxt if nxt.startswith('/') and not nxt.startswith('//') else '/settings'
            if auth_rec() and check_password((f.get('user') or [''])[0].strip(), (f.get('password') or [''])[0]):
                self.send_response(303); self.send_header('Location', nxt); self.send_header('Set-Cookie', make_cookie())
                self.send_header('Content-Length', '0'); self.end_headers()
            else:
                time.sleep(1.0)                               # slow down guessing
                self.login_page(nxt, 'Wrong username or password.')
            return
        if self.path in ('/api/settings', '/tune', '/virtual') and not logged_in(self.headers):
            return self.reply_json(401, dict(ok=False, message='log in first', login='/login?next=/settings'))
        if self.path == '/api/settings':
            try:
                body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
                self.reply_json(200, dict(ok=True, message=save_settings(body)))
            except ValueError as e:
                self.reply_json(400, dict(ok=False, message=str(e)))
            except (OSError, subprocess.SubprocessError) as e:
                self.reply_json(500, dict(ok=False, message='could not save: %s' % e))
            return
        if self.path == '/tune':                         # live settings for searchlights.py (it saves them)
            try:
                t = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
                tune = {k: (bool(v) if k in ('swap', 'flip_az') else float(v)) for k, v in t.items() if k in ('el_offset', 'swap', 'flip_az')}
                if isinstance(t.get('az_offset'), dict):
                    tune['az_offset'] = {str(n): float(o) for n, o in t['az_offset'].items()}
                rays_out.sendto(json.dumps(dict(tune=tune)).encode(), rays_dst)
            except (ValueError, OSError, TypeError, AttributeError):
                pass
            self.send_response(204); self.end_headers()
            return
        if self.path != '/virtual':
            return self.send_error(404)
        try:
            m = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
            m['t'] = time.time(); m['frame'] = 'W'
            rays_out.sendto(json.dumps(m).encode(), rays_dst)
        except (ValueError, OSError):
            pass
        self.send_response(204); self.end_headers()


for f in (osc_rx, rays_rx, debug_rx, pose_rx):
    threading.Thread(target=f, daemon=True).start()
host, port = a.http.rsplit(':', 1)
srv = ThreadingHTTPServer((host, int(port)), H); srv.daemon_threads = True
print('searchlight_preview: http://%s:%s/  (virtual person -> %s:%d, config %s)' % (
    'localhost' if host == '0.0.0.0' else host, port, rays_dst[0], rays_dst[1], a.config), flush=True)
try:
    srv.serve_forever()
except KeyboardInterrupt:
    pass
