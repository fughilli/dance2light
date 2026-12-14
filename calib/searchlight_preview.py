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
import argparse, json, os, socket, struct, threading, time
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
a = ap.parse_args()

HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'searchlight_preview.html')
DEFAULT_LIGHT = dict(heading=0.0, az_center=0.5, az_span=180.0, el_zero=0.0, el_span=90.0, pos=None, arm='both')

lock = threading.Lock()
state = dict(lights={}, osc_src=None, osc_t=None, live=None, live_t=None, jpg=None, jpg_t=None, sl=None, sl_t=None, pose={})
cfg_cache = dict(mtime=None, lights={})


def config():
    try:
        mt = os.path.getmtime(a.config)
        if mt != cfg_cache['mtime']:
            cfg_cache['lights'] = json.load(open(a.config)).get('lights', {})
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
        if len(parts) != 2 or parts[1] not in ('raw_azimuth', 'raw_elevation') or not vals:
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
            c = dict(DEFAULT_LIGHT); c.update(cfg.get(n, {}))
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
        if self.path in ('/', '/index.html'):
            body = open(HTML, 'rb').read()
            self.send_response(200); self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
        elif self.path.startswith('/cam.jpg'):
            with lock:
                body = state['jpg']
            if not body:
                return self.send_error(404)
            self.send_response(200); self.send_header('Content-Type', 'image/jpeg'); self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
        elif self.path == '/events':
            self.send_response(200); self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-cache'); self.end_headers()
            try:
                while True:
                    self.wfile.write(b'data: ' + json.dumps(snapshot()).encode() + b'\n\n'); self.wfile.flush()
                    time.sleep(1 / 30)
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_error(404)

    def do_POST(self):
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
