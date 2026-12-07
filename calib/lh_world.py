#!/usr/bin/env python3
"""One persistent lighthouse world (W) for the lamps and the Kinects.

Runs lhd (Watchman dongle + stylus on this box's USB) with a saved station calibration,
and keeps the P4 lamp in lhd's world by sending it the stations (/lh/station) every second.

The P4 sends its poses to whichever host:port last sent it OSC, so every local tool talks
to the lamp THROUGH this process: send OSC to 127.0.0.1:9200 instead of <lamp>:9000. This
process forwards it from its own socket, and relays what the lamp sends back to every
local sender heard from in the last 10 s. (Station messages then never steal the pose
stream from a survey.)

Also writes /run/lh/world.json: stations, stylus pose, lamp state, for viewers.

    lh_world.py --lamp 192.168.100.168 [--calibration /var/lib/ci-sensing/lh_calibration.json]

Calibrating the stations (once, or after a station moves): start with --fresh, then set
the stylus down still in 3-5 places both stations see, ~5 s each; lhd logs `calibrated`
and saves the file. Later starts load it (W is then the same across reboots).
"""
import argparse, json, os, select, socket, struct, subprocess, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument('--lamp', action='append', required=True, help='P4 lamp IP (repeatable)')
ap.add_argument('--lhd', default='/var/lib/ci-sensing/lhlive/target/release/lhd')
ap.add_argument('--calibration', default='/var/lib/ci-sensing/lh_calibration.json')
ap.add_argument('--fresh', action='store_true', help='solve the stations afresh (ignore the saved file)')
ap.add_argument('--master', default='', help='copy this calibration over --calibration before each lhd start (lhd saves into --calibration; the master stays fixed)')
ap.add_argument('--port', type=int, default=9200)
ap.add_argument('--record', default='', help='also record lhd raw traffic to this .rec.gz')
ap.add_argument('--state', default='/run/lh/world.json')
ap.add_argument('--freeze', default='/var/lib/ci-sensing/lh_frozen.json', help='once this file exists, its stations are sent and lhd updates are ignored (delete it to follow lhd again)')
ap.add_argument('--min-stations', type=int, default=2, help='send nothing to the lamps until lhd has solved this many')
a = ap.parse_args()


def pad(b):
    return b + b'\0' * (4 - len(b) % 4)


def osc(addr, *args):
    tags = ',' + ''.join('i' if isinstance(v, int) else 'f' for v in args)
    out = pad(addr.encode()) + pad(tags.encode())
    for v in args:
        out += struct.pack('>i', v) if isinstance(v, int) else struct.pack('>f', v)
    return out


def osc_addr(data):
    return data[:data.index(b'\0')].decode('ascii', 'replace') if b'\0' in data else ''


S = dict(stations={}, stylus=None, calibrated=None, log=[], lamp={}, started=time.time())
lock = threading.Lock()


def log(msg):
    print(msg, flush=True)
    with lock:
        S['log'] = (S['log'] + ['%.0f %s' % (time.time(), msg)])[-30:]


pose_out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def run_lhd():
    while True:
        if a.master and os.path.exists(a.master):
            import shutil
            shutil.copyfile(a.master, a.calibration)
        args = [a.lhd, '--calibration', a.calibration]
        if os.path.exists(a.calibration) and not a.fresh:
            args.append('--load-calibration')
        if a.record:
            args += ['--record', a.record]
        log('starting ' + ' '.join(args))
        p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            try:
                e = json.loads(line)
            except ValueError:
                log('lhd: ' + line.strip()[:200]); continue
            k = e.get('type')
            with lock:
                if k == 'calibrated':
                    S['stations'] = {str(s['id']): (s['p'], s['q']) for s in e.get('stations', [])}
                    S['n_calibrated'] = S.get('n_calibrated', 0) + 1
                    S['calibrated'] = dict(t=time.time(), reason=e.get('reason'), scenes=e.get('scenes'), dropped=e.get('dropped'),
                                           stations=[dict(id=s['id'], rms=s.get('rms'), up_error=s.get('up_error')) for s in e.get('stations', [])])
                elif k == 'device' and ('normals_head' in e or 'sensors_head' in e):
                    S.setdefault('devices', {})[e.get('serial') or e.get('name', '?')] = {x: y for x, y in e.items() if x != 'type'}
                elif k == 'station_dropped':
                    S['stations'].pop(str(e.get('id')), None)
                elif k == 'pose':
                    S['stylus'] = dict(t=time.time(), p=e.get('p'), q=e.get('q'), serial=e.get('serial'))
                    S.setdefault('poses', {})[e.get('serial') or '?'] = dict(t=time.time(), p=e.get('p'), q=e.get('q'))
                    try:                                  # live stylus stream for local demos
                        live = json.dumps(dict(t=time.time(), serial=e.get('serial'), p=e.get('p'), q=e.get('q'),
                                               dev_t=e.get('t'), v=e.get('v'), used=e.get('used'), gated=e.get('gated'))).encode()
                        pose_out.sendto(live, ('127.0.0.1', 9103))
                        pose_out.sendto(live, ('127.0.0.1', 9105))     # diagnostics tap
                    except OSError:
                        pass
                elif k == 'still':
                    S['still'] = dict(still=bool(e.get('still')), t=time.time())
                elif k == 'calibration_skipped':
                    S['skipped'] = dict(t=time.time(), reason=e.get('reason'), why=e.get('why'))
            if k in ('calibrated', 'calibration_skipped', 'stations_disagree', 'station_dropped', 'device', 'tracking', 'log', 'timing'):
                log('lhd %s: %s' % (k, json.dumps({x: y for x, y in e.items() if x not in ('type', 'cov', 'sensors_head', 'normals_head')})[:300]))
        log('lhd exited %s; restarting' % p.wait())
        time.sleep(2)


sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(('0.0.0.0', a.port))
lamps = [(ip, 9000) for ip in a.lamp]
subs = {}            # local (host, port) -> last heard


def station_feed():
    n = 0
    while True:
        with lock:
            st = dict(S['stations'])
            if os.path.exists(a.freeze):
                try:
                    st = {k: tuple(v) for k, v in json.load(open(a.freeze)).items()}
                except (ValueError, OSError):
                    pass
            elif len(st) >= a.min_stations and '--auto-freeze' in sys.argv:
                json.dump(st, open(a.freeze, 'w'), indent=1)
                log('froze %d stations -> %s' % (len(st), a.freeze))
            S['frozen'] = os.path.exists(a.freeze)
        if len(st) < a.min_stations:
            st = {}             # half a world is worse than the lamp's own: wait for all
        # Each station twice a second, spread out: back-to-back datagrams (amid the relayed
        # light traffic) lose the second one now and then, and a lamp forgets a station it
        # hasn't heard for 6 s, dropping its track.
        items = list(st.items())
        slots = max(2 * len(items), 1)
        for rep in range(2):
            for sid, (p, q) in items:
                msg = osc('/lh/station', int(sid), *[float(x) for x in p], *[float(x) for x in q])
                for l in lamps:
                    sock.sendto(msg, l)
                time.sleep(1.0 / slots)
        if not items:
            time.sleep(1.0)
        n += 1
        if True:
            with lock:
                S['now'] = time.time()
                os.makedirs(os.path.dirname(a.state), exist_ok=True)
                tmp = a.state + '.tmp'
                json.dump(S, open(tmp, 'w'))
                os.replace(tmp, a.state)


threading.Thread(target=run_lhd, daemon=True).start()
threading.Thread(target=station_feed, daemon=True).start()
log('relay on udp/%d -> %s' % (a.port, ', '.join(a.lamp)))
lamp_ips = set(a.lamp)
while True:
    data, src = sock.recvfrom(65536)
    now = time.time()
    if src[0] in lamp_ips:
        addr = osc_addr(data)
        if addr == '/lh/pose' and len(data) >= 44:
            with lock:
                S['lamp'][src[0]] = dict(t=now, usable=struct.unpack('>f', data[-32:-28])[0] > 0.5)
        for s, t in list(subs.items()):
            if now - t > 10:
                subs.pop(s, None)
            else:
                sock.sendto(data, s)
    elif src[0].startswith('127.'):
        subs[src] = now
        for l in lamps:
            sock.sendto(data, l)
