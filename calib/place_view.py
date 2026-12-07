#!/usr/bin/env python3
"""Full-screen prompter for the lamp placements (Kinect registration + joint station solve).

Per placement, on its own:
  PLACE      (amber)  move the lamp to a new spot and leave it
  SETTLING   (teal)   it has stopped moving; waiting a few seconds
  FINDING    (blue)   lights the lamp and finds it in each Kinect's colour image
  SURVEYING  (blue)   Gray-code survey from each camera that sees it (survey_runner.py)
  RECORDING  (purple) 40 s of the lamp's raw tracker (p4_wifi_rec.py) for the station solve
  DONE       (green)  move the lamp to the next spot
  MOVED      (red)    it moved mid-placement: put it down again (the placement restarts)

Stillness comes from the lamp's own tracker (T_WF through the lh_world relay): a placement
starts once the pose has changed < 15 mm / 1 deg over 3 s. Outputs in --out:
  P<n>_<cam>.json / _survey.npz (surveys), P<n>.rec.gz (+ .log) (recording), placements.json.

    place_view.py --lamp 192.168.100.168 --first 2 [--port 8792]
"""
import argparse, json, os, socket, struct, subprocess, sys, threading, time
import numpy as np
import cv2
import td_splanc as ts
from survey_runner import LighthouseListener

ap = argparse.ArgumentParser()
ap.add_argument('--lamp', required=True)
ap.add_argument('--relay', default='127.0.0.1:9200')
ap.add_argument('--first', type=int, default=1, help='number of the first placement')
ap.add_argument('--out', default='/var/lib/ci-sensing/out/w2')
ap.add_argument('--map', default='/var/lib/ci-sensing/calib/pixielamp2_map.csv')
ap.add_argument('--cams', default='A,B')
ap.add_argument('--level', type=float, default=0.35)
ap.add_argument('--record-s', type=float, default=40)
ap.add_argument('--port', type=int, default=8792)
ap.add_argument('--start-here', action='store_true', help='survey the lamp where it is now (no move needed first)')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
RELAY = (a.relay.split(':')[0], int(a.relay.split(':')[1]))
PY = '/var/lib/ci-sensing/py'
HERE = os.path.dirname(os.path.abspath(__file__))

S = dict(need_move=not a.start_here, last_pose=None, state='PLACE', n=a.first, msg='', detail='', done=[], cams={}, t=time.time())
try:                                        # keep the history across restarts
    S['done'] = json.load(open(os.path.join(a.out, 'placements.json')))
    if S['done'] and S['done'][-1].get('pose'):
        S['last_pose'] = np.array(S['done'][-1]['pose'])
        S['n'] = max(a.first, S['done'][-1]['n'] + 1)
except (OSError, ValueError):
    pass
lock = threading.Lock()


def set_state(state, msg='', detail=''):
    with lock:
        S.update(state=state, msg=msg, detail=detail, t=time.time())
    print(time.strftime('%H:%M:%S'), 'P%d' % S['n'], state, msg, detail, flush=True)


# ---- the lamp's pose (stillness)
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); sock.bind(('0.0.0.0', 0))
lh = LighthouseListener(sock); lh.start(); lh.recording = True


def keepalive():
    while True:
        sock.sendto(ts.osc_msg('/radius', [0.08]), RELAY)       # keeps us the relay's subscriber
        time.sleep(1.0)


threading.Thread(target=keepalive, daemon=True).start()


def motion(window=3.0, need=3):
    """(moved mm, turned deg) over the last `window` s, or None without poses."""
    now = time.time()
    xs = [m for t, m in list(lh.samples) if now - t <= window]
    if len(lh.samples) > 4000:
        del lh.samples[:2000]
    if len(xs) < need:
        return None
    p = np.array([m[:3, 3] for m in xs])
    R0 = xs[0][:3, :3] / np.cbrt(np.linalg.det(xs[0][:3, :3]))
    R1 = xs[-1][:3, :3] / np.cbrt(np.linalg.det(xs[-1][:3, :3]))
    ang = np.degrees(np.arccos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1)))
    return 1000 * float(np.ptp(p, axis=0).max()), float(ang)


def current_pose():
    xs = [m for t, m in list(lh.samples) if time.time() - t <= 6]
    return xs[-1] if xs else None


def far_from_last():
    """True once the lamp sits >= 20 cm or 20 deg from the last finished placement (or
    there is none). Carrying it, the tracker often loses lock, so moving() can't be relied on."""
    last = S.get('last_pose')
    cur = current_pose()
    if cur is None:
        return False
    if last is None:
        return True
    d = np.linalg.norm(cur[:3, 3] - last[:3, 3])
    R0 = last[:3, :3] / np.cbrt(np.linalg.det(last[:3, :3])); R1 = cur[:3, :3] / np.cbrt(np.linalg.det(cur[:3, :3]))
    ang = np.degrees(np.arccos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1)))
    return d > 0.20 or ang > 20


def still():
    # a still lamp only sends a few poses a second (it sends when the pose changes)
    m = motion(6.0, 2)
    return m is not None and m[0] < 15 and m[1] < 1.0


def moving():
    m = motion(1.5)
    return m is not None and (m[0] > 40 or m[1] > 3)


# ---- finding the lamp in each camera
shms = {}
for c in a.cams.split(','):
    s = ts.KinectShm()
    if s.open('/run/kinect/%s.shm' % c):
        shms[c] = s


def colour(s):
    for _ in range(3):
        g = s.grab_colour()
        if g is not None:
            return g[0]
        time.sleep(0.03)
    return None


def find_lamp():
    """Light the lamp fully, then dark: the brightest change in each camera is the lamp."""
    steps = dict(ts.survey_steps(250)[0])
    send = lambda addr, v: sock.sendto(ts.osc_msg(addr, v), RELAY)
    send('/mode', [1]); send('/slevel', [a.level])
    roi = {}
    imgs = {}
    for name in ('off', 'on', 'off2', 'on2'):
        send('/scode', steps['on' if name.startswith('on') else 'off'])
        time.sleep(0.6)
        imgs[name] = {c: colour(s) for c, s in shms.items()}
    send('/mode', [0])
    for c in shms:
        try:
            d = np.minimum(imgs['on'][c] - imgs['off'][c], imgs['on2'][c] - imgs['off2'][c])   # flicker-proof
        except TypeError:
            continue
        d = cv2.GaussianBlur(d, (0, 0), 6)
        _, mx, _, (x, y) = cv2.minMaxLoc(d)
        if mx < 12:
            continue
        r = 170
        roi[c] = (max(0, x - r), max(0, y - r), min(ts.CW, x + r), min(ts.CH, y + r), round(mx))
    return roi


# ---- the sequence
def run(cmd, timeout):
    p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=timeout)
    return p.stdout + p.stderr


def station_quality(rec):
    """Per base station (sync slot): sweeps and median sensors per sweep in the lamp's
    recording, from lh_live replaying it through the lighthouse timing stage."""
    p = subprocess.run(['/var/lib/ci-sensing/lhlive/target/release/lh_live', '--replay', rec], capture_output=True, text=True, timeout=120)
    sw, ids = {}, {}
    for line in p.stdout.splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get('type') == 'sweep':
            sw.setdefault(e['slot'], []).append(len(e['hits']))
        elif e.get('type') == 'station':
            ids[e['slot']] = e['id']
    out = {}
    for slot, n in sorted(sw.items()):
        n = sorted(n)
        out[str(ids.get(slot, 'slot %d' % slot))] = dict(sweeps=len(n), sensors=n[len(n) // 2], good=len(n) > 40 * a.record_s and n[len(n) // 2] >= 5)
    return out


def placement():
    n = S['n']
    tag = 'P%d' % n
    set_state('FINDING', 'finding the lamp in the cameras')
    roi = find_lamp()
    if not roi:
        set_state('MOVED', 'no camera sees the lamp', 'put it where at least one Kinect sees its LEDs'); return False
    cams = {}
    for c, (x0, y0, x1, y1, mx) in roi.items():
        if not still():
            set_state('MOVED', 'the lamp moved during the survey', 'set it down again'); return False
        set_state('SURVEYING', 'surveying from Kinect %s' % c, 'lamp at (%d, %d) in %s' % ((x0 + x1) // 2, (y0 + y1) // 2, c))
        out = run([PY, 'survey_runner.py', '--host', RELAY[0], '--port', str(RELAY[1]), '--shm', '/run/kinect/%s.shm' % c,
                   '--map', a.map, '--fixture', '%s_%s' % (tag, c), '--out', a.out, '--roi', '%d,%d,%d,%d' % (x0, y0, x1, y1),
                   '--level', str(a.level), '--frames', '6'], 180)
        line = [l for l in out.splitlines() if 'registered' in l or 'failed' in l]
        ok = bool(line) and 'registered' in line[-1]
        cams[c] = dict(ok=ok, line=(line[-1][:160] if line else out.strip()[-160:]))
    with lock:
        S['cams'] = cams
    if not any(v['ok'] for v in cams.values()):
        set_state('MOVED', 'no camera decoded the lamp', 'move it closer or turn its LEDs toward a Kinect'); return False
    if not still():
        set_state('MOVED', 'the lamp moved during the survey', 'set it down again'); return False
    set_state('RECORDING', 'recording the tracker, %d s' % a.record_s, "don't touch the lamp")
    rec = os.path.join(a.out, tag + '.rec.gz')
    p = subprocess.Popen([PY, 'p4_wifi_rec.py', a.lamp, rec, '--seconds', str(a.record_s)], cwd=HERE,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    while p.poll() is None:
        with lock:
            S['detail'] = '%d s left' % max(0, a.record_s - (time.time() - t0))
        if moving():
            p.terminate()
            set_state('MOVED', 'the lamp moved during the recording', 'set it down again'); return False
        time.sleep(0.25)
    tail = (p.stdout.read() or '').strip().splitlines()[-2:]
    set_state('RECORDING', 'checking what the tracker saw', '')
    try:
        q = station_quality(rec)
    except Exception as e:
        q = {'error': str(e)}
    with lock:
        S['done'].append(dict(n=n, cams=cams, rec=os.path.basename(rec), rec_note=' '.join(tail)[:200], stations=q, t=time.time()))
        json.dump(S['done'], open(os.path.join(a.out, 'placements.json'), 'w'), indent=1)
        S['n'] = n + 1
    return True


def loop():
    while True:
        # a new placement: the lamp settled somewhere new (>= 20 cm / 20 deg from the last one)
        while True:
            if still() and (far_from_last() or not S.get('need_move', True)):
                set_state('SETTLING', 'hold on…', 'checking it has stopped')
                time.sleep(3)
                if still():
                    break
            elif S['state'] not in ('DONE', 'PLACE') or (S['state'] == 'DONE' and not still()):
                set_state('PLACE', 'put the lamp in a new spot', 'vary the height and distance; both Kinects should see it')
            time.sleep(0.3)
        S['need_move'] = True
        try:
            ok = placement()
        except Exception as e:      # keep the prompter alive
            set_state('MOVED', 'error: %s' % e, 'set it down again'); ok = False
        if ok:
            S['last_pose'] = current_pose()
            if S['last_pose'] is not None:
                with lock:
                    S['done'][-1]['pose'] = S['last_pose'].tolist()
                    json.dump(S['done'], open(os.path.join(a.out, 'placements.json'), 'w'), indent=1)
            set_state('DONE', 'P%d done: move the lamp to the next spot' % (S['n'] - 1), '%d placements so far' % len(S['done']))
        else:
            S['need_move'] = False      # retry the same spot once it's still again
            time.sleep(2)


PAGE = r'''<!doctype html><html><head><meta charset="utf-8"><title>Lamp placements</title>
<style>html,body{margin:0;height:100%;font-family:system-ui;color:#fff;transition:background .3s}
.PLACE{background:#c77700}.SETTLING{background:#0f7f7f}.FINDING,.SURVEYING{background:#1a4fd6}
.RECORDING{background:#6a1fb0}.DONE{background:#1b7f3b}.MOVED{background:#b3261e}
#n{font-size:3vw;text-align:center;padding-top:4vh;opacity:.85}#big{font-size:8vw;font-weight:800;text-align:center;line-height:1.05;margin-top:2vh}
#sub{font-size:3.4vw;text-align:center;margin-top:2vh}#cams{font-size:1.7vw;text-align:center;margin-top:4vh;opacity:.9}
#log{font-size:1.6vw;text-align:center;margin-top:3vh;opacity:.85}</style></head><body class="PLACE">
<div id="n"></div><div id="big">…</div><div id="sub"></div><div id="live" style="font-size:2.4vw;text-align:center;margin-top:3vh;font-variant-numeric:tabular-nums"></div><div id="cams"></div><div id="log"></div>
<script>
const $=i=>document.getElementById(i);
const BIG={PLACE:'PLACE THE LAMP',SETTLING:'HOLD STILL',FINDING:'FINDING IT…',SURVEYING:'SURVEYING…',RECORDING:'RECORDING…',DONE:'MOVE TO NEXT SPOT',MOVED:'PUT IT DOWN AGAIN'};
async function poll(){try{const s=await (await fetch('state')).json();
 document.body.className=s.state;$('n').textContent='placement P'+s.n+(s.state=='DONE'?'':'');
 $('big').textContent=BIG[s.state]||s.state;$('sub').textContent=s.msg+(s.detail?' — '+s.detail:'');
 const L=s.live||{};
 $('live').innerHTML=L.tracking?`tracker ✔ ${L.poses.toFixed(1)} poses/s &nbsp; still to ${L.spread_mm??'–'} mm / ${L.turn_deg??'–'}° &nbsp; `+(L.from_last_m!=null?`${L.from_last_m} m from the last spot (need 0.2)`:'')
   :'tracker: <b>no pose</b> — it has lost lock (or is being carried); it usually relocks within ~10 s once set down';
 $('live').innerHTML+=`<div style="font-size:1.4vw;opacity:.7">${L.clock}</div>`;
 $('cams').innerHTML=Object.entries(s.cams||{}).map(([c,v])=>`Kinect ${c}: ${v.ok?'✔':'✘'} ${v.line}`).join('<br>');
 $('log').innerHTML='done: '+(s.done.map(d=>'P'+d.n+' ('+Object.entries(d.cams).filter(([c,v])=>v.ok).map(([c])=>c).join('+')+')').join(', ')||'none yet')+
  (s.done.length?'<br>last: '+Object.entries(s.done[s.done.length-1].stations||{}).map(([k,v])=>`station ${k} ${v.good?'✔':'⚠'} ${v.sweeps} sweeps, ${v.sensors} sensors`).join(' &nbsp; ')+
   (Object.values(s.done[s.done.length-1].stations||{}).filter(v=>v.good).length<2?' — <b>weak: the tracker needs a clearer view of both stations</b>':''):'');
}catch(e){$('big').textContent='(no connection)';} setTimeout(poll,300);}
poll();</script></body></html>'''


import http.server, socketserver


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *x):
        pass

    def do_GET(self):
        if self.path.startswith('/state'):
            with lock:
                out = {k: v for k, v in S.items() if k != 'last_pose'}
            cur = current_pose()
            m = motion(6.0, 2)
            live = dict(poses=sum(1 for t, _ in list(lh.samples) if time.time() - t <= 2) / 2.0,
                        tracking=cur is not None)
            if m:
                live.update(spread_mm=round(m[0], 1), turn_deg=round(m[1], 2))
            last = S.get('last_pose')
            if cur is not None and last is not None:
                live['from_last_m'] = round(float(np.linalg.norm(cur[:3, 3] - last[:3, 3])), 2)
            live['clock'] = time.strftime('%H:%M:%S')
            out['live'] = live
            body, ct = json.dumps(out).encode(), 'application/json'
        elif self.path in ('/', '/index.html'):
            body, ct = PAGE.encode(), 'text/html'
        else:
            self.send_error(404); return
        self.send_response(200); self.send_header('Content-Type', ct); self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)


class Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


threading.Thread(target=loop, daemon=True).start()
print('serving http://127.0.0.1:%d' % a.port, flush=True)
Srv(('127.0.0.1', a.port), H).serve_forever()
