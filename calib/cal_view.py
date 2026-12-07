#!/usr/bin/env python3
"""Full-screen guide for the stylus station calibration.

The page colour says what the base stations see of the stylus right now (from lh_live's
per-station sweep hits): red = no station, amber = one station, green = both. When the
stylus has been still for HOLD seconds while both stations see it (lhd's stillness), the
page turns blue: MOVE TO THE NEXT SPOT. Below: spots done, and lhd's solve against the
gates (both stations solved, up_error < 0.02 rad, rms < 1 mm, 5+ scenes).

Runs alongside lh_world.py (which runs lhd and writes /run/lh/world.json).
    cal_view.py [--port 8791]   ->  ssh -L 8791:127.0.0.1:8791 root@box
"""
import argparse, collections, http.server, json, socketserver, subprocess, threading, time

ap = argparse.ArgumentParser()
ap.add_argument('--lhlive', default='/var/lib/ci-sensing/lhlive/target/release/lh_live')
ap.add_argument('--world', default='/run/lh/world.json')
ap.add_argument('--port', type=int, default=8791)
ap.add_argument('--hold', type=float, default=6.0)
a = ap.parse_args()

lock = threading.Lock()
sweeps = collections.deque()            # (t, slot, axis, n_sensors)
slot_id = {}
spots = []                              # times a spot was completed
state = dict(green_still_since=None, done_this_still=False)


def reader():
    while True:
        p = subprocess.Popen([a.lhlive], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        for line in p.stdout:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            now = time.time()
            with lock:
                if e.get('type') == 'sweep':
                    sweeps.append((now, e['slot'], e['axis'], len(e['hits'])))
                    while sweeps and now - sweeps[0][0] > 2:
                        sweeps.popleft()
                elif e.get('type') == 'station':
                    slot_id[e['slot']] = e['id']
        p.wait(); time.sleep(1)


def status():
    now = time.time()
    with lock:
        sw = [s for s in sweeps if now - s[0] <= 1.0]
        ids = dict(slot_id)
    per = {}
    for slot in (0, 1):
        h = [s for s in sw if s[1] == slot and s[2] == 0]
        v = [s for s in sw if s[1] == slot and s[2] == 1]
        nh = sorted(s[3] for s in h); nv = sorted(s[3] for s in v)
        med = lambda x: x[len(x) // 2] if x else 0
        ok = len(h) >= 15 and len(v) >= 15 and med(nh) >= 4 and med(nv) >= 4
        per[slot] = dict(id=ids.get(slot), h=len(h), v=len(v), sensors=min(med(nh), med(nv)), ok=ok)
    seen = sum(1 for s in per.values() if s['ok'])
    try:
        w = json.load(open(a.world))
    except (OSError, ValueError):
        w = {}
    still = (w.get('still') or {}).get('still', False)
    colour = ['red', 'amber', 'green'][seen]
    with lock:
        if colour == 'green' and still:
            if state['green_still_since'] is None:
                state['green_still_since'] = now
            held = now - state['green_still_since']
            if held >= a.hold and not state['done_this_still']:
                state['done_this_still'] = True
                spots.append(now)
        else:
            state['green_still_since'] = None
            held = 0.0
            if not still:
                state['done_this_still'] = False
        move = state['done_this_still']
        n_spots = len(spots)
    cal = w.get('calibrated') or {}
    sts = cal.get('stations') or []
    gates = dict(
        both_stations=len(sts) >= 2,
        up_error=bool(sts) and all((s.get('up_error') or 9) < 0.02 for s in sts),
        rms=bool(sts) and all((s.get('rms') or 9) < 0.001 for s in sts),
        scenes=(cal.get('scenes') or 0) >= 5)
    return dict(colour='blue' if move else colour, seen=seen, per=per, still=still, held=round(held, 1), hold=a.hold,
                spots=n_spots, cal=dict(reason=cal.get('reason'), scenes=cal.get('scenes'), age=round(now - cal['t']) if cal.get('t') else None,
                                         stations=[dict(id=s['id'], rms_mm=round(1000 * (s.get('rms') or 0), 2),
                                                        up_deg=round(57.2958 * (s.get('up_error') or 0), 2)) for s in sts]),
                skipped=w.get('skipped'), gates=gates, passed=all(gates.values()))


PAGE = r'''<!doctype html><html><head><meta charset="utf-8"><title>Station calibration</title>
<style>
html,body{margin:0;height:100%;font-family:system-ui;color:#fff;transition:background .25s}
.red{background:#b3261e}.amber{background:#c77700}.green{background:#1b7f3b}.blue{background:#1a4fd6}
#big{font-size:9vw;font-weight:800;text-align:center;padding-top:8vh;line-height:1.05}
#sub{font-size:3.2vw;text-align:center;margin-top:2vh;opacity:.95}
#bar{height:3vh;background:rgba(255,255,255,.25);margin:3vh 10vw;border-radius:2vh;overflow:hidden}
#fill{height:100%;width:0;background:#fff}
#st{display:flex;justify-content:center;gap:5vw;font-size:2.6vw;margin-top:2vh}
.s{padding:1vh 2vw;border-radius:1vh;background:rgba(0,0,0,.25)}
#cal{font-size:2vw;text-align:center;margin-top:3vh;opacity:.95}
.ok{color:#b9ffcb}.no{color:#ffd0c9}
</style></head><body class="red">
<div id="big">…</div><div id="sub"></div><div id="bar"><div id="fill"></div></div>
<div id="st"></div><div id="cal"></div>
<script>
const $=i=>document.getElementById(i);
async function poll(){try{const s=await (await fetch('state')).json();
 document.body.className=s.colour;
 const B={red:'NO STATION SEES IT',amber:'ONLY ONE STATION',green:s.still?'HOLD STILL…':'BOTH STATIONS — SET IT DOWN',blue:'MOVE TO THE NEXT SPOT'};
 $('big').textContent=B[s.colour];
 $('sub').textContent=s.colour=='blue'?`spot ${s.spots} done — pick it up and move`:
   s.colour=='green'?(s.still?`${s.held.toFixed(1)} / ${s.hold} s`:'sensors up, both stations in view, then leave it'):
   s.colour=='amber'?'turn or move it until both stations see it':'point its sensors at the stations';
 $('fill').style.width=(s.colour=='blue'?100:Math.min(100,100*s.held/s.hold))+'%';
 $('st').innerHTML=[0,1].map(k=>{const p=s.per[k];return `<div class="s">station ${p.id||'slot '+k}: ${p.ok?'✔':'✘'} ${p.h}+${p.v} sweeps/s, ${p.sensors} sensors</div>`}).join('');
 const g=s.gates,c=s.cal;
 $('cal').innerHTML=`spots done: <b>${s.spots}</b> &nbsp;|&nbsp; lhd solve: ${c.reason||'none yet'}, ${c.scenes??0} scenes `+
  (c.stations||[]).map(x=>`[${x.id}: rms ${x.rms_mm} mm, tilt ${x.up_deg}°]`).join(' ')+'<br>'+
  ['both_stations','up_error','rms','scenes'].map(k=>`<span class="${g[k]?'ok':'no'}">${g[k]?'✔':'✘'} ${({both_stations:'both stations solved',up_error:'tilt < 1.1°',rms:'rms < 1 mm',scenes:'5+ scenes'})[k]}</span>`).join(' &nbsp; ')+
  (s.passed?' &nbsp; <b>— PASSES, tell Claude</b>':'')+(s.skipped?`<br><small>last skipped solve: ${s.skipped.why}</small>`:'');
}catch(e){$('big').textContent='(no connection)';} setTimeout(poll,250);}
poll();
</script></body></html>'''


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *x):
        pass

    def do_GET(self):
        if self.path.startswith('/state'):
            body, ct = json.dumps(status()).encode(), 'application/json'
        elif self.path in ('/', '/index.html'):
            body, ct = PAGE.encode(), 'text/html'
        else:
            self.send_error(404); return
        self.send_response(200)
        self.send_header('Content-Type', ct); self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)


class Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


threading.Thread(target=reader, daemon=True).start()
print('serving http://127.0.0.1:%d' % a.port, flush=True)
Srv(('127.0.0.1', a.port), H).serve_forever()
