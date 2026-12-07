#!/usr/bin/env python3
"""Live view of what a wired Vive tracker sees, next to what the Kinects see.

Runs lh_live (per-sensor sweep hits from the tracker on this box's USB) and serves
http://127.0.0.1:8790 (tunnel it: ssh -L 8790:127.0.0.1:8790 root@box):
  - each Kinect's colour image, a few fps
  - per base station (sync slot): every sensor's hits as (horizontal, vertical) sweep
    angles over the last second. All candidate pulses are kept: a sensor hit twice in
    one sweep shows two points, the second usually a reflection
  - the same hits overlaid on a Kinect image (the Kinects sit on the stations), after
    you click the lamp to anchor the overlay
  - rates: sweeps/s per station and axis, multi-hit fraction, lock losses

    lh_view.py [--lhlive PATH] [--shm /run/kinect/A.shm --shm /run/kinect/B.shm]
"""
import argparse, collections, http.server, io, json, os, socketserver, subprocess, sys, threading, time
import numpy as np
import cv2
import td_splanc as ts

ap = argparse.ArgumentParser()
ap.add_argument('--lhlive', default='/var/lib/ci-sensing/lhlive/target/release/lh_live')
ap.add_argument('--shm', action='append', default=[])
ap.add_argument('--port', type=int, default=8790)
ap.add_argument('--window', type=float, default=1.0, help='s of hits shown')
ap.add_argument('--log', default='/var/lib/ci-sensing/out/lh_live.jsonl')
a = ap.parse_args()
if not a.shm:
    a.shm = [p for p in ('/run/kinect/A.shm', '/run/kinect/B.shm') if os.path.exists(p)]

lock = threading.Lock()
S = dict(device=None, stations={}, events=collections.deque(maxlen=40),
         sweeps=collections.deque(), started=time.time(), lines=0, stderr=collections.deque(maxlen=10))
# pending horizontal sweep per slot, to pair with the next vertical one
pend = {}


def reader():
    logf = open(a.log, 'a')
    while True:
        p = subprocess.Popen([a.lhlive], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        threading.Thread(target=lambda: [S['stderr'].append(l.strip()) for l in p.stderr], daemon=True).start()
        for line in p.stdout:
            logf.write(line)
            try:
                e = json.loads(line)
            except ValueError:
                continue
            now = time.time()
            with lock:
                S['lines'] += 1
                k = e.get('type')
                if k == 'sweep':
                    S['sweeps'].append((now, e['slot'], e['axis'], e['hits']))
                    while S['sweeps'] and now - S['sweeps'][0][0] > 10:
                        S['sweeps'].popleft()
                elif k == 'device':
                    S['device'] = e if e.get('state') == 'connected' else None
                    S['events'].append((now, 'device ' + e.get('state', '')))
                elif k == 'station':
                    S['stations'][e['slot']] = e
                else:
                    S['events'].append((now, '%s %s' % (k, e.get('reason', e.get('inliers', e.get('slot', ''))))))
        S['events'].append((time.time(), 'lh_live exited %s' % p.wait()))
        time.sleep(1)


def state():
    now = time.time()
    with lock:
        sw = list(S['sweeps'])
        out = dict(device=S['device'] is not None, serial=(S['device'] or {}).get('serial'),
                   stations={str(k): v for k, v in S['stations'].items()},
                   events=[(round(now - t, 1), m) for t, m in S['events']][-15:], stderr=list(S['stderr']))
    rates, multi, pts = {}, {}, {}
    last = {}
    for t, slot, axis, hits in sw:
        key = '%d%s' % (slot, 'HV'[axis & 1])
        if now - t <= 5:
            rates[key] = rates.get(key, 0) + 0.2
            n = len(hits); m = sum(1 for h in hits if len(h[1]) > 1)
            mm = multi.setdefault(key, [0, 0]); mm[0] += m; mm[1] += n
        if now - t <= a.window:
            # pair each vertical sweep with the latest horizontal of the same slot
            if axis & 1 == 0:
                last[slot] = (t, hits)
            elif slot in last and t - last[slot][0] < 0.04:
                hx = {h[0]: h[1] for h in last[slot][1]}
                for s, cands in hits:
                    if s in hx:
                        for ax_, _ in hx[s]:
                            for ay_, _ in cands:
                                pts.setdefault(str(slot), []).append(
                                    [s, round(ax_, 5), round(ay_, 5), int(len(hx[s]) > 1 or len(cands) > 1)])
    out['rates'] = {k: round(v, 1) for k, v in sorted(rates.items())}
    out['multi'] = {k: round(v[0] / max(v[1], 1), 3) for k, v in multi.items()}
    out['sensors_seen'] = {}
    for t, slot, axis, hits in sw:
        if now - t <= 1:
            out['sensors_seen'].setdefault('%d%s' % (slot, 'HV'[axis & 1]), set()).update(h[0] for h in hits)
    out['sensors_seen'] = {k: sorted(v) for k, v in out['sensors_seen'].items()}
    out['pts'] = pts
    return out


shms = []
for p in a.shm:
    s = ts.KinectShm()
    if s.open(p):
        shms.append((os.path.basename(p).split('.')[0], s))


def jpeg(i):
    name, s = shms[i]
    col = np.frombuffer(s.m, np.uint8, ts.CW * ts.CH * 4, ts.HDR).reshape(ts.CH, ts.CW, 4)
    img = cv2.resize(col[..., :3], (960, 540), interpolation=cv2.INTER_AREA)
    img = cv2.convertScaleAbs(img, alpha=2.5, beta=10)          # the shop is dark
    return cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()


PAGE = r'''<!doctype html><html><head><meta charset="utf-8"><title>Tracker light view</title>
<style>
body{font:13px system-ui;background:#111;color:#ddd;margin:12px}
h2{font-size:15px;margin:10px 0 4px}
.row{display:flex;gap:14px;flex-wrap:wrap}
.cam{position:relative}
.cam canvas{position:absolute;left:0;top:0}
.cam img,.cam canvas{width:960px;height:540px}
.plot{background:#000;border:1px solid #333}
table{border-collapse:collapse}td,th{padding:2px 8px;border-bottom:1px solid #333;text-align:right}
.ctl label{margin-right:10px}
code{color:#9cf}
</style></head><body>
<div class="row">
 <div>
  <h2>Kinect <select id="cam"></select> — click the lamp to anchor station <select id="anchorSlot"><option>0</option><option>1</option></select></h2>
  <div class="cam"><img id="img"><canvas id="ov" width="960" height="540"></canvas></div>
  <div class="ctl">
   <label>overlay scale (px/rad·540/1080) <input id="scale" type="range" min="200" max="900" value="540"></label>
   <label>roll° <input id="roll" type="range" min="-30" max="30" value="0" step="0.5"></label>
   <label><input type="checkbox" id="flipx">flip H</label><label><input type="checkbox" id="flipy" checked>flip V</label>
  </div>
  <div>Overlay: each sensor hit of the anchored station drawn where the Kinect would see that direction (the Kinect sits on the station; roughly, until registered). Solid = a sensor's single hit in a sweep; <b style="color:#f50">ring</b> = the sensor saw that sweep twice or more (a reflection candidate).</div>
 </div>
 <div>
  <h2>Sweep angles per base station (last second)</h2>
  <canvas id="p0" class="plot" width="380" height="300"></canvas><br>
  <canvas id="p1" class="plot" width="380" height="300"></canvas>
 </div>
</div>
<div class="row">
 <div><h2>Rates</h2><table id="rates"></table><div id="stations"></div></div>
 <div><h2>Events (s ago)</h2><pre id="events"></pre></div>
</div>
<script>
const $=id=>document.getElementById(id);
let cams=[],anchor={0:null,1:null},center={0:null,1:null},last=null;
fetch('cams').then(r=>r.json()).then(c=>{cams=c;c.forEach((n,i)=>{let o=document.createElement('option');o.value=i;o.text=n;$('cam').appendChild(o)});tick();});
function tick(){ $('img').src='cam/'+$('cam').value+'?'+Date.now(); }
$('img').onload=()=>setTimeout(tick,150);$('img').onerror=()=>setTimeout(tick,1000);
$('ov').onclick=e=>{const r=e.target.getBoundingClientRect();const s=+$('anchorSlot').value;
  anchor[s]=[e.clientX-r.left,e.clientY-r.top]; center[s]=last&&median(last.pts[s]||[]);};
function median(p){ if(!p.length)return null; const xs=p.map(q=>q[1]).sort((a,b)=>a-b),ys=p.map(q=>q[2]).sort((a,b)=>a-b);
  return [xs[xs.length>>1],ys[ys.length>>1]]; }
const COL=i=>`hsl(${(i*47)%360},90%,60%)`;
function plot(cv,pts,slot){const g=cv.getContext('2d');g.clearRect(0,0,cv.width,cv.height);
  const W=cv.width,H=cv.height,sc=W/2.2; g.strokeStyle='#333';g.beginPath();g.moveTo(W/2,0);g.lineTo(W/2,H);g.moveTo(0,H/2);g.lineTo(W,H/2);g.stroke();
  g.fillStyle='#888';g.fillText('station slot '+slot+'  (H angle →, V angle ↑, ±60°)',6,12);
  for(const [s,x,y,m] of pts){const px=W/2+x*sc,py=H/2-y*sc; g.fillStyle=COL(s);
    if(m){g.strokeStyle='#f50';g.beginPath();g.arc(px,py,4,0,7);g.stroke();} else g.fillRect(px-1.5,py-1.5,3,3);}
  const c=median(pts); if(c){g.strokeStyle='#fff';g.strokeRect(W/2+c[0]*sc-6,H/2-c[1]*sc-6,12,12);}}
function overlay(st){const g=$('ov').getContext('2d');g.clearRect(0,0,960,540);
  const s=+$('anchorSlot').value, A=anchor[s], C=center[s]; if(!A||!C){g.fillStyle='#ff0';g.fillText('click the lamp in the image to anchor station '+s,10,20);return;}
  const k=+$('scale').value, r=$('roll').value*Math.PI/180, fx=$('flipx').checked?-1:1, fy=$('flipy').checked?-1:1;
  for(const [sn,x,y,m] of (st.pts[s]||[])){ let dx=(Math.tan(x)-Math.tan(C[0]))*k*fx, dy=(Math.tan(y)-Math.tan(C[1]))*k*fy;
    const u=A[0]+dx*Math.cos(r)-dy*Math.sin(r), v=A[1]+dx*Math.sin(r)+dy*Math.cos(r);
    if(m){g.strokeStyle='#f50';g.beginPath();g.arc(u,v,5,0,7);g.stroke();} else {g.fillStyle=COL(sn);g.fillRect(u-2,v-2,4,4);} }
  g.strokeStyle='#0f0';g.beginPath();g.arc(A[0],A[1],10,0,7);g.stroke();}
async function poll(){try{const st=await (await fetch('state')).json(); last=st;
  plot($('p0'),st.pts['0']||[],0); plot($('p1'),st.pts['1']||[],1); overlay(st);
  let h='<tr><th>sweep</th><th>/s</th><th>multi-hit</th><th>sensors (last 1 s)</th></tr>';
  for(const k of Object.keys(st.rates)) h+=`<tr><td>${k}</td><td>${st.rates[k]}</td><td>${(100*(st.multi[k]||0)).toFixed(1)}%</td><td>${(st.sensors_seen[k]||[]).length}</td></tr>`;
  $('rates').innerHTML=(st.device?'<tr><td colspan=4 style="text-align:left">tracker '+st.serial+' connected</td></tr>':'<tr><td colspan=4 style="color:#f80">no tracker on the box USB</td></tr>')+h;
  $('stations').innerHTML=Object.entries(st.stations).map(([k,v])=>`slot ${k}: station ${v.id} mode ${'ABC'[v.mode]} accel ${v.accel}`).join('<br>');
  $('events').textContent=st.events.map(e=>e[0]+'  '+e[1]).join('\n')+'\n'+st.stderr.join('\n');
 }catch(e){} setTimeout(poll,200);}
poll();
</script></body></html>'''


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *x):
        pass

    def send(self, body, ctype):
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p = self.path.split('?')[0]
        if p == '/':
            self.send(PAGE.encode(), 'text/html')
        elif p == '/state':
            self.send(json.dumps(state()).encode(), 'application/json')
        elif p == '/cams':
            self.send(json.dumps([n for n, _ in shms]).encode(), 'application/json')
        elif p.startswith('/cam/'):
            try:
                self.send(jpeg(int(p[5:])), 'image/jpeg')
            except (ValueError, IndexError):
                self.send_error(404)
        else:
            self.send_error(404)


class Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


threading.Thread(target=reader, daemon=True).start()
print('serving http://127.0.0.1:%d (cameras: %s)' % (a.port, ', '.join(n for n, _ in shms)), flush=True)
Srv(('127.0.0.1', a.port), H).serve_forever()
