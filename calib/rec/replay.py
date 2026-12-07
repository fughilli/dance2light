#!/usr/bin/env python3
"""Replay a recording (record.py) through the pipeline, beside the live show, touching nothing of it.

    replay.py REC [--mode full|demo|pose] [--speed 1.0] [--from S] [--secs S] [--out DIR]

  full: recorded Kinect frames -> replay shm (/run/kinect-replay/X.shm) -> a second pose service
        -> a second hand_demo; the recorded stylus stream and lighthouse relay replies are fed
        to it at their recorded times.
  demo: the recorded pose datagrams (udp 9100) straight into a second hand_demo (deterministic
        input: same poses as live, so only the demo's own behaviour differs).
  pose: Kinect frames -> pose service only.

Every output lands in OUT (default REC/replay-<stamp>): fixture datagrams (the demo's --sink),
timing events, preview tags, music features, pose datagrams, each with its arrival time, in
out.bin (records: f64 time, u16 channel, u32 length, bytes; see CHANNELS) plus the child
processes' logs. analyse.py compares a replay with the live recording.

Ports used (live uses 9xxx): 19100 pose (19101: a copy captured), 19102 preview, 19103 stylus, 19104 features,
19106 timing, 19200 relay, 19300 fixture sink.
"""
import argparse, json, os, select, shutil, socket, struct, subprocess, sys, threading, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CW, CH, DW, DH, HDR = 1920, 1080, 512, 424, 256
NPX = DW * DH
IR_OFF = HDR + CW * CH * 4 + DW * DH * 4
PTS_OFF = HDR + CW * CH * 4 + DW * DH * 12
MAP_OFF = PTS_OFF + DW * DH * 16
REC_BYTES = HDR + NPX * 4 * 3
PY = '/var/lib/ci-sensing/py'
CHANNELS = {'pose': 19101, 'preview': 19102, 'features': 19104, 'tel': 19106, 'sink': 19300}


# ------------------------------------------------------------------ pcap
def read_pcap(path):
    """-> list of (t, src ip, src port, dst ip, dst port, payload) for every IPv4 UDP packet."""
    out = []
    with open(path, 'rb') as f:
        gh = f.read(24)
        if len(gh) < 24:
            return out
        magic = struct.unpack('<I', gh[:4])[0]
        en = '<' if magic in (0xa1b2c3d4, 0xa1b23c4d) else '>'
        nano = magic in (0xa1b23c4d, 0x4d3cb2a1)
        link = struct.unpack(en + 'I', gh[20:24])[0]
        while True:
            ph = f.read(16)
            if len(ph) < 16:
                break
            ts, tf, incl, orig = struct.unpack(en + 'IIII', ph)
            d = f.read(incl)
            t = ts + tf * (1e-9 if nano else 1e-6)
            if link == 1:
                if len(d) < 14:
                    continue
                et = struct.unpack('>H', d[12:14])[0]; o = 14
                if et == 0x8100:
                    et = struct.unpack('>H', d[16:18])[0]; o = 18
                if et != 0x0800:
                    continue
            elif link == 113:            # linux cooked
                o = 16
            elif link == 276:
                o = 20
            else:
                o = 0
            ip = d[o:]
            if len(ip) < 20 or ip[0] >> 4 != 4 or ip[9] != 17:
                continue
            ihl = (ip[0] & 15) * 4
            frag = struct.unpack('>H', ip[6:8])[0]
            if frag & 0x1fff:            # later fragments: skip (first fragment kept, truncated)
                continue
            src = socket.inet_ntoa(ip[12:16]); dst = socket.inet_ntoa(ip[16:20])
            udp = ip[ihl:]
            sp, dp, ln = struct.unpack('>HHH', udp[:6])
            out.append((t, src, sp, dst, dp, udp[8:ln] if ln >= 8 else udp[8:]))
    return out


# ------------------------------------------------------------------ Kinect frames -> replay shm
class KinectReplay:
    def __init__(self, rec, cam, shm_dir):
        self.cam = cam
        self.idx = np.loadtxt(os.path.join(rec, 'kinect_%s.idx' % cam), ndmin=2)
        self.bin = np.memmap(os.path.join(rec, 'kinect_%s.bin' % cam), np.uint8, 'r')
        self.rays = np.load(os.path.join(rec, 'rays_%s.npy' % cam))
        size = os.path.getsize('/run/kinect/%s.shm' % cam) if os.path.exists('/run/kinect/%s.shm' % cam) else MAP_OFF + NPX * 4
        os.makedirs(shm_dir, exist_ok=True)
        self.path = os.path.join(shm_dir, '%s.shm' % cam)
        with open(self.path, 'wb') as f:
            f.truncate(size)
        self.m = np.memmap(self.path, np.uint8, 'r+')
        self.seq = 0
        self.pts = np.zeros((DH, DW, 4), np.float32)

    def times(self):
        return self.idx[:, 0]

    def write(self, i, shift):
        o = int(self.idx[i, 2])
        r = self.bin[o:o + REC_BYTES]
        hdr = np.array(r[:HDR])
        for off in (24, 128, 144):          # recorded unix times -> replay time
            v = np.frombuffer(hdr.tobytes(), np.float64, 1, off)[0]
            if v > 0:
                hdr[off:off + 8] = np.frombuffer(np.float64(v + shift).tobytes(), np.uint8)
        z = np.frombuffer(r[HDR + NPX * 4:HDR + NPX * 8].tobytes(), np.float32).reshape(DH, DW)
        ok = z > 0.001
        P = self.pts
        P[..., 0] = np.where(ok, self.rays[..., 0] * z, 0.0)
        P[..., 1] = np.where(ok, self.rays[..., 1] * z, 0.0)
        P[..., 2] = np.where(ok, z, 0.0)
        P[..., 3] = ok
        m = self.m
        self.seq += 1
        hdr[8:16] = np.frombuffer(np.uint64(self.seq * 2 + 1).tobytes(), np.uint8)
        m[8:16] = hdr[8:16]                                  # odd: writing
        m[16:HDR] = hdr[16:HDR]; m[0:8] = hdr[0:8]
        m[IR_OFF:IR_OFF + NPX * 4] = r[HDR:HDR + NPX * 4]
        m[PTS_OFF:PTS_OFF + NPX * 16] = P.view(np.uint8).reshape(-1)
        m[MAP_OFF:MAP_OFF + NPX * 4] = r[HDR + NPX * 8:]
        m[8:16] = np.frombuffer(np.uint64(self.seq * 2 + 2).tobytes(), np.uint8)   # even: complete


# ------------------------------------------------------------------ output capture
class Capture:
    def __init__(self, path):
        self.f = open(path, 'wb')
        self.lock = threading.Lock()
        self.socks = {}
        for name, port in CHANNELS.items():
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
            s.bind(('127.0.0.1', port)); s.setblocking(False)
            self.socks[s] = list(CHANNELS).index(name)
        self.stop = threading.Event()
        self.n = {}
        self.pose_ready = threading.Event()
        self.th = threading.Thread(target=self.run, daemon=True); self.th.start()

    def run(self):
        while not self.stop.is_set():
            r, _, _ = select.select(list(self.socks), [], [], 0.05)
            for s in r:
                while True:
                    try:
                        d = s.recv(65536)
                    except BlockingIOError:
                        break
                    t = time.time(); ch = self.socks[s]
                    with self.lock:
                        self.f.write(struct.pack('<dHI', t, ch, len(d)) + d)
                    self.n[ch] = self.n.get(ch, 0) + 1
                    if ch == list(CHANNELS).index('tel') and b'"s": "pose"' in d:
                        self.pose_ready.set()

    def close(self):
        self.stop.set(); self.th.join(2); self.f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec')
    ap.add_argument('--mode', default='full', choices=['full', 'demo', 'pose'])
    ap.add_argument('--speed', type=float, default=1.0)
    ap.add_argument('--from', dest='t_from', type=float, default=0.0, help='start this many s into the recording')
    ap.add_argument('--secs', type=float, default=0.0, help='replay at most this long (recording time; 0 = all)')
    ap.add_argument('--out', default='')
    ap.add_argument('--code', default='', help='directory with hand_demo.py etc. (default: the live calib dir); '
                                                'pose code: <code>/../pose or the snapshot')
    ap.add_argument('--pose-code', default='', help='directory with pose_service.py (default: the snapshot)')
    ap.add_argument('--demo-args', default='', help='extra hand_demo arguments')
    a = ap.parse_args()
    rec = a.rec.rstrip('/')
    meta = json.load(open(os.path.join(rec, 'meta.json')))
    out = a.out or os.path.join(rec, 'replay-' + time.strftime('%H%M%S') + '-' + a.mode)
    os.makedirs(out, exist_ok=True)
    code = a.code or '/var/lib/ci-sensing/calib'
    pose_code = a.pose_code or os.path.join(rec, 'snapshot', 'pose')
    units = open(os.path.join(rec, 'snapshot', 'units.txt')).read()
    print('replay', rec, 'mode', a.mode, '->', out, flush=True)

    # recorded datagrams
    lo = read_pcap(os.path.join(rec, 'lo.pcap'))
    print('lo.pcap: %d UDP datagrams' % len(lo), flush=True)
    rec_t0 = meta['t0'] + a.t_from
    rec_t1 = meta['t1'] if not a.secs else min(meta['t1'], rec_t0 + a.secs)
    lo = [p for p in lo if rec_t0 <= p[0] <= rec_t1]
    # the live demo's relay socket: the port the relay (9200) answers to
    relay_back = [p for p in lo if p[2] == 9200 and p[1] == '127.0.0.1' and p[4] not in (9200,)]
    stylus = [p for p in lo if p[4] == 9103 and p[3] == '127.0.0.1']
    poses = [p for p in lo if p[4] == 9100 and p[3] == '127.0.0.1']
    print('in window: %d pose, %d stylus, %d relay replies' % (len(poses), len(stylus), len(relay_back)), flush=True)

    # the demo's config: the live command line, inputs and outputs redirected
    procs = []
    logs = []
    tmp = os.path.join(out, 'run'); os.makedirs(tmp, exist_ok=True)
    cap = Capture(os.path.join(out, 'out.bin'))
    if a.mode in ('full', 'demo'):
        argv = None
        for line in units.splitlines():
            if 'hand_demo.py' in line and 'argv[]=' in line:
                argv = line.split('argv[]=')[1].split(' ;')[0].split()
                break
        if argv is None:
            sys.exit('no hand_demo command line in the snapshot')
        argv = argv[argv.index(next(x for x in argv if x.endswith('hand_demo.py'))) + 1:]
        shutil.copy(os.path.join(rec, 'snapshot', 'demo', 'planes.json'), os.path.join(tmp, 'planes.json')) \
            if os.path.exists(os.path.join(rec, 'snapshot', 'demo', 'planes.json')) else None
        for fz in ('fuse_offset_A.json', 'fuse_offset_B.json'):
            src = os.path.join(rec, 'snapshot', 'demo', fz)
            if os.path.exists(src):
                shutil.copy(src, os.path.join(tmp, fz))
        demo = [PY, os.path.join(code, 'hand_demo.py')] + argv + [
            '--listen', '19100', '--stylus-port', '19103', '--relay', '127.0.0.1:19200',
            '--features', '127.0.0.1:19104', '--tel', '127.0.0.1:19106', '--preview', '127.0.0.1:19102',
            '--sink', '127.0.0.1:19300', '--status', os.path.join(tmp, 'status.json'),
            '--shm', os.path.join(tmp, 'pose_splanc.shm'), '--live-calib', os.path.join(tmp, 'live'),
            '--planes', os.path.join(tmp, 'planes.json'), '--fuse-file', os.path.join(tmp, 'fuse_offset_%s.json'),
            '--kinect-shm', '/run/kinect-replay/%s.shm' if a.mode == 'full' else '/run/kinect/%s.shm'] + a.demo_args.split()
        lg = open(os.path.join(out, 'hand_demo.log'), 'w'); logs.append(lg)
        procs.append(subprocess.Popen(demo, cwd=code, stdout=lg, stderr=subprocess.STDOUT))
        open(os.path.join(out, 'hand_demo.cmd'), 'w').write(' '.join(demo))
    kin = []
    if a.mode in ('full', 'pose'):
        kin = [KinectReplay(rec, c, '/run/kinect-replay') for c in ('A', 'B') if os.path.exists(os.path.join(rec, 'kinect_%s.idx' % c))]
        for k in kin:                                # a first frame in place before the pose service opens it
            k.write(0, time.time() - k.times()[0])
        pose = [PY, os.path.join(pose_code, 'pose_service.py')] + sum([['--shm', k.path] for k in kin], []) + [
            '--source', 'ir', '--osc', '127.0.0.1:19100', '--osc', '127.0.0.1:19101', '--telemetry', '127.0.0.1:19106', '--report', '10']
        lg = open(os.path.join(out, 'pose_service.log'), 'w'); logs.append(lg)
        procs.append(subprocess.Popen(pose, cwd=pose_code, stdout=lg, stderr=subprocess.STDOUT))
        open(os.path.join(out, 'pose_service.cmd'), 'w').write(' '.join(pose))
        print('waiting for the pose service to load its engines...', flush=True)
        t_w = time.time()
        while time.time() - t_w < 120:                # ready: its log says the engines are up, or it sends
            if cap.pose_ready.is_set():
                break
            for k in kin:                             # keep feeding frame 0 so it has something to chew
                k.write(0, time.time() - k.times()[0])
            time.sleep(0.1)
        print('pose service up after %.0f s' % (time.time() - t_w), flush=True)
    if a.mode == 'demo':
        time.sleep(3.0)                               # the demo's own start-up (imports, calibration)

    # schedule: (recorded time, kind, payload)
    ev = []
    if a.mode in ('full', 'demo'):
        ev += [(p[0], 1, p[5]) for p in stylus]
        ev += [(p[0], 2, p[5]) for p in relay_back]
    if a.mode == 'demo':
        ev += [(p[0], 3, p[5]) for p in poses]
    ev.sort(key=lambda e: (e[0], e[1]))
    print('%d events over %.1f s of recording' % (len(ev), rec_t1 - rec_t0), flush=True)

    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    relay = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    relay.bind(('127.0.0.1', 19200)); relay.setblocking(False)
    demo_rsock = [None]
    relay_in = open(os.path.join(out, 'relay_in.bin'), 'wb')    # what the demo sent its tracked lamp
    start = time.time() + 0.5
    shift = start - rec_t0 / 1.0                       # recorded time -> wall time (speed 1)
    late = []
    sent = {0: 0, 1: 0, 2: 0, 3: 0}
    k_late = []

    def play_kinect(k):                    # each camera on its own thread: a frame write takes a few ms
        for i, t in enumerate(k.times()):
            if not rec_t0 <= t <= rec_t1:
                continue
            when = start + (t - rec_t0) / a.speed
            d = when - time.time()
            if d > 0:
                time.sleep(d)
            k_late.append(time.time() - when)
            k.write(i, when - t)
            sent[0] += 1
    kth = [threading.Thread(target=play_kinect, args=(k,), daemon=True) for k in kin]
    for th in kth:
        th.start()
    try:
        for t, kind, payload in ev:
            when = start + (t - rec_t0) / a.speed
            while True:
                now = time.time()
                try:
                    while True:
                        d, addr = relay.recvfrom(65536)
                        demo_rsock[0] = addr
                        relay_in.write(struct.pack('<dI', now, len(d)) + d)
                except BlockingIOError:
                    pass
                if now >= when:
                    break
                time.sleep(min(0.0005, when - now))
            late.append(time.time() - when)
            if kind == 1:
                tx.sendto(payload, ('127.0.0.1', 19103))
            elif kind == 2:
                if demo_rsock[0] is not None:
                    relay.sendto(payload, demo_rsock[0])
            elif kind == 3:
                tx.sendto(payload, ('127.0.0.1', 19100))
            sent[kind] += 1
    except KeyboardInterrupt:
        pass
    for th in kth:
        th.join()
    time.sleep(1.0)
    for p in procs:
        p.terminate()
    for p in procs:
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            p.kill()
    cap.close(); relay_in.close()
    for lg in logs:
        lg.close()
    L = np.array(late) * 1e3 if late else np.zeros(1)
    info = dict(rec=rec, mode=a.mode, speed=a.speed, t_from=a.t_from, start=start, rec_t0=rec_t0, rec_t1=rec_t1,
                shift=start - rec_t0, sent={'kinect': sent[0], 'stylus': sent[1], 'relay': sent[2], 'pose': sent[3]},
                captured={list(CHANNELS)[k]: v for k, v in cap.n.items()},
                schedule_late_ms=dict(median=float(np.median(L)), p99=float(np.percentile(L, 99)), max=float(L.max())))
    if k_late:
        KL = np.array(k_late) * 1e3
        info['kinect_late_ms'] = dict(median=float(np.median(KL)), p99=float(np.percentile(KL, 99)), max=float(KL.max()))
    json.dump(info, open(os.path.join(out, 'replay.json'), 'w'), indent=1)
    print(json.dumps(info, indent=1), flush=True)


if __name__ == '__main__':
    main()
