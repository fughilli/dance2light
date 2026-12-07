#!/usr/bin/env python3
"""Record everything the live show sees and does, for offline replay (see replay.py).

    record.py [--secs 180] [--out /var/lib/ci-sensing/rec/<stamp>]

Into the output directory:
  kinect_A.bin, kinect_B.bin   every depth/IR frame of each Kinect bridge, lossless: per frame
                               the 256 B shm header (timestamps, counters, intrinsics), IR f32,
                               point z f32 (x, y are rebuilt from per-pixel rays, see rays_*.npy;
                               w = z > 0.001) and the depth->colour map i32. Index: kinect_*.idx
                               (recorder time, depth count, byte offset). No colour image (the
                               pipeline never uses it).
  rays_A.npy, rays_B.npy       x/z and y/z per pixel, taken from a live point cloud at start
  points_ref_*.npy             one full live point cloud per camera, to verify the rebuild
  lo.pcap, wlan.pcap           every packet on loopback and on the Wi-Fi (pose OSC, stylus /
                               lighthouse data, the relay, timing events, music features, fixture
                               egress, lamp consoles), kernel timestamps; tailscale excluded
  sys.jsonl                    every 0.25 s: per-CPU and per-process/thread CPU, memory, UDP
                               counters (SndbufErrors...), Wi-Fi interface counters; every 1 s:
                               GPU (nvidia-smi), Wi-Fi station stats (iw), demo status.json
  tv/*.jpg                     the TV preview at 4 fps (half size)
  journal.txt                  the system journal over the recording
  snapshot/                    code and calibration files in use (calib/*.py, pose/, demo/,
                               lighthouse calibration, planes), and the units' command lines
"""
import argparse, glob, json, os, shutil, signal, subprocess, sys, threading, time
import numpy as np

CW, CH, DW, DH, HDR = 1920, 1080, 512, 424, 256
IR_OFF = HDR + CW * CH * 4 + DW * DH * 4
PTS_OFF = HDR + CW * CH * 4 + DW * DH * 12
MAP_OFF = PTS_OFF + DW * DH * 16
NPX = DW * DH
REC_BYTES = HDR + NPX * 4 * 3          # header, IR, z, cmap


def kinect_recorder(cam, out, stop, stats):
    try:
        _kinect_recorder(cam, out, stop, stats)
    except Exception as e:
        import traceback
        stats['ERROR_' + cam] = repr(e); traceback.print_exc()


def _kinect_recorder(cam, out, stop, stats):
    path = '/run/kinect/%s.shm' % cam
    m = np.memmap(path, np.uint8, 'r')
    u64 = lambda o: int(np.frombuffer(m, np.uint64, 1, o)[0])
    # rays from a live cloud: x/z, y/z per pixel (constant: the bridge's ray tables)
    for _ in range(200):
        s0 = u64(8)
        if not s0 & 1:
            pts = np.frombuffer(m, np.float32, NPX * 4, PTS_OFF).reshape(DH, DW, 4).copy()
            if u64(8) == s0:
                break
        time.sleep(0.005)
    np.save(os.path.join(out, 'points_ref_%s.npy' % cam), pts)
    fx, fy, cx, cy = np.frombuffer(m, np.float32, 4, 44)
    c = np.arange(DW); r = np.arange(DH)
    rx = ((c + 0.5 - cx) / fx).astype(np.float32); ry = ((r + 0.5 - cy) / fy).astype(np.float32)
    rays = np.stack([np.broadcast_to(rx[None, :], (DH, DW)), np.broadcast_to(-ry[:, None], (DH, DW))], -1).astype(np.float32)
    ok = pts[..., 3] > 0.5
    err = float(np.abs(rays[ok] * pts[ok][:, 2:3] - pts[ok][:, :2]).max()) if ok.any() else -1
    np.save(os.path.join(out, 'rays_%s.npy' % cam), rays)
    stats['ray_err_' + cam] = err
    f = open(os.path.join(out, 'kinect_%s.bin' % cam), 'wb', buffering=16 << 20)
    idx = open(os.path.join(out, 'kinect_%s.idx' % cam), 'w')
    last = u64(16); n = 0; off = 0; torn = 0
    buf = np.empty(REC_BYTES, np.uint8)
    while not stop.is_set():
        dc = u64(16)
        if dc == last:
            time.sleep(0.0007); continue
        for _ in range(20):
            s0 = u64(8)
            if s0 & 1:
                time.sleep(0.0003); continue
            t = time.time()
            buf[:HDR] = m[:HDR]
            buf[HDR:HDR + NPX * 4] = m[IR_OFF:IR_OFF + NPX * 4]
            z = np.frombuffer(m, np.float32, NPX * 4, PTS_OFF)[2::4]
            buf[HDR + NPX * 4:HDR + NPX * 8] = np.ascontiguousarray(z).view(np.uint8)
            buf[HDR + NPX * 8:] = m[MAP_OFF:MAP_OFF + NPX * 4]
            if u64(8) == s0:
                break
            torn += 1
        else:
            continue
        dc2 = int(np.frombuffer(buf, np.uint64, 1, 16)[0])
        if dc2 - last > 1:
            stats['skipped_' + cam] = stats.get('skipped_' + cam, 0) + dc2 - last - 1
        last = dc2
        f.write(buf.tobytes())
        idx.write('%.6f %d %d\n' % (t, dc2, off))
        off += REC_BYTES; n += 1
        stats['frames_' + cam] = n
    stats['torn_' + cam] = torn
    f.close(); idx.close()


def procs():
    """pid -> short name for the processes worth watching."""
    out = {}
    for d in glob.glob('/proc/[0-9]*'):
        try:
            cmd = open(d + '/cmdline', 'rb').read().replace(b'\0', b' ').decode(errors='replace')
        except OSError:
            continue
        for key in ('kinect_bridge', 'pose_service', 'hand_demo', 'lh_world', 'lhd', 'fixture_music', 'preview.py',
                    'lamp_console', 'record.py', 'Xorg', 'tcpdump', 'pipewire', 'pulseaudio'):
            if key in cmd:
                arg = ''
                if 'kinect_bridge' in cmd and '--file' in cmd:
                    arg = cmd.split('--file')[1].split()[0].split('/')[-1]
                out[int(d.split('/')[-1])] = key + (':' + arg if arg else '')
                break
    return out


def sys_sampler(out, stop):
    f = open(os.path.join(out, 'sys.jsonl'), 'w')
    tick = os.sysconf('SC_CLK_TCK')
    P = procs(); t_p = time.time(); t_slow = 0.0
    while not stop.is_set():
        t = time.time()
        if t - t_p > 5:
            P = procs(); t_p = t
        rec = dict(t=t, cpu=[l.split()[:8] for l in open('/proc/stat') if l.startswith('cpu')])
        pr = {}
        for pid, name in P.items():
            try:
                th = {}
                for td in glob.glob('/proc/%d/task/*' % pid):
                    s = open(td + '/stat').read()
                    rest = s[s.rindex(')') + 2:].split()
                    comm = s[s.index('(') + 1:s.rindex(')')]
                    th[td.split('/')[-1]] = [comm, int(rest[11]) + int(rest[12]), rest[0], int(rest[36]) if len(rest) > 36 else 0]
                st = open('/proc/%d/statm' % pid).read().split()
                pr[pid] = dict(name=name, rss=int(st[1]) * 4096, th=th)
            except (OSError, ValueError, IndexError):
                continue
        rec['proc'] = pr; rec['tick'] = tick
        rec['snmp'] = [l.split() for l in open('/proc/net/snmp') if l.startswith('Udp')]
        rec['dev'] = [l.split() for l in open('/proc/net/dev') if 'wlp5s0' in l or 'lo:' in l]
        try:
            rec['softnet'] = open('/proc/net/softnet_stat').read().split('\n')[:12]
        except OSError:
            pass
        if t - t_slow >= 1.0:
            t_slow = t
            try:
                rec['gpu'] = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,utilization.memory,memory.used,clocks.sm,temperature.gpu,power.draw',
                                             '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=2).stdout.strip()
                rec['iw'] = subprocess.run(['iw', 'dev', 'wlp5s0', 'station', 'dump'], capture_output=True, text=True, timeout=2).stdout
                rec['iwlink'] = subprocess.run(['iw', 'dev', 'wlp5s0', 'link'], capture_output=True, text=True, timeout=2).stdout
                rec['status'] = json.load(open('/run/demo/status.json'))
            except Exception as e:
                rec['slow_err'] = repr(e)
        f.write(json.dumps(rec) + '\n')
        stop.wait(max(0.0, 0.25 - (time.time() - t)))
    f.close()


def tv_grabber(out, stop, stats):
    d = os.path.join(out, 'tv'); os.makedirs(d, exist_ok=True)
    try:
        from PIL import ImageGrab
    except Exception as e:
        stats['tv_err'] = repr(e); return
    n = 0
    while not stop.is_set():
        t = time.time()
        try:
            im = ImageGrab.grab(xdisplay=':0')
            im.resize((im.width // 2, im.height // 2)).save(os.path.join(d, '%.3f.jpg' % t), quality=70)
            n += 1
        except Exception as e:
            stats['tv_err'] = repr(e)
        stats['tv_frames'] = n
        stop.wait(max(0.0, 0.25 - (time.time() - t)))


def snapshot(out):
    s = os.path.join(out, 'snapshot'); os.makedirs(s, exist_ok=True)
    for src in ['/var/lib/ci-sensing/calib', '/var/lib/ci-sensing/demo']:
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(s, os.path.basename(src)), ignore=shutil.ignore_patterns('*.bin', '*.npy', '*.pcap', '__pycache__', 'rec', '*.jpg', '*.png', '*.log'), dirs_exist_ok=True)
    for g in ['/var/lib/ci-sensing/lh_*.json', '/var/lib/ci-sensing/*.json', '/run/demo/*.json']:
        for p in glob.glob(g):
            shutil.copy(p, s)
    try:
        ps = subprocess.run(['systemctl', 'show', '-p', 'ExecStart', '-p', 'Environment', 'hand-demo', 'lh-world', 'pose-service',
                             'fixture-music', 'lamp-console', 'kinect-bridge-A', 'kinect-bridge-B', 'tv-preview'], capture_output=True, text=True).stdout
        open(os.path.join(s, 'units.txt'), 'w').write(ps)
        pose = subprocess.run(['systemctl', 'show', '-p', 'ExecStart', '--value', 'pose-service'], capture_output=True, text=True).stdout
        for tok in pose.split():
            if tok.endswith('pose_service.py'):
                shutil.copytree(os.path.dirname(tok), os.path.join(s, 'pose'), dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns('*.onnx', '*.engine', '*.trt', '__pycache__'))
                break
    except Exception as e:
        open(os.path.join(s, 'snapshot_err.txt'), 'w').write(repr(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--secs', type=float, default=180)
    ap.add_argument('--out', default='')
    ap.add_argument('--cams', default='A,B')
    a = ap.parse_args()
    out = a.out or '/var/lib/ci-sensing/rec/' + time.strftime('%Y%m%d-%H%M%S')
    os.makedirs(out, exist_ok=True)
    print('recording to', out, flush=True)
    snapshot(out)
    stop = threading.Event(); stats = {}
    t0 = time.time()
    caps = [subprocess.Popen(['tcpdump', '-i', 'lo', '-s', '0', '-B', '65536', '-n', '-w', os.path.join(out, 'lo.pcap')], stderr=subprocess.DEVNULL),
            subprocess.Popen(['tcpdump', '-i', 'wlp5s0', '-s', '0', '-B', '65536', '-n', '-w', os.path.join(out, 'wlan.pcap'),
                              'not', 'udp', 'port', '41641'], stderr=subprocess.DEVNULL)]
    ths = [threading.Thread(target=kinect_recorder, args=(c, out, stop, stats), daemon=True) for c in a.cams.split(',')]
    ths += [threading.Thread(target=sys_sampler, args=(out, stop), daemon=True),
            threading.Thread(target=tv_grabber, args=(out, stop, stats), daemon=True)]
    for t in ths:
        t.start()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        while time.time() - t0 < a.secs and not stop.is_set():
            time.sleep(1.0)
            el = time.time() - t0
            print('%5.0f s  %s' % (el, ' '.join('%s=%s' % kv for kv in sorted(stats.items()))), flush=True)
    except KeyboardInterrupt:
        pass
    stop.set()
    for t in ths:
        t.join(timeout=5)
    for p in caps:
        p.send_signal(signal.SIGINT)
    for p in caps:
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
    t1 = time.time()
    j = subprocess.run(['journalctl', '--since', '@%d' % int(t0 - 5), '--until', '@%d' % int(t1 + 2), '--no-pager', '-o', 'short-iso-precise'],
                       capture_output=True, text=True).stdout
    open(os.path.join(out, 'journal.txt'), 'w').write(j)
    json.dump(dict(t0=t0, t1=t1, stats=stats, rec_bytes=REC_BYTES, layout='header256 + ir f32 + z f32 + cmap i32 (512x424)'),
              open(os.path.join(out, 'meta.json'), 'w'), indent=1)
    print('done:', out, json.dumps(stats), flush=True)
    os.system('du -sh %s' % out)


if __name__ == '__main__':
    main()
