#!/usr/bin/env python3
"""Where do the tracker's poses go missing on the way back? Drives a P4 player with a
steady OSC stream (so it has a peer to send to) and compares, per console period:

  lamp side   [tracker] ... out N (fail F), poll gap max P ms, send gap max S ms
  box side    /lh/pose datagrams received on the driving socket, and their gaps

out-delta minus received = lost between the P4 and this box (SDIO relay, air, box).
send gap max (lamp) vs received gap max (box) says whether the stalls start on the lamp.

    pose_return_test.py --host 192.168.100.168 [--rate 30] [--secs 60]
"""
import argparse, re, socket, struct, threading, time
import numpy as np

OUT = re.compile(r'out (\d+) \(fail (\d+)\), poll gap max (\d+) ms, send gap max (\d+) ms')


def osc(addr, *vals):
    def s(x):
        b = x.encode()
        return b + b'\0' * (4 - len(b) % 4)
    return s(addr) + s(',' + 'f' * len(vals)) + struct.pack('>%df' % len(vals), *vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', required=True)
    ap.add_argument('--rate', type=float, default=30)
    ap.add_argument('--secs', type=float, default=60)
    a = ap.parse_args()
    lines = []                                    # (host time, out, fail, poll_gap, send_gap)

    def console():
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.settimeout(0.5)
        last = 0
        buf = ''
        while True:
            if time.time() - last > 30:
                s.sendto(b'hi', (a.host, 9001)); last = time.time()
            try:
                d, _ = s.recvfrom(8192)
            except socket.timeout:
                continue
            buf = (buf + d.decode('utf-8', 'replace'))[-4000:]
            for m in OUT.finditer(buf):
                lines.append((time.time(),) + tuple(int(g) for g in m.groups()))
            buf = buf[buf.rfind('\n') + 1:] if '\n' in buf else buf
    threading.Thread(target=console, daemon=True).start()

    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); tx.setblocking(False)
    msg = osc('/radius', 0.08)
    arr = []
    t0 = time.time(); nxt = t0
    while time.time() - t0 < a.secs:
        now = time.time()
        if now >= nxt:
            tx.sendto(msg, (a.host, 9000)); nxt += 1.0 / a.rate
        try:
            while True:
                d, _ = tx.recvfrom(2048)
                if d.startswith(b'/lh/pose'):
                    arr.append(time.time())
        except BlockingIOError:
            time.sleep(0.0005)
    arr = np.array(arr)
    L = [l for l in lines if t0 + 2 < l[0] < t0 + a.secs]
    print('drive %.0f Hz for %.0f s: box received %d /lh/pose (%.1f/s)' % (a.rate, a.secs, len(arr), len(arr) / a.secs))
    if len(L) >= 2:
        sent = L[-1][1] - L[0][1]
        got = int(((arr > L[0][0]) & (arr <= L[-1][0])).sum())
        span = L[-1][0] - L[0][0]
        print('between console lines (%.0f s): lamp sent %d (%.1f/s, fail %d), box received %d -> %.1f%% lost on the way back'
              % (span, sent, sent / span, L[-1][2] - L[0][2], got, 100 * (1 - got / max(sent, 1))))
        print('lamp per period: poll gap max %s ms; send gap max %s ms' % ([l[3] for l in L], [l[4] for l in L]))
    g = np.diff(arr) * 1000
    print('box receive gaps: p50 %.0f, p90 %.0f, p99 %.0f, max %.0f ms; gaps > 100 ms: %d'
          % (np.median(g), np.percentile(g, 90), np.percentile(g, 99), g.max(), int((g > 100).sum())))


if __name__ == '__main__':
    main()
