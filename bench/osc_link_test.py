#!/usr/bin/env python3
"""Wi-Fi OSC delivery test to one Splanc P4 player, using the player's own counters.

Sends one harmless OSC message (default: /radius 0.08, the effect's default) at a
series of rates. The player's UDP console (:9001) reports `[net] ... link rx=<frames>`
every few seconds; the rx delta per phase, minus the idle baseline, is what arrived.
The player also streams /lh/pose back to the sending socket; its inter-arrival
times show the return path's jitter and stalls.

    osc_link_test.py --host 192.168.100.168 [--rates 0,30,60,120,240] [--secs 15]
"""
import argparse, re, socket, struct, threading, time
import numpy as np


def osc(addr, *vals):
    def s(x):
        b = x.encode()
        return b + b'\0' * (4 - len(b) % 4)
    return s(addr) + s(',' + 'f' * len(vals)) + struct.pack('>%df' % len(vals), *vals)


class Console(threading.Thread):
    RX = re.compile(r'\[net\] t=(\d+) link rx=(\d+)/(\d+)B')

    def __init__(self, host):
        super().__init__(daemon=True)
        self.host, self.rx = host, []      # (host time, player ms, rx frames)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(0.5)

    def run(self):
        last = 0
        while True:
            if time.time() - last > 30:
                self.sock.sendto(b'hi', (self.host, 9001)); last = time.time()
            try:
                d, _ = self.sock.recvfrom(8192)
            except socket.timeout:
                continue
            for m in self.RX.finditer(d.decode('utf-8', 'replace')):
                self.rx.append((time.time(), int(m.group(1)), int(m.group(2))))


def rate_between(rx, t0, t1):
    pts = [r for r in rx if t0 <= r[0] <= t1]
    if len(pts) < 2:
        return None
    (_, a_ms, a), (_, b_ms, b) = pts[0], pts[-1]
    return (b - a) / max((b_ms - a_ms) / 1000.0, 1e-3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', required=True)
    ap.add_argument('--port', type=int, default=9000)
    ap.add_argument('--rates', default='0,30,60,120,240')
    ap.add_argument('--secs', type=float, default=15)
    ap.add_argument('--addr', default='/radius')
    ap.add_argument('--value', type=float, default=0.08)
    ap.add_argument('--dup', type=int, default=1, help='copies of each message (sent ~1 ms apart)')
    a = ap.parse_args()

    con = Console(a.host); con.start()
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    tx.settimeout(0.001)
    msg = osc(a.addr, a.value)
    time.sleep(6)                                   # first console lines
    base = None
    print('%6s %9s %10s %9s %9s | return /lh/pose: %s' % ('rate', 'sent/s', 'player rx/s', 'extra/s', 'delivered', 'msgs/s, gap p50/p99/max ms'))
    for rate in [float(r) for r in a.rates.split(',')]:
        t0 = time.time(); sent = 0; arr = []
        nxt = t0
        while time.time() - t0 < a.secs:
            now = time.time()
            if rate > 0 and now >= nxt:
                for k in range(a.dup):
                    if k:
                        time.sleep(0.001)
                    tx.sendto(msg, (a.host, a.port))
                sent += 1
                nxt += 1.0 / rate
            try:
                while True:
                    d, _ = tx.recvfrom(2048)
                    if d.startswith(b'/lh/pose'):
                        arr.append(time.time())
            except (socket.timeout, BlockingIOError):
                pass
        t1 = time.time()
        # Only console lines written while this phase was sending (a line arrives ~ when it
        # is written; skip the first second so a line from the previous phase can't count).
        r = rate_between(con.rx, t0 + 1.0, t1)
        time.sleep(1.0)
        if rate == 0:
            base = r
        extra = None if (r is None or base is None) else r - base
        sps = sent / (t1 - t0)
        g = np.diff(arr) * 1000 if len(arr) > 2 else None
        ret = 'none' if g is None else '%.0f, %.0f/%.0f/%.0f' % (len(arr) / (t1 - t0), np.median(g), np.percentile(g, 99), g.max())
        print('%6.0f %9.1f %10s %9s %9s | %s' % (rate, sps, '-' if r is None else '%.1f' % r,
              '-' if extra is None else '%.1f' % extra,
              '-' if (extra is None or rate == 0) else '%.0f%%' % (100 * extra / (sps * a.dup)), ret), flush=True)


if __name__ == '__main__':
    main()
