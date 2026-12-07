#!/usr/bin/env python3
"""Simulate the Splanc firmware's per-frame OSC mailbox (firmware/osc/src/lib.rs, Mailbox<12> in
player_app/ffi.rs) on the datagrams a lamp actually got (wlan.pcap of a recording), to count what
it drops.

Rules (as the firmware): every message is stored as ceil(nargs/4) 4-float entries ("chunks");
a message whose NEW chunks don't fit in the free entries is dropped whole; a message to an address
already waiting coalesces (latest wins); the render task drains everything at each frame boundary.

    mailbox_sim.py REC [--fps 125] [--cap 12] [--bunch-ms 0]
--bunch-ms: also model Wi-Fi delivering packets in bursts (arrival rounded up to this grid).
"""
import argparse, collections, json, math, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay import read_pcap


def osc_msgs(d):
    """[(addr, nargs)] of one datagram (bundles flattened one level)."""
    out = []
    def one(m):
        try:
            e = m.index(b'\0'); addr = m[:e].decode()
            o = (e + 4) & ~3
            e2 = m.index(b'\0', o); tags = m[o + 1:e2].decode()
            out.append((addr, sum(1 for c in tags if c in 'fi')))
        except (ValueError, UnicodeDecodeError):
            pass
    if d.startswith(b'#bundle\0'):
        o = 16
        while o + 4 <= len(d):
            n = struct.unpack('>I', d[o:o + 4])[0]; one(d[o + 4:o + 4 + n]); o += 4 + n
    else:
        one(d)
    return out


def chunks(addr, n):
    return [addr] if n <= 4 else ['%s/%d' % (addr, 4 * k) for k in range(math.ceil(n / 4))]


def simulate(arrivals, fps, cap, phase=0.0):
    """arrivals: [(t, [(addr, nargs)])] sorted. -> per-address (sent, dropped, coalesced), frames
    in which a given address was applied."""
    period = 1.0 / fps
    box = {}
    st = collections.defaultdict(lambda: [0, 0, 0])
    applied = collections.defaultdict(list)
    nxt = None
    for t, msgs in arrivals:
        if nxt is None:
            nxt = (math.floor((t - phase) / period) + 1) * period + phase
        while t >= nxt:                         # frame boundaries passed: drain
            for a in {k.rsplit('/', 1)[0] if k.count('/') > 1 and k.rsplit('/', 1)[1].isdigit() else k for k in box}:
                applied[a].append(nxt)
            box.clear(); nxt += period
        for addr, n in msgs:
            st[addr][0] += 1
            cs = chunks(addr, n)
            fresh = [c for c in cs if c not in box]
            if len(fresh) > cap - len(box):
                st[addr][1] += 1
                continue
            if len(fresh) < len(cs):
                st[addr][2] += 1
            for c in cs:
                box[c] = t
    return st, applied


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec')
    ap.add_argument('--fps', type=float, default=125.0)
    ap.add_argument('--cap', type=int, default=12)
    ap.add_argument('--bunch-ms', type=float, default=0.0)
    ap.add_argument('--hosts', default='192.168.100.18=BigLamp,192.168.100.168=PixieLamp2')
    ap.add_argument('--replay', default='', help='a replay dir instead: its fixture sink (out.bin) and relay input (relay_in.bin)')
    a = ap.parse_args()
    streams = {}
    if a.replay:
        from replay import CHANNELS
        names = list(CHANNELS)
        with open(os.path.join(a.replay, 'out.bin'), 'rb') as f:
            while True:
                h = f.read(14)
                if len(h) < 14:
                    break
                t, ch, n = struct.unpack('<dHI', h); d = f.read(n)
                if names[ch] == 'sink':
                    nm, msg = d.split(b'\0', 1)
                    streams.setdefault(nm.decode(), []).append((t, osc_msgs(msg)))
        with open(os.path.join(a.replay, 'relay_in.bin'), 'rb') as f:   # the tracked lamp, via the relay
            while True:
                h = f.read(12)
                if len(h) < 12:
                    break
                t, n = struct.unpack('<dI', h); d = f.read(n)
                streams.setdefault('PixieLamp2', []).append((t, osc_msgs(d)))
        todo = [(None, nm) for nm in sorted(streams) if nm != 'Cube']
    else:
        wl = read_pcap(os.path.join(a.rec, 'wlan.pcap'))
        todo = [tuple(hn.split('=')) for hn in a.hosts.split(',')]
    for h, name in todo:
        if a.replay:
            arr = streams[name]
        else:
            arr = [(t, osc_msgs(p)) for t, s, sp, d, dp, p in wl if d == h and dp == 9000]
        if a.bunch_ms:
            g = a.bunch_ms / 1000.0
            arr = [(math.ceil(t / g) * g, m) for t, m in arr]
        arr.sort(key=lambda x: x[0])
        if not arr:
            print(name, 'no datagrams'); continue
        span = arr[-1][0] - arr[0][0]
        res = []
        for ph in np.linspace(0, 1.0 / a.fps, 4, endpoint=False):
            res.append(simulate(arr, a.fps, a.cap, ph)[0])
        print('%s: %d datagrams in %.0f s (%.0f/s), device %g fps, mailbox %d entries%s' % (
            name, len(arr), span, len(arr) / span, a.fps, a.cap, ', Wi-Fi bunching %g ms' % a.bunch_ms if a.bunch_ms else ''))
        addrs = sorted(res[0], key=lambda k: -res[0][k][0])
        tot_s = tot_d = 0
        for ad in addrs:
            s = np.mean([r[ad][0] for r in res]); d = np.mean([r[ad][1] for r in res])
            tot_s += s; tot_d += d
            print('   %-12s sent %6.0f  dropped %6.0f (%4.1f%%)' % (ad, s, d, 100 * d / max(s, 1)))
        print('   %-12s sent %6.0f  dropped %6.0f (%4.1f%%)' % ('ALL', tot_s, tot_d, 100 * tot_d / max(tot_s, 1)))


if __name__ == '__main__':
    main()
