#!/usr/bin/env python3
"""Engage / release the tracking show from a cue (e.g. the presenter app), over UDP OSC.

Listens on the TAILNET address only (default 100.94.145.34:9310; the box firewall trusts tailscale0,
nothing on the LAN can reach it). Every message gets a reply to the sender's address and port.

    /show/engage    start the fixture output (hand-demo) and the sound (fixture-music)
    /show/release   stop both: nothing reaches the fixtures or the music. Tracking (pose-service,
                    the Kinect bridges, lh-world) keeps running, so engaging again is quick.
    /show/status    just report

Reply:  /show/state ,sii  <"engaged" | "released" | "partial">  <hand-demo up 0/1>  <fixture-music up 0/1>
(after /show/engage the units are started first; hand-demo needs ~3-5 s before light reaches the
fixtures, fixture-music ~2 s before sound).

    show_control.py [--bind 100.94.145.34] [--port 9310]
"""
import argparse, socket, struct, subprocess, sys, time

ENGAGE = '/var/lib/ci-sensing/show_engage.sh'
UNITS = ('hand-demo', 'fixture-music')


def osc_parse(d):
    try:
        e = d.index(b'\0'); return d[:e].decode()
    except (ValueError, UnicodeDecodeError):
        return None


def osc(addr, args):
    def s(x):
        b = x.encode(); return b + b'\0' * (4 - len(b) % 4)
    tags = ',' + ''.join('s' if isinstance(v, str) else 'i' for v in args)
    out = s(addr) + s(tags)
    for v in args:
        out += s(v) if isinstance(v, str) else struct.pack('>i', int(v))
    return out


def up(u):
    return subprocess.run(['systemctl', 'is-active', '-q', u]).returncode == 0


def state():
    a = [up(u) for u in UNITS]
    return ('engaged' if all(a) else 'released' if not any(a) else 'partial'), int(a[0]), int(a[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bind', default='100.94.145.34')
    ap.add_argument('--port', type=int, default=9310)
    a = ap.parse_args()
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind((a.bind, a.port))
    print('show_control: listening on %s:%d (state %s)' % (a.bind, a.port, state()[0]), flush=True)
    while True:
        d, src = s.recvfrom(2048)
        addr = osc_parse(d)
        if addr == '/show/engage':
            subprocess.run([ENGAGE], timeout=30)
            print('show_control: engage from %s:%d' % src, flush=True)
            time.sleep(0.5)
        elif addr == '/show/release':
            subprocess.run(['systemctl', 'stop'] + list(UNITS), timeout=30)
            print('show_control: release from %s:%d' % src, flush=True)
        elif addr != '/show/status':
            continue
        st = state()
        s.sendto(osc('/show/state', list(st)), src)


if __name__ == '__main__':
    main()
