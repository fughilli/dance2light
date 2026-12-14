#!/usr/bin/env python3
"""Print the Project Flashlight OSC on the network: join 224.0.0.1:8888 (as the searchlight
controller does) and decode every message. Run it on any machine on the lights' network to see
whether searchlights.py's commands arrive.

    flashlight_listen.py [--group 224.0.0.1] [--port 8888] [--if 192.168.1.10]
"""
import argparse, socket, struct, time

ap = argparse.ArgumentParser()
ap.add_argument('--group', default='224.0.0.1')
ap.add_argument('--port', type=int, default=8888)
ap.add_argument('--if', dest='iface', default='0.0.0.0', help='local address of the interface to join on')
a = ap.parse_args()

s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
if hasattr(socket, 'SO_REUSEPORT'):
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
s.bind(('', a.port))
s.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, socket.inet_aton(a.group) + socket.inet_aton(a.iface))
print('listening on %s:%d' % (a.group, a.port), flush=True)


def parse(d):
    i = d.index(b'\0'); addr = d[:i].decode(); o = (i + 4) & ~3
    j = d.index(b'\0', o); tags = d[o + 1:j].decode(); o = (j + 4) & ~3
    vals = []
    for t in tags:
        if t == 'f':
            vals.append(round(struct.unpack_from('>f', d, o)[0], 4)); o += 4
        elif t == 'i':
            vals.append(struct.unpack_from('>i', d, o)[0]); o += 4
        else:
            vals.append('?' + t); break
    return addr, vals


while True:
    d, src = s.recvfrom(65536)
    try:
        addr, vals = parse(d)
    except (ValueError, struct.error):
        addr, vals = '(unparsed %d B)' % len(d), []
    print('%.3f %s %s %s' % (time.time(), src[0], addr, ' '.join(map(str, vals))), flush=True)
