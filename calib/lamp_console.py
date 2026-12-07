"""Log a Splanc lamp's UDP console (port 9001) to a file, resubscribing every 60 s,
with a timestamp per line and a note when it goes silent."""
import json, re, socket, sys, time
host, path = sys.argv[1], sys.argv[2]
name = sys.argv[3] if len(sys.argv) > 3 else host
TEL = ('127.0.0.1', 9106)           # the TV preview's pipeline plot: the lamp's own counters
FT = re.compile(r'r\d+:(\d+)/(\d+)/(\d+).*?fps=(\d+)', re.S)
P2P = re.compile(r'photon->photon ([\d.]+) ms')
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(('0.0.0.0', 0)); s.settimeout(0.25)
t_sub = 0.0; t_last = time.time(); silent = False
with open(path, 'a', buffering=1) as f:
    f.write('%s console log start\n' % time.strftime('%H:%M:%S'))
    while True:
        now = time.time()
        quiet = now - t_last > 1.5
        if now - t_sub > (0.25 if quiet else 5):   # hammer while silent, so a reboot's first lines are caught
            s.sendto(b'hi', (host, 9001)); t_sub = now
        try:
            d, _ = s.recvfrom(4096)
        except socket.timeout:
            if now - t_last > 20 and not silent:
                f.write('%s --- console silent for 20 s ---\n' % time.strftime('%H:%M:%S')); silent = True
            continue
        t_last = time.time(); silent = False
        txt = d.decode(errors='replace')
        ev = {}
        m = FT.search(txt)
        if m:
            ev.update(render_ms=int(m.group(2)) / 1000.0, render_max=int(m.group(3)) / 1000.0, fps=int(m.group(4)))
        m = P2P.search(txt)
        if m:
            ev.update(p2p=float(m.group(1)))
        if ev:
            ev.update(s='lamp', name=name, t=t_last)
            try:
                s.sendto(json.dumps(ev).encode(), TEL)
            except OSError:
                pass
        for line in txt.splitlines():
            f.write('%s %s\n' % (time.strftime('%H:%M:%S'), line))
