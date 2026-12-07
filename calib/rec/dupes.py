#!/usr/bin/env python3
"""Double-detection score of a replay: from the demo's track tags (preview channel of out.bin),
how often two track ids sit within --near m of each other (one person seen twice), and how many
ids were born.

    dupes.py REPLAY_DIR [--near 0.45]
"""
import argparse, collections, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay import CHANNELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('replay')
    ap.add_argument('--near', type=float, default=0.45)
    a = ap.parse_args()
    names = list(CHANNELS)
    tags = []
    with open(os.path.join(a.replay, 'out.bin'), 'rb') as f:
        while True:
            h = f.read(14)
            if len(h) < 14:
                break
            t, ch, n = struct.unpack('<dHI', h); d = f.read(n)
            if names[ch] != 'preview' or not d.startswith(b'/track/'):
                continue
            e = d.index(b'\0'); pid = int(d[7:e]); o = (e + 4) & ~3; e2 = d.index(b'\0', o); k = e2 - o - 2; o2 = (e2 + 4) & ~3
            v = struct.unpack_from('>%df' % k, d, o2)
            tags.append((t, pid, np.array(v[:3])))
    # frames: tags sent within 2 ms of each other belong to one tracking frame
    frames = []; cur = []; t_last = None
    for t, pid, X in tags:
        if t_last is not None and t - t_last > 0.002:
            frames.append(cur); cur = []
        cur.append((pid, X)); t_last = t
    if cur:
        frames.append(cur)
    dup = 0; n_ppl = collections.Counter(); pairs = collections.Counter()
    for fr in frames:
        n_ppl[len(fr)] += 1
        hit = False
        for i in range(len(fr)):
            for j in range(i + 1, len(fr)):
                if np.linalg.norm(fr[i][1] - fr[j][1]) < a.near:
                    hit = True; pairs[(fr[i][0], fr[j][0])] += 1
        dup += hit
    ids = sorted({pid for _, pid, _ in tags})
    print('%s: %d tracking frames with people, %d ids born (%s)' % (os.path.basename(a.replay), len(frames), len(ids), ' '.join(map(str, ids[:40]))))
    print('  people per frame: %s' % ' '.join('%d:%d' % kv for kv in sorted(n_ppl.items())))
    print('  frames with two ids within %.2f m: %d (%.1f%%)' % (a.near, dup, 100.0 * dup / max(len(frames), 1)))
    for (p1, p2), c in pairs.most_common(6):
        print('    ids %d+%d: %d frames' % (p1, p2, c))


if __name__ == '__main__':
    main()
