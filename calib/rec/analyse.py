#!/usr/bin/env python3
"""Find stalls in a recording (record.py) or a replay of one (replay.py).

    analyse.py REC [--replay REC/replay-...] [--gap-ms 100]

Per stage, from the timing events (udp 9106 in lo.pcap, or the replay's out.bin) and the
packets actually put on the wire (wlan.pcap: udp 9000 to each fixture): event rates, the
longest gaps and the worst durations, then a timeline of every stall (a gap > --gap-ms in any
stage, or a work bar longer than that), each with what the system was doing around it
(CPU per process / thread, UDP buffer errors, Wi-Fi counters).
"""
import argparse, collections, json, os, struct, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay import read_pcap, CHANNELS  # noqa: E402

FIX_PORT = 9000


def osc_addr(d):
    try:
        return d[:d.index(b'\0')].decode()
    except ValueError:
        return '?'


def load_tel_pcap(rec):
    lo = read_pcap(os.path.join(rec, 'lo.pcap'))
    tel = [(t, json.loads(p)) for t, s, sp, d, dp, p in lo if dp == 9106 and p[:1] == b'{']
    pose_in = [(t, osc_addr(p)) for t, s, sp, d, dp, p in lo if dp == 9100]
    return lo, tel, pose_in


def load_out_bin(path):
    names = list(CHANNELS)
    out = collections.defaultdict(list)
    with open(path, 'rb') as f:
        while True:
            h = f.read(14)
            if len(h) < 14:
                break
            t, ch, n = struct.unpack('<dHI', h)
            out[names[ch]].append((t, f.read(n)))
    return out


def gaps(ts):
    ts = np.sort(np.asarray(ts))
    if len(ts) < 2:
        return np.zeros(0), ts
    return np.diff(ts), ts


def stage_series(tel):
    """stage -> list of (t0, t1) from the timing events."""
    S = collections.defaultdict(list)
    for t, e in tel:
        k = e.get('s')
        if k == 'pose':
            for cam, dec, shm, prep in e['f']:
                if dec > 0:
                    S['%s decoded' % cam].append((dec, dec))
                S['%s in shm' % cam].append((shm, shm))
            for cam, d0, d1, nb in e.get('det', []):
                S['detector'].append((d0, d1))
            S['pose run'].append((e['p0'], e['p1']))
            S['pose sent'].append((e['tx'], e['tx']))
        elif k == 'trk':
            S['demo rx'].append((e['rx'], e['rx']))
            S['tracking'].append((e['c0'], e['c1']))
        elif k == 'fx':
            S['fx uniforms'].append((e['c0'], e['c1']))
        elif k == 'tx':
            for name, tt in e['e']:
                S['demo tx ' + name].append((tt, tt))
        elif k == 'lamp':
            S['lamp console ' + e.get('name', '?')].append((e.get('t', t), e.get('t', t)))
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec')
    ap.add_argument('--replay', default='')
    ap.add_argument('--gap-ms', type=float, default=100.0)
    a = ap.parse_args()
    rec = a.rec.rstrip('/')
    meta = json.load(open(os.path.join(rec, 'meta.json')))
    if a.replay:
        ob = load_out_bin(os.path.join(a.replay, 'out.bin'))
        tel = [(t, json.loads(p)) for t, p in ob['tel'] if p[:1] == b'{']
        wire = collections.defaultdict(list)
        for t, p in ob['sink']:
            name = p[:p.index(b'\0')].decode(); wire['wire ' + name].append(t)
        t0 = tel[0][0] if tel else 0
        print('replay', a.replay)
    else:
        lo, tel, pose_in = load_tel_pcap(rec)
        wl = read_pcap(os.path.join(rec, 'wlan.pcap'))
        hosts = {}
        try:
            for line in open(os.path.join(rec, 'journal.txt')):
                if 'hand_demo: /pose/' in line and '->' in line:
                    for part in line.split('->', 1)[1].split(','):
                        w = part.split()
                        if len(w) >= 2 and w[1].count('.') == 3:
                            hosts[w[1]] = w[0]
        except OSError:
            pass
        wire = collections.defaultdict(list)
        for t, s, sp, d, dp, p in wl:
            if dp == FIX_PORT:
                wire['wire ' + hosts.get(d, d)].append(t)
        wire['pose datagrams (9100)'] = [t for t, _ in pose_in]
        t0 = meta['t0']
        print('recording', rec, '%.0f s' % (meta['t1'] - meta['t0']))
    S = stage_series(tel)
    trk_people = np.array(sorted(e['c0'] for t, e in tel if e.get('s') == 'trk' and e.get('n')))
    pose_ts = np.array(sorted(x[0] for x in S.get('demo rx', []))) if a.replay else np.array(sorted(wire.get('pose datagrams (9100)', [])))

    def active(ta, tb, ref):
        """did ref events happen strictly inside (ta, tb)? (then a gap there is a real stall)"""
        if len(ref) == 0:
            return False
        i = np.searchsorted(ref, ta, side='right')
        return i < len(ref) and ref[i] < tb

    def is_stall(k, ta, tb):
        g = (tb - ta) * 1e3
        if k.startswith('lamp console'):
            return False
        if k == 'detector':
            return g > max(a.gap_ms, 250)
        if k in ('demo rx', 'tracking', 'pose datagrams (9100)'):
            return g > a.gap_ms and active(ta + 0.06, tb - 0.06, pose_ts if k == 'tracking' else trk_people)
        if k.startswith('demo tx') or k.startswith('wire'):
            return g > a.gap_ms and active(ta + 0.03, tb - 0.03, trk_people)
        return g > a.gap_ms
    print('\n%-28s %7s %9s %9s %9s %10s' % ('stage', 'n', 'rate/s', 'gap p99', 'gap max', 'dur max'))
    stalls = []
    allst = dict(S)
    for k, v in wire.items():
        allst[k] = [(t, t) for t in v]
    for k in sorted(allst):
        v = allst[k]
        if not v:
            continue
        st = np.array([x[0] for x in v]); du = np.array([x[1] - x[0] for x in v]) * 1e3
        g, ts = gaps(st)
        span = ts[-1] - ts[0] if len(ts) > 1 else 1
        print('%-28s %7d %9.1f %9.1f %9.1f %10.1f' % (k, len(v), len(v) / max(span, 1e-3), np.percentile(g, 99) * 1e3 if len(g) else 0,
                                                    g.max() * 1e3 if len(g) else 0, du.max() if len(du) else 0))
        for i in np.flatnonzero(g * 1e3 > a.gap_ms):
            if is_stall(k, ts[i], ts[i + 1]):
                stalls.append((ts[i], ts[i + 1], k, 'gap'))
        for (s0, s1) in v:
            if (s1 - s0) * 1e3 > a.gap_ms:
                stalls.append((s0, s1, k, 'work'))
    stalls.sort()
    # system context
    sysrec = []
    if not a.replay and os.path.exists(os.path.join(rec, 'sys.jsonl')):
        for line in open(os.path.join(rec, 'sys.jsonl')):
            try:
                sysrec.append(json.loads(line))
            except ValueError:
                pass

    def cpu_between(ta, tb):
        """per-process / thread CPU % between the samples around [ta, tb]."""
        A = [r for r in sysrec if r['t'] <= ta]; B = [r for r in sysrec if r['t'] >= tb]
        if not A or not B:
            return ''
        A, B = A[-1], B[0]; dt = B['t'] - A['t']; tick = B.get('tick', 100)
        out = []
        for pid, pb in B['proc'].items():
            pa = A['proc'].get(pid)
            if not pa:
                continue
            for tid, (comm, ticks, state, cpu) in pb['th'].items():
                if tid in pa['th']:
                    pct = (ticks - pa['th'][tid][1]) / tick / dt * 100
                    if pct > 25:
                        out.append('%s/%s %.0f%%' % (pb['name'], comm, pct))
        ua = {r[0]: r for r in A['snmp']}; ub = {r[0]: r for r in B['snmp']}
        try:
            hdr = ua['Udp:'] if not ua['Udp:'][1].isdigit() else None
            names = [r for r in A['snmp'] if not r[1].isdigit()][0][1:]
            va = [int(x) for x in [r for r in A['snmp'] if r[1].isdigit()][0][1:]]
            vb = [int(x) for x in [r for r in B['snmp'] if r[1].isdigit()][0][1:]]
            dd = {n: y - x for n, x, y in zip(names, va, vb) if y - x and 'Errors' in n}
            if dd:
                out.append('UDP ' + ' '.join('%s+%d' % kv for kv in dd.items()))
        except (KeyError, IndexError, ValueError):
            pass
        return ', '.join(out)

    print('\nstalls (> %.0f ms), merged across stages:' % a.gap_ms)
    merged = []
    for s0, s1, k, kind in stalls:
        if merged and s0 <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], s1); merged[-1][2].append('%s %s %.0f ms' % (k, kind, (s1 - s0) * 1e3))
        else:
            merged.append([s0, s1, ['%s %s %.0f ms' % (k, kind, (s1 - s0) * 1e3)]])
    for s0, s1, what in merged[:200]:
        print('  t=%7.2f s  %5.0f ms  %s' % (s0 - t0, (s1 - s0) * 1e3, '; '.join(what[:8]) + (' ...' if len(what) > 8 else '')))
        ctx = cpu_between(s0, s1) if sysrec else ''
        if ctx:
            print('             busy: ' + ctx)
    print('\n%d stall windows' % len(merged))


if __name__ == '__main__':
    main()
