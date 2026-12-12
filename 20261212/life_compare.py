"""Compare one life of two runs: score curve, action mix, click targets, player movement, enemies, head state."""
import json, sys, collections, statistics as st
GW, GH, C, R = 1600, 900, 15, 13
cp = lambda x, y: (min(C-1, int(x/GW*C)), min(R-1, int(y/1000*R)))
def co(n):
    _, x, y = n.split(' '); return min(C-1, int(float(x[:-1])/100*C)), min(R-1, int(float(y[:-1])/100*R))
def lives(S):
    out, cur, prev = [], [], None
    for s in S:
        v = s.get('value')
        if v is None: continue
        if prev is not None and v < prev: out.append(cur); cur = []
        cur.append(s); prev = v
    out.append(cur); return out
for path, life in [(a.split(':')[0], int(a.split(':')[1])) for a in sys.argv[1:]]:
    S = [json.loads(l) for l in open(path)]
    L = lives(S)[life-1]
    t0 = L[0]['elapsed_s']
    print(f"\n===== {path.split('/')[-3][9:15]} life {life}: t {t0:.1f}-{L[-1]['elapsed_s']:.1f}s, best {max(s['value'] for s in L)}")
    # score curve every 10 s
    print(' score by 10s:', ' '.join(str(max([s['value'] for s in L if s['elapsed_s']-t0 < k] or [0])) for k in range(10, int(L[-1]['elapsed_s']-t0)+11, 10)))
    seg = collections.defaultdict(lambda: collections.Counter())
    keys = collections.Counter(); clicks_y = []; aim = []; py = []; px = []; nen = []; top = []; qspread = []; bs = []
    for s in L:
        m = s.get('meta') or {}; c = m.get('choice') or ''
        d = s.get('details') or {}; p = d.get('player')
        if p: px.append(p[0]); py.append(p[1])
        ens = [(e[0], e[1]) for e in d.get('enemies') or [] if 0 <= e[0] < GW and 0 <= e[1] < GH]
        nen.append(len(ens))
        if not c or c == 'start step': continue
        k = int((s['elapsed_s']-t0)//15); seg[k][c.split(' ')[0]] += 1
        if c.startswith('hold'): keys[c[5:]] += 1
        if c.startswith('click'):
            clicks_y.append(co(c)[1])
            if ens: aim.append(any(max(abs(a-b) for a, b in zip(co(c), cp(*e))) <= 1 for e in ens))
        if 'pi_top' in m: top.append(m['pi_top'][0][1]); qspread.append(m['Q_range'][1]-m['Q_range'][0]); bs.append(m['b'])
    print(' action mix by 15s:', ' | '.join(f"{k*15}s " + ','.join(f"{a}{v/sum(c.values()):.2f}" for a, v in sorted(c.items())) for k, c in sorted(seg.items())))
    print(' top keys held:', keys.most_common(6))
    print(' click rows (0=top .. 12=bottom) hist:', [clicks_y.count(r) for r in range(R)])
    print(f" aim near1 {sum(aim)/max(1,len(aim)):.3f} (n {len(aim)}) | enemies on screen mean {st.mean(nen):.1f}")
    if px: print(f" player x mean {st.mean(px):.0f} sd {st.pstdev(px):.0f} range [{min(px)},{max(px)}] | y mean {st.mean(py):.0f} sd {st.pstdev(py):.0f}")
    if top: print(f" pi top-1 prob mean {st.mean(top):.3f} | Q spread mean {st.mean(qspread):.2f} | b mean {st.mean(bs):.2f}")
    # last 3 s before the end of the life
    print(' last steps:')
    for s in L[-6:]:
        m = s.get('meta') or {}; d = s.get('details') or {}
        p = d.get('player'); ens = [(e[0], e[1], e[3]) for e in d.get('enemies') or [] if 0 <= e[0] < GW and 0 <= e[1] < GH]
        near = sorted(ens, key=lambda e: (e[0]-p[0])**2+(e[1]-p[1])**2)[:2] if p else []
        print(f"   t {s['elapsed_s']:.1f} v {s['value']} {m.get('choice')} player {p} nearest {near}")
