"""Share of decisions whose chosen option is a click within one cell of an on-screen enemy, by 30 s window."""
import json, sys
GW, GH, COLS, ROWS = 1600, 900, 15, 13
def cell_pt(x, y): return min(COLS-1, int(x/GW*COLS)), min(ROWS-1, int(y/1000*ROWS))
def cell_opt(n):
    _, x, y = n.split(' '); return min(COLS-1, int(float(x[:-1])/100*COLS)), min(ROWS-1, int(float(y[:-1])/100*ROWS))
for path in sys.argv[1:]:
    rows = {}
    for l in open(path):
        s = json.loads(l); m = s.get('meta') or {}; c = m.get('choice') or ''
        if m.get('forced') or c == 'start step': continue
        ens = [cell_pt(e[0], e[1]) for e in (s.get('details') or {}).get('enemies') or [] if 0 <= e[0] < GW and 0 <= e[1] < GH]
        if not ens: continue
        hit = c.startswith('click') and any(max(abs(a-b) for a, b in zip(cell_opt(c), e)) <= 1 for e in ens)
        w = int(s['elapsed_s'] // 30)
        rows.setdefault(w, []).append(hit)
    print(path.split('/')[-3][:40], ' '.join(f"{w*30}-{w*30+30}s:{sum(v)/len(v):.2f}(n{len(v)})" for w, v in sorted(rows.items())))
