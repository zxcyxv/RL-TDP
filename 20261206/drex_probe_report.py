"""Read drex_probe.json (drex_probe.py) and print, for the two state texts (prev: with "Previous action", noprev: without):

1. the shape of E: entropy, top-1 probability, the kind of the top-1 option, how often the top-1 repeats the
   previous action, and E on the previous action
2. whether E moves toward enemies, by screen region (3 x 3 over the 1600 x 900 game area):
   for each click cell with an enemy inside it, E(cell) on that frame against the same cell's mean E over the
   frames where it has no enemy. lift = sum of the first / sum of the second over all (frame, enemy cell) pairs
   of the region; lift 1 = E ignores the enemies there.

Usage: python drex_probe_report.py <run>/asteroid_capitalist/drex_probe.json
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys

GW, GH, COLS, ROWS = 1600, 900, 15, 13          # game area; the click grid spans the 1600 x 1000 page
REGION = {(0, 0): 'top-left', (0, 1): 'top-mid', (0, 2): 'top-right', (1, 0): 'mid-left', (1, 1): 'center',
          (1, 2): 'mid-right', (2, 0): 'bot-left', (2, 1): 'bot-mid', (2, 2): 'bot-right'}


def main():
    d = json.load(open(sys.argv[1]))
    names, rows = d['names'], d['rows']
    cells = {}                                       # option index -> (col, row) of the click grid
    for i, n in enumerate(names):
        if n.startswith('click'):
            _, x, y = n.split(' ')
            fx, fy = float(x[:-1]) / 100, float(y[:-1]) / 100
            cells[i] = (min(COLS - 1, int(fx * COLS)), min(ROWS - 1, int(fy * ROWS)))
    by_cell = {v: k for k, v in cells.items()}

    def region_of_cell(c, r):
        x, y = (c + 0.5) / COLS * GW, (r + 0.5) / ROWS * 1000
        return None if y >= GH else (min(2, int(y / GH * 3)), min(2, int(x / GW * 3)))

    def enemy_cells(row):
        out = set()
        for e in (row.get('details') or {}).get('enemies') or []:
            if 0 <= e[0] < GW and 0 <= e[1] < GH:
                out.add((min(COLS - 1, int(e[0] / GW * COLS)), min(ROWS - 1, int(e[1] / 1000 * ROWS))))
        return out

    print(f"frames: {len(rows)}")
    for key in ('E_prev', 'E_noprev'):
        Es = [r[key] for r in rows]
        H = [-sum(p * math.log(p) for p in E if p > 0) for E in Es]
        top = [max(range(len(E)), key=E.__getitem__) for E in Es]
        kinds = {'click': 0, 'hold': 0, 'wait': 0}
        for t in top:
            kinds[names[t].split(' ')[0]] += 1
        rep = sum(1 for r, t in zip(rows, top) if names[t] == r['prev_action'])
        e_prev = [E[names.index(r['prev_action'])] for r, E in zip(rows, Es) if r['prev_action'] in names]
        print(f"\n== {key}")
        print(f"  H(E) median {st.median(H):.2f} nats; top-1 p median {st.median(max(E) for E in Es):.3f}")
        print(f"  top-1 kind: {kinds}; top-1 = previous action in {rep}/{len(rows)}")
        print(f"  E(previous action) median {st.median(e_prev):.3f}")
        mass = {k: st.mean(sum(p for n, p in zip(names, E) if n.startswith(k)) for E in Es) for k in kinds}
        print("  mean E mass: " + ", ".join(f"{k} {v:.3f}" for k, v in mass.items()))
        # lift by region
        ec = [enemy_cells(r) for r in rows]
        mean_without = {}
        for i, cr in cells.items():
            vals = [E[i] for E, s in zip(Es, ec) if cr not in s]
            mean_without[cr] = st.mean(vals) if vals else 0.0
        acc = {g: [0.0, 0.0, 0] for g in REGION}
        for E, s in zip(Es, ec):
            for cr in s:
                g = region_of_cell(*cr)
                if g is None or cr not in by_cell:
                    continue
                acc[g][0] += E[by_cell[cr]]
                acc[g][1] += mean_without[cr]
                acc[g][2] += 1
        print(f"  {'region':10s} {'pairs':>6s} {'E(enemy cell)':>14s} {'same cell, no enemy':>20s} {'lift':>6s}")
        for g, name in REGION.items():
            a, b, n = acc[g]
            if n:
                print(f"  {name:10s} {n:6d} {a / n:14.5f} {b / n:20.5f} {a / b if b else float('nan'):6.2f}")


if __name__ == '__main__':
    main()
