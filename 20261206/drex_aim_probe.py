"""Can Drex Max point at enemies? Ask it directly on the frames a recorded run saved (drex_agent_rec.py + --frames).

On every K-th decision frame where the player is on screen and at least one enemy is on screen, two questions
over the 195 click options only (same grid as the starter: 15 x 13 cells of the 1600 x 1000 page):
  nearest  "the enemy ship closest to your own ship"
  any      "any enemy ship"
State text: Brief and Controls (no previous action). Truth: the harness reader's player and enemy positions.
A choice hits when its cell is within one cell (Chebyshev) of the target's cell (cells ~107 x 77 px, ships ~50 px).
Chance: the share of the 195 cells that would hit, per frame.

Usage: /venv/drex/bin/python drex_aim_probe.py <run>/asteroid_capitalist [--every 3]
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
import time
from pathlib import Path

sys.path[:0] = ["/workspace/gga", "/workspace/gga/local_agents", "/workspace/drex-decision-models"]
from PIL import Image  # noqa: E402

from drex_max.model import DecisionModel  # noqa: E402
from valen_agent import OPTIONS  # noqa: E402

GW, GH, COLS, ROWS = 1600, 900, 15, 13
CLICKS = [n for n in OPTIONS if n.startswith('click')]
TAIL = ' click X% Y% clicks X% across and Y% down the screen.'
QUESTIONS = {
    'nearest': 'You are playing the video game in the image. Choose the click that lands on the enemy ship closest to your own ship.' + TAIL,
    'any': 'You are playing the video game in the image. Choose a click that lands on an enemy ship.' + TAIL,
}


def cell_of_option(name):
    _, x, y = name.split(' ')
    return min(COLS - 1, int(float(x[:-1]) / 100 * COLS)), min(ROWS - 1, int(float(y[:-1]) / 100 * ROWS))


def cell_of_point(x, y):
    return min(COLS - 1, int(x / GW * COLS)), min(ROWS - 1, int(y / 1000 * ROWS))


def region(x, y):
    return ('top', 'mid', 'bot')[min(2, int(y / GH * 3))] + '-' + ('left', 'mid', 'right')[min(2, int(x / GW * 3))]


def near(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= 1


def main():
    run = Path(sys.argv[1])
    every = int(sys.argv[sys.argv.index('--every') + 1]) if '--every' in sys.argv else 3
    game = json.load(open('/workspace/gga/games.json'))['games']['asteroid_capitalist']
    state = f"Brief: {game['description']}\nControls: {game['controls']}"
    steps = [json.loads(l) for l in open(run / 'steps.jsonl')]
    dec = [s for s in steps if 'top' in (s.get('meta') or {})][::every]
    todo = []
    for s in dec:
        d = s.get('details') or {}
        p = d.get('player')
        ens = [(e[0], e[1]) for e in d.get('enemies') or [] if 0 <= e[0] < GW and 0 <= e[1] < GH]
        if p and 0 <= p[0] < GW and 0 <= p[1] < GH and ens:
            todo.append((s, p, ens))
    model = DecisionModel("/workspace/weights/drex-max-v1", load_in_8bit=True)
    qs = {k: {'type': 'choice', 'criteria': dict.fromkeys(CLICKS), 'instructions': v} for k, v in QUESTIONS.items()}
    cells = [cell_of_option(n) for n in CLICKS]
    rows, t0 = [], time.time()
    for i, (s, p, ens) in enumerate(todo):
        frame = Image.open(run / 'frames' / f"{s['step']:04d}.jpg").convert('RGB')
        frame.thumbnail((768, 768))
        r = {'step': s['step'], 'player': p, 'enemies': ens}
        for k, q in qs.items():
            r[k] = [float(x) for x in model.predict([{'state': state, 'question': q, 'images': [frame]}])[0]]
        rows.append(r)
        if i % 25 == 0:
            print(f"{i + 1}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    json.dump({'clicks': CLICKS, 'rows': rows}, open(run / 'drex_aim_probe.json', 'w'))

    # report
    out = {'nearest': {}, 'any': {}}
    for r in rows:
        p, ens = r['player'], r['enemies']
        tgt = min(ens, key=lambda e: math.dist(e, p))
        tcell = cell_of_point(*tgt)
        ecells = [cell_of_point(*e) for e in ens]
        for k in ('nearest', 'any'):
            E = r[k]
            best = max(range(len(E)), key=E.__getitem__)
            if k == 'nearest':
                hit = near(cells[best], tcell)
                chance = sum(near(c, tcell) for c in cells) / len(cells)
                mass = sum(e for e, c in zip(E, cells) if near(c, tcell))
                key = region(*tgt)
            else:
                hit = any(near(cells[best], ec) for ec in ecells)
                chance = sum(any(near(c, ec) for ec in ecells) for c in cells) / len(cells)
                mass = sum(e for e, c in zip(E, cells) if any(near(c, ec) for ec in ecells))
                key = region(*((cells[best][0] + 0.5) / COLS * GW, (cells[best][1] + 0.5) / ROWS * 1000))
            out[k].setdefault(key, []).append((hit, chance, mass, max(E)))
            out[k].setdefault('ALL', []).append((hit, chance, mass, max(E)))
    for k, label in (('nearest', 'by region of the nearest enemy'), ('any', 'by region of the chosen cell')):
        print(f"\n== {k}: {label}")
        print(f"  {'region':10s} {'n':>4s} {'hit':>6s} {'chance':>7s} {'E near target':>14s} {'top-1 p':>8s}")
        for key in sorted(out[k], key=lambda x: (x != 'ALL', x)):
            v = out[k][key]
            print(f"  {key:10s} {len(v):4d} {st.mean(h for h, *_ in v):6.2f} {st.mean(c for _, c, *_ in v):7.2f}"
                  f" {st.mean(m for *_, m, _ in v):14.3f} {st.median(t for *_, t in v):8.3f}")


if __name__ == '__main__':
    main()
