"""Ask Drex Max again, offline, on the frames a recorded run saved (gga.runner --frames, drex_agent_rec.py).

For every K-th decision of the run, two questions on the same frame (768 thumbnail, drex_agent.QUESTION):
  prev    the state text the agent used: Brief, Controls, "Previous action: <the run's previous choice>"
  noprev  the same without the "Previous action" line (as wps_q_agent.py with PREV_ACTION=0)
and saves the full E (255 probabilities, OPTIONS order) of both. The first decisions are checked against the top 10
the run logged, to confirm the state text is rebuilt exactly.

Usage: /venv/drex/bin/python drex_probe.py <run>/asteroid_capitalist [--every 3] [--out probe.json]
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

sys.path[:0] = ["/workspace/gga", "/workspace/gga/local_agents", "/workspace/drex-decision-models"]
from PIL import Image  # noqa: E402

from drex_agent import QUESTION  # noqa: E402
from drex_max.model import DecisionModel  # noqa: E402
from valen_agent import OPTIONS  # noqa: E402

NAMES = list(OPTIONS)


def main():
    run = Path(sys.argv[1])
    every = int(sys.argv[sys.argv.index('--every') + 1]) if '--every' in sys.argv else 3
    out = Path(sys.argv[sys.argv.index('--out') + 1]) if '--out' in sys.argv else run / 'drex_probe.json'
    game = json.load(open('/workspace/gga/games.json'))['games']['asteroid_capitalist']
    head = f"Brief: {game['description']}\nControls: {game['controls']}"
    steps = [json.loads(l) for l in open(run / 'steps.jsonl')]
    # the agent's last_action at each decision: the previous decision's choice ('none' before the first)
    todo, last = [], 'none'
    for s in steps:
        m = s.get('meta') or {}
        if 'top' not in m:
            continue
        todo.append((s, last))
        last = m['choice']
    model = DecisionModel("/workspace/weights/drex-max-v1", load_in_8bit=True)

    def ask(state, frame):
        return [float(p) for p in model.predict([{'state': state, 'question': QUESTION, 'images': [frame]}])[0]]

    # check: the rebuilt state text gives the logged top 10
    for s, last in todo[:5]:
        frame = Image.open(run / 'frames' / f"{s['step']:04d}.jpg").convert('RGB')
        frame.thumbnail((768, 768))
        E = ask(f"{head}\nPrevious action: {last}", frame)
        err = max(abs(E[NAMES.index(n)] - p) for n, p in s['meta']['top'])
        print(f"check step {s['step']}: max |E - logged top10| = {err:.4f}", flush=True)
        if err > 0.01:
            sys.exit("state text or image does not match the run; stopping")
    rows, t0 = [], time.time()
    pick = todo[::every]
    for i, (s, last) in enumerate(pick):
        frame = Image.open(run / 'frames' / f"{s['step']:04d}.jpg").convert('RGB')
        frame.thumbnail((768, 768))
        rows.append({'step': s['step'], 'elapsed_s': s['elapsed_s'], 'prev_action': last,
                     'details': s.get('details'), 'choice': s['meta']['choice'],
                     'E_prev': ask(f"{head}\nPrevious action: {last}", frame),
                     'E_noprev': ask(head, frame)})
        if i % 25 == 0:
            print(f"{i + 1}/{len(pick)}  {time.time() - t0:.0f}s", flush=True)
    json.dump({'names': NAMES, 'rows': rows}, open(out, 'w'))
    print(out)


if __name__ == '__main__':
    main()
