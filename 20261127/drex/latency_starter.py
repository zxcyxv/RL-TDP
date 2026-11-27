"""Drex Max 8-bit latency with the organizer starter's exact question
(Kaggle notebook martynaplomecka/gga-starter-drex-max-decision-model, cell 3):
255 options, state = brief + controls + previous action, frame thumbnail 768x768.
"""
import io, json, statistics, sys, time
from pathlib import Path
import torch
from PIL import Image
sys.path.insert(0, "/workspace/drex-decision-models")
from drex_max.model import DecisionModel

KEYS = [['Space'], ['Enter'], ['ArrowLeft'], ['ArrowRight'], ['ArrowUp'], ['ArrowDown'], ['w'], ['a'], ['s'], ['d'],
        ['Shift'], ['Control'], ['Escape'], ['Tab'], ['Backspace'], *[[k] for k in 'bcefghijklmnopqrtuvxyz0123456789'],
        *[[v, h] for v in ['ArrowUp', 'ArrowDown'] for h in ['ArrowLeft', 'ArrowRight']],
        *[[v, h] for v in 'ws' for h in 'ad'], *[[k, 'Space'] for k in ['ArrowLeft', 'ArrowRight', 'a', 'd']]]
GRID = 15, 13
CELLS = [((c + 0.5) / GRID[0], (r + 0.5) / GRID[1]) for r in range(GRID[1]) for c in range(GRID[0])]
OPTIONS = {'wait': None, **{'hold ' + ' and '.join(k): k for k in KEYS}, **{f'click {x:.0%} {y:.0%}': (x, y) for x, y in CELLS}}
QUESTION = {'type': 'choice', 'criteria': dict.fromkeys(OPTIONS), 'instructions': (
    'You are playing the video game in the image. Choose the input that best makes progress in the game. '
    'hold X holds key X until your next choice, and choosing it again presses it again. '
    'click X% Y% clicks X% across and Y% down the screen. wait lets go of every key and button.')}
assert len(OPTIONS) == 255

games = json.load(open('/workspace/gga/games.json'))['games']
frame_path = sys.argv[1]
model = DecisionModel("/workspace/weights/drex-max-v1", load_in_8bit=True)
res = {}
for gid in games:
    g = games[gid]
    frame = Image.open(frame_path).convert('RGB'); frame.thumbnail((768, 768))
    state = f"Brief: {g['description']}\nControls: {g.get('controls')}\nPrevious action: none"
    rows = [{'state': state, 'question': QUESTION, 'images': [frame]}]
    ts = []
    for k in range(6):
        torch.cuda.synchronize(); a = time.perf_counter()
        b = model.prepare(rows)
        with torch.inference_mode():
            p = (model(b) / model.temperature).softmax(-1)
        torch.cuda.synchronize(); ts.append(time.perf_counter() - a)
    res[gid] = {"tokens": int(b.inputs["input_ids"].shape[1]), "frame": list(frame.size),
                "total_s_median": statistics.median(ts[1:]), "min": min(ts[1:]), "max": max(ts[1:])}
    print(gid, res[gid], flush=True)
Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
