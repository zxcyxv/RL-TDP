"""Summarize the paths logged by run.py --trace_every.

python diag/traj_view.py --drago /home/user/yixiangsun/drago/src logs/<name>.jsonl [--task 0] [--map EP ...]

Per traced episode: distinct cells, steps inside the goal quadrant, closest distance to the goal,
the (x, y, dir) state visited most and how many steps it took, and how many steps the agent
pressed forward without moving. --map prints the grid with that episode's visit counts.
"""
import argparse, collections, json, sys

import numpy as np

sys.path.insert(0, __file__.rsplit('/diag/', 1)[0])
import run as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('log')
ap.add_argument('--drago', required=True)
ap.add_argument('--task', type=int, default=0)
ap.add_argument('--map', type=int, nargs='*', default=[])
args = ap.parse_args()
sys.path.insert(0, args.drago)
from custom_minigrid_env.NewFourRoomsEnv import NewFourRoomsEnv  # noqa: E402

env = R.make_env(NewFourRoomsEnv, args.task)
env.reset(seed=0)
gx, gy = R.GOAL_POSES[args.task]
mid = 13
rows = [json.loads(l) for l in open(args.log)]
tr = [r for r in rows if r['kind'] == 'trace' and r['task'] == args.task]
train = {r['ep']: r for r in rows if r['kind'] == 'train' and r['task'] == args.task}

print('ep    ret  hit  cells  inQuad  minDist  topState(x,y,dir):steps  fwdBlocked  actions(L,R,F)')
for r in tr:
    s = np.array([t[:4] for t in r['steps']])
    xs, ys, ds, acts = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
    cells = len(set(zip(xs, ys)))
    inq = int((((xs - mid) * (gx - mid) > 0) & ((ys - mid) * (gy - mid) >= 0)).sum())
    dist = float(np.min(np.hypot(xs - gx, ys - gy)))
    top, cnt = collections.Counter(zip(xs, ys, ds)).most_common(1)[0]
    blocked = int(sum(1 for i in range(len(s) - 1) if acts[i] == 2 and xs[i] == xs[i + 1] and ys[i] == ys[i + 1]))
    nact = np.bincount(acts, minlength=3)
    t = train.get(r['ep'], {})
    print(f"{r['ep']:4d} {t.get('return', 0):6.1f} {str(t.get('first_hit')):>4} {cells:5d} {inq:6d} {dist:8.1f}  "
          f"{tuple(int(v) for v in top)}:{cnt:<3d}              {blocked:4d}      {tuple(int(v) for v in nact)}")

for ep in args.map:
    r = next(x for x in tr if x['ep'] == ep)
    vis = collections.Counter((t[0], t[1]) for t in r['steps'])
    print(f'\nep {ep}: visit counts (#: wall/obstacle, G: goal, S: start)')
    for y in range(env.height):
        line = ''
        for x in range(env.width):
            c = env.grid.get(x, y)
            if (x, y) == (gx, gy):
                ch = 'G'
            elif c is not None and c.type != 'goal':
                ch = '#' if c.type == 'wall' else c.color[0]
            elif (x, y) in vis:
                v = vis[(x, y)]
                ch = str(v) if v < 10 else '*'
            else:
                ch = '.'
            line += ch
        print(line)
    print('last 30 steps (x,y,dir,a):', [tuple(t[:4]) for t in r['steps'][-30:]])
