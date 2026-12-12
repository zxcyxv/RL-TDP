"""Does Drex's g support one-shot (or few-shot) generalization of "click on the enemy"?  (2026-12-12 evening)

User's goal: one-shot or few-shot learning. A one-shot head stores the rewarded action's feature as a memory and
scores new actions by similarity to it. That works only if similarity in the feature carries the relation
"this click is on an enemy" rather than "the screen looks alike" or "the same cell".

Data: the baseline run 071700 (Drex alone, sampled from E) and its recorded g (G_DIR).
Frames: decisions with the player and at least one enemy on screen (as g_probe.py). Label of a click option:
near1 (its cell is within one cell of an enemy's cell).

Memories (keys = the chosen click's feature at that decision):
  rewarded          clicks followed by a score increase within the next 1..4 decisions (no score drop between):
                    what an online one-shot learner would store
  rewarded_near1    the rewarded clicks that were near1 (attribution right)
  rewarded_far      the rewarded clicks that were not near1 (attribution wrong: another action or chance)
Query: every other frame at least EXCL decisions away from all memories used; its 195 click options are ranked
by similarity to the memory (K > 1: mean similarity to the K memories). Metric: within-frame AUC of near1 and
top-1 hit against chance, averaged over (memory set, frame) pairs.

Features (similarity = cosine):
  g_raw             g as is
  x_head            the head's x: g minus the global mean of all options, divided by the per-dimension sd,
                    unit length (center_std_unit with whole-run statistics instead of running ones)
  d_frame           g minus the mean of the frame's own 195 click options (only the within-frame part)
  w_probe           upper bound for a learned metric: x_head with each dimension weighted by |u|, u the
                    weights of a logistic probe trained on the first 60% of frames (memories and queries then
                    only from the last 40%)
Also the probe itself (u . x) on the same queries as the ceiling.

Usage: /venv/drex/bin/python oneshot_probe.py <run>/asteroid_capitalist <G_DIR> [--out out.json]
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).parent)]
from g_probe import CLICK_IDX, CELLS, NAMES, DEV, auc, cell_of_point, GW, GH, fit_logreg  # noqa: E402

EXCL = 10
KS = (1, 3, 10, 30)
DRAWS = 40


def load(run, gdir):
    S = [json.loads(l) for l in open(run / 'steps.jsonl')]
    val = [s.get('value') or 0 for s in S]
    frames = []
    for i, s in enumerate(S):
        m = s.get('meta') or {}
        if 'g_idx' not in m:
            continue
        d = s.get('details') or {}
        p = d.get('player')
        ens = [(e[0], e[1]) for e in d.get('enemies') or [] if 0 <= e[0] < GW and 0 <= e[1] < GH]
        if not (p and 0 <= p[0] < GW and 0 <= p[1] < GH and ens):
            continue
        ec = [cell_of_point(*e) for e in ens]
        near1 = [any(max(abs(c[0] - e[0]), abs(c[1] - e[1])) <= 1 for e in ec) for c in CELLS]
        c = m.get('choice') or ''
        rewarded = False
        if c.startswith('click'):
            w = val[i:i + 5]
            rewarded = len(w) == 5 and all(b >= a for a, b in zip(w, w[1:])) and w[-1] > w[0]
        ci = CLICK_IDX.index(NAMES.index(c)) if c.startswith('click') else None
        frames.append({'i': i, 'g_idx': m['g_idx'], 'near1': near1, 'choice_ci': ci, 'rewarded': rewarded})
    G = torch.from_numpy(np.stack([np.load(gdir / f"g_{f['g_idx']:05d}.npy")[CLICK_IDX] for f in frames])).to(DEV)
    Gall_mean = None
    return frames, G


def features(G, frames, u=None):
    """Returns dict name -> [F, 195, H] fp16 unit vectors (built in chunks)."""
    F = G.shape[0]
    g = G.float()
    mu = g.mean((0, 1))
    sd = (g - mu).pow(2).mean((0, 1)).sqrt().clamp_min(1e-3 * float((g - mu).pow(2).mean().sqrt()))
    del g
    out = {}
    def build(fn):
        parts = []
        for a in range(0, F, 64):
            x = fn(G[a:a + 64].float())
            parts.append(torch.nn.functional.normalize(x, dim=-1).half())
        return torch.cat(parts)
    out['g_raw'] = build(lambda x: x)
    out['x_head'] = build(lambda x: (x - mu) / sd)
    out['d_frame'] = build(lambda x: x - x.mean(1, keepdim=True))
    if u is not None:
        out['w_probe'] = build(lambda x: (x - mu) / sd * u.abs())
    return out, mu, sd


def evaluate(X, frames, mem_sets, queries, rng):
    """X: [F, 195, H] unit. mem_sets: {name: [frame indices]}. queries: allowed query frame indices."""
    res = {}
    lab = torch.tensor([f['near1'] for f in frames], device=DEV)
    step = [f['i'] for f in frames]
    for name, mems in mem_sets.items():
        res[name] = {}
        for K in KS:
            if len(mems) < K:
                continue
            aucs, hits, chance = [], [], []
            draws = [[m] for m in mems] if K == 1 else [rng.sample(mems, K) for _ in range(DRAWS)]
            for ms in draws:
                keys = torch.stack([X[m, frames[m]['choice_ci']] for m in ms]).float()        # [K, H]
                q = [j for j in queries if all(abs(step[j] - step[m]) >= EXCL for m in ms)]
                if not q:
                    continue
                sim = (X[q].float() @ keys.T).mean(-1)                                       # [nq, 195]
                for r in range(len(q)):
                    y = lab[q[r]]
                    if 0 < int(y.sum()) < len(y):
                        aucs.append(auc(sim[r], y))
                        hits.append(float(y[sim[r].argmax()]))
                        chance.append(float(y.float().mean()))
            if aucs:
                res[name][K] = {'n_sets': len(draws), 'within_auc': float(np.mean(aucs)),
                                'top1': float(np.mean(hits)), 'chance': float(np.mean(chance)), 'pairs': len(aucs)}
    return res


def main():
    run, gdir = Path(sys.argv[1]), Path(sys.argv[2])
    out_path = Path(sys.argv[sys.argv.index('--out') + 1]) if '--out' in sys.argv else Path('oneshot.json')
    frames, G = load(run, gdir)
    F = len(frames)
    rew = [k for k, f in enumerate(frames) if f['rewarded']]
    clicks = [k for k, f in enumerate(frames) if f['choice_ci'] is not None]
    print(f'frames {F}, click decisions {len(clicks)}, rewarded clicks {len(rew)}, '
          f'of which near1 {sum(frames[k]["near1"][frames[k]["choice_ci"]] for k in rew)}; '
          f'near1 share among all clicks {np.mean([frames[k]["near1"][frames[k]["choice_ci"]] for k in clicks]):.3f}',
          flush=True)
    report = {'frames': F, 'clicks': len(clicks), 'rewarded': len(rew),
              'rewarded_near1': sum(frames[k]['near1'][frames[k]['choice_ci']] for k in rew),
              'near1_share_clicks': float(np.mean([frames[k]['near1'][frames[k]['choice_ci']] for k in clicks]))}

    # probe direction from the first 60% of frames (for w_probe and the ceiling)
    a = int(F * 0.6)
    feats, mu, sd = features(G, frames)
    Xtr = ((G[:int(a * 0.85)].float() - mu) / sd).reshape(-1, G.shape[-1])
    Xva = ((G[int(a * 0.85):a].float() - mu) / sd).reshape(-1, G.shape[-1])
    ytr = torch.tensor([v for f in frames[:int(a * 0.85)] for v in f['near1']], device=DEV, dtype=torch.float32)
    yva = torch.tensor([v for f in frames[int(a * 0.85):a] for v in f['near1']], device=DEV, dtype=torch.float32)
    _, l2, net = fit_logreg(Xtr, ytr, Xva, yva)
    u = net.weight.detach().squeeze(0)
    del Xtr, Xva
    torch.cuda.empty_cache()
    feats['w_probe'] = torch.cat([torch.nn.functional.normalize((G[i:i + 64].float() - mu) / sd * u.abs(), dim=-1).half()
                                  for i in range(0, F, 64)])

    rng = random.Random(1)
    late = list(range(a, F))
    late_set = set(late)
    def sets(pool):
        r = [k for k in rew if k in pool]
        return {'rewarded': r,
                'rewarded_near1': [k for k in r if frames[k]['near1'][frames[k]['choice_ci']]],
                'rewarded_far': [k for k in r if not frames[k]['near1'][frames[k]['choice_ci']]]}
    all_pool = set(range(F))
    for name, X in feats.items():
        if name == 'w_probe':
            res = evaluate(X, frames, sets(late_set), late, rng)
        else:
            res = {'all': evaluate(X, frames, sets(all_pool), list(range(F)), rng),
                   'late': evaluate(X, frames, sets(late_set), late, rng)}
        report[name] = res
        print(name, json.dumps(res), flush=True)

    # ceiling: the probe score itself on the late frames
    lab = [f['near1'] for f in frames]
    aucs, hits, ch = [], [], []
    with torch.no_grad():
        for j in late:
            s = ((G[j].float() - mu) / sd) @ u
            y = torch.tensor(lab[j], device=DEV)
            if 0 < int(y.sum()) < len(y):
                aucs.append(auc(s, y)); hits.append(float(y[s.argmax()])); ch.append(float(y.float().mean()))
    report['probe_ceiling_late'] = {'within_auc': float(np.mean(aucs)), 'top1': float(np.mean(hits)),
                                    'chance': float(np.mean(ch)), 'frames': len(aucs)}
    print('probe ceiling', report['probe_ceiling_late'], flush=True)
    json.dump(report, open(out_path, 'w'), indent=1)


if __name__ == '__main__':
    main()
