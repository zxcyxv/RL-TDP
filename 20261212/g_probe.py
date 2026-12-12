"""Is "this click lands on an enemy" linear in Drex's g(s, a)?  (2026-12-12, between steps 2 and 3)

Data: a run of drex_g_rec_agent.py (Drex alone, sampled from E) with GGA_LOG_DETAILS=1, so steps.jsonl has the
reader's player and enemy positions at every step, and G_DIR has g [255, 5120] of every decision.

Rows: one per (decision frame, click option), 195 per frame, on frames where the player and at least one enemy
are on screen. Label: the option's grid cell is within one cell (Chebyshev) of an on-screen enemy's cell
("near1", as 20261206/drex_aim_probe.py), or is that cell ("exact").

Split by time: the first 60% of frames train, the next 10% choose the L2 weight, the last 30% test.
Probes (each scored on the test frames):
  g          logistic regression on g (standardized with the train mean and std)       <- the question
  d          same on d = g - mean of g over the frame's 195 click options (only the within-frame part)
  cell       logistic regression on the option's cell, one-hot (195): where enemies usually are
  logE       Drex's own log E(a) as the score (no fitting)
  g_mlp      a 2-layer MLP on g (hidden 256): is the information there but not linearly
Metrics: pooled AUC; within-frame AUC (mean over test frames with both classes: does the score rank the
enemy cells of a screen above the others, which is what Q differences inside one state do); top-1 hit (the
best-scored click of a frame is labeled 1) against chance (the share of labeled cells). Intervals: 95%, over
test frames (mean +- 1.96 se); the g - cell difference is paired by frame.
Also the shared component the 12-12 handover (section 6) left unmeasured: per frame,
|mean_a g|^2 / mean_a |g|^2 over all 255 options, and the mean cosine between options.

Usage: /venv/drex/bin/python g_probe.py <run>/asteroid_capitalist <G_DIR> [--out probe.json]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = ["/workspace/gga", "/workspace/gga/local_agents"]
from valen_agent import OPTIONS  # noqa: E402

GW, GH, COLS, ROWS = 1600, 900, 15, 13
NAMES = list(OPTIONS)
CLICK_IDX = [i for i, n in enumerate(NAMES) if n.startswith('click')]
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def cell_of_option(name):
    _, x, y = name.split(' ')
    return min(COLS - 1, int(float(x[:-1]) / 100 * COLS)), min(ROWS - 1, int(float(y[:-1]) / 100 * ROWS))


def cell_of_point(x, y):
    return min(COLS - 1, int(x / GW * COLS)), min(ROWS - 1, int(y / 1000 * ROWS))


CELLS = [cell_of_option(NAMES[i]) for i in CLICK_IDX]


def load(run: Path, gdir: Path):
    frames = []
    for line in open(run / 'steps.jsonl'):
        s = json.loads(line)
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
        exact = [c in ec for c in CELLS]
        frames.append({'step': s['step'], 'g_idx': m['g_idx'], 'near1': near1, 'exact': exact,
                       'logE': [math.log(max(m['E'][i], 1e-12)) for i in CLICK_IDX] if 'E' in m else None})
    G = np.stack([np.load(gdir / f"g_{f['g_idx']:05d}.npy") for f in frames])     # [F, 255, H] fp16
    return frames, G


def shared_component(G):
    out = []
    for i in range(0, len(G), 64):
        g = torch.from_numpy(G[i:i + 64]).to(DEV).float()                       # [b, 255, H]
        mu = g.mean(1)
        ratio = (mu.pow(2).sum(-1) / g.pow(2).sum(-1).mean(1))
        gn = torch.nn.functional.normalize(g, dim=-1)
        cos = gn @ gn.transpose(1, 2)
        n = g.shape[1]
        mcos = (cos.sum((1, 2)) - n) / (n * (n - 1))
        out += list(zip(ratio.tolist(), mcos.tolist()))
    r = np.array(out)
    return {'mean_sq_share': float(r[:, 0].mean()), 'mean_cos': float(r[:, 1].mean())}


def auc(score, y):
    y = y.bool()
    pos, neg = score[y], score[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    allv = torch.cat([pos, neg])
    rank = allv.argsort().argsort().float() + 1
    return float((rank[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit_logreg(Xtr, ytr, Xva, yva, mlp=False, l2s=(1e-4, 1e-3, 1e-2, 1e-1, 1.0)):
    best = None
    pw = (1 - ytr.mean()) / ytr.mean().clamp_min(1e-6)
    for l2 in l2s:
        torch.manual_seed(1)
        if mlp:
            net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, 1)).to(DEV)
        else:
            net = torch.nn.Linear(Xtr.shape[1], 1).to(DEV)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
        n = len(Xtr)
        for ep in range(8):
            perm = torch.randperm(n, device=DEV)
            for i in range(0, n, 4096):
                b = perm[i:i + 4096]
                loss = lossf(net(Xtr[b]).squeeze(-1), ytr[b])
                loss = loss + l2 * sum(p.pow(2).sum() for nm, p in net.named_parameters() if 'weight' in nm)
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            a = auc(net(Xva).squeeze(-1), yva)
        if best is None or a > best[0]:
            best = (a, l2, net)
    return best


def evaluate(score, y, nf):
    """score, y: [nf*195]. Pooled AUC, within-frame AUCs, top-1 hits, chance, per frame."""
    s, yy = score.view(nf, -1), y.view(nf, -1)
    within = [auc(s[i], yy[i]) for i in range(nf)]
    top1 = [float(yy[i, s[i].argmax()]) for i in range(nf)]
    chance = [float(yy[i].mean()) for i in range(nf)]
    return {'pooled_auc': auc(score, y), 'within': within, 'top1': top1, 'chance': chance}


def ci(v):
    v = np.array([x for x in v if not math.isnan(x)])
    return float(v.mean()), float(1.96 * v.std(ddof=1) / math.sqrt(len(v))), len(v)


def main():
    run, gdir = Path(sys.argv[1]), Path(sys.argv[2])
    out_path = Path(sys.argv[sys.argv.index('--out') + 1]) if '--out' in sys.argv else run / 'g_probe.json'
    frames, G = load(run, gdir)
    F = len(frames)
    print(f"frames with player and enemy on screen: {F}", flush=True)
    report = {'frames': F, 'shared': shared_component(G)}
    print('shared component', report['shared'], flush=True)

    a, b = int(F * 0.6), int(F * 0.7)
    parts = {'tr': range(0, a), 'va': range(a, b), 'te': range(b, F)}
    Gc = G[:, CLICK_IDX]                                                            # [F, 195, H]
    onehot = torch.eye(len(CLICK_IDX), device=DEV)

    def X_of(kind, idx):
        g = torch.from_numpy(Gc[list(idx)]).to(DEV).float()
        if kind == 'd':
            g = g - g.mean(1, keepdim=True)
        if kind == 'cell':
            return onehot.repeat(len(idx), 1)
        return g.reshape(-1, g.shape[-1])

    for label in ('near1', 'exact'):
        Y = {k: torch.tensor([v for i in r for v in frames[i][label]], device=DEV, dtype=torch.float32)
             for k, r in parts.items()}
        res = {'base_rate_train': float(Y['tr'].mean())}
        per = {}
        for kind, mlp in (('g', False), ('d', False), ('cell', False), ('g_mlp', True)):
            src = 'g' if kind == 'g_mlp' else kind
            X = {k: X_of(src, r) for k, r in parts.items()}
            if src != 'cell':
                mu, sd = X['tr'].mean(0), X['tr'].std(0).clamp_min(1e-4)
                X = {k: (v - mu) / sd for k, v in X.items()}
            va_auc, l2, net = fit_logreg(X['tr'], Y['tr'], X['va'], Y['va'], mlp=mlp)
            with torch.no_grad():
                score = net(X['te']).squeeze(-1)
                tr_auc = auc(net(X['tr']).squeeze(-1), Y['tr'])
            ev = evaluate(score, Y['te'], len(parts['te']))
            per[kind] = ev
            res[kind] = {'l2': l2, 'train_auc': tr_auc, 'val_auc': va_auc, 'test_pooled_auc': ev['pooled_auc'],
                         'test_within_auc': ci(ev['within']), 'test_top1': ci(ev['top1']), 'chance': ci(ev['chance'])}
            print(label, kind, json.dumps(res[kind]), flush=True)
            del X
            torch.cuda.empty_cache()
        if frames[0]['logE'] is not None:
            sc = torch.tensor([v for i in parts['te'] for v in frames[i]['logE']], device=DEV)
            ev = evaluate(sc, Y['te'], len(parts['te']))
            per['logE'] = ev
            res['logE'] = {'test_pooled_auc': ev['pooled_auc'], 'test_within_auc': ci(ev['within']),
                           'test_top1': ci(ev['top1'])}
            print(label, 'logE', json.dumps(res['logE']), flush=True)
        for other in ('cell', 'logE'):
            if other in per:
                dw = [x - y for x, y in zip(per['g']['within'], per[other]['within']) if not (math.isnan(x) or math.isnan(y))]
                dt = [x - y for x, y in zip(per['g']['top1'], per[other]['top1'])]
                res[f'g_minus_{other}'] = {'within_auc': ci(dw), 'top1': ci(dt)}
                print(label, f'g - {other}', json.dumps(res[f'g_minus_{other}']), flush=True)
        report[label] = res
    json.dump(report, open(out_path, 'w'), indent=1)
    print('wrote', out_path)


if __name__ == '__main__':
    main()
