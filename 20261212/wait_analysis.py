"""Why did the center_bias head (080203) push 'wait' (and keys) up?  Offline, on the baseline run's g (071700).

A. Geometry of x = g - mu (mu: the agent's running mean over all 255 options of every decision so far).
   For one decision, an update of w along x(s, c) that raises Q(s, c) by 1 raises Q(s, o) by x_o . x_c / |x_c|^2.
   We average this "leak" over the baseline's decisions where a click c was taken, by option group (the taken
   click itself, other clicks, keys, wait), and over decisions where a key or wait was taken.
B. Replay: the center_bias learning rule (same gamma, lambda, beta, tau, reward, life ends) run on the baseline's
   trajectory (its actions and scores, fixed: no feedback from the head's policy). Track, per decision, the
   head's Q of wait / mean of keys / mean of clicks relative to the frame's mean Q, b, and pi(wait) / E(wait).
   Also attribute the change of (Q_wait - mean Q_click) at each update to the trace's contents: the part from
   click entries, from key entries and from wait entries of e_x.
Usage: python wait_analysis.py <baseline run>/asteroid_capitalist <G_DIR> [--out wait_analysis.json]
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

NAMES = list(OPTIONS)
WAIT = NAMES.index('wait')
KEYS = [i for i, n in enumerate(NAMES) if n.startswith('hold')]
CLICKS = [i for i, n in enumerate(NAMES) if n.startswith('click')]
GAMMA, LAMBDA, BETA, TAU = 0.99, 0.8, 0.5, 1.0
EPS = 1e-12


def symlog(x):
    return math.copysign(math.log1p(abs(x)), x)


def main():
    run, gdir = Path(sys.argv[1]), Path(sys.argv[2])
    out = Path(sys.argv[sys.argv.index('--out') + 1]) if '--out' in sys.argv else Path('wait_analysis.json')
    steps = [json.loads(l) for l in open(run / 'steps.jsonl')]
    torch.set_num_threads(16)

    # decisions in order; forced steps (start input) mark life ends as in the agent
    seq = []
    for s in steps:
        m = s.get('meta') or {}
        if m.get('forced') or m.get('choice') == 'start step':
            seq.append(('forced', s))
        elif 'g_idx' in m:
            seq.append(('dec', s))

    # ---- A + B in one pass (mu is causal, as in the agent)
    D = 5120
    mu = torch.zeros(D)
    n = 0
    w = torch.zeros(D)
    b = 0.0
    e = torch.zeros(D)
    eb = 0.0
    q_prev = None
    score_prev = None
    leak = {'click_taken': {'self': [], 'other_clicks': [], 'keys': [], 'wait': []},
            'key_taken': {'self': [], 'clicks': [], 'other_keys': [], 'wait': []},
            'wait_taken': {'clicks': [], 'keys': []}}
    norms = {'wait': [], 'keys': [], 'clicks': []}
    cos_wait = {'mean_click_x': [], 'mean_key_x': []}
    trace_rows = []
    attrib = []                    # per update: delta, change of (Q_wait - mean Q_click) split by trace contents
    # the trace's parts, kept separately so the update can be attributed
    e_parts = {'click': torch.zeros(D), 'key': torch.zeros(D), 'wait': torch.zeros(D)}
    dec_i = 0

    def end_life():
        nonlocal q_prev, score_prev, eb, b
        if q_prev is not None:
            delta = -q_prev
            update(delta, None)
        e.zero_()
        for v in e_parts.values():
            v.zero_()
        eb = 0.0
        q_prev = None
        score_prev = None

    def update(delta, x):
        nonlocal w, b
        en = float(e @ e)
        if en > EPS:
            if x is not None:
                c = BETA * delta / en
                rec = {'delta': delta}
                for k, v in e_parts.items():
                    dq = c * (x[WAIT] @ v - x[CLICKS].mean(0) @ v)
                    rec[k] = float(dq)
                attrib.append(rec)
            w += (BETA * delta / en) * e
        if eb * eb > EPS:
            b += BETA * delta / eb

    for kind, s in seq:
        if kind == 'forced':
            end_life()
            continue
        m = s['meta']
        g = torch.from_numpy(np.load(gdir / f"g_{m['g_idx']:05d}.npy")).float()
        n += 1
        mu += max(1.0 / n, 0.001) * (g.mean(0) - mu)
        x = g - mu
        p = torch.tensor(m['E'])
        k = NAMES.index(m['choice'])

        # A: geometry
        nx = x.norm(dim=1)
        norms['wait'].append(float(nx[WAIT])); norms['keys'].append(float(nx[KEYS].mean())); norms['clicks'].append(float(nx[CLICKS].mean()))
        mc, mk = x[CLICKS].mean(0), x[KEYS].mean(0)
        cos_wait['mean_click_x'].append(float(torch.nn.functional.cosine_similarity(x[WAIT], mc, dim=0)))
        cos_wait['mean_key_x'].append(float(torch.nn.functional.cosine_similarity(x[WAIT], mk, dim=0)))
        lk = (x @ x[k]) / (x[k] @ x[k])                  # leak of a unit raise of Q(s, k)
        if k in CLICKS:
            oc = [i for i in CLICKS if i != k]
            L = leak['click_taken']; L['self'].append(float(lk[k])); L['other_clicks'].append(float(lk[oc].mean()))
            L['keys'].append(float(lk[KEYS].mean())); L['wait'].append(float(lk[WAIT]))
        elif k in KEYS:
            ok = [i for i in KEYS if i != k]
            L = leak['key_taken']; L['self'].append(float(lk[k])); L['clicks'].append(float(lk[CLICKS].mean()))
            L['other_keys'].append(float(lk[ok].mean())); L['wait'].append(float(lk[WAIT]))
        else:
            L = leak['wait_taken']; L['clicks'].append(float(lk[CLICKS].mean())); L['keys'].append(float(lk[KEYS].mean()))

        # B: replay of the center_bias rule
        score = s.get('value')
        if score is not None and score_prev is not None and score < score_prev:
            end_life()
        r = 0.0 if score is None or score_prev is None else symlog(max(0.0, score - score_prev))
        if score is not None:
            score_prev = score
        logE = p.clamp_min(1e-30).log()
        if q_prev is not None:
            qn = b + x @ w
            v = TAU * float(torch.logsumexp(logE + qn / TAU, 0))
            update(r + GAMMA * v - q_prev, x)
        Q = b + x @ w
        pi = torch.softmax(logE + Q / TAU, 0)
        qm = Q.mean()
        trace_rows.append({'t': s['elapsed_s'], 'b': b, 'Qwait_rel': float(Q[WAIT] - qm), 'Qkeys_rel': float(Q[KEYS].mean() - qm),
                           'Qclicks_rel': float(Q[CLICKS].mean() - qm), 'pi_wait': float(pi[WAIT]), 'E_wait': float(p[WAIT]),
                           'pi_keys': float(pi[KEYS].sum()), 'E_keys': float(p[KEYS].sum()),
                           'pi_clicks': float(pi[CLICKS].sum()), 'E_clicks': float(p[CLICKS].sum())})
        group = 'click' if k in CLICKS else 'key' if k in KEYS else 'wait'
        for kk in e_parts:
            e_parts[kk] *= GAMMA * LAMBDA
        e_parts[group] += x[k]
        e.mul_(GAMMA * LAMBDA).add_(x[k])
        eb = GAMMA * LAMBDA * eb + 1.0
        q_prev = float(Q[k])
        dec_i += 1

    def mean(v):
        return float(np.mean(v)) if v else float('nan')

    res = {
        'decisions': dec_i,
        'norms': {k: mean(v) for k, v in norms.items()},
        'cos_wait': {k: mean(v) for k, v in cos_wait.items()},
        'leak': {t: {k: mean(v) for k, v in d.items()} | {'n': len(next(iter(d.values())))} for t, d in leak.items()},
    }
    A = attrib
    pos = [a for a in A if a['delta'] > 0]
    neg = [a for a in A if a['delta'] < 0]
    res['attrib'] = {
        'n_updates': len(A),
        'sum_change_Qwait_minus_Qclick': {k: float(sum(a[k] for a in A)) for k in ('click', 'key', 'wait')},
        'from_positive_delta': {k: float(sum(a[k] for a in pos)) for k in ('click', 'key', 'wait')},
        'from_negative_delta': {k: float(sum(a[k] for a in neg)) for k in ('click', 'key', 'wait')},
    }
    T = trace_rows
    res['replay_by_30s'] = []
    for w0 in range(0, 180, 30):
        rows = [r for r in T if w0 <= r['t'] < w0 + 30]
        if rows:
            res['replay_by_30s'].append({'t': w0, **{k: mean([r[k] for r in rows]) for k in rows[0] if k != 't'}})
    json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps({k: res[k] for k in ('decisions', 'norms', 'cos_wait', 'leak', 'attrib')}, indent=1))
    print('replay by 30 s:')
    for r in res['replay_by_30s']:
        print(' '.join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))


if __name__ == '__main__':
    main()
