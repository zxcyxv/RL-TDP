"""Summarize a game run (steps.jsonl): per-run best scores, rises, and the GDN agent's diagnostics by minute."""
import json
import sys
from pathlib import Path


def load(run):
    p = next(Path(run).glob('*/steps.jsonl'))
    return [json.loads(l) for l in open(p)]


def bests(steps):
    out, best, prev = [], 0, None
    for s in steps:
        v = s.get('value')
        if v is None:
            continue
        if prev is not None and v < prev:
            out.append(best)
            best = 0
        best = max(best, v)
        prev = v
    out.append(best)
    return out


def rises(steps):
    n, prev = 0, None
    for s in steps:
        v = s.get('value')
        if v is not None and prev is not None and v > prev:
            n += 1
        if v is not None:
            prev = v
    return n


for run in sys.argv[1:]:
    st = load(run)
    print(Path(run).name)
    print('  steps', len(st), ' run bests', bests(st), ' max', max(bests(st)), ' score rises', rises(st))
    ms = [s['meta'] for s in st if 'Q' in s.get('meta', {})]
    if not ms:
        cm = [s['meta']['mass']['click'] for s in st if 'mass' in s.get('meta', {})]
        if cm:
            print('  E click mass mean', round(sum(cm) / len(cm), 3))
        continue
    third = max(1, len(ms) // 3)
    for i in range(3):
        b = ms[i * third:(i + 1) * third]
        avg = lambda k: sum(x[k] for x in b) / len(b)
        print(f'  part {i + 1}: KL {avg("KL"):.3f}  click pi {avg("click_pi"):.3f} E {avg("click_E"):.3f}  '
              f'Qmax {avg("Q_max"):.3f}  |W| {avg("W_norm"):.2f}  cos prev {avg("cos_prev"):.3f} '
              f'mean {avg("cos_mean"):.3f} p90 {avg("cos_p90"):.3f}  rewards {sum(1 for x in b if x["r"] > 0)}')
    big = sorted(ms, key=lambda x: -x['KL'])[:5]
    print('  largest KL turns:', [(x['choice'], round(x['KL'], 2), round(x['pi'], 3), round(x['pE'], 3)) for x in big])
