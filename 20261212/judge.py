"""Decision 8 of 2026-12-12: score per second per life, head run against the baseline run.

A life is cut where the reader's score drops (or at the end of the run: that life is cut short, marked '*').
Score per second = the life's best score / the life's length in game seconds (from its first to its last step).
Report: per-life table of both runs; the mean difference head - baseline with a 95% interval (Welch t, lives as
samples); the head run's slope over lives (least squares, with its 95% interval).
Usage: python3 judge.py <head steps.jsonl> <baseline steps.jsonl> [--drop-last]
  --drop-last: leave out each run's last life when it is cut short by the end of the run.
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys

# two-sided 95% t quantiles by degrees of freedom
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042}


def t95(df: float) -> float:
    if df >= 30:
        return 1.96 if df > 120 else 2.042
    keys = sorted(T95)
    for k in keys:
        if df <= k:
            return T95[k]
    return 2.042


def lives(path: str):
    out, cur = [], None
    prev = None
    for line in open(path):
        s = json.loads(line)
        v, t = s.get('value'), s['elapsed_s']
        if v is None:
            continue
        if prev is not None and v < prev:
            out.append(cur)
            cur = None
        if cur is None:
            cur = {'t0': t, 't1': t, 'best': v}
        cur['t1'], cur['best'] = t, max(cur['best'], v)
        prev = v
    if cur is not None:
        cur['cut'] = True
        out.append(cur)
    for L in out:
        L['len'] = max(L['t1'] - L['t0'], 0.2)
        L['sps'] = L['best'] / L['len']
    return out


def main():
    head, base = lives(sys.argv[1]), lives(sys.argv[2])
    if '--drop-last' in sys.argv:
        head = [L for L in head if not L.get('cut')] or head
        base = [L for L in base if not L.get('cut')] or base
    for name, ls in (('head', head), ('baseline', base)):
        print(f"{name}: " + ' / '.join(f"{L['best']} pts {L['len']:.0f}s = {L['sps']:.2f}/s{'*' if L.get('cut') else ''}" for L in ls))
    a, b = [L['sps'] for L in head], [L['sps'] for L in base]
    d = st.mean(a) - st.mean(b)
    if len(a) > 1 and len(b) > 1:
        va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
        se = math.sqrt(va + vb)
        df = (va + vb) ** 2 / ((va ** 2 / (len(a) - 1)) + (vb ** 2 / (len(b) - 1))) if va + vb > 0 else 1
        print(f"mean score/s: head {st.mean(a):.2f} ({len(a)} lives), baseline {st.mean(b):.2f} ({len(b)} lives); "
              f"head - baseline {d:+.2f}, 95% [{d - t95(df) * se:+.2f}, {d + t95(df) * se:+.2f}] (Welch df {df:.1f})")
    if len(a) > 2:
        x = list(range(1, len(a) + 1))
        mx, my = st.mean(x), st.mean(a)
        sxx = sum((xi - mx) ** 2 for xi in x)
        slope = sum((xi - mx) * (yi - my) for xi, yi in zip(x, a)) / sxx
        res = [yi - (my + slope * (xi - mx)) for xi, yi in zip(x, a)]
        se = math.sqrt(sum(r * r for r in res) / (len(a) - 2) / sxx)
        print(f"head slope over lives: {slope:+.2f} score/s per life, 95% [{slope - t95(len(a) - 2) * se:+.2f}, "
              f"{slope + t95(len(a) - 2) * se:+.2f}]")


if __name__ == '__main__':
    main()
