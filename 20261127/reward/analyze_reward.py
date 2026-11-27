"""Reward from Drex score readings, three estimators of each frame's symlog score:
  E   : expectation over all bins (renormalized without 'none')         [= reward A before]
  MAP : symlog midpoint of the most probable bin
  LOC : expectation over the most probable bin and its 2 neighbours each side
reward = estimate(j) - estimate(i) for consecutive read frames (1 s apart).
Pairs where either frame's top answer is 'none' get reward 0.
Sign agreement uses |r| < eps -> 0, eps = half the smallest symlog bin step at that score
is not used; instead eps = 1e-6 (MAP/LOC exact ties) and 0.05 for E.
Usage: READ_BINS=coarse|fine python3 analyze_reward.py <read dir> [out.json]
"""
import json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from read_score import BINS, MIDS  # noqa: E402
from analyze import auc, spearman, r3  # noqa: E402

SL = [math.copysign(math.log1p(abs(m)), m) for m in MIDS]
K = len(BINS)


def est(p):
    q = p[:K]
    top = max(range(len(p)), key=p.__getitem__)
    if top == K:
        return None
    z = sum(q) or 1e-12
    e = sum(a * b for a, b in zip(q, SL)) / z
    lo, hi = max(0, top - 2), min(K, top + 3)
    zl = sum(q[lo:hi])
    loc = sum(q[k] * SL[k] for k in range(lo, hi)) / zl
    return {"E": e, "MAP": SL[top], "LOC": loc}


res = {}
for path in sorted(Path(sys.argv[1]).glob("*.jsonl")):
    recs = [json.loads(l) for l in path.open()]
    ests = [est(r["p"]) for r in recs]
    g = {}
    for name, eps in (("E", 0.05), ("MAP", 1e-6), ("LOC", 0.02)):
        rs, ds = [], []
        for (a, ea), (b, eb) in zip(zip(recs, ests), zip(recs[1:], ests[1:])):
            r = 0.0 if ea is None or eb is None else eb[name] - ea[name]
            rs.append(r)
            ds.append((b["value"] or 0) - (a["value"] or 0))
        sgn = lambda x, e=0: (x > e) - (x < -e)
        up = [d > 0 for d in ds]
        g[name] = {"sign_agree": r3(sum(sgn(r, eps) == sgn(d) for r, d in zip(rs, ds)) / len(ds)),
                   "auc_up": r3(auc([r for r, u in zip(rs, up) if u], [r for r, u in zip(rs, up) if not u])),
                   "spearman_d": r3(spearman(rs, ds)),
                   "up_detected": r3(sum(sgn(r, eps) > 0 for r, u in zip(rs, up) if u) / max(1, sum(up))),
                   "false_up": r3(sum(sgn(r, eps) > 0 for r, u in zip(rs, up) if not u) / max(1, len(up) - sum(up)))}
    res[path.stem] = g
print(json.dumps(res, indent=1))
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
