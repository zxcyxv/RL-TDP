"""Compare Drex's score reading (read_score.py) with the local reader, per game.

Per frame: hit (most probable bin contains the reader value), within1 (it is the
right bin or a neighbour), |l - symlog(v)| (l: expected symlog score), p_none.
Per consecutive pair of read frames (1 s apart with stride 5): truth d = v_j - v_i;
  reward A = l_j - l_i,  reward B = symlog(s_j - s_i);
sign agreement over pairs (sign 0 when |r| < eps), and AUC of r for d > 0.
Rows are split by the reader state (playing / terminal / menu).
"""
import json, math, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from read_score import BINS, MIDS  # noqa: E402
from analyze import auc, spearman, r3  # noqa: E402


def symlog(x):
    return math.copysign(math.log1p(abs(x)), x)


def bin_of(v):
    for k, (lo, hi) in enumerate(BINS):
        if lo <= v <= hi:
            return k
    return None


EPS = 0.05   # |reward| below this counts as 0 for the sign check (symlog units)


def per_frame(p):
    pn = p[-1]
    q = p[:-1]
    z = sum(q) or 1e-12
    l = sum(pk * symlog(m) for pk, m in zip(q, MIDS)) / z
    s = sum(pk * m for pk, m in zip(q, MIDS)) / z
    top = max(range(len(p)), key=p.__getitem__)
    return l, s, pn, top


res = {}
for path in sorted(Path(sys.argv[1]).glob("*.jsonl")):
    recs = [json.loads(l) for l in path.open()]
    frames = defaultdict(list)
    for r in recs:
        l, s, pn, top = per_frame(r["p"])
        v = r["value"] or 0
        b = bin_of(v)
        r.update(l=l, s=s, pn=pn, top=top)
        frames[r["state"]].append({"hit": top == b, "within1": b is not None and abs(top - b) <= 1,
                                   "err": abs(l - symlog(v)), "pn": pn, "none_top": top == len(BINS),
                                   "l": l, "v": v})
    g = {"frames": len(recs)}
    for st, fs in frames.items():
        n = len(fs)
        g[f"frame[{st}]"] = {"n": n, "hit": r3(sum(f["hit"] for f in fs) / n),
                             "within1": r3(sum(f["within1"] for f in fs) / n),
                             "mean_abs_err_symlog": r3(sum(f["err"] for f in fs) / n),
                             "mean_p_none": r3(sum(f["pn"] for f in fs) / n),
                             "none_is_top": r3(sum(f["none_top"] for f in fs) / n),
                             "spearman_l_v": r3(spearman([f["l"] for f in fs], [f["v"] for f in fs]))}
    pairs = [(a, b) for a, b in zip(recs, recs[1:])]
    d = [(b["value"] or 0) - (a["value"] or 0) for a, b in pairs]
    rA = [b["l"] - a["l"] for a, b in pairs]
    rB = [symlog(b["s"] - a["s"]) for a, b in pairs]
    sgn = lambda x, e=0: (x > e) - (x < -e)
    up = [x > 0 for x in d]
    g["pairs"] = {"n": len(pairs), "d_sign": dict(Counter(sgn(x) for x in d)),
                  "A_sign_agree": r3(sum(sgn(r, EPS) == sgn(x) for r, x in zip(rA, d)) / len(d)),
                  "B_sign_agree": r3(sum(sgn(r, EPS) == sgn(x) for r, x in zip(rB, d)) / len(d)),
                  "A_auc_up": r3(auc([r for r, u in zip(rA, up) if u], [r for r, u in zip(rA, up) if not u])),
                  "B_auc_up": r3(auc([r for r, u in zip(rB, up) if u], [r for r, u in zip(rB, up) if not u])),
                  "A_spearman_d": r3(spearman(rA, d)), "B_spearman_d": r3(spearman(rB, d))}
    res[path.stem] = g
print(json.dumps(res, indent=1))
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
