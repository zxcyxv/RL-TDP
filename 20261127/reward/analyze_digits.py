"""Score readings as exact integers (read_digits_valen.py) against the reader.

Per frame: exact (reading == floor of reader value; Cavebots/none: reading is None),
within 10% (|reading - v| <= 0.1 v, or exact for v < 10).
Per consecutive pair (1 s): reward = symlog(read_j) - symlog(read_i), 0 if either is None;
sign agreement with d = v_j - v_i, ups detected, false ups.
"""
import json, math, sys
from collections import defaultdict
from pathlib import Path


def symlog(x):
    return math.copysign(math.log1p(abs(x)), x)


res = {}
for path in sorted(Path(sys.argv[1]).glob("*.jsonl")):
    recs = [json.loads(l) for l in path.open()]
    g = {"tokens": recs[0].get("tokens")}
    for key in [k for k in ("a", "b") if k in recs[0]]:
        by = defaultdict(lambda: [0, 0, 0])
        for r in recs:
            v = math.floor(r["value"] or 0)
            x = r[key]
            ok = x == v if r["state"] in ("playing", "terminal") else x is None
            near = x is not None and (abs(x - v) <= 0.1 * v if v >= 10 else x == v)
            s = by[r["state"]]
            s[0] += 1; s[1] += ok; s[2] += near
        frame = {st: {"n": n, "exact": round(e / n, 3), "within10%": round(w / n, 3)} for st, (n, e, w) in by.items()}
        rs, ds = [], []
        for a, b in zip(recs, recs[1:]):
            ra, rb = a[key], b[key]
            rs.append(0.0 if ra is None or rb is None else symlog(rb) - symlog(ra))
            ds.append((b["value"] or 0) - (a["value"] or 0))
        sgn = lambda x: (x > 1e-9) - (x < -1e-9)
        up = [d > 0 for d in ds]
        pairs = {"sign_agree": round(sum(sgn(r) == sgn(d) for r, d in zip(rs, ds)) / len(ds), 3),
                 "up_detected": round(sum(sgn(r) > 0 for r, u in zip(rs, up) if u) / max(1, sum(up)), 3),
                 "false_up": round(sum(sgn(r) > 0 for r, u in zip(rs, up) if not u) / max(1, len(up) - sum(up)), 3)}
        g[key] = {"frame": frame, "pairs": pairs}
    res[path.stem] = g
print(json.dumps(res, indent=1))
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
