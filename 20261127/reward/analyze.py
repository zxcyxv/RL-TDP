"""Per game: how well each question form separates score increases (reader d > 0).

AUC: probability a random 'up' pair gets a higher number than a random
'not up' pair (0.5 = chance). acc@0.5 for noul, 3-class accuracy for choice,
Spearman between score's expected level and d. 'majority' is the accuracy of
always answering the most common class.
"""
import json, sys
from collections import Counter
from pathlib import Path


def auc(pos, neg):
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def ranks(xs):
    order = sorted(range(len(xs)), key=xs.__getitem__)
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx) ** 0.5
    vy = sum((b - my) ** 2 for b in ry) ** 0.5
    return cov / (vx * vy) if vx and vy else None


def r3(x):
    return None if x is None else round(x, 3)


if __name__ == "__main__":
    res = {}
    for path in sorted(Path(sys.argv[1]).glob("*.jsonl")):
        recs = [json.loads(l) for l in path.open()]
        cls = ["increased" if r["d"] > 0 else "decreased" if r["d"] < 0 else "unchanged" for r in recs]
        up = [c == "increased" for c in cls]
        pn = [r["noul"]["noul"] for r in recs]
        pc = [r["choice"]["probabilities"]["increased"] for r in recs]
        ps = [r["score"]["score"] for r in recs]
        counts = Counter(cls)
        res[path.stem] = {
            "pairs": len(recs), "classes": dict(counts),
            "noul_auc": r3(auc([p for p, u in zip(pn, up) if u], [p for p, u in zip(pn, up) if not u])),
            "noul_acc@0.5": r3(sum((p > 0.5) == u for p, u in zip(pn, up)) / len(recs)),
            "noul_mean_p_up": r3(sum(p for p, u in zip(pn, up) if u) / max(1, sum(up))),
            "noul_mean_p_notup": r3(sum(p for p, u in zip(pn, up) if not u) / max(1, len(up) - sum(up))),
            "updown_majority_acc": r3(max(sum(up), len(up) - sum(up)) / len(up)),
            "choice_auc_increased": r3(auc([p for p, u in zip(pc, up) if u], [p for p, u in zip(pc, up) if not u])),
            "choice_acc3": r3(sum(r["choice"]["choice"] == c for r, c in zip(recs, cls)) / len(recs)),
            "choice_majority_acc3": r3(counts.most_common(1)[0][1] / len(recs)),
            "choice_confusion": dict(Counter((c, r["choice"]["choice"]) for r, c in zip(recs, cls)).most_common()),
            "score_auc": r3(auc([p for p, u in zip(ps, up) if u], [p for p, u in zip(ps, up) if not u])),
            "score_spearman_d": r3(spearman(ps, [r["d"] for r in recs])),
        }
        res[path.stem]["choice_confusion"] = {f"{a}->{b}": n for (a, b), n in res[path.stem]["choice_confusion"].items()}
    print(json.dumps(res, indent=1))
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
