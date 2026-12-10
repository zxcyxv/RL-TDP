"""실험 8 집계: python -m gglite.report8"""
import json

import numpy as np

from .run import OUT


def breakeven(cv, ca):
    """누적 목표 수가 argmax 이상이 되고 그 뒤로 다시 밑돌지 않는 첫 지점(결정 수). 없으면 None."""
    d = np.cumsum(cv) - np.cumsum(ca)
    for k in range(len(d)):
        if (d[k:] >= 0).all():
            return 100 * (k + 1)
    return None


def main():
    res = json.loads((OUT / "exp8.json").read_text())
    base = res["prior_argmax"]
    bf = {r["seed"]: r["g100_first600"] for r in base["rows"]}
    print(f"prior_argmax first600 {base['summary']['g100_first600']:.2f} last1000 {base['summary']['g100_last']:.2f} "
          f"post5 {base['summary']['post5']:.2f}")
    print(f"{'cond/variant':18s} {'first600':>8s} {'>argmax':>7s} {'last1000':>8s} {'post5':>6s} {'slots':>6s} "
          f"{'breakeven':>9s}  blocks")
    for key, v in res.items():
        if "/" not in key:
            continue
        s, rows = v["summary"], v["rows"]
        wins = sum(r["g100_first600"] > bf[r["seed"]] for r in rows)
        be = breakeven(s["curve"], base["summary"]["curve"])
        print(f"{key:18s} {s['g100_first600']:8.2f} {wins:5d}/20 {s['g100_last']:8.2f} {s['post5']:6.2f} "
              f"{s['slots']:6.1f} {str(be):>9s}  {s['blocks']}")


if __name__ == "__main__":
    main()
