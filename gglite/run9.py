"""실험 9: 불변성·등변성 위의 한 번 배우기 (목숨마다 새 지도). 설계와 사전 예측: docs/gglite_exp9_design.md

    python -m gglite.run9          # 과제 300–319, 조건 2개 × 변형 7개
    python -m gglite.run9 report   # 집계
"""
from __future__ import annotations

import json
import sys

import numpy as np

from .run import COMMON, OUT, _save, run_set, summary
from .run4 import SEEDS
from .run5 import NEW

D_CFG = COMMON | NEW["D_keyavg_theta0.3"]
LAT = dict(gamma=0.9, tau=0.01, bonus=0.03, iters=30)
VARIANTS = {
    "prior_argmax": ("none", D_CFG, "argmax"),
    "oracle": ("none", D_CFG, "oracle"),
    "situation": ("plan", D_CFG | dict(tie="random"), "argmax"),
    "lattice": ("lattice", LAT | dict(inv=True, equi=True), "argmax"),
    "lattice_noinv": ("lattice", LAT | dict(inv=False, equi=True), "argmax"),
    "lattice_noequi": ("lattice", LAT | dict(inv=True, equi=False), "argmax"),
    "lattice_none": ("lattice", LAT | dict(inv=False, equi=False), "argmax"),
}
CONDITIONS = {"fixed": dict(maps="fixed"), "per_life": dict(maps="per_life")}


def run() -> None:
    res = {"variants": {k: [h, c, a] for k, (h, c, a) in VARIANTS.items()}, "conditions": CONDITIONS}
    for cname, env in CONDITIONS.items():
        for vname, (head, cfg, act) in VARIANTS.items():
            rows = run_set(SEEDS, head, cfg, act, f"{cname} {vname}", env)
            res[f"{cname}/{vname}"] = dict(summary=summary(rows), rows=rows)
            print(cname, vname, json.dumps(res[f"{cname}/{vname}"]["summary"]), flush=True)
            _save("exp9.json", res)


def report() -> None:
    res = json.loads((OUT / "exp9.json").read_text())
    for cname in CONDITIONS:
        base = {r["seed"]: r["g100_first600"] for r in res[f"{cname}/prior_argmax"]["rows"]}
        print(f"== {cname}")
        print(f"{'variant':16s} {'first600':>8s} {'>argmax':>7s} {'last1000':>8s} {'post5':>6s} {'slots':>6s}  blocks")
        for vname in VARIANTS:
            v = res.get(f"{cname}/{vname}")
            if v is None:
                continue
            s, rows = v["summary"], v["rows"]
            wins = sum(r["g100_first600"] > base[r["seed"]] for r in rows)
            post5 = "-" if s["post5"] is None else f"{s['post5']:.2f}"
            print(f"{vname:16s} {s['g100_first600']:8.2f} {wins:5d}/20 {s['g100_last']:8.2f} {post5:>6s} "
                  f"{s['slots']:6.1f}  {s['blocks']}")


if __name__ == "__main__":
    report() if sys.argv[1:] == ["report"] else run()
