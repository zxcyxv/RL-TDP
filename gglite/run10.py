"""실험 10: 가능도 슬롯 읽기 (평균 빼기 없음). 설계와 사전 예측: docs/gglite_exp10_design.md

    python -m gglite.run10          # 과제 300–319, 조건 5개 × 변형 2개 (비교 대상은 실험 7 값)
    python -m gglite.run10 report   # 집계
"""
from __future__ import annotations

import json
import sys

from .run import COMMON, OUT, _save, run_set, summary
from .run4 import SEEDS
from .run5 import NEW
from .run7 import CONDITIONS as C7

D_CFG = COMMON | NEW["D_keyavg_theta0.3"]
CONDITIONS = {k: C7[k] for k in ("clean", "onoise", "blur2", "blur4", "blur2+onoise")}
VARIANTS = {"lik_prior": D_CFG | dict(read="likelihood", prior=True), "lik": D_CFG | dict(read="likelihood")}
ARGMAX = 5.83


def run() -> None:
    res = {"variants": VARIANTS, "conditions": CONDITIONS}
    for cname, noise in CONDITIONS.items():
        for vname, cfg in VARIANTS.items():
            rows = run_set(SEEDS, "plan", cfg, "sample", f"{cname} {vname}", noise)
            res[f"{cname}/{vname}"] = dict(summary=summary(rows), rows=rows)
            print(cname, vname, json.dumps(res[f"{cname}/{vname}"]["summary"]), flush=True)
            _save("exp10.json", res)


def report() -> None:
    e7 = json.loads((OUT / "exp7.json").read_text())
    e10 = json.loads((OUT / "exp10.json").read_text())
    b = json.loads((OUT / "exp3_baselines.json").read_text())["test_new/prior_argmax"]["rows"]
    arg = {r["seed"]: r["g100_last"] for r in b}
    print(f"{'condition':13s} " + "  ".join(f"{v:>22s}" for v in ("fixed0.3", "fixed0.9", "lik_prior", "lik")))
    for c in CONDITIONS:
        cells = []
        for src, v in ((e7, "fixed0.3"), (e7, "fixed0.9"), (e10, "lik_prior"), (e10, "lik")):
            x = src.get(f"{c}/{v}")
            if x is None:
                cells.append(f"{'-':>22s}")
                continue
            s, rows = x["summary"], x["rows"]
            wins = sum(r["g100_last"] > arg[r["seed"]] for r in rows)
            cells.append(f"{s['g100_last']:6.2f} /{s['slots']:6.1f} /{wins:3d}/20")
        print(f"{c:13s} " + "  ".join(cells))


if __name__ == "__main__":
    report() if sys.argv[1:] == ["report"] else run()
