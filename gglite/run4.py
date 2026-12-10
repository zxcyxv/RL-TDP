"""실험 4: 관측 잡음과 보상 판독 잡음에서의 계획 머리. 설계와 사전 예측: docs/gglite_exp4_design.md

    python -m gglite.run4   # 과제 300–319, 설정은 실험 3에서 고른 값 그대로 (다시 고르지 않음)
"""
from __future__ import annotations

import json

from .run import COMMON, OUT, _save, run_set, summary

SEEDS = list(range(300, 320))
PLAN = json.loads((OUT / "exp3_select.json").read_text())["chosen"]["plan"] | dict(nmax=128)
VARIANTS = {
    "A_plan": PLAN,
    "B_avg": PLAN | dict(avg=True),
    "C_avg_theta0.3": PLAN | dict(avg=True, theta=0.3),
}
CONDITIONS = {
    "clean": {},
    "rnoise": dict(r_fp=0.01, r_miss=0.03),
    "onoise": dict(flip=0.01),
    "both": dict(flip=0.01, r_fp=0.01, r_miss=0.03),
}

if __name__ == "__main__":
    import sys
    only = sys.argv[1:] or list(CONDITIONS)                  # 조건 일부만 다시 돌릴 때: python -m gglite.run4 onoise both
    path = OUT / "exp4.json"
    res = json.loads(path.read_text()) if path.exists() and sys.argv[1:] else {"variants": VARIANTS, "conditions": CONDITIONS}
    for cname, noise in ((c, CONDITIONS[c]) for c in only):
        for vname, cfg in VARIANTS.items():
            rows = run_set(SEEDS, "plan", COMMON | cfg, "sample", f"{cname} {vname}", noise)
            res[f"{cname}/{vname}"] = dict(summary=summary(rows), rows=rows)
            print(cname, vname, json.dumps(res[f"{cname}/{vname}"]["summary"]), flush=True)
            _save("exp4.json", res)
