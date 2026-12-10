"""실험 8: 행동 선택 — 표본 추출 대 최빈값. 설계와 사전 예측: docs/gglite_exp8_design.md

    python -m gglite.run8   # 과제 300–319. 실험 5의 D에서 행동 선택만 바꿈
"""
from __future__ import annotations

import json

from .run import COMMON, _save, run_set, summary
from .run4 import CONDITIONS, SEEDS
from .run5 import NEW

D_CFG = NEW["D_keyavg_theta0.3"]
VARIANTS = {"sample": "sample", "greedy": "argmax"}     # greedy = π의 최빈값 (log E + Q/τ가 가장 큰 행동)

if __name__ == "__main__":
    res = {"cfg": D_CFG, "conditions": CONDITIONS}
    rows = run_set(SEEDS, "none", COMMON | D_CFG, "argmax", "prior_argmax")   # 관측·보상을 안 쓰므로 조건마다 같다
    res["prior_argmax"] = dict(summary=summary(rows), rows=rows)
    print("prior_argmax", json.dumps(res["prior_argmax"]["summary"]), flush=True)
    _save("exp8.json", res)
    for cname, noise in CONDITIONS.items():
        for vname, act in VARIANTS.items():
            rows = run_set(SEEDS, "plan", COMMON | D_CFG, act, f"{cname} {vname}", noise)
            res[f"{cname}/{vname}"] = dict(summary=summary(rows), rows=rows)
            print(cname, vname, json.dumps(res[f"{cname}/{vname}"]["summary"]), flush=True)
            _save("exp8.json", res)
