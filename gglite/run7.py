"""실험 7: 상대 θ (κ × 최근 최고 유사도의 중앙값). 설계와 사전 예측: docs/gglite_exp7_design.md

    python -m gglite.run7   # 과제 300–319. 실험 5의 D에서 슬롯 생성 기준만 바꿈
"""
from __future__ import annotations

import json
from pathlib import Path

from .run import COMMON, OUT, _save, run_set, summary
from .run4 import SEEDS
from .run5 import NEW

D_CFG = NEW["D_keyavg_theta0.3"]
CONDITIONS = {
    "clean": {}, "onoise": dict(flip=0.01),
    "blur2": dict(blur=2.0), "blur2+onoise": dict(blur=2.0, flip=0.01),
    "blur4": dict(blur=4.0), "blur4+onoise": dict(blur=4.0, flip=0.01),
}
VARIANTS = {
    "fixed0.3": D_CFG | dict(theta=0.3), "fixed0.9": D_CFG | dict(theta=0.9),
    "kappa0.8": D_CFG | dict(kappa=0.8), "kappa0.9": D_CFG | dict(kappa=0.9),
}
# 앞 실험에서 같은 구현·설정으로 이미 돌린 것 (결정적이라 다시 돌려도 같다)
REUSE = {("clean", "fixed0.3"): ("exp5.json", "clean/D_keyavg_theta0.3"),
         ("onoise", "fixed0.3"): ("exp5.json", "onoise/D_keyavg_theta0.3"),
         ("blur2", "fixed0.3"): ("exp6.json", "blur2.0/theta0.3"), ("blur2", "fixed0.9"): ("exp6.json", "blur2.0/theta0.9"),
         ("blur4", "fixed0.3"): ("exp6.json", "blur4.0/theta0.3"), ("blur4", "fixed0.9"): ("exp6.json", "blur4.0/theta0.9")}

if __name__ == "__main__":
    res = {"variants": VARIANTS, "conditions": CONDITIONS}
    for cname, noise in CONDITIONS.items():
        for vname, cfg in VARIANTS.items():
            key = f"{cname}/{vname}"
            if (cname, vname) in REUSE:
                f, k = REUSE[(cname, vname)]
                res[key] = json.loads((OUT / f).read_text())[k] | {"reused": f"{f}:{k}"}
            else:
                rows = run_set(SEEDS, "plan", COMMON | cfg, "sample", f"{cname} {vname}", noise)
                res[key] = dict(summary=summary(rows), rows=rows)
            print(cname, vname, json.dumps(res[key]["summary"]), flush=True)
            _save("exp7.json", res)
