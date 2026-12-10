"""실험 6: 유사도가 연속적인 관측(흐린 화면)에서 슬롯 생성 기준 θ. 설계와 사전 예측: docs/gglite_exp6_design.md

    python -m gglite.run6   # 과제 300–319, 실험 5의 D(키 평균, 평균 쓰기)에서 θ만 바꿈, 잡음 없음
"""
from __future__ import annotations

import json

from .run import COMMON, _save, run_set, summary
from .run4 import SEEDS
from .run5 import NEW

D_CFG = NEW["D_keyavg_theta0.3"]
BLURS = (2.0, 4.0)
THETAS = (0.3, 0.7, 0.9)

if __name__ == "__main__":
    res = {"base": D_CFG}
    for b in BLURS:
        for th in THETAS:
            rows = run_set(SEEDS, "plan", COMMON | D_CFG | dict(theta=th), "sample", f"blur{b} theta{th}", dict(blur=b))
            res[f"blur{b}/theta{th}"] = dict(summary=summary(rows), rows=rows)
            print(f"blur{b} theta{th}", json.dumps(res[f"blur{b}/theta{th}"]["summary"]), flush=True)
            _save("exp6.json", res)
