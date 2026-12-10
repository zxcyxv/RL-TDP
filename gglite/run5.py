"""실험 5: 슬롯 키 평균 갱신. 설계와 사전 예측: docs/gglite_exp5_design.md

    python -m gglite.run5   # 과제 300–319, 실험 4와 같은 잡음 조건. 설정은 실험 4의 C에 키 평균만 바꿈
"""
from __future__ import annotations

import json
import sys

from .run import COMMON, OUT, _save, run_set, summary
from .run4 import CONDITIONS, SEEDS, VARIANTS

C = VARIANTS["C_avg_theta0.3"]
NEW = {
    "D_keyavg_theta0.3": C | dict(avg_keys=True),
    "E_keyavg_theta0.5": C | dict(avg_keys=True, theta=0.5),
}

if __name__ == "__main__":
    res = {"variants": NEW, "conditions": CONDITIONS}
    for cname, noise in CONDITIONS.items():
        for vname, cfg in NEW.items():
            rows = run_set(SEEDS, "plan", COMMON | cfg, "sample", f"{cname} {vname}", noise)
            res[f"{cname}/{vname}"] = dict(summary=summary(rows), rows=rows)
            print(cname, vname, json.dumps(res[f"{cname}/{vname}"]["summary"]), flush=True)
            _save("exp5.json", res)
