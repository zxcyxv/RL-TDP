"""실험 3: 계획 머리의 탐색 보너스, τ 아래쪽 확장. 설계와 사전 예측: docs/gglite_exp3_design.md

    python -m gglite.run3 baselines   # 학습 없음: 새 검사 과제 300–319
    python -m gglite.run3 select      # 훈련 과제 20개
    python -m gglite.run3 test        # 새 검사 과제 300–319 (주), 200–219 (참고)
"""
from __future__ import annotations

import json
import sys

from .run import COMMON, OUT, TRAIN, _save, run_set, summary

TEST_NEW = list(range(300, 320))
TEST_REF = list(range(200, 220))
GRID = {
    "plan": [dict(iters=10, gamma=0.9, e_temp=1.0, tau=t, bonus=c) for t in (0.01, 0.03) for c in (0.0, 0.01, 0.03, 0.1)],
    "btsp": [dict(tau_et=0.6, theta_p=0.1, gamma=0.99, e_temp=1.0, tau=t) for t in (0.01, 0.03)],
    "sr": [dict(alpha=1.0, lam=0.9, gamma=0.9, e_temp=1.0, tau=t) for t in (0.01, 0.03)],
}


def baselines() -> None:
    res = {}
    for name, act in (("prior_sample", "sample"), ("prior_argmax", "argmax"), ("oracle", "oracle")):
        rows = run_set(TEST_NEW, "none", COMMON, act, f"test_new {name}")
        res[f"test_new/{name}"] = dict(summary=summary(rows), rows=rows)
        print("test_new", name, json.dumps(res[f"test_new/{name}"]["summary"]), flush=True)
    _save("exp3_baselines.json", res)


def select() -> None:
    res = {}
    for head, grid in GRID.items():
        for i, g in enumerate(grid):
            rows = run_set(TRAIN, head, COMMON | g, "sample", f"select {head} {g}")
            res[f"{head}/{i}"] = dict(head=head, cfg=g, summary=summary(rows), rows=rows)
            print("select", head, g, json.dumps(res[f"{head}/{i}"]["summary"]), flush=True)
            _save("exp3_select.json", res)
    cand = lambda h: [v for k, v in res.items() if k != "chosen" and v["head"] == h]
    res["chosen"] = {h: max(cand(h), key=lambda v: v["summary"]["g100"])["cfg"] for h in GRID}
    best0 = max((v for v in cand("plan") if v["cfg"]["bonus"] == 0.0), key=lambda v: v["summary"]["g100"])["cfg"]
    res["chosen"]["plan_nobonus"] = best0
    print("chosen", json.dumps(res["chosen"]), flush=True)
    _save("exp3_select.json", res)


def test() -> None:
    chosen = json.loads((OUT / "exp3_select.json").read_text())["chosen"]
    res = {"chosen": chosen}
    for split, seeds in (("test_new", TEST_NEW), ("test_ref", TEST_REF)):
        for name, g in chosen.items():
            head = "plan" if name.startswith("plan") else name
            rows = run_set(seeds, head, COMMON | g, "sample", f"{split} {name} {g}")
            res[f"{split}/{name}"] = dict(cfg=g, summary=summary(rows), rows=rows)
            print(split, name, json.dumps(res[f"{split}/{name}"]["summary"]), flush=True)
            _save("exp3_test.json", res)


if __name__ == "__main__":
    {"baselines": baselines, "select": select, "test": test}[sys.argv[1]]()
