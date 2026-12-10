"""실험 2: 계획 머리, 그리고 τ·e_temp 고르기. 설계와 사전 예측: docs/gglite_exp2_design.md

    python -m gglite.run2 baselines   # 학습 없음: 새 검사 과제(200–219) 포함, e_temp 0.3 샘플링 추가
    python -m gglite.run2 select      # 훈련 과제 20개로 머리별 (τ, e_temp) 고르기
    python -m gglite.run2 test        # 새 검사 과제 20개 (주), 실험 1 검사 과제 20개 (참고)
"""
from __future__ import annotations

import json
import sys

from .run import COMMON, OUT, TRAIN, _save, run_set, summary

TEST_NEW = list(range(200, 220))
TEST_OLD = list(range(100, 120))
HEADS = {
    "btsp": dict(tau_et=0.6, theta_p=0.1),     # 실험 1에서 고른 값
    "sr": dict(alpha=1.0, lam=0.9),            # 실험 1에서 고른 값
    "plan": dict(iters=10),
}
TAUS = (0.03, 0.1, 0.3)
ETEMPS = (1.0, 0.3)
GAMMAS = (0.9, 0.99)


def baselines() -> None:
    res = {}
    for split, seeds in (("train", TRAIN), ("test_new", TEST_NEW), ("test_old", TEST_OLD)):
        for name, act, extra in (("prior_sample", "sample", {}), ("prior_sample_et0.3", "sample", dict(e_temp=0.3)),
                                 ("prior_argmax", "argmax", {}), ("oracle", "oracle", {})):
            rows = run_set(seeds, "none", COMMON | extra, act, f"{split} {name}")
            res[f"{split}/{name}"] = dict(summary=summary(rows), rows=rows)
            print(split, name, json.dumps(res[f"{split}/{name}"]["summary"]), flush=True)
    _save("exp2_baselines.json", res)


def select() -> None:
    res = {}
    for head, h in HEADS.items():
        for tau in TAUS:
            for et in ETEMPS:
                for gm in GAMMAS:
                    g = h | dict(tau=tau, e_temp=et, gamma=gm)
                    rows = run_set(TRAIN, head, COMMON | g, "sample", f"select {head} {g}")
                    key = f"{head}/{tau}/{et}/{gm}"
                    res[key] = dict(head=head, cfg=g, summary=summary(rows), rows=rows)
                    print("select", head, g, json.dumps(res[key]["summary"]), flush=True)
                    _save("exp2_select.json", res)
    res["chosen"] = {head: max((v for v in res.values() if isinstance(v, dict) and v.get("head") == head),
                               key=lambda v: v["summary"]["g100"])["cfg"] for head in HEADS}
    print("chosen", json.dumps(res["chosen"]), flush=True)
    _save("exp2_select.json", res)


def test() -> None:
    chosen = json.loads((OUT / "exp2_select.json").read_text())["chosen"]
    res = {"chosen": chosen}
    for split, seeds in (("test_new", TEST_NEW), ("test_old", TEST_OLD)):
        for head, g in chosen.items():
            rows = run_set(seeds, head, COMMON | g, "sample", f"{split} {head} {g}")
            res[f"{split}/{head}"] = dict(cfg=g, summary=summary(rows), rows=rows)
            print(split, head, json.dumps(res[f"{split}/{head}"]["summary"]), flush=True)
            _save("exp2_test.json", res)


if __name__ == "__main__":
    {"baselines": baselines, "select": select, "test": test}[sys.argv[1]]()
