"""BTSP-TD 범용화 1·2단계 실행과 판정.

    python -m btsptd.stages 1     # 1단계: 임의 특징 격자
    python -m btsptd.stages 2     # 2단계: 얼린 백본 + Drex형 슬롯 읽기
    python -m btsptd.stages 2b    # 2b단계: 같은 과제, 온라인 백색화 헤드
설계와 사전 예측: docs/btsp_td_stages_design.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .head import TraceQHead

OUT = Path("runs/btsp_stages")
FIG = Path("docs/figs/btsp_stages")
SEEDS = range(5)


# ======================= 1단계: 임의 특징 격자 =======================
class Grid:
    def __init__(self, n: int = 8):
        self.n = n
        self.goal = (n - 1, n - 1)

    def reset(self):
        self.pos = (0, 0)
        return self.pos

    def step(self, a: int):
        x, y = self.pos
        dx, dy = [(1, 0), (-1, 0), (0, 1), (0, -1)][a]
        self.pos = (min(max(x + dx, 0), self.n - 1), min(max(y + dy, 0), self.n - 1))
        done = self.pos == self.goal
        return self.pos, (1.0 if done else 0.0), done


def stage1_run(scale: float, normalize: bool, seed: int, episodes: int = 300, max_steps: int = 200,
               whiten: bool = False) -> dict:
    rng = np.random.default_rng(1000 + seed)
    env = Grid()
    n_states = env.n * env.n
    P = rng.standard_normal((128, n_states))
    obs = lambda p: scale * (P[:, p[0] * env.n + p[1]] + 5.0)
    head = TraceQHead(d=128, n_slots=4, alpha=0.3, lam=0.9, gamma=0.97, tau=0.05,
                      normalize=normalize, whiten=whiten, seed=seed)
    lengths = []
    for ep in range(episodes):
        p = env.reset()
        head.begin_episode()
        for t in range(max_steps):
            a = head.act(obs(p))
            p, r, done = env.step(a)
            head.observe(r, done or t == max_steps - 1)
            if done:
                break
        lengths.append(t + 1)
    # 탐욕 평가
    p = env.reset()
    g = max_steps
    for t in range(max_steps):
        p, r, done = env.step(head.greedy(obs(p)))
        if done:
            g = t + 1
            break
    return {"greedy_steps": g, "lengths": lengths, "nan": bool(np.isnan(head.W).any())}


def stage1() -> dict:
    res = {}
    for norm in (True, False):
        for s in (1e-3, 1.0, 1e3):
            key = f"{'norm' if norm else 'raw'}_{s:g}"
            res[key] = [stage1_run(s, norm, seed) for seed in SEEDS]
    j = {}
    g = {k: [r["greedy_steps"] for r in v] for k, v in res.items()}
    means = {k: float(np.mean(v)) for k, v in g.items()}
    j["S1-P1"] = dict(greedy=g, mean=means,
                      ok=all(means[f"norm_{s:g}"] <= 17 for s in (1e-3, 1.0, 1e3)))
    raw_fail = [means[f"raw_{s:g}"] > 28 or any(r["nan"] for r in res[f"raw_{s:g}"]) for s in (1e-3, 1.0, 1e3)]
    j["S1-P2"] = dict(raw_fail_per_scale=raw_fail,
                      nan={k: [r["nan"] for r in v] for k, v in res.items() if k.startswith("raw")},
                      ok=any(raw_fail))
    return {"judge": j, "lengths": {k: [r["lengths"] for r in v] for k, v in res.items()}}


# ============ 2단계: 얼린 백본 + Drex형 슬롯 읽기 ============
N_SLOTS = 255
LEFT, RIGHT, ADV = 0, 1, 2


class FrozenESN:
    """얼린 무작위 순환망. 학습하지 않는다. 헤드에는 상태 h만 넘긴다."""

    def __init__(self, D: int = 256, n_tok: int = 9, emb: int = 16, radius: float = 0.9, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.E = rng.standard_normal((n_tok, emb))
        W = rng.standard_normal((D, D)) / np.sqrt(D)
        self.W = W * radius / np.max(np.abs(np.linalg.eigvals(W)))
        self.Win = rng.standard_normal((D, emb)) / np.sqrt(emb)
        self.W0 = rng.standard_normal((N_SLOTS, D))      # 얼린 사전 읽기 (prior 로짓)
        self.D = D
        self.reset()

    def reset(self):
        self.h = np.zeros(self.D)

    def step(self, tok: int) -> np.ndarray:
        self.h = np.tanh(self.W @ self.h + self.Win @ self.E[tok])
        return self.h

    def prior(self, h: np.ndarray) -> np.ndarray:
        z = self.W0 @ h
        return (z - z.mean()) / (z.std() + 1e-12)


# 토큰: 0=단서A 1=단서B 2..6=방해 7=갈림길 8=진행
def episode_tokens(rng, L1: int, L2: int):
    cue = int(rng.integers(2))
    toks = [cue] + [int(rng.integers(2, 7)) for _ in range(L1)] + [7] + [8] * L2
    return cue, toks


def stage2_run(variant: str, seed: int, L1: int = 5, L2: int = 5, episodes: int = 3000,
               whiten: bool = False) -> dict:
    rng = np.random.default_rng(2000 + seed)
    bb = FrozenESN(seed=seed)
    lam = 0.0 if variant == "lam0" else 0.9
    d = bb.E.shape[1] if variant == "memoryless" else bb.D
    head = TraceQHead(d=d, n_slots=N_SLOTS, alpha=0.3, lam=lam, gamma=0.97, tau=0.05,
                      whiten=whiten, seed=seed)
    m_choice = np.zeros(N_SLOTS, bool); m_choice[[LEFT, RIGHT]] = True
    m_adv = np.zeros(N_SLOTS, bool); m_adv[ADV] = True
    bias = np.zeros(N_SLOTS); bias[LEFT] = 3.0
    correct = []
    for ep in range(episodes):
        cue, toks = episode_tokens(rng, L1, L2)
        bb.reset(); head.begin_episode()
        choice = None
        for t, tok in enumerate(toks):
            h = bb.step(tok)
            x = bb.E[tok] if variant == "memoryless" else h
            mask = m_choice if tok == 7 else m_adv
            prior = bb.prior(h) + (bias if variant == "biased-prior" else 0.0)
            k = head.act(x, mask=mask, prior=prior)
            if tok == 7:
                choice = k
            last = t == len(toks) - 1
            r = float(choice == (LEFT if cue == 0 else RIGHT)) if last else 0.0
            head.observe(r, last)
        correct.append(float(choice == (LEFT if cue == 0 else RIGHT)))
    return {"correct": correct}


def reach_episode(c: list, thr: float = 0.9, win: int = 100) -> int:
    c = np.asarray(c)
    ma = np.convolve(c, np.ones(win) / win, mode="valid")
    idx = np.nonzero(ma >= thr)[0]
    return int(idx[0] + win) if len(idx) else len(c)


def stage2() -> dict:
    variants = ["full", "memoryless", "lam0", "biased-prior"]
    res = {v: [stage2_run(v, s) for s in SEEDS] for v in variants}
    acc = {v: [float(np.mean(r["correct"][-300:])) for r in res[v]] for v in variants}
    m = {v: float(np.mean(a)) for v, a in acc.items()}
    reach = {v: [reach_episode(r["correct"]) for r in res[v]] for v in ["full", "lam0"]}
    j = {
        "S2-P1": dict(acc=acc["full"], mean=m["full"], ok=m["full"] >= 0.9),
        "S2-P2": dict(acc=acc["memoryless"], mean=m["memoryless"], ok=m["memoryless"] <= 0.6),
        "S2-P3": dict(reach=reach, mean={k: float(np.mean(v)) for k, v in reach.items()},
                      ok=float(np.mean(reach["lam0"])) > float(np.mean(reach["full"]))),
        "S2-P4": dict(acc=acc["biased-prior"], mean=m["biased-prior"], ok=m["biased-prior"] >= 0.9),
    }
    sweep = {}
    for L1 in (2, 5, 10, 20):
        rs = [stage2_run("full", s, L1=L1) for s in SEEDS]
        sweep[L1] = [float(np.mean(r["correct"][-300:])) for r in rs]
    j["sweep_L1"] = sweep
    curves = {v: np.mean([r["correct"] for r in res[v]], axis=0).tolist() for v in variants}
    return {"judge": j, "curves": curves}


# ============ 2b단계: 온라인 백색화 (docs/btsp_td_stage2b_design.md) ============
def ridge_decode(L1: int, seed: int, n: int = 3000) -> float:
    """갈림길 시점 백본 상태에서 단서를 오프라인 릿지로 디코딩한 정답률 (상한 참고치)."""
    bb = FrozenESN(seed=seed)
    rng = np.random.default_rng(7 + seed)
    X, y = [], []
    for _ in range(n):
        cue, toks = episode_tokens(rng, L1, 5)
        bb.reset()
        for tok in toks:
            h = bb.step(tok)
            if tok == 7:
                X.append(h.copy()); y.append(2.0 * cue - 1.0)
                break
    X = np.c_[np.array(X), np.ones(n)]; y = np.array(y)
    tr, te = slice(0, 2 * n // 3), slice(2 * n // 3, None)
    w = np.linalg.solve(X[tr].T @ X[tr] + 1e-3 * np.eye(X.shape[1]), X[tr].T @ y[tr])
    return float(np.mean(np.sign(X[te] @ w) == y[te]))


def stage2b() -> dict:
    variants = ["full", "memoryless", "lam0", "biased-prior"]
    res = {v: [stage2_run(v, s, whiten=True) for s in SEEDS] for v in variants}
    acc = {v: [float(np.mean(r["correct"][-300:])) for r in res[v]] for v in variants}
    m = {v: float(np.mean(a)) for v, a in acc.items()}
    reach = {v: [reach_episode(r["correct"]) for r in res[v]] for v in ["full", "lam0"]}
    sweep, ridge = {}, {}
    for L1 in (2, 5, 10, 20):
        rs = res["full"] if L1 == 5 else [stage2_run("full", s, L1=L1, whiten=True) for s in SEEDS]
        sweep[L1] = [float(np.mean(r["correct"][-300:])) for r in rs]
        ridge[L1] = [ridge_decode(L1, s) for s in SEEDS]
    s1 = {f"{sc:g}": [stage1_run(sc, True, seed, whiten=True)["greedy_steps"] for seed in SEEDS]
          for sc in (1e-3, 1.0, 1e3)}
    s1m = {k: float(np.mean(v)) for k, v in s1.items()}
    j = {
        "S2b-P1": dict(acc=acc["full"], mean=m["full"], ok=m["full"] >= 0.9),
        "S2b-P2": dict(acc=acc["memoryless"], mean=m["memoryless"], ok=m["memoryless"] <= 0.6),
        "S2b-P3": dict(reach=reach, mean={k: float(np.mean(v)) for k, v in reach.items()},
                       ok=float(np.mean(reach["lam0"])) > float(np.mean(reach["full"]))),
        "S2b-P4": dict(acc=acc["biased-prior"], mean=m["biased-prior"], ok=m["biased-prior"] >= 0.9),
        "S2b-P5": dict(acc=sweep[2], mean=float(np.mean(sweep[2])), ok=float(np.mean(sweep[2])) >= 0.9),
        "S2b-P6": dict(greedy=s1, mean=s1m, ok=all(v <= 17 for v in s1m.values())),
        "sweep_L1": sweep,
        "ridge_L1": ridge,
    }
    curves = {v: np.mean([r["correct"] for r in res[v]], axis=0).tolist() for v in variants}
    return {"judge": j, "curves": curves}


# ======================= 그림 =======================
def figures(stage: int, out: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    if stage == "1":
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
        for ax, pre in zip(axes, ["norm", "raw"]):
            for s, c in zip(("0.001", "1", "1000"), ("C0", "C1", "C2")):
                L = np.mean(out["lengths"][f"{pre}_{s}"], axis=0)
                ax.plot(np.convolve(L, np.ones(10) / 10, mode="valid"), color=c, label=f"scale {s}")
            ax.axhline(14, color="k", ls="--", lw=0.8)
            ax.set_title("normalized head" if pre == "norm" else "raw (no normalization)", fontsize=9)
            ax.set_xlabel("episode"); ax.set_yscale("log")
        axes[0].set_ylabel("steps to goal (10-ep mean)"); axes[0].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(FIG / "stage1_learning.png", dpi=150); plt.close(fig)
    else:
        fig, ax = plt.subplots(figsize=(7, 3.4))
        for v, c in zip(out["curves"], ("C0", "C1", "C2", "C3")):
            y = np.convolve(out["curves"][v], np.ones(100) / 100, mode="valid")
            ax.plot(y, color=c, label=v)
        ax.axhline(0.9, color="k", ls="--", lw=0.8)
        ax.set_xlabel("episode"); ax.set_ylabel("accuracy (100-ep mean)"); ax.legend(fontsize=8)
        name = "stage2b_learning.png" if stage == "2b" else "stage2_learning.png"
        fig.tight_layout(); fig.savefig(FIG / name, dpi=150); plt.close(fig)


def main() -> None:
    stage = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"1": stage1, "2": stage2, "2b": stage2b}[stage]()
    (OUT / f"stage{stage}.json").write_text(json.dumps(out, ensure_ascii=False))
    figures(stage, out)
    for k, v in out["judge"].items():
        print(k, json.dumps(v, ensure_ascii=False))


if __name__ == "__main__":
    main()
