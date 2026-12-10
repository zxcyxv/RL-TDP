"""실험 실행. 설계와 사전 예측: docs/gglite_exp1_design.md

    python -m gglite.run baselines   # 학습 없음: 사전분포(샘플링, argmax), 최단 경로 오라클, 평균 빼기 유무별 슬롯 수
    python -m gglite.run select      # 훈련 과제 20개로 머리별 설정 고르기
    python -m gglite.run test        # 고른 설정으로 숨은 과제 20개
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from .heads import HEADS
from .modules import KeyEncoder, Policy, SlotMemory
from .task import A, BUDGET, D, LIFE_MAX, Task, blur

OUT = Path("runs/gglite")
TRAIN = list(range(0, 20))
TEST = list(range(100, 120))
ACT_SEED = 1                                    # 시작 위치와 행동 샘플링 시드 (restart 규칙: 시드 1)
NMAX = 256
BLOCK = 500

COMMON = dict(gamma=0.99, tau=0.1, e_temp=1.0, theta=0.7, k=4, beta=10.0, center=True, dt=0.2)
GRID = {
    "td": [dict(alpha=a, lam=0.9) for a in (0.1, 0.3, 1.0)],
    "btsp": [dict(tau_et=t, theta_p=th) for t in (0.6, 1.2, 2.4) for th in (0.1, 0.3)],
    "sr": [dict(alpha=a, lam=0.9) for a in (0.1, 0.3, 1.0)],
}


class Agent:
    """백본 대역이 주는 (상태 x, 사전분포 E)만 받는다. 키 → 슬롯 → 가치 머리 → 정책."""

    def __init__(self, head: str, cfg: dict, rng: np.random.Generator, act: str = "sample", n_actions: int = A):
        self.cfg, self.rng, self.act_mode, self.A = cfg, rng, act, n_actions
        nmax = cfg.get("nmax", NMAX)
        self.keys = KeyEncoder(D, cfg["center"])
        self.slots = SlotMemory(D, cfg["theta"], cfg["k"], cfg["beta"], nmax, cfg.get("avg_keys", False),
                                cfg.get("kappa", 0.0), read=cfg.get("read", "cosine"),
                                radius_q=cfg.get("radius_q", 0.25))
        self.pol = Policy(cfg["tau"], cfg["e_temp"])
        self.head = HEADS[head](A=self.A, policy=self.pol, **(cfg | dict(nmax=nmax)))
        self.last = None

    def new_task(self) -> None:
        self.keys.reset()
        self.slots.reset()
        self.head.reset()
        self.last = None                                  # (직전 행동, 직전 슬롯 활성): 전이 모델의 사전 예측용

    def new_life(self) -> None:
        self.head.new_life()
        self.slots.new_life()
        self.last = None

    def _prior(self):
        """사전 예측 π = (1 − ε)·T[a]·p_prev + ε/n (계획 머리의 전이 모델. 다른 머리나 목숨 처음에는 없음)."""
        n = self.slots.n
        if not self.cfg.get("prior") or self.last is None or n == 0 or not hasattr(self.head, "T"):
            return None
        a, pp = self.last
        pred = np.maximum(self.head.T[a, :n, :n] @ pp[:n], 0.0)
        tot = pred.sum()
        pred = pred / tot if tot > 0 else np.full(n, 1.0 / n)
        eps = self.cfg.get("prior_eps", 0.1)
        return (1 - eps) * pred + eps / n

    def see(self, x: np.ndarray, cell=None) -> np.ndarray:
        """cell(에이전트 칸)은 이 머리가 쓰지 않는다 (격자 머리와 같은 호출 꼴)."""
        p = self.slots.write_read(x, self.keys.mu, self._prior())
        self.last = None
        self.keys.observe(x)
        return p

    def act(self, p: np.ndarray, E: np.ndarray) -> int:
        if hasattr(self.head, "see_prior"):
            self.head.see_prior(p, E, self.slots.n)
        pi = self.pol.pi(E, self.head.q(p, self.slots.n))
        if self.act_mode == "argmax":
            if self.cfg.get("tie") == "random":          # 값이 똑같은 행동끼리는 무작위로 (실험 9부터)
                best = np.flatnonzero(pi == pi.max())
                a = int(best[self.rng.integers(len(best))]) if len(best) > 1 else int(best[0])
            else:
                a = int(np.argmax(pi))
        else:
            a = int(self.rng.choice(self.A, p=pi))
        self.last = (a, p)
        return a


def make_agent(head: str, cfg: dict, rng: np.random.Generator, act: str, task: Task):
    if head == "lattice":
        from .lattice import LatticeAgent
        return LatticeAgent(cfg, rng, act, task.A, task.click_cell)
    return Agent(head, cfg, rng, act, task.A)


def run_task(seed: int, head: str, cfg: dict, act: str = "sample", noise: dict | None = None) -> dict:
    """noise: 환경 조건.
    - flip (화면 픽셀이 스텝마다 뒤집힐 확률), r_fp (목표가 아닌 스텝에 보상 1로 잘못 읽을 확률),
      r_miss (목표 도달을 0으로 잘못 읽을 확률). 머리는 잡음 섞인 것을 보고, 지표는 참 보상으로 센다.
    - blur: 화면 흐림 σ. layout: 행동 배치 (small 54개, full 255개. task.layout).
    - lives: single (기호에 닿으면 목숨 끝, LIFE_MAX에서 절단. 실험 1–8) 또는 multi (목표에 닿으면 +1을 받고
      무작위 시작 위치에서 같은 목숨을 이어 간다. 방해 기호에 닿으면 죽는다(머리에게 종료). life_cap에서 절단).
      multi의 판 점수는 대회 하네스처럼 가장 좋았던 목숨의 점수(목숨 안 목표 수의 최댓값)다.
    - budget: 과제 하나의 결정 수 (기본 BUDGET).
    - maps: fixed (지도가 과제 내내 같다. 실험 1–8) 또는 per_life (목숨마다 지도를 새로 뽑는다. 모양, 목표 기호,
      조작 방식은 그대로)"""
    noise = noise or {}
    flip, r_fp, r_miss = noise.get("flip", 0.0), noise.get("r_fp", 0.0), noise.get("r_miss", 0.0)
    multi = noise.get("lives", "single") == "multi"
    budget = noise.get("budget", BUDGET)
    cap = noise.get("life_cap", budget if multi else LIFE_MAX)
    nrng = np.random.default_rng(10_000 + seed)
    task = Task(seed, noise.get("layout", "small"))
    rng = np.random.default_rng(ACT_SEED)
    ag = make_agent(head, cfg, rng, act, task)
    per_life = noise.get("maps", "fixed") == "per_life"
    mrng = np.random.default_rng(20_000 + seed)
    ag.new_task()
    sig = noise.get("blur", 0.0)
    base = (lambda c: blur(task.render(c), sig)) if sig else task.render      # 흐림: 가까운 위치끼리 화면이 겹침
    render = (lambda c: np.abs(base(c) - (nrng.random(D) < flip))) if flip else base
    x = task.new_life(rng)
    p = ag.see(render(x), x)
    nb = -(-budget // BLOCK)
    lives, goals, blocks, t_life, plateaus, noops, life_goals = [], 0.0, np.zeros(nb), 0, 0, 0, 0
    curve = np.zeros(-(-budget // 100))             # 100결정 단위 목표 수
    for t in range(budget):
        a = task.oracle[x] if act == "oracle" else ag.act(p, task.E[x])
        y, done, r = task.step(x, a)
        noops += int(y == x)
        t_life += 1
        if multi and r > 0:                         # 득점: 같은 목숨이 무작위 시작 위치에서 이어진다
            y, done = task.new_life(rng), False
            life_goals += 1
        p2 = ag.see(render(y), y)
        r_obs = r
        if r_miss and r > 0 and nrng.random() < r_miss:
            r_obs = 0.0
        elif r_fp and r == 0 and nrng.random() < r_fp:
            r_obs = 1.0
        info = ag.head.update(p, a, r_obs, p2, None if done else task.E[y], done, ag.slots.n)
        plateaus += int(info.get("plateau", False))
        goals += r
        blocks[t // BLOCK] += r
        curve[t // 100] += r
        if done or t_life >= cap:
            if multi:
                lives.append((t_life, "death" if done else "cut", life_goals))
            else:
                lives.append((t_life, "goal" if r > 0 else ("other" if done else "timeout"), int(r > 0)))
            ag.new_life()
            if per_life:
                task.new_map(mrng)
            x = task.new_life(rng)
            p = ag.see(render(x), x)
            t_life, life_goals = 0, 0
        else:
            x, p = y, p2
    scores = [g for _, _, g in lives] + ([life_goals] if t_life else [])     # 끝나지 않은 마지막 목숨도 센다
    succ = [g > 0 for _, _, g in lives]
    first = succ.index(True) if any(succ) else None
    post5 = float(np.mean(succ[first + 1:first + 6])) if first is not None and len(succ) > first + 1 else None
    blen = np.minimum(BLOCK, budget - BLOCK * np.arange(nb))
    half = budget // 2
    code = {"goal": "g", "other": "o", "timeout": "t", "death": "d", "cut": "c"}
    return dict(seed=seed, scheme=task.scheme, g100=100 * goals / budget, blocks=(100 * blocks / blen).tolist(),
                g100_last=100 * float(curve[half // 100:].sum()) / (budget - half) if budget % 200 == 0 else None,
                lives=len(lives), g100_first600=float(curve[:6].sum()) / 6 if budget >= 600 else None,
                curve=curve.tolist(), best_life=max(scores) if scores else 0, life_scores=scores,
                success=float(np.mean(succ)) if succ else 0.0, first_success=first, post5=post5,
                slots=ag.slots.n, plateaus=plateaus, noop_frac=noops / budget,
                life_seq="".join(code[o] for _, o, _ in lives),
                life_len=float(np.mean([n for n, _, _ in lives])) if lives else None)


def run_set(seeds, head, cfg, act="sample", tag="", noise=None):
    out, t0 = [], time.time()
    for i, s in enumerate(seeds):
        r = run_task(s, head, cfg, act, noise)
        out.append(r)
        print(f"{tag} task {s} ({i + 1}/{len(seeds)}) g100 {r['g100']:.2f} first600 {r['g100_first600']:.2f} "
              f"blocks {[round(b, 1) for b in r['blocks']]} "
              f"success {r['success']:.2f} first {r['first_success']} post5 {r['post5']} slots {r['slots']} "
              f"{time.time() - t0:.0f}s", flush=True)
    return out


def summary(rows) -> dict:
    f = lambda k: (float(np.mean([r[k] for r in rows if r.get(k) is not None]))
                   if any(r.get(k) is not None for r in rows) else None)
    out = {k: f(k) for k in ("g100", "g100_last", "g100_first600", "success", "post5", "slots")} | {
        "blocks": np.mean([r["blocks"] for r in rows], 0).round(2).tolist()}
    if all("curve" in r for r in rows):
        out["curve"] = np.mean([r["curve"] for r in rows], 0).round(2).tolist()
    return out


def _save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1))


def baselines() -> None:
    res = {}
    for split, seeds in (("train", TRAIN), ("test", TEST)):
        for name, act in (("prior_sample", "sample"), ("prior_argmax", "argmax"), ("oracle", "oracle")):
            rows = run_set(seeds, "none", COMMON, act, f"{split} {name}")
            res[f"{split}/{name}"] = dict(summary=summary(rows), rows=rows)
            print(split, name, json.dumps(res[f"{split}/{name}"]["summary"]), flush=True)
        rows = run_set(seeds, "none", COMMON | dict(center=False), "sample", f"{split} prior_sample_nocenter")
        res[f"{split}/prior_sample_nocenter"] = dict(summary=summary(rows), rows=rows)
        print(split, "nocenter slots", json.dumps(res[f"{split}/prior_sample_nocenter"]["summary"]), flush=True)
    _save("baselines.json", res)


def select() -> None:
    res = {}
    for head, grid in GRID.items():
        for i, g in enumerate(grid):
            cfg = COMMON | g
            rows = run_set(TRAIN, head, cfg, "sample", f"select {head} {g}")
            res[f"{head}/{i}"] = dict(head=head, cfg=g, summary=summary(rows), rows=rows)
            print("select", head, g, json.dumps(res[f"{head}/{i}"]["summary"]), flush=True)
            _save("select.json", res)
    best = {}
    for head in GRID:
        cand = [v for v in res.values() if v["head"] == head]
        best[head] = max(cand, key=lambda v: v["summary"]["g100"])["cfg"]
    res["chosen"] = best
    print("chosen", json.dumps(best), flush=True)
    _save("select.json", res)


def test() -> None:
    chosen = json.loads((OUT / "select.json").read_text())["chosen"]
    res = {"chosen": chosen}
    rows = run_set(TEST, "none", COMMON, "sample", "test prior")
    res["prior"] = dict(summary=summary(rows), rows=rows)
    for head, g in chosen.items():
        rows = run_set(TEST, head, COMMON | g, "sample", f"test {head} {g}")
        res[head] = dict(cfg=g, summary=summary(rows), rows=rows)
        print("test", head, json.dumps(res[head]["summary"]), flush=True)
        _save("test.json", res)
    _save("test.json", res)


if __name__ == "__main__":
    {"baselines": baselines, "select": select, "test": test}[sys.argv[1]]()
