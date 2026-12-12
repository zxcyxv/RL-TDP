"""점 클릭 토이: 행동 표현 g(s, a) 위의 공유 선형 머리가 Drex 대역 사전분포를 보정하는가.

과제: 15 × 13 격자(클릭 칸 195개). 매 시행 점이 한 칸에 나타나고, 클릭 한 번으로 점 칸을 맞히면 보상 1, 아니면 0.
사전분포 E (Drex 대역): 점에서 오른쪽으로 2칸 어긋난 곳이 중심인 가우스(σ = 1칸). 점 근처를 누를 줄은 알지만
위치 판단이 일정하게 틀린 경우.
정책: π(a|s) ∝ E(a|s)·exp(Q(s, a)/τ). 행동은 π에서 표본 추출.
머리:
  prior : Q = 0 (Drex 단독)
  rows  : Q(s, a) = w_aᵀ·h(s), h(s) = 점 위치의 장소 부호. 행동별 줄 (지금까지의 꼴)
  g     : Q(s, a) = wᵀ·g(s, a), g = [클릭 위치의 장소 부호, 점에 대한 상대 위치의 장소 부호]. w는 모든 행동이 공유
  gabs  : Q(s, a) = wᵀ·g(a), g = 클릭 위치의 장소 부호만. w 공유
갱신(모두 같은 꼴): 한 시행이 끝이라 γ = 0, δ = r − Q(s, a_t), 정규화 델타 규칙 x ← x + β·δ·f/|f|².
잡음: 표현은 매 시행 가우스 잡음을 받는다(신호 노름의 NOISE배). g는 같은 화면의 선택지 195개 평균을 뺀다.
판 하나: 1단계 T1시행(점은 왼쪽 x ∈ [0, 5], 학습함) → 2단계 T2시행(점은 처음 보는 오른쪽 x ∈ [7, 12], 학습 멈춤).
점은 x ≤ 12에만 둔다(어긋난 중심 x + 2가 격자 안에 있도록). 시드 1에서 판 N_GAMES개를 이어서 만든다.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

W, H = 15, 13
A = W * H
CELLS = np.array([(x, y) for y in range(H) for x in range(W)], float)   # 행동 번호 → 칸 (x, y)
SIG_G, SIG_E = 1.0, 1.0                                                  # 장소 부호 폭, 사전분포 폭 (칸)
OFFSET = np.array([2.0, 0.0])                                            # 사전분포의 위치 판단 오차
TAU, BETA, NOISE = 0.1, 0.5, 0.3
N_GAMES, T1, T2, BLOCK = 20, 600, 300, 100
LEFT = np.array([i for i in range(A) if CELLS[i, 0] <= 5])
RIGHT = np.array([i for i in range(A) if 7 <= CELLS[i, 0] <= 12])
HEADS = ["prior", "rows", "g", "gabs"]


def unit_rows(m: np.ndarray) -> np.ndarray:
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def bumps(p: np.ndarray, c: np.ndarray, sig: float) -> np.ndarray:
    return np.exp(-((p[:, None, :] - c[None, :, :]) ** 2).sum(-1) / (2 * sig * sig))


ABS = unit_rows(bumps(CELLS, CELLS, SIG_G))                                       # [A, 195]
DISP = np.array([(dx, dy) for dy in range(-(H - 1), H) for dx in range(-(W - 1), W)], float)
REL = unit_rows(bumps(DISP, DISP, SIG_G))                                         # [725, 725]


def rel_rows(d: int) -> np.ndarray:
    """칸마다 점 d에 대한 상대 위치의 장소 부호 [A, 725]."""
    disp = (CELLS - CELLS[d]).astype(int)
    return REL[(disp[:, 1] + H - 1) * (2 * W - 1) + (disp[:, 0] + W - 1)]


def log_prior(d: int) -> np.ndarray:
    z = -((CELLS - (CELLS[d] + OFFSET)) ** 2).sum(1) / (2 * SIG_E ** 2)
    return z - np.logaddexp.reduce(z)


def noisy(m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """행마다 신호 노름의 NOISE배인 가우스 잡음을 더한다."""
    norm = np.linalg.norm(m, axis=-1, keepdims=True)
    return m + rng.standard_normal(m.shape) * NOISE * norm / np.sqrt(m.shape[-1])


class Head:
    def __init__(self, kind: str):
        self.kind = kind
        self.w = {"prior": None, "rows": np.zeros((A, A)), "g": np.zeros(A + REL.shape[1]),
                  "gabs": np.zeros(A)}[kind]

    def features(self, d: int, rng: np.random.Generator):
        if self.kind == "rows":
            return noisy(ABS[d], rng)                                   # 상태 부호 h(s) [195]
        if self.kind == "g":
            g = noisy(np.hstack([ABS, rel_rows(d)]), rng)
        elif self.kind == "gabs":
            g = noisy(ABS, rng)
        else:
            return None
        return g - g.mean(0)                                            # 같은 화면의 선택지 평균 빼기

    def q(self, f) -> np.ndarray:
        if self.kind == "prior":
            return np.zeros(A)
        if self.kind == "rows":
            return self.w @ f
        return f @ self.w

    def learn(self, f, a: int, delta: float) -> None:
        if self.kind == "rows":
            self.w[a] += BETA * delta * f / (f @ f)
        elif self.kind in ("g", "gabs"):
            self.w += BETA * delta * f[a] / (f[a] @ f[a])


def play(head: Head, dots: np.ndarray, rng: np.random.Generator, learn: bool) -> tuple[np.ndarray, np.ndarray]:
    hit, greedy = np.zeros(len(dots)), np.zeros(len(dots))
    for t, d in enumerate(dots):
        f = head.features(d, rng)
        q = head.q(f)
        z = log_prior(d) + q / TAU
        p = np.exp(z - z.max())
        p /= p.sum()
        a = int(rng.choice(A, p=p))
        r = float(a == d)
        hit[t], greedy[t] = r, float(int(np.argmax(z)) == d)
        if learn:
            head.learn(f, a, r - q[a])
    return hit, greedy


def main() -> None:
    out = Path(__file__).with_name("results.json")
    ss = np.random.SeedSequence(1)
    games = []
    t0 = time.time()
    for gi, gs in enumerate(ss.spawn(N_GAMES)):
        dot_ss, act_ss = gs.spawn(2)
        rd = np.random.default_rng(dot_ss)
        dots1, dots2 = rd.choice(LEFT, T1), rd.choice(RIGHT, T2)
        rec = {}
        for kind, hs in zip(HEADS, act_ss.spawn(len(HEADS))):
            rng = np.random.default_rng(hs)
            head = Head(kind)
            h1, g1 = play(head, dots1, rng, learn=True)
            h2, g2 = play(head, dots2, rng, learn=False)
            rec[kind] = dict(curve=h1.reshape(-1, BLOCK).mean(1).tolist(),
                             greedy_curve=g1.reshape(-1, BLOCK).mean(1).tolist(),
                             late=float(h1[T1 // 2:].mean()), late_greedy=float(g1[T1 // 2:].mean()),
                             transfer=float(h2.mean()), transfer_greedy=float(g2.mean()))
        games.append(rec)
        print(f"판 {gi + 1}/{N_GAMES} ({time.time() - t0:.0f}초): " +
              "  ".join(f"{k} 후반 {rec[k]['late']:.3f} 전이 {rec[k]['transfer']:.3f}" for k in HEADS), flush=True)
    out.write_text(json.dumps(dict(config=dict(W=W, H=H, SIG_G=SIG_G, SIG_E=SIG_E, OFFSET=OFFSET.tolist(), TAU=TAU,
                                               BETA=BETA, NOISE=NOISE, N_GAMES=N_GAMES, T1=T1, T2=T2, seed=1),
                                   games=games), indent=1))
    report(games)


def report(games: list[dict]) -> None:
    tcrit = 2.093                                                      # t 분포, 자유도 19, 양측 95%
    n = len(games)
    print("\n1단계 학습 곡선 (100시행마다 적중률, 판 평균; 괄호는 argmax 정책의 적중률)")
    for k in HEADS:
        c = np.mean([g[k]["curve"] for g in games], 0)
        gc = np.mean([g[k]["greedy_curve"] for g in games], 0)
        print(f"  {k:6s}" + "".join(f" {a:.3f}({b:.2f})" for a, b in zip(c, gc)))
    print("\n사전분포 대비 차이 (판별 짝 비교, 평균 ± 95% 신뢰구간, 이긴 판 수)")
    for metric in ["late", "transfer"]:
        for k in HEADS[1:]:
            d = np.array([g[k][metric] - g["prior"][metric] for g in games])
            half = tcrit * d.std(ddof=1) / np.sqrt(n)
            print(f"  {metric:8s} {k:5s}: {d.mean():+.3f} ± {half:.3f}  ({int((d > 0).sum())}/{n})")
    print("\n절대값 (판 평균)")
    for k in HEADS:
        print(f"  {k:6s} 후반 {np.mean([g[k]['late'] for g in games]):.3f}  전이 {np.mean([g[k]['transfer'] for g in games]):.3f}"
              f"  (argmax 후반 {np.mean([g[k]['late_greedy'] for g in games]):.3f}, 전이 {np.mean([g[k]['transfer_greedy'] for g in games]):.3f})")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        report(json.loads(Path(__file__).with_name("results.json").read_text())["games"])
    else:
        main()
