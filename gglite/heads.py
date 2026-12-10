"""가치 머리. 모두 슬롯 활성 p를 입력으로 받고 같은 인터페이스를 쓴다 (역전파 없음, 국소 규칙만).

    reset(): 새 과제    new_life(): 새 목숨 (흔적 비움)
    q(p, n) -> Q[A]     update(p, a, r, p2, E2, done, n) -> 기록용 dict

- NoLearn: Q = 0 (정책 = 사전분포).
- TDQ: 행동별 선형 Q = W[a]·p. TD(λ), 누적 흔적, ‖e‖²로 나누는 정규화 (restart 브랜치 머리와 같은 꼴).
- BTSPQ: 같은 Q. 쓰기는 |δ|가 문턱을 넘을 때만(고원) 한 번에: W += δ·ET. ET는 초 단위 시간척도로 감쇠하는
  포화 적격 흔적 (방금 한 짝은 1이라 그 짝의 오차를 한 번에 다 고친다). W는 [−w_max, w_max]로 묶는다.
- SRQ: 행동별 후속 표상 Ψ[a] (다음 슬롯부터의 할인 점유), 보상 지도 r̂. Q(s, a) = r̂ᵀ·Ψ[a]·p.
  Ψ는 모든 전이에서 TD(λ)로 배우고 (보상이 없어도 배움), r̂는 도착한 화면에서 받은 보상으로 한 번에 쓴다.
- PlanQ: 슬롯 모델을 한 번에 쓴다 — 전이 T[a] (처음에는 "제자리"), 종료 D[a], 보상 R[a], 슬롯별 사전분포.
  가치는 사전분포를 기본 정책으로 둔 soft 가치 반복 (V = τ·log Σ E·exp(Q/τ), Q = R + γ·(1 − D)·V(T·p)),
  이전 스텝의 V에서 이어서 매 결정마다 iters번. 행동 정책에 묶이지 않아 보상 한 번이 아는 전이를 따라 퍼진다.
  bonus > 0이면 안 해 본 (슬롯, 행동) 쌍의 Q에 bonus를 더한다 (결정론적 세계를 가정한 R-max 꼴의 낙관).
  avg = True면 모델 쓰기의 스텝을 1 대신 1/N(슬롯, 행동)으로 한다 (그 쌍에서 본 것의 평균, 잡음에 강함).
부트스트랩은 모두 사전분포에 대한 KL 정규화 정책 기준이다 (soft value, SR은 그 정책의 기댓값).
"""
from __future__ import annotations

import numpy as np

from .modules import Policy

EPS = 1e-8


class NoLearn:
    def __init__(self, A: int, nmax: int, policy: Policy, **_):
        self.A = A

    def reset(self) -> None: ...

    def new_life(self) -> None: ...

    def q(self, p, n) -> np.ndarray:
        return np.zeros(self.A)

    def update(self, p, a, r, p2, E2, done, n) -> dict:
        return {}


class TDQ:
    def __init__(self, A: int, nmax: int, policy: Policy, gamma: float, alpha: float, lam: float, **_):
        self.A, self.nmax, self.pol, self.gamma, self.alpha, self.lam = A, nmax, policy, gamma, alpha, lam
        self.reset()

    def reset(self) -> None:
        self.W = np.zeros((self.A, self.nmax))
        self.new_life()

    def new_life(self) -> None:
        self.e = np.zeros((self.A, self.nmax))

    def q(self, p, n) -> np.ndarray:
        return self.W[:, :n] @ p[:n]

    def _delta(self, p, a, r, p2, E2, done, n) -> float:
        v2 = 0.0 if done else self.pol.soft_value(E2, self.q(p2, n))
        return r + self.gamma * v2 - float(self.W[a, :n] @ p[:n])

    def update(self, p, a, r, p2, E2, done, n) -> dict:
        delta = self._delta(p, a, r, p2, E2, done, n)
        self.e *= self.gamma * self.lam
        self.e[a] += p
        self.W += (self.alpha * delta / (float((self.e ** 2).sum()) + EPS)) * self.e
        return {"delta": delta}


class BTSPQ(TDQ):
    def __init__(self, A: int, nmax: int, policy: Policy, gamma: float, tau_et: float, theta_p: float,
                 dt: float, w_max: float = 1.0, **_):
        self.d_et, self.theta_p, self.w_max = float(np.exp(-dt / tau_et)), theta_p, w_max
        super().__init__(A, nmax, policy, gamma, alpha=1.0, lam=0.0)

    def new_life(self) -> None:
        self.et = np.zeros((self.A, self.nmax))

    def update(self, p, a, r, p2, E2, done, n) -> dict:
        delta = self._delta(p, a, r, p2, E2, done, n)
        self.et *= self.d_et
        self.et[a] = np.minimum(1.0, self.et[a] + p)
        plateau = abs(delta) >= self.theta_p
        if plateau:
            self.W += delta * self.et
            np.clip(self.W, -self.w_max, self.w_max, out=self.W)
        return {"delta": delta, "plateau": bool(plateau)}


class SRQ:
    def __init__(self, A: int, nmax: int, policy: Policy, gamma: float, alpha: float, lam: float,
                 alpha_r: float = 1.0, **_):
        self.A, self.nmax, self.pol = A, nmax, policy
        self.gamma, self.alpha, self.lam, self.alpha_r = gamma, alpha, lam, alpha_r
        self.reset()

    def reset(self) -> None:
        self.Psi = np.zeros((self.A, self.nmax, self.nmax))     # Psi[a, i, j]: 특징 j, 행동 a → 미래 슬롯 i
        self.rhat = np.zeros(self.nmax)
        self.new_life()

    def new_life(self) -> None:
        self.e = np.zeros((self.A, self.nmax))

    def _F(self, p, n) -> np.ndarray:
        return self.Psi[:, :n, :n] @ p[:n]                      # [A, n]

    def q(self, p, n) -> np.ndarray:
        return self._F(p, n) @ self.rhat[:n]

    def update(self, p, a, r, p2, E2, done, n) -> dict:
        pr = p2[:n]
        self.rhat[:n] += self.alpha_r * (r - float(self.rhat[:n] @ pr)) * pr / (float(pr @ pr) + EPS)
        if done:
            target = pr
        else:
            F2 = self._F(p2, n)
            target = pr + self.gamma * (self.pol.pi(E2, F2 @ self.rhat[:n]) @ F2)
        err = target - self.Psi[a, :n, :n] @ p[:n]
        self.e *= self.gamma * self.lam
        self.e[a] += p
        en = self.e[:, :n]
        self.Psi[:, :n, :n] += (self.alpha / (float((en ** 2).sum()) + EPS)) * err[None, :, None] * en[:, None, :]
        return {"delta": float(np.linalg.norm(err))}


class PlanQ:
    def __init__(self, A: int, nmax: int, policy: Policy, gamma: float, iters: int = 10, bonus: float = 0.0,
                 avg: bool = False, **_):
        self.A, self.nmax, self.pol, self.gamma, self.iters, self.bonus = A, nmax, policy, gamma, iters, bonus
        self.avg = avg
        self.reset()

    def reset(self) -> None:
        self.T = np.broadcast_to(np.eye(self.nmax, dtype=np.float32), (self.A, self.nmax, self.nmax)).copy()
        self.D = np.zeros((self.A, self.nmax), np.float32)          # 종료 확률
        self.R = np.zeros((self.A, self.nmax), np.float32)          # 보상
        self.logE = np.zeros((self.nmax, self.A))                    # 슬롯별 사전분포 (본 적 있는 것만)
        self.known = np.zeros(self.nmax, bool)
        self.V = np.zeros(self.nmax)
        self.N = np.zeros((self.A, self.nmax), np.int32)            # (행동, 슬롯) 시도 횟수

    def new_life(self) -> None: ...

    def see_prior(self, p, E, n) -> None:
        i = int(np.argmax(p[:n]))
        self.logE[i] = self.pol.log_prior(E)
        self.known[i] = True

    def _qall(self, n) -> np.ndarray:
        vn = np.einsum("aji,j->ai", self.T[:, :n, :n], self.V[:n])  # [A, n]: 행동 a로 슬롯 i에서 간 곳의 가치
        q = self.R[:, :n] + self.gamma * (1 - self.D[:, :n]) * vn
        if self.bonus:
            q = q + self.bonus * (self.N[:, :n] == 0)
        return q

    def _plan(self, n) -> None:
        k = self.known[:n]
        for _ in range(self.iters):
            q = self._qall(n)
            z = self.logE[:n] + q.T / self.pol.tau                     # [n, A]
            self.V[:n] = np.where(k, self.pol.tau * np.logaddexp.reduce(z, axis=1), 0.0)

    def q(self, p, n) -> np.ndarray:
        return self._qall(n) @ p[:n]

    def update(self, p, a, r, p2, E2, done, n) -> dict:
        pn = p[:n]
        i = int(np.argmax(pn))
        self.N[a, i] += 1
        nn = (float(pn @ pn) + EPS) * (self.N[a, i] if self.avg else 1)
        if not done:
            pred = self.T[a, :n, :n] @ pn
            self.T[a, :n, :n] += np.outer(p2[:n] - pred, pn / nn).astype(np.float32)
            self.see_prior(p2, E2, n)
        self.D[a, :n] += (float(done) - float(self.D[a, :n] @ pn)) * pn / nn
        self.R[a, :n] += (r - float(self.R[a, :n] @ pn)) * pn / nn
        # 슬롯 활성이 퍼져 있으면(관측 잡음 등) 위의 쓰기가 범위를 벗어날 수 있다. 모델을 유효한 범위로 자른다:
        # T 열은 [0, 1]이고 합 ≤ 1 (가치 반복이 수축하도록), D는 [0, 1], R은 [−1, 1]. 원-핫이면 아무것도 바꾸지 않는다.
        cols = np.flatnonzero(pn > 0)
        Ta = self.T[a]                                            # 2차원으로 먼저 꺼낸다 (T[a, :n, cols]는 축 순서가 바뀜)
        tc = np.clip(Ta[:n, cols], 0.0, 1.0)                      # [n, 열]
        Ta[:n, cols] = tc / np.maximum(tc.sum(0, keepdims=True), 1.0)
        np.clip(self.D[a, :n], 0.0, 1.0, out=self.D[a, :n])
        np.clip(self.R[a, :n], -1.0, 1.0, out=self.R[a, :n])
        self._plan(n)
        return {}


HEADS = {"none": NoLearn, "td": TDQ, "btsp": BTSPQ, "sr": SRQ, "plan": PlanQ}
