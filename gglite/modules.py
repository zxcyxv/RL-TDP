"""머리의 공통 모듈. 입력은 얼린 백본이 주는 상태 x와 사전분포 E뿐이다 (대회 에이전트와 같은 인터페이스).

- KeyEncoder: 키 공간. 이 과제에서 앞서 본 상태들의 평균을 빼고 길이 1로 만든다 (표현학습 없음).
- SlotMemory: 호프필드 슬롯. 처음 보는 상태를 한 번에 저장하고, top-k softmax로 읽는다.
- Policy: π ∝ E^(1/e_temp) · exp(Q/τ). 사전분포에 대한 KL 정규화와 같은 꼴이다.
"""
from __future__ import annotations

import numpy as np


class KeyEncoder:
    """μ = 이 과제에서 앞서 본 상태들의 평균 (지금 상태 제외, 처음에는 0). center=False면 μ = 0."""

    def __init__(self, d: int, center: bool = True):
        self.d, self.center = d, center
        self.reset()

    def reset(self) -> None:
        self.mu = np.zeros(self.d, np.float64)
        self.n = 0

    def observe(self, x: np.ndarray) -> None:
        if self.center:
            self.n += 1
            self.mu += (x - self.mu) / self.n


class SlotMemory:
    """키 = 처음 저장할 때의 상태 x 그대로. 유사도는 지금의 μ로 둘 다 평균을 뺀 코사인이다.

    쓰기: 가장 비슷한 슬롯과의 코사인이 θ 미만이면 x를 새 슬롯으로 저장 (한 번에, 경사하강 없음).
    avg_keys = True면, 새 슬롯을 만들지 않은 관측은 가장 비슷한 슬롯의 키를 그 관측 쪽으로 1/m만큼 옮긴다
    (m = 그 슬롯에 들어온 관측 수, 즉 키 = 들어온 관측의 평균).
    kappa > 0이면 θ를 상대값으로 둔다: θ = κ × (최근 관측들이 가장 비슷한 슬롯과 보인 코사인의 중앙값).
    관측 잡음은 같은 상태든 이웃 상태든 유사도를 거의 같은 비율로 낮추므로, 잡음 수준에 맞춰 θ가 저절로 내려간다.
    처음 warm개 관측 동안은 θ = κ.
    읽기: p = 상위 k개 코사인에 softmax(β·cos), 나머지 0. Σp = 1.
    """

    def __init__(self, d: int, theta: float, k: int, beta: float, nmax: int = 512, avg_keys: bool = False,
                 kappa: float = 0.0, window: int = 200, warm: int = 50):
        self.d, self.theta, self.k, self.beta, self.nmax, self.avg_keys = d, theta, k, beta, nmax, avg_keys
        self.kappa, self.window, self.warm = kappa, window, warm
        self.K = np.zeros((nmax, d), np.float64)
        self.m = np.zeros(nmax, np.int64)
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.m[:] = 0
        self.best: list[float] = []

    def threshold(self) -> float:
        if self.kappa <= 0:
            return self.theta
        if len(self.best) < self.warm:
            return self.kappa
        return self.kappa * float(np.median(self.best[-self.window:]))

    def _cos(self, x: np.ndarray, mu: np.ndarray) -> np.ndarray:
        kc = self.K[:self.n] - mu
        xc = x - mu
        return (kc @ xc) / (np.linalg.norm(kc, axis=1) * np.linalg.norm(xc) + 1e-12)

    def write_read(self, x: np.ndarray, mu: np.ndarray) -> np.ndarray:
        """→ p [nmax] (앞 n개만 의미 있음)."""
        cos = self._cos(x, mu) if self.n else np.zeros(0)
        th = self.threshold()
        if self.n:
            self.best.append(float(cos.max()))
        if self.n == 0 or cos.max() < th:
            if self.n < self.nmax:
                self.K[self.n] = x
                self.m[self.n] = 1
                self.n += 1
                cos = self._cos(x, mu)
        elif self.avg_keys:
            i = int(np.argmax(cos))
            self.m[i] += 1
            self.K[i] += (x - self.K[i]) / self.m[i]
            cos = self._cos(x, mu)
        k = min(self.k, self.n)
        idx = np.argpartition(-cos, k - 1)[:k]
        v = self.beta * cos[idx]
        v = np.exp(v - v.max())
        p = np.zeros(self.nmax)
        p[idx] = v / v.sum()
        return p


class Policy:
    def __init__(self, tau: float, e_temp: float = 1.0):
        self.tau, self.e_temp = tau, e_temp

    def log_prior(self, E: np.ndarray) -> np.ndarray:
        le = np.log(np.maximum(E, 1e-12)) / self.e_temp
        return le - np.logaddexp.reduce(le)

    def pi(self, E: np.ndarray, Q: np.ndarray) -> np.ndarray:
        z = self.log_prior(E) + Q / self.tau
        z = np.exp(z - z.max())
        return z / z.sum()

    def soft_value(self, E: np.ndarray, Q: np.ndarray) -> float:
        """V = τ·log Σ_a E(a)·exp(Q(a)/τ): 사전분포에 대한 KL 정규화 최적 정책의 가치 (Q가 0이면 0)."""
        return float(self.tau * np.logaddexp.reduce(self.log_prior(E) + Q / self.tau))
