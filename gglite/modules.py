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
                 kappa: float = 0.0, window: int = 200, warm: int = 50, read: str = "cosine", radius_q: float = 0.25):
        self.d, self.theta, self.k, self.beta, self.nmax, self.avg_keys = d, theta, k, beta, nmax, avg_keys
        self.kappa, self.window, self.warm = kappa, window, warm
        self.read, self.radius_q = read, radius_q
        self.K = np.zeros((nmax, d), np.float64)
        self.m = np.zeros(nmax, np.int64)
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.m[:] = 0
        self.best: list[float] = []
        self.pair_d2: list[float] = []      # 가능도 읽기: 연속한 두 관측 사이 거리² (잡음 크기 추정용)
        self.prev = None
        self.sq, self.sq_n = 0.0, 0         # 관측 길이²의 누적 평균 (바닥값의 척도)
        self._cache = None

    def new_life(self) -> None:
        self.prev = None                    # 목숨 경계를 건너는 쌍은 세지 않는다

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

    def scales(self) -> tuple[float, float, float]:
        """→ (관측끼리의 골짜기 반경², 관측 한 개의 잡음 몫 N, 가능도 온도). 연속한 두 관측 사이 거리²의 분포에서 구한다.

        행동의 일부는 상태를 바꾸지 않는다. 그래서 이 분포는 "제자리(잡음만)"와 "이동(상태 변화 + 잡음)"의
        두 봉우리다. 두 봉우리를 가르는 골짜기(Otsu: 두 무리 사이 분산이 가장 큰 자리)를 반경²으로 쓴다.
        N = 아래 무리 평균 / 2 (두 관측 모두 잡음이 있으므로). 온도는 아래 무리의 평균 / 차원 수(= 차원당 잡음 분산 × 2)다.
        잡음이 없으면 아래 무리는 0이라 반경과 온도는 바닥값만 남는다. 처음 10쌍 전에는 바닥값이고 N = 0이다."""
        floor = 1e-6 * max(self.sq, 1e-12)
        if len(self.pair_d2) < 10:
            return floor, 0.0, floor
        if self._cache is None or len(self.pair_d2) - self._cache[0] >= 10:
            v = np.sort(np.asarray(self.pair_d2))
            c = np.cumsum(v)
            i = np.arange(1, len(v))                                     # 아래 무리 크기
            m0 = c[:-1] / i
            m1 = (c[-1] - c[:-1]) / (len(v) - i)
            between = i * (len(v) - i) * (m1 - m0) ** 2
            j = int(np.argmax(between))
            R2 = max(0.5 * (v[j] + v[j + 1]), floor)
            T = max(m0[j] / self.d, floor)
            self._cache = (len(self.pair_d2), R2, 0.5 * float(m0[j]), T)
        return self._cache[1], self._cache[2], self._cache[3]

    def _write_read_lik(self, x: np.ndarray, prior) -> np.ndarray:
        """가능도 읽기: 사후 ∝ 사전(전이 모델의 예측) × exp(−‖x − kᵢ‖² / T). 평균 빼기 없음.

        - 공통 배경은 차이 x − kᵢ에서 저절로 지워진다.
        - 새 슬롯: 어느 원형으로도 설명되지 않으면(모든 원형까지의 거리²가 각자의 반경²을 넘으면) 만든다.
        - 온도: 차원당 잡음 분산 × 2 (가우스 가능도 exp(−d²/(2s²))). 반경과 온도는 scales()."""
        if self.prev is not None:
            self.pair_d2.append(float(((x - self.prev) ** 2).sum()))
        self.prev = x.copy()
        self.sq_n += 1
        self.sq += (float(x @ x) - self.sq) / self.sq_n
        R2, N, T = self.scales()
        n = self.n
        d2 = ((self.K[:n] - x) ** 2).sum(1) if n else np.zeros(0)
        p = np.zeros(self.nmax)
        # 원형 i는 관측 m개의 평균이라 잡음이 작다. 관측 한 개의 잡음 몫을 N(= 아래 무리 평균의 절반)이라 하면
        # 같은 상태의 관측과 원형 사이 거리²는 N(1 + 1/m), 다른 상태는 S + N(1 + 1/m)이다.
        # 관측끼리의 골짜기는 S/2 + 2N이므로, 원형 i의 반경² = 골짜기 − N(1 − 1/mᵢ).
        floor = 1e-6 * max(self.sq, 1e-12)
        Rn = np.maximum(R2 - N * (1 - 1 / np.maximum(self.m[:n], 1)), floor) if n else np.zeros(0)
        if (n == 0 or (d2 > Rn).all()) and n < self.nmax:
            self.K[n] = x
            self.m[n] = 1
            self.n += 1
            p[n] = 1.0
            return p
        if self.avg_keys:
            i = int(np.argmin(d2))
            self.m[i] += 1
            self.K[i] += (x - self.K[i]) / self.m[i]
            d2[i] = float(((self.K[i] - x) ** 2).sum())
        z = -d2 / T
        if prior is not None:
            z = z + np.log(np.maximum(prior[:n], 1e-300))
        k = min(self.k, n)
        idx = np.argpartition(-z, k - 1)[:k]
        v = np.exp(z[idx] - z[idx].max())
        p[idx] = v / v.sum()
        return p

    def write_read(self, x: np.ndarray, mu: np.ndarray, prior=None) -> np.ndarray:
        """→ p [nmax] (앞 n개만 의미 있음). prior는 가능도 읽기에서만 쓴다."""
        if self.read == "likelihood":
            return self._write_read_lik(x, prior)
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
