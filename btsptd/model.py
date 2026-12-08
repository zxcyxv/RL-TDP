"""BTSP-TD 최소 모델: 흔적 query 선형 어텐션 + δ 의존 plateau.

설계: docs/btsp_td_exp1_design.md
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Config:
    n_bins: int = 100          # 원형 트랙 칸 수 (한 스텝 = 한 칸)
    n_in: int = 100            # CA3형 입력 수 (칸마다 하나)
    n_ca1: int = 200           # CA1 세포 수
    sigma: float = 2.0         # 입력 폭 (칸)
    dt: float = 0.1            # s
    tau_et: float = 1.0        # 적격 흔적 시간상수 (s)
    gamma: float = 0.98        # 스텝당 할인
    kappa: float = 0.01        # plateau 확률 기울기
    p_max: float = 0.1
    quantum: float = 0.05      # plateau 한 번이 만드는 field 정점 (V 단위)
    wmax_mult: float = 5.0     # W_max = 한 번 쓰기의 최대 시냅스 가중치 × 이 값
    variant: str = "main"      # main | C1 | C2 | C3

    @property
    def rho(self) -> float:
        return float(np.exp(-self.dt / self.tau_et))

    def for_variant(self, variant: str) -> "Config":
        if variant == "C1":
            return replace(self, variant=variant, gamma=0.0)
        return replace(self, variant=variant)


def input_matrix(cfg: Config) -> np.ndarray:
    """X[x, j]: 위치 x에서 입력 j의 활동. 원형 가우시안, 정점 1."""
    x = np.arange(cfg.n_bins)[:, None]
    c = np.linspace(0, cfg.n_bins, cfg.n_in, endpoint=False)[None, :]
    d = np.abs(x - c)
    d = np.minimum(d, cfg.n_bins - d)
    return np.exp(-d**2 / (2 * cfg.sigma**2))


def steady_trace(cfg: Config, X: np.ndarray, pos: int) -> np.ndarray:
    """일정 속도로 충분히 달린 뒤 위치 pos까지의 정상 상태 흔적."""
    e = np.zeros(cfg.n_in)
    for k in range(10 * cfg.n_bins):
        e = cfg.rho * e + X[(pos - 10 * cfg.n_bins + 1 + k) % cfg.n_bins]
    return e


def write_scale(cfg: Config, X: np.ndarray) -> tuple[float, float]:
    """η (field 정점 = quantum)와 W_max."""
    e = steady_trace(cfg, X, 0)
    field = X @ e                      # 이 흔적을 한 번 쓰면 생기는 조율 곡선 (η=1)
    eta = cfg.quantum / field.max()
    wmax = cfg.wmax_mult * eta * e.max()
    return float(eta), float(wmax)


def true_value(cfg: Config, reward_pos: int | None) -> np.ndarray:
    """V*(x) = Σ_{k≥1} γ^{k-1} r(x+k), 원형 정상 상태. γ=0이면 다음 칸 보상만."""
    v = np.zeros(cfg.n_bins)
    if reward_pos is None:
        return v
    for x in range(cfg.n_bins):
        k = (reward_pos - x) % cfg.n_bins
        k = cfg.n_bins if k == 0 else k          # x == R: 한 바퀴 뒤
        v[x] = cfg.gamma ** (k - 1) / (1 - cfg.gamma ** cfg.n_bins) if cfg.gamma > 0 else float(k == 1)
    return v


class Agent:
    def __init__(self, cfg: Config, seed: int):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.X = input_matrix(cfg)
        self.eta, self.wmax = write_scale(cfg, self.X)
        self.S = np.zeros((cfg.n_ca1, cfg.n_in))
        self.e = np.zeros(cfg.n_in)               # ẽ_{t-1}
        self.q_prev: np.ndarray | None = None

    def tuning(self) -> np.ndarray:
        """Y[i, x] = S_i · x(x)."""
        return self.S @ self.X.T

    def step(self, pos: int, r: float) -> int:
        """한 스텝 진행. 반환값: 이번 스텝의 plateau 사건 수."""
        cfg = self.cfg
        q = self.X[pos]
        n_events = 0
        if self.q_prev is not None:
            w = self.S.sum(axis=0)
            delta = r + cfg.gamma * (w @ q) - (w @ self.q_prev)
            n_events = self._write(delta)
        self.e = cfg.rho * self.e + q
        self.q_prev = q
        return n_events

    def _write(self, delta: float) -> int:
        cfg, S, e = self.cfg, self.S, self.e
        if delta == 0.0:
            return 0
        if cfg.variant == "C2":                   # 조밀한 기댓값 갱신
            S += self.eta * cfg.kappa * delta * e[None, :]
            np.clip(S, 0.0, self.wmax, out=S)
            return 0
        if delta > 0:
            p = np.full(cfg.n_ca1, min(cfg.p_max, cfg.kappa * delta))
            sign = 1.0
        else:
            if cfg.variant == "C3":
                return 0
            a = S @ e
            tot = a.sum()
            if tot <= 0:
                return 0
            p = np.minimum(cfg.p_max, cfg.n_ca1 * cfg.kappa * (-delta) * a / tot)
            sign = -1.0
        hit = self.rng.random(cfg.n_ca1) < p
        n = int(hit.sum())
        if n:
            S[hit] = np.clip(S[hit] + sign * self.eta * e[None, :], 0.0, self.wmax)
        return n
