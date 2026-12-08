"""범용 흔적-query 선형 Q 헤드 (true online Sarsa(λ)).

어떤 모델의 상태 벡터 h든 받아서, 리플레이 버퍼 없이 실시간으로 선택지별 선형 Q를 학습한다.
설계: docs/btsp_td_stages_design.md

    head = TraceQHead(d=h_dim, n_slots=255)
    head.begin_episode()
    k = head.act(h, mask=valid, prior=model_logits)   # 결정
    head.observe(r, terminal)                          # 결과
"""
from __future__ import annotations

import numpy as np


class TraceQHead:
    def __init__(self, d: int, n_slots: int = 255, alpha: float = 0.3, lam: float = 0.9,
                 gamma: float = 0.97, tau: float = 0.05, normalize: bool = True,
                 ema: float = 1e-3, clip: float = 5.0, whiten: bool = False,
                 refresh: int = 200, shrink: float = 1e-2, seed: int = 0):
        self.d, self.n_slots = d, n_slots
        self.whiten, self.refresh, self.shrink = whiten, refresh, shrink
        self.alpha, self.lam, self.gamma, self.tau = alpha, lam, gamma, tau
        self.normalize, self.ema, self.clip = normalize, ema, clip
        self.rng = np.random.default_rng(seed)
        self.W = np.zeros((n_slots, d + 1))       # 선형 Q (슬롯 × 특징)
        self.E = np.zeros_like(self.W)            # 과거 query의 흔적 (dutch trace)
        self.mu = np.zeros(d)
        self.var = np.ones(d)
        self.n_seen = 0
        if whiten:                                 # 온라인 백색화 (2b단계)
            self.C = np.zeros((d, d))
            self.M = None                          # None이면 아직 차원별 표준화
            self.mu_bar = np.zeros(d)
            self.since = 0
        self.begin_episode()

    # ---- 특징 ----
    def features(self, h, update_stats: bool = True) -> np.ndarray:
        h = np.asarray(h, dtype=float).ravel()
        if not self.normalize:
            return np.append(h, 1.0)
        if update_stats:
            self.n_seen += 1
            rate = max(self.ema, 1.0 / self.n_seen)
            diff = h - self.mu
            self.mu += rate * diff
            self.var += rate * (diff * (h - self.mu) - self.var)
            if self.whiten:
                self.C += rate * ((1.0 - rate) * np.outer(diff, diff) - self.C)
                self.since += 1
        if self.whiten and self.M is not None:
            z = self.M @ (h - self.mu_bar)
        else:
            z = (h - self.mu) / np.sqrt(self.var + 1e-12)
        z = np.clip(z, -self.clip, self.clip)
        return np.append(z, 1.0) / np.sqrt(self.d + 1)

    def _refresh_whitening(self) -> None:
        """M ← (C + εI)^(-1/2). 흔적이 0인 에피소드 경계에서만 부르고, Q가 보존되도록 W를 바꾼다."""
        if self.M is None:
            M_old, mu_old = np.diag(1.0 / np.sqrt(self.var + 1e-12)), self.mu.copy()
        else:
            M_old, mu_old = self.M, self.mu_bar
        ev, U = np.linalg.eigh(self.C)
        ev = np.maximum(ev, 0.0) + self.shrink * max(np.trace(self.C), 1e-12) / self.d
        M_new = (U / np.sqrt(ev)) @ U.T
        M_new_inv = (U * np.sqrt(ev)) @ U.T
        Wz = self.W[:, :-1]
        with np.errstate(all="ignore"):
            WzM = Wz @ M_old
            self.W[:, -1] += WzM @ (self.mu - mu_old)
            self.W[:, :-1] = WzM @ M_new_inv
        self.M, self.mu_bar, self.since = M_new, self.mu.copy(), 0

    # ---- 에피소드 ----
    def begin_episode(self) -> None:
        if getattr(self, "whiten", False) and self.since >= self.refresh:
            self._refresh_whitening()
        self.E[:] = 0.0
        self.Q_old = 0.0
        self.prev: tuple[np.ndarray, int] | None = None
        self.r_pending: float | None = None

    def q_values(self, q: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            return self.W @ q

    def _policy(self, Q: np.ndarray, mask, prior, greedy: bool) -> int:
        with np.errstate(all="ignore"):
            logits = Q / self.tau
            if prior is not None:
                logits = logits + np.asarray(prior, dtype=float)
        # 발산한 기준선에서도 멈추지 않도록 (NaN → 0, ±inf → 유한)
        logits = np.nan_to_num(logits, nan=0.0, posinf=1e300, neginf=-1e300)
        if mask is not None:
            logits = np.where(mask, logits, -np.inf)
        if greedy:
            return int(np.argmax(logits))
        m = logits.max()
        p = np.exp(logits - m)
        p /= p.sum()
        return int(self.rng.choice(len(p), p=p))

    def act(self, h, mask=None, prior=None) -> int:
        q = self.features(h)
        Q = self.q_values(q)
        k = self._policy(Q, mask, prior, greedy=False)
        if self.prev is not None and self.r_pending is not None:
            self._update(self.r_pending, q, k, terminal=False)
        self.prev, self.r_pending = (q, k), None
        return k

    def greedy(self, h, mask=None, prior=None) -> int:
        """학습·통계 갱신 없이 탐욕 선택 (평가용)."""
        q = self.features(h, update_stats=False)
        return self._policy(self.q_values(q), mask, prior, greedy=True)

    def observe(self, r: float, terminal: bool) -> None:
        if terminal:
            if self.prev is not None:
                self._update(r, None, None, terminal=True)
            self.begin_episode()
        else:
            self.r_pending = float(r)

    # ---- true online Sarsa(λ) ----
    def _update(self, r: float, q1, k1, terminal: bool) -> None:
        q, k = self.prev
        a, gl = self.alpha, self.gamma * self.lam
        with np.errstate(all="ignore"):
            Qsa = self.W[k] @ q
            Q1 = 0.0 if terminal else self.W[k1] @ q1
            delta = r + self.gamma * Q1 - Qsa
            c = self.E[k] @ q
            self.E *= gl
            self.E[k] += (1.0 - a * gl * c) * q
            self.W += a * (delta + Qsa - self.Q_old) * self.E
            self.W[k] -= a * (Qsa - self.Q_old) * q
        self.Q_old = Q1
