"""실험 4 진단 (사후): TD 기대 갱신 dS/dt = B − S·Ã, Ã = E[w·(φ − gφ′)·eᵀ]. Ã 고유값 실수부 최솟값 (<0이면 α와 무관하게 발산)."""
import numpy as np

from btsptd.exp4 import *  # noqa: F403

def amat(kind, width, weight, tmin=0, n_ep=200, seed=5):
    feat = Feat(kind, width)
    rng = np.random.default_rng(seed)
    v, x0 = sample(rng, n_ep)
    q = q_of(positions(v, x0, T + 1)); f = feat(q, query_trace(q)).astype(np.complex128)
    out = []
    for c in range(C):
        e = np.zeros((n_ep, feat.dim), complex); A = np.zeros((feat.dim, feat.dim), complex)
        for t in range(T):
            e = HQ[c] * e + f[:, t]                      # e ← g·λ·e + φ_t
            if t < tmin: continue
            w = 1 / (np.abs(e) ** 2).sum(1) if weight == "nlms" else np.full(n_ep, 1 / feat.dim)
            A += ((f[:, t] - G[c] * f[:, t + 1]) * w[:, None]).T @ e
        ev = np.linalg.eigvals(A / (n_ep * (T - tmin)))
        out.append((ev.real.min(), (ev.real < 0).sum()))
    return out

if __name__ == "__main__":
  for kind, width in [("cur", 0), ("hist", 0), ("hist", 500)]:
    for weight in ("nlms", "plain"):
        for tmin in (0, BURN):
            r = amat(kind, width, weight, tmin)
            print(f"{kind:4s} w={width:4d} {weight:5s} t>={tmin:2d}  per channel (min Re, #neg):",
                  [(f"{a:.2e}", int(b)) for a, b in r], flush=True)
