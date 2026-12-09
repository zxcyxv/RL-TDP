"""실험 4 진단 (사후): TD 기대 갱신 dS/dt = B − S·Ã, Ã = E[w·(φ − gφ′)·eᵀ]. Ã 고유값 실수부 최솟값 (<0이면 α와 무관하게 발산)."""
import sys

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

if __name__ == "__main__" and sys.argv[1:] == []:
  for kind, width in [("cur", 0), ("hist", 0), ("hist", 500)]:
    for weight in ("nlms", "plain"):
        for tmin in (0, BURN):
            r = amat(kind, width, weight, tmin)
            print(f"{kind:4s} w={width:4d} {weight:5s} t>={tmin:2d}  per channel (min Re, #neg):",
                  [(f"{a:.2e}", int(b)) for a, b in r], flush=True)


def lstd(kind, width, n_ep=200, seed=7):
    """TD(λ) 고정점 (사후 진단): S·E[(φ−gφ′)eᵀ] = E[q′eᵀ]. 학습 분포 = TD와 같은 에피소드 전체 스텝, 균일 가중."""
    feat = Feat(kind, width)
    rng = np.random.default_rng(seed)
    v, x0 = sample(rng, n_ep)
    q = q_of(positions(v, x0, T + 1))
    f = feat(q, query_trace(q))
    te = eval_rows(episodes(2, 100))
    ft = feat(te["q"], te["z"]).reshape(te["n"], -1)
    S = np.zeros((C, N, feat.dim), complex)
    for c in range(C):
        e = np.zeros((n_ep, feat.dim), np.complex64)
        Mm = np.zeros((feat.dim, feat.dim), np.complex64)
        Bm = np.zeros((N, feat.dim), np.complex64)
        for t in range(T):
            e = np.complex64(HQ[c]) * e + f[:, t]
            Mm += (f[:, t] - np.complex64(G[c]) * f[:, t + 1]).T @ e
            Bm += q[:, t + 1].T.astype(np.float32) @ e
        Mm = Mm.astype(complex); eps = 1e-8 * np.abs(np.diag(Mm)).mean()
        S[c] = np.linalg.solve((Mm + eps * np.eye(feat.dim)).T, Bm.astype(complex).T).T
    Mh = predict(S, ft)
    return dict(map_err=map_err(Mh, te["M"]), speed=speed_err(Mh, te["M"], te["v"]), decode=decode(Mh, te))


def lstd_main():
    import json
    res = {}
    for name, kind, width in [("Q0 cur", "cur", 0), ("Q2 hist", "hist", 0), ("Q3 relu(hist) F=2000", "hist", 2000)]:
        res[name] = lstd(kind, width)
        print(name, json.dumps(res[name]), flush=True)
    (OUT / "lstd.json").write_text(json.dumps(res, indent=1))


def spectrum():
    """특징 공분산 스펙트럼과, 고유값이 큰 방향만 배웠을 때의 지도 오차 (사후 진단)."""
    tr, te = eval_rows(episodes(1, 300)), eval_rows(episodes(2, 100))
    # TD 학습 분포(모든 t)로 공분산
    ep = episodes(3, 200)
    for name, kind, w in [("Q0 cur", "cur", 0), ("Q3 relu(hist)", "hist", 2000)]:
        feat = Feat(kind, w)
        Fall = feat(ep["q"], ep["z"]).reshape(-1, feat.dim).astype(np.float64)
        Sig = Fall.T @ Fall / len(Fall)
        lam, U = np.linalg.eigh(Sig); lam, U = lam[::-1], U[:, ::-1]
        frac = lam / lam.sum()
        mu = Fall.mean(0); Sc = Sig - np.outer(mu, mu); lc = np.linalg.eigvalsh(Sc)[::-1]
        print(f"{name}: top eig {frac[0]:.3f} of trace | cos(top eigvec, mean) {abs(U[:,0]@mu)/np.linalg.norm(mu):.3f}"
              f" | #eig ≥ 1e-4·trace {np.sum(frac >= 1e-4)} | centered: top {lc[0]/lc.sum():.3f}, #≥1e-4 {np.sum(lc/lc.sum() >= 1e-4)}")
        # 릿지 해를 고유방향별로 잘라 평가: 학습률 α/평균‖e‖² 로 50000 배치스텝 동안 시간상수 < 스텝 수인 방향만 배운다고 보면
        A = feat(tr["q"], tr["z"]).reshape(tr["n"], -1).astype(np.float64)
        At = feat(te["q"], te["z"]).reshape(te["n"], -1).astype(np.float64)
        Y = tr["M"].reshape(tr["n"], -1); Y = np.c_[Y.real, Y.imag]
        Z, Zt = A @ U, At @ U
        for thr in (1e-2, 1e-3, 1e-4, 1e-5, 0):
            k = int(np.sum(frac >= thr)) if thr > 0 else len(frac)
            Gk = Z[:, :k].T @ Z[:, :k]
            D = np.linalg.solve(Gk + 1e-5 * np.trace(Gk) / k * np.eye(k), Z[:, :k].T @ Y)
            P = Zt[:, :k] @ D
            Mh = (P[:, :C * N] + 1j * P[:, C * N:]).reshape(-1, C, N)
            print(f"   directions with λ/trace ≥ {thr:g}: k={k:4d}  map error {map_err(Mh, te['M']):.3f}")


if __name__ == "__main__" and sys.argv[1:] == ["spectrum"]:
    spectrum()


if __name__ == "__main__" and sys.argv[1:] == ["lstd"]:
    lstd_main()
