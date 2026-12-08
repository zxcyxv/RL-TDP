"""BTSP-TD 실험 3: 복소 할인 SR.

    python -m btsptd.exp3
설계와 사전 예측: docs/btsp_td_exp3_design.md
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .model import Config, input_matrix

OUT = Path("runs/btsp_exp3")
FIG = Path("docs/figs/btsp_exp3")
H = 50            # 복원할 미래 시간표 길이
LAPS = 500
ALPHA = 0.3
LAM = 0.9


def bank(name: str, k: int) -> list[complex]:
    if name == "real":
        tau = 2 * 50 ** (np.arange(k) / (k - 1)) if k > 1 else np.array([50.0])
        return list(1 - 1 / tau)
    P = 100 / 2 ** np.arange(k)
    return [0.98 * np.exp(2j * np.pi / p) for p in P]


BANKS = {"real8": bank("real", 8), "cplx4": bank("cplx", 4), "real1": [0.98]}


def true_code(cfg: Config, X: np.ndarray, g: complex) -> np.ndarray:
    """M*[x, j] = Σ_{k≥1} g^{k-1} X[x+k, j] (원형 정상 상태)."""
    n = cfg.n_bins
    M = np.zeros((n, X.shape[1]), complex)
    for x in range(n):
        for k in range(1, n + 1):
            M[x] += g ** (k - 1) * X[(x + k) % n]
    return M / (1 - g ** n)


def features(codes: list[np.ndarray], gs: list[complex]) -> np.ndarray:
    """[x, j, 실수 차원]. 복소 채널은 실수부·허수부."""
    F = []
    for C, g in zip(codes, gs):
        F.append(C.real)
        if abs(np.imag(g)) > 0:
            F.append(C.imag)
    return np.stack(F, -1)


def timeline(X: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    return np.stack([[X[np.arange(x + 1, x + H + 1) % n, j] for j in range(X.shape[1])] for x in range(n)])


def decode(F: np.ndarray, T: np.ndarray, noise: float = 0.0, seed: int = 0) -> tuple[float, float]:
    """짝수 입력으로 학습, 홀수 입력으로 검사. (R², 도착 시점 오차)."""
    n = F.shape[0]
    rng = np.random.default_rng(seed)
    F = F + noise * F.reshape(-1, F.shape[-1]).std(0) * rng.standard_normal(F.shape)
    tr, te = np.arange(n) % 2 == 0, np.arange(n) % 2 == 1
    A = np.c_[F[:, tr].reshape(-1, F.shape[-1]), np.ones(tr.sum() * n)]
    B = T[:, tr].reshape(-1, H)
    G = A.T @ A
    D = np.linalg.solve(G + 1e-6 * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), A.T @ B)
    At = np.c_[F[:, te].reshape(-1, F.shape[-1]), np.ones(te.sum() * n)]
    Bt = T[:, te].reshape(-1, H)
    P = At @ D
    r2 = 1 - ((P - Bt) ** 2).sum() / ((Bt - Bt.mean(0)) ** 2).sum()
    xs, js = np.meshgrid(np.arange(n), np.arange(n)[te], indexing="ij")
    kstar = ((js - xs) % n).ravel()
    m = (kstar >= 3) & (kstar <= 45)
    khat = P.argmax(1) + 1
    return float(r2), float(np.abs(khat[m] - kstar[m]).mean())


def learn(cfg: Config, X: np.ndarray, gs: list[complex], truth: list[np.ndarray]) -> dict:
    n_in = X.shape[1]
    g = np.array(gs, complex)
    C = len(g)
    S = np.zeros((C, n_in, n_in), complex)
    z = np.zeros((C, n_in), complex)          # q_{t-1}까지의 흔적
    q_prev = None
    curve = []
    Mstar = np.stack(truth)                    # [C, x, j]
    for lap in range(LAPS):
        for pos in range(cfg.n_bins):
            q = X[pos]
            if q_prev is not None:
                d = q[None, :] + g[:, None] * (S @ q) - S @ q_prev          # [C, n_in]
                zz = (np.abs(z) ** 2).sum(1)
                S += (ALPHA / zz)[:, None, None] * d[:, :, None] * z[:, None, :]
            z = g[:, None] * LAM * z + q[None, :]
            q_prev = q
        if lap % 10 == 9:
            M = np.einsum("cjk,xk->cxj", S, X)
            curve.append(float(np.linalg.norm(M - Mstar) / np.linalg.norm(Mstar)))
    M = np.einsum("cjk,xk->cxj", S, X)
    per_ch = [float(np.linalg.norm(M[c] - Mstar[c]) / np.linalg.norm(Mstar[c])) for c in range(C)]
    return {"codes": list(M), "map_err": float(np.linalg.norm(M - Mstar) / np.linalg.norm(Mstar)),
            "per_channel": per_ch, "curve": curve}


def _np(o):
    return o.item() if hasattr(o, "item") else str(o)


def main() -> None:
    cfg = Config()
    X = input_matrix(cfg)
    T = timeline(X)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, gs in BANKS.items():
        truth = [true_code(cfg, X, g) for g in gs]
        lr = learn(cfg, X, gs, truth)
        res[name] = dict(
            map_err=lr["map_err"], per_channel=lr["per_channel"], curve=lr["curve"],
            ideal={nz: decode(features(truth, gs), T, nz) for nz in (0.0, 0.01, 0.05)},
            learned={nz: decode(features(lr["codes"], gs), T, nz) for nz in (0.0, 0.01, 0.05)},
        )
    c, r = res["cplx4"], res["real8"]
    j = {
        "L1": dict(map_err=c["map_err"], ok=c["map_err"] <= 0.1),
        "L2": dict(map_err=r["map_err"], ok=r["map_err"] <= 0.1),
        "L3": dict(r2=c["learned"][0.0][0], dk=c["learned"][0.0][1],
                   ok=c["learned"][0.0][0] >= 0.9 * 0.642 and c["learned"][0.0][1] <= 1.0),
        "L4": dict(cplx=c["learned"][0.0], real=r["learned"][0.0],
                   ok=c["learned"][0.0][0] > r["learned"][0.0][0] and c["learned"][0.0][1] < r["learned"][0.0][1]),
        "desc": {k: {kk: vv for kk, vv in v.items() if kk != "curve"} for k, v in res.items()},
    }
    (OUT / "judgement.json").write_text(json.dumps(j, ensure_ascii=False, indent=1, default=_np))
    (OUT / "curves.json").write_text(json.dumps({k: v["curve"] for k, v in res.items()}))
    figures(res, cfg, X)
    for k, v in j.items():
        print(k, json.dumps(v, ensure_ascii=False, default=_np))


def figures(res: dict, cfg: Config, X: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for name, c in zip(res, ("C1", "C0", "C7")):
        axes[0].plot(np.arange(1, len(res[name]["curve"]) + 1) * 10, res[name]["curve"], color=c, label=name)
    axes[0].set_yscale("log"); axes[0].set_xlabel("lap"); axes[0].set_ylabel("map error"); axes[0].legend(fontsize=8)
    axes[0].axhline(0.1, color="k", lw=0.6, ls="--")
    # 복원 예: 입력 50, 위치 30 (도착 20스텝 뒤)
    T = timeline(X)
    axes[1].plot(np.arange(1, H + 1), T[30, 50], "k", lw=2, label="true future")
    for name, c in zip(("real8", "cplx4", "real1"), ("C1", "C0", "C7")):
        gs = BANKS[name]
        truth = [true_code(cfg, X, g) for g in gs]
        F = features(truth, gs)
        n = F.shape[0]
        tr = np.arange(n) % 2 == 0
        A = np.c_[F[:, tr].reshape(-1, F.shape[-1]), np.ones(tr.sum() * n)]
        B = T[:, tr].reshape(-1, H)
        G = A.T @ A
        D = np.linalg.solve(G + 1e-6 * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), A.T @ B)
        axes[1].plot(np.arange(1, H + 1), np.r_[F[30, 50], 1.0] @ D, color=c, label=f"{name} (ideal code)")
    axes[1].set_xlabel("steps ahead"); axes[1].set_ylabel("input 50 activity"); axes[1].legend(fontsize=7)
    axes[1].set_title("decoded future timeline at position 30", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "fig1_learning_and_decoding.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
