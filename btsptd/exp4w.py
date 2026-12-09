"""실험 4 후속 (탐색, 사전 예측 없음): Q3 ReLU(W·흔적)에서 W도 TD 오차 역전파로 학습.

    python -m btsptd.exp4w LR [BATCHES]

- S: 사후 실행(global)과 같은 TD(λ) 쓰기 (α / 평균‖e‖², 평균은 배치마다 EMA로 갱신)
- W: semi-gradient TD(0). L = ½·Σ_c‖δ_c‖², 목표 쪽 φ_{t+1}에는 기울기 없음. Adam.
- 편향 없음 (원래 구조 그대로), W 초기값은 고정 W 실행과 같음.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from .exp4 import (ALPHA, BATCH, BURN, C, F_MAIN, G, HQ, N, OUT, T, Feat, decode, episodes, eval_rows,
                   map_err, mean_trace_norm, positions, predict, q_of, query_trace, sample, speed_err)


def hist_input(z: np.ndarray) -> np.ndarray:
    zz = z.reshape(*z.shape[:-2], C * N)
    return np.concatenate([zz.real, zz.imag], -1).astype(np.float32)


def feats(h: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pre = h @ W
    return np.concatenate([np.maximum(pre, 0), np.ones(pre.shape[:-1] + (1,), np.float32)], -1), pre > 0


def learn_w(lr: float, batches: int, te: dict, seed: int = 0, log_every: int = 10) -> dict:
    feat = Feat("hist", F_MAIN, seed)
    W0 = feat.W.copy()
    W = feat.W.copy()
    nbar = mean_trace_norm(feat).astype(np.float32)[:, None]          # [C, 1]
    S = np.zeros((C, N, F_MAIN + 1), np.complex64)
    g = G.astype(np.complex64)[:, None, None]
    hq = HQ.astype(np.complex64)[:, None, None]
    m = np.zeros_like(W)
    v2 = np.zeros_like(W)
    b1, b2, eps, k = 0.9, 0.999, 1e-8, 0
    rng = np.random.default_rng(seed)
    h_te = hist_input(te["z"]).reshape(te["n"], -1)
    small = slice(0, 20 * (T - BURN))
    curve, drift, dead = [], [], []
    for b in range(batches):
        v, x0 = sample(rng, BATCH)
        q = q_of(positions(v, x0, T + 1))
        h = hist_input(query_trace(q))                                   # [B, T+1, 2CN]
        qn = q.astype(np.float32)
        e = np.zeros((C, BATCH, F_MAIN + 1), np.complex64)
        en = np.zeros(C)
        for t in range(T):
            ft, mask = feats(h[:, t], W)
            fn, _ = feats(h[:, t + 1], W)
            e = hq * e + ft[None]
            d = qn[:, t + 1].T[None] + g * (S @ fn.T) - S @ ft.T          # [C, N, B]
            gphi = np.real(np.matmul(S.conj().transpose(0, 2, 1), d)).sum(0)[:-1]   # −∂L/∂φ_t, [F, B]
            grad = -(h[:, t].T @ (gphi.T * mask)) / BATCH                  # ∂L/∂W, [2CN, F]
            w = np.broadcast_to(ALPHA / (BATCH * nbar), (C, BATCH))
            S += (d * w[:, None, :]) @ e
            en += (np.abs(e) ** 2).sum(-1).mean(1)
            k += 1
            m = b1 * m + (1 - b1) * grad
            v2 = b2 * v2 + (1 - b2) * grad ** 2
            W -= lr * (m / (1 - b1 ** k)) / (np.sqrt(v2 / (1 - b2 ** k)) + eps)
        nbar = (0.9 * nbar + 0.1 * (en / T)[:, None]).astype(np.float32)
        if b % log_every == log_every - 1:
            fs, ms = feats(h_te[small], W)
            curve.append(map_err(predict(S, fs), te["M"][small]))
            drift.append(float(np.linalg.norm(W - W0) / np.linalg.norm(W0)))
            dead.append(float((~ms.any(0)).mean()))
            print(f"lr={lr:g} batch {b + 1} trans {(b + 1) * BATCH * T // 1000}k map_err {curve[-1]:.3f} "
                  f"W_drift {drift[-1]:.3f} dead {dead[-1]:.3f}", flush=True)
            if not np.isfinite(curve[-1]):
                print(f"lr={lr:g} NONFINITE — stop", flush=True)
                break
    f_te, _ = feats(h_te, W)
    Mh = predict(S, f_te)
    return dict(lr=lr, map_err=map_err(Mh, te["M"]), speed=speed_err(Mh, te["M"], te["v"]),
                decode=decode(Mh, te), curve=curve, w_drift=drift, dead_frac=dead,
                transitions=batches * BATCH * T)


def _np(o):
    return o.item() if hasattr(o, "item") else str(o)


if __name__ == "__main__":
    lr = float(sys.argv[1])
    batches = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    OUT.mkdir(parents=True, exist_ok=True)
    te = eval_rows(episodes(2, 100))
    t0 = time.time()
    r = learn_w(lr, batches, te)
    (OUT / f"learn_w_lr{lr:g}.json").write_text(json.dumps(r, indent=1, default=_np))
    print(json.dumps({k: v for k, v in r.items() if k not in ("curve", "w_drift", "dead_frac")}, default=_np),
          f"{time.time() - t0:.0f}s", flush=True)
