"""BTSP-TD 실험 5: 호프필드 슬롯 특징으로 읽는 복소 SR (실험 4 트랙, 검증 1단계).

    python -m btsptd.exp5 slots      # θ별 슬롯 수 (학습 없음)
    python -m btsptd.exp5 capacity   # 슬롯 설정별 표상 용량 (릿지, 학습 없음)
    python -m btsptd.exp5 run        # 온라인 TD(λ) + 슬롯 온라인 생성, 이어서 같은 슬롯으로 용량·고정점
설계와 사전 예측: docs/btsp_td_exp5_design.md
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from .exp4 import (ALPHA, BATCH, BURN, C, G, HQ, N, RIDGE, T, decode, episodes, eval_rows, map_err, positions,
                   predict, q_of, query_trace, sample, speed_err)

OUT = Path("runs/btsp_exp5")
NMAX = 6000


def host(z: np.ndarray) -> np.ndarray:
    """붙일 모델의 상태 대역: 흔적 z_t의 실수부·허수부 (800차원), 단위 길이로 정규화."""
    zz = z.reshape(*z.shape[:-2], C * N)
    x = np.concatenate([zz.real, zz.imag], -1).astype(np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class Slots:
    """호프필드 슬롯. 키 = 만들어질 때의 x (단위 벡터). 쓰기: 가장 가까운 키와의 코사인 < θ면 새 슬롯 (한 번에).
    읽기: p = top-k softmax(β·Kᵀx). k = 1이면 가장 가까운 슬롯 하나만 1 (원-핫)."""

    def __init__(self, theta: float, k: int, beta: float, d: int = 2 * C * N, nmax: int = NMAX):
        self.theta, self.k, self.beta = theta, k, beta
        self.K = np.zeros((nmax, d), np.float32)
        self.n = 0
        self.full = False

    def write(self, x: np.ndarray) -> int:
        """x [B, d]를 순서대로 본다. 만든 슬롯 수를 돌려준다."""
        if self.n:
            new = np.flatnonzero((x @ self.K[:self.n].T).max(1) < self.theta)
        else:
            new = np.arange(len(x))
        made = 0
        for b in new:
            if self.n and (self.K[:self.n] @ x[b]).max() >= self.theta:   # 같은 배치 안에서 먼저 만든 슬롯과 겹침
                continue
            if self.n == len(self.K):
                self.full = True
                break
            self.K[self.n] = x[b]
            self.n += 1
            made += 1
        return made

    def __call__(self, x: np.ndarray, n: int | None = None) -> np.ndarray:
        """x [..., d] → p [..., n] (n = 현재 슬롯 수 또는 지정)."""
        n = self.n if n is None else n
        s = x @ self.K[:n].T
        sh = s.shape
        s = s.reshape(-1, n)
        k = min(self.k, n)
        idx = np.argpartition(-s, k - 1, axis=1)[:, :k]
        v = np.take_along_axis(s, idx, 1) * self.beta
        v = np.exp(v - v.max(1, keepdims=True))
        v /= v.sum(1, keepdims=True)
        p = np.zeros_like(s)
        np.put_along_axis(p, idx, v, 1)
        return p.reshape(sh)


def stream_slots(theta: float, k: int, beta: float, n_batches: int, seed: int = 0, log_every: int = 0) -> tuple:
    """TD 실행과 같은 에피소드 흐름으로 슬롯만 만든다. 슬롯 수 곡선도 돌려준다."""
    sl = Slots(theta, k, beta)
    rng = np.random.default_rng(seed)
    curve = []
    for b in range(n_batches):
        v, x0 = sample(rng, BATCH)
        x = host(query_trace(q_of(positions(v, x0, T + 1))))
        for t in range(T + 1):
            sl.write(x[:, t])
        curve.append(sl.n)
        if log_every and b % log_every == log_every - 1:
            print(f"  θ={theta} batch {b + 1} slots {sl.n}", flush=True)
        if sl.full:
            break
    return sl, curve


def slots_main() -> None:
    for theta in (0.8, 0.85, 0.9, 0.93):
        t0 = time.time()
        sl, curve = stream_slots(theta, 1, 1.0, 500)
        marks = {b: curve[b - 1] for b in (10, 50, 100, 200, 300, 400, 500) if b <= len(curve)}
        print(f"θ={theta}: slots by batch {marks} full={sl.full} {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- 표상 용량 (학습 없음)

def ridge(sl: Slots, tr: dict, te: dict) -> dict:
    A = sl(host(tr["z"])).reshape(tr["n"], -1).astype(np.float64)
    Y = tr["M"].reshape(tr["n"], -1)
    Gm = A.T @ A
    D = np.linalg.solve(Gm + RIDGE * np.trace(Gm) / len(Gm) * np.eye(len(Gm)), A.T @ np.c_[Y.real, Y.imag])
    P = sl(host(te["z"])).reshape(te["n"], -1).astype(np.float64) @ D
    Mh = (P[:, :C * N] + 1j * P[:, C * N:]).reshape(-1, C, N)
    return dict(map_err=map_err(Mh, te["M"]), speed=speed_err(Mh, te["M"], te["v"]), decode=decode(Mh, te))


def capacity_main(configs) -> dict:
    tr, te = eval_rows(episodes(1, 300)), eval_rows(episodes(2, 100))
    res = {}
    built = {}
    for theta, k, beta in configs:
        t0 = time.time()
        if theta not in built:
            built[theta] = stream_slots(theta, 1, 1.0, 300)[0]
        sl = built[theta]
        sl.k, sl.beta = k, beta
        name = f"θ={theta} k={k} β={beta:.0f}"
        res[name] = dict(slots=sl.n, **ridge(sl, tr, te))
        print(name, json.dumps(res[name]), f"{time.time() - t0:.0f}s", flush=True)
    return res


# ---------------------------------------------------------------- TD(λ) 고정점 (같은 슬롯)

def lstd(sl: Slots, te: dict, n_ep: int = 200, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    v, x0 = sample(rng, n_ep)
    q = q_of(positions(v, x0, T + 1))
    f = sl(host(query_trace(q)))
    n = sl.n
    S = np.zeros((C, N, n), complex)
    for c in range(C):
        e = np.zeros((n_ep, n), np.complex64)
        Mm = np.zeros((n, n), np.complex64)
        Bm = np.zeros((N, n), np.complex64)
        for t in range(T):
            e = np.complex64(HQ[c]) * e + f[:, t]
            Mm += (f[:, t] - np.complex64(G[c]) * f[:, t + 1]).T @ e
            Bm += q[:, t + 1].T.astype(np.float32) @ e
        Mm = Mm.astype(complex)
        eps = 1e-8 * np.abs(np.diag(Mm)).mean()
        S[c] = np.linalg.solve((Mm + eps * np.eye(n)).T, Bm.astype(complex).T).T
    Mh = predict(S, sl(host(te["z"])).reshape(te["n"], -1))
    return dict(map_err=map_err(Mh, te["M"]), speed=speed_err(Mh, te["M"], te["v"]), decode=decode(Mh, te))


# ---------------------------------------------------------------- 온라인 TD(λ) + 슬롯 온라인 생성

def learn(theta: float, k: int, beta: float, batches: int, te: dict, seed: int = 0, log_every: int = 10) -> dict:
    """실험 4 사후 실행과 같은 TD(λ): 상수 스텝 α/평균‖e‖² (평균은 배치마다 EMA). 슬롯은 처음 보는 상태에서 생긴다."""
    sl = Slots(theta, k, beta)
    S = np.zeros((C, N, NMAX), np.complex64)
    g = G.astype(np.complex64)[:, None, None]
    hq = HQ.astype(np.complex64)[:, None, None]
    rng = np.random.default_rng(seed)
    small = slice(0, 20 * (T - BURN))
    x_small = host(te["z"]).reshape(te["n"], -1)[small]
    nbar = None
    curve, nslots = [], []
    t0 = time.time()
    for b in range(batches):
        v, x0 = sample(rng, BATCH)
        q = q_of(positions(v, x0, T + 1))
        x = host(query_trace(q))                                       # [B, T+1, d]
        for t in range(T + 1):
            sl.write(x[:, t])                                          # 처음 보는 상태 → 새 슬롯 (그 방문에서)
        n = sl.n
        f = sl(x).astype(np.complex64)                                 # [B, T+1, n]
        qn = q.astype(np.float32)
        e = np.zeros((C, BATCH, n), np.complex64)
        en = np.zeros((C, 1), np.float32)
        for t in range(T):                                             # 이번 배치의 평균 ‖e‖² (갱신 전에 잼)
            e = hq * e + f[None, :, t]
            en += (np.abs(e) ** 2).sum(-1).mean(1, keepdims=True) / T
        nbar = en if nbar is None else 0.9 * nbar + 0.1 * en
        w = (ALPHA / (BATCH * nbar))[:, :, None]                       # [C, 1, 1]
        Sn = S[:, :, :n]
        e = np.zeros((C, BATCH, n), np.complex64)
        for t in range(T):
            ft, fn = f[:, t], f[:, t + 1]
            e = hq * e + ft[None]
            d = qn[:, t + 1].T[None] + g * (Sn @ fn.T) - Sn @ ft.T      # [C, N, B]
            Sn += (d * w) @ e
        S[:, :, :n] = Sn
        if b % log_every == log_every - 1:
            curve.append(map_err(predict(S[:, :, :n], sl(x_small)), te["M"][small]))
            nslots.append(n)
            print(f"θ={theta} k={k} β={beta} batch {b + 1} trans {(b + 1) * BATCH * T // 1000}k "
                  f"slots {n} map_err {curve[-1]:.3f} {time.time() - t0:.0f}s", flush=True)
            if not np.isfinite(curve[-1]):
                print("NONFINITE — stop", flush=True)
                break
    Mh = predict(S[:, :, :sl.n], sl(host(te["z"])).reshape(te["n"], -1))
    res = dict(map_err=map_err(Mh, te["M"]), speed=speed_err(Mh, te["M"], te["v"]), decode=decode(Mh, te),
               curve=curve, slots=nslots, transitions=batches * BATCH * T)
    return res, sl


def _np(o):
    return o.item() if hasattr(o, "item") else str(o)


def run_main(configs, batches: int = 500) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    te = eval_rows(episodes(2, 100))
    tr = eval_rows(episodes(1, 300))
    res = {}
    for theta, k, beta in configs:
        name = f"θ={theta} k={k} β={beta}"
        t0 = time.time()
        r, sl = learn(theta, k, beta, batches, te)
        print(name, "TD", json.dumps({a: b for a, b in r.items() if a not in ("curve", "slots")}, default=_np),
              f"{time.time() - t0:.0f}s", flush=True)
        r["capacity"] = ridge(sl, tr, te)
        print(name, "capacity", json.dumps(r["capacity"]), flush=True)
        r["fixed_point"] = lstd(sl, te)
        print(name, "fixed point", json.dumps(r["fixed_point"]), flush=True)
        res[name] = r
        (OUT / "learn.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=_np))


if __name__ == "__main__":
    if sys.argv[1:] == ["slots"]:
        slots_main()
    elif sys.argv[1:2] == ["capacity"]:
        OUT.mkdir(parents=True, exist_ok=True)
        cfg = [(th, k, b / (1 - th)) for th in (0.93, 0.95, 0.97, 0.98) for k, b in ((1, 1.0), (8, 1.0), (8, 3.0))]
        (OUT / "capacity.json").write_text(json.dumps(capacity_main(cfg), ensure_ascii=False, indent=1, default=_np))
    elif sys.argv[1:] == ["run"]:
        run_main([(0.98, 8, 50.0), (0.98, 1, 50.0)])


# ---------------------------------------------------------------- 사후 진단: 표현이 좋으면 슬롯이 몇 개 드는가

def host_sr(M: np.ndarray) -> np.ndarray:
    """가장 좋은 경우의 상태 표현: 참 SR M*_t 자체 (미래가 비슷하면 가깝다). 실수부·허수부, 단위 길이."""
    mm = M.reshape(*M.shape[:-2], C * N)
    x = np.concatenate([mm.real, mm.imag], -1).astype(np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def ideal_main(thetas=(0.7, 0.8, 0.9, 0.95), n_batches: int = 100) -> dict:
    from .exp4 import true_sr
    tr, te = eval_rows(episodes(1, 300)), eval_rows(episodes(2, 100))
    res = {}
    for theta in thetas:
        t0 = time.time()
        sl = Slots(theta, 1, 1.0, d=2 * C * N)
        rng = np.random.default_rng(0)
        for b in range(n_batches):
            v, x0 = sample(rng, BATCH)
            x = host_sr(true_sr(v, x0))
            for t in range(T + 1):
                sl.write(x[:, t])
            if sl.full:
                break
        for k, bb in ((1, 1.0), (8, 1.0)):
            sl.k, sl.beta = k, bb / (1 - theta)
            A = sl(host_sr(tr["M"])).astype(np.float64)
            Y = tr["M"].reshape(tr["n"], -1)
            Gm = A.T @ A
            D = np.linalg.solve(Gm + RIDGE * np.trace(Gm) / len(Gm) * np.eye(len(Gm)), A.T @ np.c_[Y.real, Y.imag])
            P = sl(host_sr(te["M"])).astype(np.float64) @ D
            Mh = (P[:, :C * N] + 1j * P[:, C * N:]).reshape(-1, C, N)
            name = f"θ={theta} k={k}"
            res[name] = dict(slots=sl.n, full=sl.full, map_err=map_err(Mh, te["M"]))
            print(name, json.dumps(res[name]), f"{time.time() - t0:.0f}s", flush=True)
    return res


if __name__ == "__main__" and sys.argv[1:] == ["ideal"]:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ideal.json").write_text(json.dumps(ideal_main(), ensure_ascii=False, indent=1, default=_np))
