"""BTSP-TD 실험 6 (검증 2단계): 갈림길에서 두 미래가 섞이지 않는가, 구체적 미래 하나를 꺼낼 수 있는가.

    python -m btsptd.exp6 ideal   # 학습 없음: 참 슬롯 SR로 계산한 상한 (설정 확인)
    python -m btsptd.exp6 run     # 온라인 TD(λ) + 슬롯 온라인 생성, 이어서 평가
설계와 사전 예측: docs/btsp_td_exp6_design.md
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from .exp5 import Slots

OUT = Path("runs/btsp_exp6")

LS, LB = 30, 40                          # 줄기 30칸, 가지 40칸
L = LS + LB                              # 에피소드 상태 수 (t = 0..69)
SIN = COS = np.sqrt(0.5)                 # 가지는 줄기 끝에서 좌우 45°
D, ELL = 256, 1.5                        # 붙일 모델 상태: 2D 위치의 무작위 푸리에 특징 256차원, 길이척도 1.5칸
G = np.array([0.98, 0.98 * np.exp(2j * np.pi / 100)])   # 실수 채널(분포), 복소 채널(도착 시점)
LAM = 0.9
HQ = G * LAM
C = len(G)
THETA, K, BETA = 0.8, 4, 15.0            # 슬롯 생성 기준, 읽기 top-k, 역온도 (β = 3/(1−θ))
ALPHA, BATCH = 0.3, 16
HS = (10, 20, 30, 40)                    # 구체적 미래를 꺼낼 지평 (스텝)
DMIN = 3                                 # 두 가지의 후보 위치가 5.7칸 이상 떨어지는 깊이부터 평가
BETA_R, R_ITERS = 50.0, 20               # 호프필드 검색 역온도, 반복 수
HIT = 2.0                                # 성공 기준: 가능한 미래 위치 중 하나와 2칸 이내
CONC = 0.9                               # 구체성 기준: 검색 결과가 저장 상태 하나와 코사인 0.9 이상 (섞인 채로 멈추지 않음)


def positions(branch: np.ndarray) -> np.ndarray:
    """branch [B] (0 = A 왼쪽, 1 = B 오른쪽) → 위치 [B, L, 2]."""
    t = np.arange(L)
    d = np.maximum(t - LS + 1, 0)                                   # 가지 깊이 (줄기에서는 0)
    sign = np.where(branch == 0, -1.0, 1.0)[:, None]
    x = sign * d[None] * SIN
    y = np.where(t < LS, t, LS - 1 + d * COS)[None].repeat(len(branch), 0)
    return np.stack([x, y], -1)


_rf = np.random.default_rng(42)
WF = _rf.standard_normal((2, D)) / ELL
BF = _rf.uniform(0, 2 * np.pi, D)


def host(pos: np.ndarray) -> np.ndarray:
    """붙일 모델의 상태 대역: 위치의 무작위 푸리에 특징 (조밀한 연속 벡터), 단위 길이."""
    x = np.cos(pos @ WF + BF).astype(np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def locations() -> tuple[np.ndarray, np.ndarray]:
    """모든 위치 110개와 표지 (0 줄기, 1 A, 2 B). 순서: 줄기 0..29, A 깊이 1..40, B 깊이 1..40."""
    pa, pb = positions(np.array([0]))[0], positions(np.array([1]))[0]
    pos = np.concatenate([pa[:LS], pa[LS:], pb[LS:]])
    lab = np.r_[np.zeros(LS), np.ones(LB), 2 * np.ones(LB)].astype(int)
    return pos, lab


def slot_labels(sl: Slots, xs: np.ndarray, lab: np.ndarray, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """슬롯 키는 겪은 상태의 복사본이므로, 가장 비슷한 위치로 슬롯의 위치와 표지를 정한다."""
    i = np.argmax(sl.K[:sl.n] @ xs.T, 1)
    return lab[i], pos[i]


def stream(sl: Slots, rng: np.random.Generator, n_batches: int) -> None:
    for _ in range(n_batches):
        x = host(positions(rng.integers(0, 2, BATCH)))
        for t in range(L):
            sl.write(x[:, t])


def exact_sr(f_seq: np.ndarray) -> np.ndarray:
    """f_seq [2, L, n]: 두 가지 경로의 슬롯 활성. 반환 [2, L, C, n]: M*_c(t) = Σ_{k≥1} g^{k−1} p_{t+k} (끝에서 0)."""
    out = np.zeros(f_seq.shape[:2] + (C, f_seq.shape[-1]), complex)
    M = np.zeros((2, C, f_seq.shape[-1]), complex)
    for t in range(L - 2, -1, -1):
        M = f_seq[:, t + 1, None, :] + G[None, :, None] * M
        out[:, t] = M
    return out


def evaluate(sl: Slots, S: np.ndarray | None) -> dict:
    """S [C, n, n]: 학습한 슬롯 SR (None이면 참 슬롯 SR로 계산한 상한)."""
    pos_all, lab_all = locations()
    xs = host(pos_all)
    slab, spos = slot_labels(sl, xs, lab_all, pos_all)
    n = sl.n
    seqs = positions(np.array([0, 1]))
    f_seq = sl(host(seqs), n).astype(np.float64)                     # [2, L, n]
    Mstar = exact_sr(f_seq)                                            # [2, L, C, n] (줄기 부분은 두 경로가 같지 않음)
    Mstar_mix = Mstar.copy()
    Mstar_mix[:, :LS] = Mstar[:, :LS].mean(0, keepdims=True)           # 줄기 상태의 참값 = 두 가지의 평균 (50/50)
    if S is None:
        Mh = Mstar_mix
    else:
        Mh = np.einsum("cij,blj->blci", S[:, :n, :n], f_seq)
    res = {}
    # 지도 오차 (학습한 슬롯 SR 대 참 슬롯 SR, 모든 상태, 채널별)
    res["map_err"] = [float(np.linalg.norm(Mh[:, :, c] - Mstar_mix[:, :, c]) / np.linalg.norm(Mstar_mix[:, :, c]))
                      for c in range(C)]
    # G1: 줄기 상태에서 가지 A 질량 비율 (실수 채널)
    r = np.maximum(Mh[0, :LS, 0].real, 0)                              # [LS, n]
    mA, mB = r[:, slab == 1].sum(1), r[:, slab == 2].sum(1)
    fracA = mA / (mA + mB)
    res["fracA"] = fracA.tolist()
    res["split_dev"] = float(np.abs(fracA - 0.5).mean())
    # G5: 가지 슬롯의 도착 시점 복원 (복소 채널 위상), 줄기 상태 0..29에서
    z = Mh[0, :LS, 1]                                                  # [LS, n]
    khat = 1 + (np.angle(z) % (2 * np.pi)) * 100 / (2 * np.pi)
    depth = np.where(slab > 0, np.rint((spos[:, 1] - (LS - 1)) / COS), 0)   # 슬롯 위치의 가지 깊이 (1..40)
    kstar = (LS - 1 - np.arange(LS))[:, None] + depth[None]
    br = slab > 0
    res["arrival_err"] = float(np.abs(khat[:, br] - kstar[:, br]).mean())
    # G2–G4: 지평 h의 구체적 미래
    W_dec = np.linalg.lstsq(np.c_[xs, np.ones(len(xs))], pos_all, rcond=None)[0]   # 위치 선형 복원기 (조밀 그대로 읽기)
    Kn = sl.K[:n].astype(np.float64)

    def retrieve(xi: np.ndarray) -> np.ndarray:
        xi = xi / np.linalg.norm(xi)
        for _ in range(R_ITERS):
            s = BETA_R * (Kn @ xi)
            a = np.exp(s - s.max())
            a /= a.sum()
            xi = Kn.T @ a
            xi /= np.linalg.norm(xi)
        c = Kn @ xi
        return spos[np.argmax(c)], float(c.max())

    rows = []
    for h in HS:
        for i in range(LS):
            d = h - (LS - 1 - i)                                       # 지평 h에서의 가지 깊이
            if d < DMIN or d > LB:
                continue
            cand = np.array([[-d * SIN, LS - 1 + d * COS], [d * SIN, LS - 1 + d * COS]])
            dist = lambda p: float(np.min(np.linalg.norm(cand - p, axis=1)))
            mu = np.abs(z[i]) * (np.abs(khat[i] - h) <= 1)             # 슬롯 방식: 도착 시점이 h ± 1인 슬롯
            p_slot, c_slot = retrieve(Kn.T @ mu) if mu.sum() > 0 else (np.array([np.nan, np.nan]), 0.0)
            m = 0.5 * (host(cand[:1])[0] + host(cand[1:])[0])           # 참 평균 미래 상태 (조밀, 정확값)
            p_lin = np.r_[m, 1] @ W_dec
            p_hop, c_hop = retrieve(m)
            fail = lambda p, c: dist(p) if (c >= CONC and np.all(np.isfinite(p))) else np.inf
            rows.append(dict(h=h, i=i, d=d, slot=fail(p_slot, c_slot), slot_cos=c_slot, slot_x=float(p_slot[0]),
                             dense_lin=dist(p_lin), dense_hop=fail(p_hop, c_hop), dense_hop_cos=c_hop))
    res["queries"] = rows
    for key in ("slot", "dense_lin", "dense_hop"):
        v = np.array([q[key] for q in rows])
        res[f"{key}_hit"] = float((v <= HIT).mean())
        res[f"{key}_dist_mean"] = float(np.mean(np.minimum(v, 99)))
    deep = np.array([q["d"] >= 5 for q in rows])
    res["dense_lin_dist_mean_d5"] = float(np.mean([q["dense_lin"] for q, k in zip(rows, deep) if k]))
    sx = np.array([q["slot_x"] for q in rows])
    res["slot_fracA_retrieved"] = float(np.mean(sx[np.isfinite(sx)] < 0))
    res["slots"] = n
    res["slots_by_label"] = [int((slab == k).sum()) for k in range(3)]
    return res


def _summary(res: dict) -> dict:
    return {k: v for k, v in res.items() if k not in ("queries", "fracA")}


def ideal_main(n_batches: int = 50) -> dict:
    sl = Slots(THETA, K, BETA, d=D)
    stream(sl, np.random.default_rng(0), n_batches)
    res = evaluate(sl, None)
    print("ideal", json.dumps(_summary(res)), flush=True)
    return res


def learn(batches: int, seed: int = 0, log_every: int = 10) -> tuple[dict, Slots, np.ndarray]:
    """실험 5와 같은 TD(λ). 예측 대상은 다음 슬롯 활성 p_{t+1}. 마지막 상태는 끝(부트스트랩 0)."""
    sl = Slots(THETA, K, BETA, d=D)
    S = np.zeros((C, 2000, 2000), np.complex64)
    g = G.astype(np.complex64)[:, None, None]
    hq = HQ.astype(np.complex64)[:, None, None]
    rng = np.random.default_rng(seed)
    nbar = None
    log = []
    t0 = time.time()
    for b in range(batches):
        x = host(positions(rng.integers(0, 2, BATCH)))
        for t in range(L):
            sl.write(x[:, t])
        n = sl.n
        f = sl(x).astype(np.complex64)                                 # [B, L, n]
        e = np.zeros((C, BATCH, n), np.complex64)
        en = np.zeros((C, 1), np.float32)
        for t in range(L - 1):
            e = hq * e + f[None, :, t]
            en += (np.abs(e) ** 2).sum(-1).mean(1, keepdims=True) / (L - 1)
        nbar = en if nbar is None else 0.9 * nbar + 0.1 * en
        w = (ALPHA / (BATCH * nbar))[:, :, None]
        Sn = S[:, :n, :n]
        e = np.zeros((C, BATCH, n), np.complex64)
        for t in range(L - 1):
            ft, fn = f[:, t], f[:, t + 1]
            e = hq * e + ft[None]
            boot = np.float32(t + 1 < L - 1)
            d = fn.T[None] + boot * g * (Sn @ fn.T) - Sn @ ft.T        # [C, n, B]
            Sn += (d * w) @ e
        S[:, :n, :n] = Sn
        if b % log_every == log_every - 1:
            r = evaluate(sl, S)
            log.append(dict(batch=b + 1, **{k: r[k] for k in ("map_err", "split_dev", "arrival_err", "slot_hit")}))
            print(f"batch {b + 1} trans {(b + 1) * BATCH * (L - 1) // 1000}k slots {n} map_err "
                  f"{[round(v, 3) for v in r['map_err']]} split_dev {r['split_dev']:.3f} "
                  f"arrival_err {r['arrival_err']:.2f} slot_hit {r['slot_hit']:.2f} {time.time() - t0:.0f}s", flush=True)
            if not np.all(np.isfinite(r["map_err"])):
                print("NONFINITE — stop", flush=True)
                break
    return dict(log=log), sl, S


def _np(o):
    return o.item() if hasattr(o, "item") else str(o)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["ideal"]:
        (OUT / "ideal.json").write_text(json.dumps(ideal_main(), ensure_ascii=False, indent=1, default=_np))
    elif sys.argv[1:2] == ["run"]:
        batches = int(sys.argv[2]) if len(sys.argv) > 2 else 300
        out, sl, S = learn(batches)
        res = evaluate(sl, S)
        res["log"] = out["log"]
        print("final", json.dumps(_summary({k: v for k, v in res.items() if k != "log"})), flush=True)
        (OUT / "learn.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=_np))
