"""BTSP-TD 실험 4: 과거 질의(흔적)로 읽는 복소 SR — 속도가 변하는 트랙.

    python -m btsptd.exp4 capacity   # 학습 없이 표상 용량 (릿지, 참 SR에 맞춤)
    python -m btsptd.exp4            # 온라인 TD 학습과 판정
설계와 사전 예측: docs/btsp_td_exp4_design.md
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path("runs/btsp_exp4")
FIG = Path("docs/figs/btsp_exp4")

N = 100                                   # 트랙 길이 = 입력 수
SIG = 2.0
CEN = np.arange(N, dtype=float)
PER = np.array([100, 50, 25, 12.5])
G = 0.98 * np.exp(2j * np.pi / PER)       # 목표의 복소 할인 (실험 3 cplx4)
LAM = 0.9
HQ = G * LAM                              # 질의 흔적과 적격 흔적의 감쇠 (실험 3과 같음)
C = len(G)
T = 100                                   # 에피소드 길이 (스텝)
BURN = 30                                 # 평가는 t ≥ BURN (흔적에 이력이 찬 뒤)
VMIN, VMAX = 1.0, 3.0                     # 에피소드마다 일정한 속도 (칸/스텝)
KTAIL = 400                               # 참 SR 꼬리 (0.98^400 ≈ 3e-4)
H = 30                                    # 복원할 미래 시간표 길이
RIDGE = 1e-5
F_MAIN = 2000
ALPHA = 0.3
BATCH = 16

VARIANTS = {                              # 이름: (특징 종류, ReLU 폭)
    "Q0 cur": ("cur", 0),
    "Q1 relu(cur)": ("cur", F_MAIN),
    "Q2 hist": ("hist", 0),
    "Q3 relu(hist)": ("hist", F_MAIN),
}


def q_of(x: np.ndarray) -> np.ndarray:
    d = np.abs(x[..., None] - CEN) % N
    d = np.minimum(d, N - d)
    return np.exp(-d ** 2 / (2 * SIG ** 2))


def sample(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    return rng.uniform(VMIN, VMAX, n), rng.uniform(0, N, n)


def positions(v: np.ndarray, x0: np.ndarray, length: int) -> np.ndarray:
    return (x0[:, None] + v[:, None] * np.arange(length)) % N


def true_sr(v: np.ndarray, x0: np.ndarray, upto: int = T + 1) -> np.ndarray:
    """M*[n, t, c, j] = Σ_{k≥1} g_c^{k−1} q_j(x_{t+k}). 속도가 끝까지 일정하다고 보고 뒤에서부터 재귀."""
    xs = positions(v, x0, upto + KTAIL)
    M = np.zeros((len(v), C, N), complex)
    out = np.zeros((len(v), upto, C, N), np.complex64)
    for t in range(upto + KTAIL - 2, -1, -1):
        M = q_of(xs[:, t + 1])[:, None, :] + G[None, :, None] * M
        if t < upto:
            out[:, t] = M
    return out


def query_trace(q: np.ndarray) -> np.ndarray:
    """z_t = HQ·z_{t−1} + q_t (에피소드 시작에서 0). [n, L, C, N]."""
    n, L, _ = q.shape
    z = np.zeros((n, C, N), complex)
    out = np.zeros((n, L, C, N), np.complex64)
    for t in range(L):
        z = HQ[None, :, None] * z + q[:, t, None, :]
        out[:, t] = z
    return out


class Feat:
    """cur: 현재 입력 q_t. hist: 흔적 z_t의 실수부·허수부. width > 0이면 ReLU(W·h) (W 고정, 편향 0). 끝에 상수 1."""

    def __init__(self, kind: str, width: int, seed: int = 0):
        self.kind = kind
        d_in = N if kind == "cur" else 2 * C * N
        rng = np.random.default_rng(1000 + seed)
        self.W = (rng.standard_normal((d_in, width)) / np.sqrt(d_in)).astype(np.float32) if width else None
        self.dim = (width or d_in) + 1

    def __call__(self, q: np.ndarray, z: np.ndarray) -> np.ndarray:
        if self.kind == "cur":
            h = q.astype(np.float32)
        else:
            zz = z.reshape(*z.shape[:-2], C * N)
            h = np.concatenate([zz.real, zz.imag], -1).astype(np.float32)
        if self.W is not None:
            h = np.maximum(h @ self.W, 0)
        return np.concatenate([h, np.ones(h.shape[:-1] + (1,), np.float32)], -1)


def episodes(seed: int, n: int) -> dict:
    rng = np.random.default_rng(seed)
    v, x0 = sample(rng, n)
    xs = positions(v, x0, T + H + 1)
    q = q_of(xs[:, :T + 1])
    return dict(v=v, x0=x0, xs=xs, q=q, z=query_trace(q), M=true_sr(v, x0))


def eval_rows(ep: dict) -> dict:
    """평가 표본: t = BURN..T−1."""
    sl = slice(BURN, T)
    n = len(ep["v"])
    tt = np.arange(BURN, T)
    fut = q_of(ep["xs"][:, BURN + 1:T + H])                       # [n, T−BURN+H−1, N]
    fut = np.stack([fut[:, i:i + H] for i in range(T - BURN)], 1)  # [n, T−BURN, H, N]
    return dict(q=ep["q"][:, sl], z=ep["z"][:, sl], M=ep["M"][:, sl].reshape(-1, C, N),
                v=np.repeat(ep["v"], T - BURN), x=ep["xs"][:, sl].reshape(-1),
                fut=fut.reshape(-1, H, N).transpose(0, 2, 1), n=n * len(tt))


def map_err(Mh: np.ndarray, M: np.ndarray) -> float:
    return float(np.linalg.norm(Mh - M) / np.linalg.norm(M))


def speed_err(Mh: np.ndarray, M: np.ndarray, v: np.ndarray) -> list[float]:
    edges = np.linspace(VMIN, VMAX, 5)
    return [map_err(Mh[(v >= a) & (v < b)], M[(v >= a) & (v < b)]) for a, b in zip(edges[:-1], edges[1:])]


def decode(code: np.ndarray, rows: dict) -> tuple[float, float]:
    """실험 3과 같은 복원: 코드(입력당 채널 4개의 실수부·허수부)에서 앞 H스텝 시간표를 선형 복원.
    짝수 입력으로 학습, 홀수 입력으로 검사. (R², 도착 시점 오차; 첫 도착 3–25스텝인 쌍만)."""
    Fe = np.concatenate([code.real, code.imag], 1).transpose(0, 2, 1)   # [S, N, 2C]
    tr = np.arange(N) % 2 == 0
    te = ~tr
    A = np.c_[Fe[:, tr].reshape(-1, 2 * C), np.ones(tr.sum() * len(Fe))]
    B = rows["fut"][:, tr].reshape(-1, H)
    Gm = A.T @ A
    D = np.linalg.solve(Gm + 1e-6 * np.trace(Gm) / len(Gm) * np.eye(len(Gm)), A.T @ B)
    At = np.c_[Fe[:, te].reshape(-1, 2 * C), np.ones(te.sum() * len(Fe))]
    Bt = rows["fut"][:, te].reshape(-1, H)
    P = At @ D
    r2 = 1 - ((P - Bt) ** 2).sum() / ((Bt - Bt.mean(0)) ** 2).sum()
    kstar = (((CEN[te][None, :] - rows["x"][:, None]) % N) / rows["v"][:, None]).ravel()
    m = (kstar >= 3) & (kstar <= 25)
    khat = P.argmax(1) + 1
    return float(r2), float(np.abs(khat[m] - kstar[m]).mean())


def predict(S: np.ndarray, f: np.ndarray) -> np.ndarray:
    return (S @ f.T).transpose(2, 0, 1)                              # [S, C, N]


# ---------------------------------------------------------------- 표상 용량 (학습 없음)

def capacity() -> dict:
    tr_ep, te_ep = episodes(1, 300), episodes(2, 100)
    tr, te = eval_rows(tr_ep), eval_rows(te_ep)
    res = {"true code": dict(decode=decode(te["M"], te))}
    configs = [("Q0 cur", "cur", 0), ("Q1 relu(cur)", "cur", F_MAIN), ("Q2 hist", "hist", 0)]
    configs += [(f"Q3 relu(hist) F={w}", "hist", w) for w in (500, 2000, 4000)]
    for name, kind, w in configs:
        t0 = time.time()
        feat = Feat(kind, w)
        A = feat(tr["q"], tr["z"]).reshape(tr["n"], -1).astype(np.float64)
        Y = tr["M"].reshape(tr["n"], -1)
        Gm = A.T @ A
        D = np.linalg.solve(Gm + RIDGE * np.trace(Gm) / len(Gm) * np.eye(len(Gm)),
                            A.T @ np.c_[Y.real, Y.imag])
        At = feat(te["q"], te["z"]).reshape(te["n"], -1).astype(np.float64)
        P = At @ D
        Mh = (P[:, :C * N] + 1j * P[:, C * N:]).reshape(-1, C, N)
        res[name] = dict(map_err=map_err(Mh, te["M"]), speed=speed_err(Mh, te["M"], te["v"]),
                         decode=decode(Mh, te))
        print(name, json.dumps(res[name]), f"{time.time() - t0:.0f}s", flush=True)
    print("true code", res["true code"])
    return res


# ---------------------------------------------------------------- 온라인 TD(λ)

def mean_trace_norm(feat: Feat, n_ep: int = 32, seed: int = 99) -> np.ndarray:
    """채널별 평균 ‖e‖² (에피소드 전체 스텝). 학습 전에 한 번 재는 상수."""
    rng = np.random.default_rng(seed)
    v, x0 = sample(rng, n_ep)
    q = q_of(positions(v, x0, T + 1))
    f = feat(q, query_trace(q))
    e = np.zeros((C, n_ep, feat.dim), complex)
    acc = np.zeros(C)
    for t in range(T):
        e = HQ[:, None, None] * e + f[None, :, t]
        acc += (np.abs(e) ** 2).sum(-1).mean(1)
    return acc / T


def learn(kind: str, width: int, batches: int, te: dict, seed: int = 0, log_every: int = 10,
          norm: str = "sample") -> dict:
    """norm = sample: α/‖e‖² 표본별 (사전 등록). global: α/평균‖e‖² 상수 (사후 수정)."""
    feat = Feat(kind, width, seed)
    nbar = mean_trace_norm(feat).astype(np.float32)[:, None]
    S = np.zeros((C, N, feat.dim), np.complex64)
    g = G.astype(np.complex64)[:, None, None]
    hq = HQ.astype(np.complex64)[:, None, None]
    rng = np.random.default_rng(seed)
    small = slice(0, 20 * (T - BURN))
    f_small = feat(te["q"], te["z"]).reshape(te["n"], -1)[small]
    curve = []
    for b in range(batches):
        v, x0 = sample(rng, BATCH)
        q = q_of(positions(v, x0, T + 1))
        f = feat(q, query_trace(q))                                  # [B, T+1, dim]
        qn = q.astype(np.float32)
        e = np.zeros((C, BATCH, feat.dim), np.complex64)
        for t in range(T):
            ft, fn = f[:, t], f[:, t + 1]
            e = hq * e + ft[None]
            d = qn[:, t + 1].T[None] + g * (S @ fn.T) - S @ ft.T       # [C, N, B]
            if norm == "sample":
                w = ALPHA / (BATCH * (np.abs(e) ** 2).sum(-1))       # [C, B]
            else:
                w = np.broadcast_to(ALPHA / (BATCH * nbar), (C, BATCH))
            S += (d * w[:, None, :]) @ e
        if b % log_every == log_every - 1:
            curve.append(map_err(predict(S, f_small), te["M"][small]))
    Mh = predict(S, feat(te["q"], te["z"]).reshape(te["n"], -1))
    return dict(map_err=map_err(Mh, te["M"]), speed=speed_err(Mh, te["M"], te["v"]),
                decode=decode(Mh, te), curve=curve, transitions=batches * BATCH * T)


def _np(o):
    return o.item() if hasattr(o, "item") else str(o)


def main(batches: int, norm: str = "sample") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    te = eval_rows(episodes(2, 100))
    res = {}
    for name, (kind, width) in VARIANTS.items():
        t0 = time.time()
        res[name] = learn(kind, width, batches, te, norm=norm)
        r = {k: v for k, v in res[name].items() if k != "curve"}
        print(name, json.dumps(r, default=_np), f"{time.time() - t0:.0f}s", flush=True)
    fn = "learn.json" if norm == "sample" else f"learn_{norm}.json"
    (OUT / fn).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=_np))


COLORS = {"Q0 cur": "#257de0", "Q1 relu(cur)": "#f47230", "Q2 hist": "#00b894", "Q3 relu(hist)": "#f2a600"}
CAP_KEY = {"Q0 cur": "Q0 cur", "Q1 relu(cur)": "Q1 relu(cur)", "Q2 hist": "Q2 hist",
           "Q3 relu(hist)": f"Q3 relu(hist) F={F_MAIN}"}


def figures() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pre = json.loads((OUT / "learn.json").read_text())
    post = json.loads((OUT / "learn_global.json").read_text())
    cap = json.loads((OUT / "capacity.json").read_text())
    fix = json.loads((OUT / "lstd.json").read_text())
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
    for ax, lr, title in ((axes[0], pre, "pre-registered: per-sample step α/‖e‖²"),
                          (axes[1], post, "post-hoc: global step α/mean‖e‖²")):
        for name, c in COLORS.items():
            y = lr[name]["curve"]
            x = np.arange(1, len(y) + 1) * 10 * BATCH * T / 1000
            ax.plot(x, y, color=c, lw=1.6, label=name)
            if name != "Q1 relu(cur)":
                lab = "Q0 ≈ Q1" if name == "Q0 cur" else name
                dy = {"Q2 hist": 5, "Q3 relu(hist)": -5}.get(name, 0) if lr is post else 0
                ax.annotate(lab, (x[-1], y[-1]), xytext=(4, dy), textcoords="offset points", fontsize=7, va="center")
        ax.set_yscale("log")
        ax.set_xlim(0, x[-1] * 1.22)
        ax.set_xlabel("transitions (thousands)")
        ax.set_ylabel("map error (test, 20 episodes)")
        ax.set_title(title, fontsize=9)
    for name, c in COLORS.items():
        axes[1].axhline(cap[CAP_KEY[name]]["map_err"], color=c, lw=0.9, ls="--")
    axes[1].text(5, cap[CAP_KEY["Q3 relu(hist)"]]["map_err"] * 1.05, "dashed: ridge capacity", fontsize=7)
    ax = axes[2]
    centers = np.linspace(VMIN, VMAX, 5)[:-1] + (VMAX - VMIN) / 8
    for name, key, c in (("Q0 cur", "Q0 cur", COLORS["Q0 cur"]),
                         ("Q3 relu(hist)", "Q3 relu(hist) F=2000", COLORS["Q3 relu(hist)"])):
        ax.plot(centers, post[name]["speed"], color=c, lw=1.6, marker="o", ms=5, label=f"{name}: TD (post-hoc)")
        ax.plot(centers, fix[key]["speed"], color=c, lw=1.2, ls=":", marker="s", ms=5, label=f"{name}: TD fixed point")
        ax.plot(centers, cap[key]["speed"], color=c, lw=0.9, ls="--", marker="o", ms=4, mfc="white",
                label=f"{name}: ridge capacity")
    ax.set_xlabel("speed bin center (bins/step)")
    ax.set_ylabel("map error (test, 100 episodes)")
    ax.set_title("error by speed", fontsize=9)
    ax.set_ylim(0, None)
    ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.43))
    for a in axes:
        a.grid(alpha=0.25, lw=0.5)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_learning_and_speed.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1:] == ["fig"]:
        figures()
    elif sys.argv[1:] == ["capacity"]:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "capacity.json").write_text(json.dumps(capacity(), ensure_ascii=False, indent=1, default=_np))
    elif sys.argv[1:2] == ["time"]:
        te = eval_rows(episodes(2, 100))
        for name, (kind, width) in VARIANTS.items():
            t0 = time.time()
            learn(kind, width, 2, te, log_every=10 ** 9)
            print(name, f"{(time.time() - t0) / 2:.2f}s/batch")
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 500, sys.argv[2] if len(sys.argv) > 2 else "sample")
