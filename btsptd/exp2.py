"""BTSP-TD 실험 2: 세포별 후속표상(SR) 목표.

    python -m btsptd.exp2
설계와 사전 예측: docs/btsp_td_exp2_design.md
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .model import Config, input_matrix, steady_trace, true_value

OUT = Path("runs/btsp_exp2")
FIG = Path("docs/figs/btsp_exp2")
PHASES = [("formation", 200, 70), ("relocation", 200, 20), ("extinction", 200, None), ("return", 100, 70)]
ALPHAS = (0.03, 0.1, 0.3)
BETA = 0.5
THR = 0.2
SEEDS = range(5)
QUANT_FRAC = 0.04          # 한 번 쓰기의 field 정점 = 참 SR 최댓값의 4%
P_MAX = 0.1


def true_sr(cfg: Config, X: np.ndarray) -> np.ndarray:
    """M*[x, j] = Σ_{k≥1} γ^{k-1} X[x+k, j] (원형 정상 상태)."""
    n, g = cfg.n_bins, cfg.gamma
    M = np.zeros((n, X.shape[1]))
    for x in range(n):
        for k in range(1, n + 1):
            M[x] += g ** (k - 1) * X[(x + k) % n]
    return M / (1 - g ** n)


def plateau_scale(cfg: Config, X: np.ndarray, M: np.ndarray) -> tuple[float, float]:
    """η (한 번 쓰기의 field 정점 = QUANT_FRAC × max M*)와 κ (기대 갱신 = α 0.1 조밀)."""
    e = steady_trace(cfg, X, 0)
    eta = QUANT_FRAC * M.max() / (X @ e).max()
    kappa = 0.1 / ((e @ e) * eta)
    return float(eta), float(kappa)


class Learner:
    def __init__(self, kind: str, alpha: float, cfg: Config, X: np.ndarray, seed: int = 0,
                 eta: float = 0.0, kappa: float = 0.0):
        self.kind, self.alpha, self.cfg, self.X = kind, alpha, cfg, X
        n = X.shape[1]
        self.rng = np.random.default_rng(seed)
        self.eta, self.kappa = eta, kappa
        self.S = np.zeros((n, n))     # 세포 × 입력 (SR)
        self.w = np.zeros(n)          # 보상 읽기 (SR)
        self.v = np.zeros(n)          # 가치 유닛 (스칼라)
        self.e = np.zeros(n)          # ẽ_{t-1}
        self.q_prev = None

    def step(self, pos: int, r: float) -> int:
        cfg, q, e = self.cfg, self.X[pos], self.e
        events = 0
        if self.q_prev is not None:
            ee = e @ e
            if self.kind == "scalar":
                d = r + cfg.gamma * (self.v @ q) - self.v @ self.q_prev
                self.v += self.alpha / ee * d * e
            else:
                d = q + cfg.gamma * (self.S @ q) - self.S @ self.q_prev
                if self.kind == "sr":
                    self.S += self.alpha / ee * np.outer(d, e)
                else:  # sr_plateau
                    p = np.minimum(P_MAX, self.kappa * np.abs(d))
                    hit = self.rng.random(len(d)) < p
                    events = int(hit.sum())
                    if events:
                        self.S[hit] += np.sign(d[hit])[:, None] * self.eta * e[None, :]
        if self.kind != "scalar":
            self.w += BETA * (r - self.w @ q) * q / (q @ q)
        self.e = cfg.rho * e + q
        self.q_prev = q
        return events

    def value(self) -> np.ndarray:
        if self.kind == "scalar":
            return self.X @ self.v
        return self.X @ (self.S.T @ self.w)

    def tuning(self) -> np.ndarray:
        """Y[j, x]: 세포 j의 위치 x 반응."""
        return self.S @ self.X.T


def run_one(kind: str, alpha: float, seed: int = 0) -> dict:
    cfg = Config()
    X = input_matrix(cfg)
    M = true_sr(cfg, X)
    eta, kappa = plateau_scale(cfg, X, M)
    ag = Learner(kind, alpha, cfg, X, seed, eta, kappa)
    laps, snaps = [], {}
    for name, n_laps, R in PHASES:
        Vs = true_value(cfg, R)
        for _ in range(n_laps):
            ev = sum(ag.step(pos, 1.0 if pos == R else 0.0) for pos in range(cfg.n_bins))
            V = ag.value()
            m = {"phase": name, "events": ev,
                 "v_err": float(np.linalg.norm(V - Vs) / np.linalg.norm(Vs)) if R is not None
                 else float(np.abs(V).mean())}
            if kind != "scalar":
                m["map_err"] = float(np.linalg.norm(ag.tuning() - M.T) / np.linalg.norm(M))
            laps.append(m)
        if kind != "scalar":
            snaps[name] = ag.tuning()
    return {"laps": laps, "snaps": snaps}


def phase_laps(laps: list, name: str) -> list:
    return [l for l in laps if l["phase"] == name]


def reach(laps: list, name: str) -> int:
    L = phase_laps(laps, name)
    for i, l in enumerate(L):
        if l["v_err"] < THR:
            return i + 1
    return len(L)


def diversity(Y: np.ndarray) -> float:
    C = np.corrcoef(Y)
    return float(C[np.triu_indices(len(Y), 1)].mean())


def com_offsets(Y: np.ndarray) -> np.ndarray:
    n = Y.shape[1]
    out = []
    for j in range(len(Y)):
        rel = ((np.arange(n) - j + 50) % n) - 50
        out.append((Y[j] * rel).sum() / Y[j].sum())
    return np.array(out)


def judge(res: dict) -> dict:
    sr = {a: res[f"sr_{a}"] for a in ALPHAS}
    sc = {a: res[f"scalar_{a}"] for a in ALPHAS}
    pl = [res[f"sr_plateau_{s}"] for s in SEEDS]
    last = lambda r, ph, k="v_err": phase_laps(r["laps"], ph)[-1][k]
    j = {}
    v1 = last(sr[0.1], "formation")
    j["R1"] = dict(v_err=v1, ok=v1 <= 0.2)
    rr = {a: dict(sr=reach(sr[a]["laps"], "relocation"), scalar=reach(sc[a]["laps"], "relocation")) for a in ALPHAS}
    j["R2"] = dict(reach=rr, ok=all(v["sr"] <= v["scalar"] / 3 for v in rr.values()))
    r_sr, r_sc = reach(sr[0.1]["laps"], "return"), reach(sc[0.1]["laps"], "return")
    j["R3"] = dict(sr=r_sr, scalar=r_sc, ok=r_sr <= 5 and r_sr < r_sc)
    Yb, Ye = sr[0.1]["snaps"]["relocation"], sr[0.1]["snaps"]["extinction"]
    corr = float(np.corrcoef(Yb.ravel(), Ye.ravel())[0, 1])
    mb, me = last(sr[0.1], "relocation", "map_err"), last(sr[0.1], "extinction", "map_err")
    j["R4"] = dict(corr=corr, map_err_before=mb, map_err_after=me, ok=corr >= 0.95 and me <= 1.2 * mb)
    Yf = sr[0.1]["snaps"]["formation"]
    div, com = diversity(Yf), com_offsets(Yf)
    j["R5"] = dict(diversity=div, com_mean=float(com.mean()), frac_com_neg=float((com < 0).mean()),
                   ok=div < 0.5 and (com < 0).mean() >= 0.9)
    vp = [last(r, "formation") for r in pl]
    j["R6"] = dict(plateau=vp, plateau_mean=float(np.mean(vp)), dense=v1, ratio=float(np.mean(vp) / v1),
                   ok=float(np.mean(vp)) >= 3 * v1)
    # 기술 통계
    j["desc"] = {
        "v_err_formation_end": {k: last(r, "formation") for k, r in res.items() if not k.startswith("sr_plateau")},
        "map_err_formation_end": {k: last(r, "formation", "map_err") for k, r in res.items()
                                  if not k.startswith("scalar")},
        "reach": {k: {ph: reach(r["laps"], ph) for ph in ("formation", "relocation", "return")}
                  for k, r in res.items()},
        "plateau_events_first20_last20": [
            float(np.mean([[l["events"] for l in phase_laps(r["laps"], "formation")[:20]] for r in pl])),
            float(np.mean([[l["events"] for l in phase_laps(r["laps"], "formation")[-20:]] for r in pl]))],
        "plateau_diversity": [diversity(r["snaps"]["formation"]) for r in pl],
    }
    return j


def figures(res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    bounds = np.cumsum([n for _, n, _ in PHASES])
    # 그림 1: 바퀴별 가치 오차
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for key, lab, c in [("sr_0.1", "SR dense (α=0.1)", "C0"), ("scalar_0.1", "scalar dense (α=0.1)", "C1")]:
        ax.plot([l["v_err"] for l in res[key]["laps"]], color=c, label=lab)
    pm = np.mean([[l["v_err"] for l in res[f"sr_plateau_{s}"]["laps"]] for s in SEEDS], axis=0)
    ax.plot(pm, color="C2", label="SR plateau (5 seeds)")
    for b in bounds[:-1]:
        ax.axvline(b, color="k", lw=0.6, ls=":")
    ax.axhline(THR, color="k", lw=0.6, ls="--")
    ax.set_yscale("log"); ax.set_xlabel("lap"); ax.set_ylabel("value error (extinction: mean |V|)")
    ax.set_title("formation A | relocation B | extinction | return A", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig1_value_error.png", dpi=150); plt.close(fig)
    # 그림 2: 조율 곡선 (형성 끝)
    cfg = Config(); X = input_matrix(cfg); M = true_sr(cfg, X)
    mats = [("true SR", M.T), ("SR dense", res["sr_0.1"]["snaps"]["formation"]),
            ("SR plateau (seed 0)", res["sr_plateau_0"]["snaps"]["formation"])]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (t, Y) in zip(axes, mats):
        im = ax.imshow(Y, aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=M.max())
        ax.set_title(t, fontsize=9); ax.set_xlabel("position"); ax.set_ylabel("cell (= its input)")
    fig.colorbar(im, ax=axes, fraction=0.02)
    fig.savefig(FIG / "fig2_tuning.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    # 그림 3: 도달 바퀴
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for ax, ph in zip(axes, ("relocation", "return")):
        x = np.arange(len(ALPHAS))
        ax.bar(x - 0.2, [reach(res[f"sr_{a}"]["laps"], ph) for a in ALPHAS], 0.4, label="SR dense")
        ax.bar(x + 0.2, [reach(res[f"scalar_{a}"]["laps"], ph) for a in ALPHAS], 0.4, label="scalar dense")
        ax.set_xticks(x); ax.set_xticklabels([f"α={a}" for a in ALPHAS]); ax.set_yscale("log")
        ax.set_title(f"laps to value error < {THR}: {ph}", fontsize=9)
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig3_reach.png", dpi=150); plt.close(fig)


def _np(o):
    return o.item() if hasattr(o, "item") else str(o)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for a in ALPHAS:
        res[f"sr_{a}"] = run_one("sr", a)
        res[f"scalar_{a}"] = run_one("scalar", a)
    for s in SEEDS:
        res[f"sr_plateau_{s}"] = run_one("sr_plateau", 0.1, s)
    j = judge(res)
    (OUT / "judgement.json").write_text(json.dumps(j, ensure_ascii=False, indent=1, default=_np))
    (OUT / "laps.json").write_text(json.dumps({k: r["laps"] for k, r in res.items()}))
    np.savez_compressed(OUT / "snaps.npz", **{f"{k}_{ph}": Y for k, r in res.items() for ph, Y in r["snaps"].items()})
    figures(res)
    for k, v in j.items():
        print(k, json.dumps(v, ensure_ascii=False, default=_np))


if __name__ == "__main__":
    main()
