"""BTSP-TD 실험 1 실행과 판정.

    python -m btsptd.exp1            # 실행 + 판정 + 그림
설계와 사전 예측: docs/btsp_td_exp1_design.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .model import Agent, Config, true_value

A, B = 70, 20
PHASES = [("formation", 200, A), ("relocation", 200, B), ("extinction", 200, None)]
VARIANTS = ["main", "C1", "C2", "C3"]
SEEDS = range(5)
FIELD_THR = 0.025
OUT = Path("runs/btsp_exp1")
FIG = Path("docs/figs/btsp_exp1")


def pre_window(R: int, n: int = 100) -> np.ndarray:
    return np.array([(R - k) % n for k in range(1, 11)])


def field_locs(Y: np.ndarray) -> np.ndarray:
    has = Y.max(axis=1) > FIELD_THR
    return Y[has].argmax(axis=1)


def lap_metrics(Y: np.ndarray, cfg: Config, R: int | None) -> dict:
    locs = field_locs(Y)
    V = Y.sum(axis=0)
    Vs = true_value(cfg, R)
    m = {
        "n_fields": len(locs),
        "win_A": int(np.isin(locs, pre_window(A)).sum()),
        "win_B": int(np.isin(locs, pre_window(B)).sum()),
        "v_err": float(np.linalg.norm(V - Vs) / np.linalg.norm(Vs)) if R is not None else float(V.mean()),
    }
    return m


def run_one(variant: str, seed: int) -> dict:
    cfg = Config().for_variant(variant)
    ag = Agent(cfg, seed)
    laps, snaps = [], {}
    for name, n_laps, R in PHASES:
        for lap in range(n_laps):
            ev = 0
            for pos in range(cfg.n_bins):
                ev += ag.step(pos, 1.0 if pos == R else 0.0)
            m = lap_metrics(ag.tuning(), cfg, R)
            m.update(phase=name, events=ev)
            laps.append(m)
        snaps[name] = ag.tuning()
    return {"laps": laps, "snaps": snaps, "eta": ag.eta, "wmax": ag.wmax}


def density(Y: np.ndarray, n: int = 100) -> np.ndarray:
    return np.bincount(field_locs(Y), minlength=n).astype(float)


def smooth(d: np.ndarray, k: int = 2) -> np.ndarray:
    return np.mean([np.roll(d, s) for s in range(-k, k + 1)], axis=0)


def half_width(d: np.ndarray) -> int:
    pk = int(d.argmax())
    for k in range(1, len(d)):
        if d[(pk - k) % len(d)] < 0.5 * d[pk]:
            return k
    return len(d)


def density_ratio(Y: np.ndarray, R: int) -> float:
    locs = field_locs(Y)
    if len(locs) == 0:
        return float("nan")
    return float(np.isin(locs, pre_window(R)).sum() / (len(locs) * 10 / 100))


def offset(Y: np.ndarray, R: int, n: int = 100) -> float:
    locs = field_locs(Y)
    d = (locs - R + n // 2) % n - n // 2
    d = d[np.abs(d) <= 25]
    return float(d.mean()) if len(d) else float("nan")


def diversity(Y: np.ndarray) -> float:
    Yf = Y[Y.max(axis=1) > FIELD_THR]
    if len(Yf) < 2:
        return float("nan")
    C = np.corrcoef(Yf)
    iu = np.triu_indices(len(Yf), 1)
    return float(np.nanmean(C[iu]))


def judge(res: dict) -> dict:
    cfg = Config()
    get = lambda v, s, ph: res[v][s]["snaps"][ph]
    seeds = list(SEEDS)
    out = {}

    # P1
    ratio = [density_ratio(get("main", s, "formation"), A) for s in seeds]
    offs = [offset(get("main", s, "formation"), A) for s in seeds]
    out["P1"] = dict(ratio=ratio, offset=offs, ok=bool(np.mean(ratio) > 1.5 and np.mean(offs) < 0))

    # P2
    dens = {v: smooth(np.mean([density(get(v, s, "formation")) for s in seeds], axis=0)) for v in ["main", "C1"]}
    hw = {v: half_width(dens[v]) for v in dens}
    corr = float(np.corrcoef(dens["main"], true_value(cfg, A))[0, 1])
    out["P2"] = dict(half_width=hw, corr_main_vstar=corr, ok=bool(hw["main"] >= 1.5 * hw["C1"] and corr >= 0.7))

    # P3
    ev = np.array([[l["events"] for l in res["main"][s]["laps"][:200]] for s in seeds])
    first, last = ev[:, :20].mean(), ev[:, -20:].mean()
    out["P3"] = dict(first20=float(first), last20=float(last), ok=bool(last < 0.5 * first))

    # P4
    def win(v, s, idx, key):
        return res[v][s]["laps"][idx][key]
    a_before = [win("main", s, 199, "win_A") for s in seeds]
    a_after = [win("main", s, 399, "win_A") for s in seeds]
    b_ratio = [density_ratio(get("main", s, "relocation"), B) for s in seeds]
    c3_before = [win("C3", s, 199, "win_A") for s in seeds]
    c3_after = [win("C3", s, 399, "win_A") for s in seeds]
    ok4 = (np.mean(a_after) <= 0.5 * np.mean(a_before) and np.mean(b_ratio) > 1.5
           and np.mean(c3_after) >= 0.8 * np.mean(c3_before))
    out["P4"] = dict(main_A_before=a_before, main_A_after=a_after, main_B_ratio=b_ratio,
                     C3_A_before=c3_before, C3_A_after=c3_after, ok=bool(ok4))

    # P5
    b_before = [win("main", s, 399, "win_B") for s in seeds]
    b_after = [win("main", s, 599, "win_B") for s in seeds]
    c3b_before = [win("C3", s, 399, "win_B") for s in seeds]
    c3b_after = [win("C3", s, 599, "win_B") for s in seeds]
    ok5 = np.mean(b_after) <= 0.5 * np.mean(b_before) and np.mean(c3b_after) >= 0.8 * np.mean(c3b_before)
    out["P5"] = dict(main_B_before=b_before, main_B_after=b_after,
                     C3_B_before=c3b_before, C3_B_after=c3b_after, ok=bool(ok5))

    # P6
    div = {v: [diversity(get(v, s, "formation")) for s in seeds] for v in ["main", "C2"]}
    out["P6"] = dict(diversity=div, ok=bool(np.mean(div["main"]) < 0.7 and np.nanmean(div["C2"]) > 0.95))
    return out


def figures(res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    cfg = Config()
    seeds = list(SEEDS)
    x = np.arange(cfg.n_bins)

    # 그림 1: 형성 끝 밀도 vs V*
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for v, c in [("main", "C0"), ("C1", "C1"), ("C3", "C3")]:
        d = smooth(np.mean([density(res[v][s]["snaps"]["formation"]) for s in seeds], axis=0))
        ax.plot(x, d / d.sum(), color=c, label=f"{v} field density")
    vs = true_value(cfg, A)
    ax.plot(x, vs / vs.sum(), "k--", label="V* (normalized)")
    ax.axvline(A, color="gray", lw=0.8)
    ax.set_xlabel("position (bin); reward at 70")
    ax.set_ylabel("fraction")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig1_density_formation.png", dpi=150); plt.close(fig)

    # 그림 2: 바퀴별 창 field 수와 plateau 수
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for v, c in [("main", "C0"), ("C1", "C1"), ("C3", "C3")]:
        L = [res[v][s]["laps"] for s in seeds]
        wa = np.mean([[l["win_A"] for l in Ls] for Ls in L], axis=0)
        wb = np.mean([[l["win_B"] for l in Ls] for Ls in L], axis=0)
        ev = np.mean([[l["events"] for l in Ls] for Ls in L], axis=0)
        axes[0].plot(wa, color=c, label=v); axes[1].plot(wb, color=c, label=v)
        axes[2].plot(np.convolve(ev, np.ones(5) / 5, mode="same"), color=c, label=v)
    for a, t in zip(axes, ["fields in pre-window of A", "fields in pre-window of B", "plateau events / lap (5-lap mean)"]):
        for b in (200, 400):
            a.axvline(b, color="gray", lw=0.8)
        a.set_title(t, fontsize=9); a.set_xlabel("lap")
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig2_laps.png", dpi=150); plt.close(fig)

    # 그림 3: 시드 0 main 조율 곡선 (단계 끝, 위치순 정렬)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for a, ph in zip(axes, ["formation", "relocation", "extinction"]):
        Y = res["main"][0]["snaps"][ph]
        Yf = Y[Y.max(axis=1) > FIELD_THR]
        if len(Yf):
            Yf = Yf[np.argsort(Yf.argmax(axis=1))]
            a.imshow(Yf / Yf.max(axis=1, keepdims=True), aspect="auto", cmap="viridis", interpolation="nearest")
        a.set_title(f"main seed0, end of {ph} ({len(Yf)} field cells)", fontsize=9)
        a.set_xlabel("position (bin)")
    axes[0].set_ylabel("cell (sorted)")
    fig.tight_layout(); fig.savefig(FIG / "fig3_tuning_seed0.png", dpi=150); plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    res = {v: {s: run_one(v, s) for s in SEEDS} for v in VARIANTS}
    j = judge(res)
    (OUT / "judgement.json").write_text(json.dumps(j, indent=2, ensure_ascii=False))
    summ = {v: {s: res[v][s]["laps"] for s in SEEDS} for v in VARIANTS}
    (OUT / "laps.json").write_text(json.dumps(summ))
    np.savez_compressed(OUT / "snaps.npz", **{f"{v}_{s}_{ph}": res[v][s]["snaps"][ph]
                                              for v in VARIANTS for s in SEEDS for ph in res[v][s]["snaps"]})
    figures(res)
    print(f"eta={res['main'][0]['eta']:.3e} wmax={res['main'][0]['wmax']:.3e}")
    for k, v in j.items():
        print(k, json.dumps(v, ensure_ascii=False))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
