"""실험 7 사후 진단: 조건별 같은 상태/이웃 상태 코사인, 신호 대 잡음, 상대 θ 궤적.

    python -m gglite.diag7
"""
import numpy as np

from . import run as R
from .modules import SlotMemory
from .run5 import NEW
from .task import D, Task, blur

CONDS = {"clean": (0, 0), "onoise": (0, .01), "blur2": (2, 0), "blur2+onoise": (2, .01),
         "blur4": (4, 0), "blur4+onoise": (4, .01)}


def cosc(a, b, mu):
    a, b = a - mu, b - mu
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def stats(seeds=range(300, 305)):
    rng = np.random.default_rng(0)
    print(f"{'cond':14s} {'same':>6s} {'same_avg10':>10s} {'nbr':>6s} {'nbr_avg10':>9s} {'far':>6s} {'SNR':>7s}")
    for cname, (sig, flip) in CONDS.items():
        out = {k: [] for k in ["same", "same_avg", "nbr", "nbr_avg", "far", "snr"]}
        for s in seeds:
            t = Task(s)
            cells = [x for x in t.free if x not in t.sym_at]
            clean = {x: (blur(t.render(x), sig) if sig else t.render(x)) for x in cells}
            noisy = lambda x: np.abs(clean[x] - (rng.random(D) < flip)) if flip else clean[x].copy()
            mu = np.mean([noisy(x) for x in cells for _ in range(5)], 0)
            ex = {x: np.mean([noisy(x) for _ in range(200)], 0) if flip else clean[x] for x in cells}
            sig_e = np.mean([np.sum((ex[x] - mu) ** 2) for x in cells])
            noi_e = np.mean([np.sum((noisy(x) - ex[x]) ** 2) for x in cells for _ in range(5)])
            out["snr"].append(sig_e / max(noi_e, 1e-12) if flip else np.inf)
            for x in cells:
                out["same"].append(cosc(noisy(x), noisy(x), mu))
                out["same_avg"].append(cosc(noisy(x), np.mean([noisy(x) for _ in range(10)], 0), mu))
                nb = [y for y in cells if abs(y[0] - x[0]) + abs(y[1] - x[1]) == 1]
                far = [y for y in cells if abs(y[0] - x[0]) + abs(y[1] - x[1]) >= 3]
                for y in nb:
                    out["nbr"].append(cosc(noisy(x), noisy(y), mu))
                    out["nbr_avg"].append(cosc(noisy(x), np.mean([noisy(y) for _ in range(10)], 0), mu))
                for y in far[:3]:
                    out["far"].append(cosc(noisy(x), noisy(y), mu))
        q = lambda v: f"{np.median(v):.2f}"
        print(f"{cname:14s} {q(out['same']):>6s} {q(out['same_avg']):>10s} {q(out['nbr']):>6s} "
              f"{q(out['nbr_avg']):>9s} {q(out['far']):>6s} {np.median(out['snr']):7.2f}")


def theta_trace(seed=300, cond="onoise", kappa=0.9):
    sig, flip = CONDS[cond]
    log = []
    orig = SlotMemory.write_read

    def wr(self, x, mu):
        p = orig(self, x, mu)
        log.append((self.threshold(), self.n, self.best[-1] if self.best else np.nan))
        return p
    SlotMemory.write_read = wr
    cfg = R.COMMON | NEW["D_keyavg_theta0.3"] | dict(kappa=kappa)
    noise = dict(flip=flip) | (dict(blur=float(sig)) if sig else {})
    r = R.run_task(seed, "plan", cfg, "sample", noise)
    SlotMemory.write_read = orig
    print(f"{cond} kappa{kappa} task {seed}: g100_last {r['g100_last']:.2f} slots {r['slots']}")
    for t in [50, 100, 200, 400, 800, 1200, 1600, 2000]:
        i = min(t, len(log)) - 1
        win = [b for _, _, b in log[max(0, i - 200):i + 1]]
        print(f"  t={t:5d} θ={log[i][0]:.3f} slots={log[i][1]:3d} best-cos median={np.nanmedian(win):.3f} "
              f"q10={np.nanquantile(win, .1):.3f} q90={np.nanquantile(win, .9):.3f}")


if __name__ == "__main__":
    stats()
    for cond in ["onoise", "blur2+onoise"]:
        for k in [0.8, 0.9]:
            theta_trace(300, cond, k)
