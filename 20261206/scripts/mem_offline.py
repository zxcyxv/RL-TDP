"""Replay saved h through the agent's own memory() in both modes; compare the read m and the feature phi."""
import sys, types, torch
sys.path.insert(0, '/workspace/gga/local_agents')
import gdn_q_agent as G
h_all = torch.load('/workspace/gdn_logs/20261206_063129_game1.pt')['h'].float().to(G.DEV)
def replay(accum):
    G.MEM_ACCUM = accum
    ag = G.Agent.__new__(G.Agent)
    probe = G.Agent.__init__.__code__  # not used; build the band constants as __init__ does
    import math
    zs, gs, cs = [], [], []
    for ts, argc in G.BANDS:
        T = max(1.0, round(ts / G.STEP_S)); mag, th = math.exp(-1 / T), math.pi / (3 * T)
        zs.append(complex(mag * math.cos(th), mag * math.sin(th))); gs.append(math.sqrt(1 - mag * mag))
        cs.append(complex(math.cos(math.radians(argc)), math.sin(math.radians(argc))))
    ag.z = torch.tensor(zs, dtype=torch.complex64, device=G.DEV)[:, None]
    ag.g = torch.tensor(gs, dtype=torch.float32, device=G.DEV)
    ag.c = torch.tensor(cs, dtype=torch.complex64, device=G.DEV)
    D = h_all.shape[1]; ag.mu = None; ag.xs = torch.zeros(D, device=G.DEV)
    ag.B = torch.zeros(len(G.BANDS), D, dtype=torch.complex64, device=G.DEV)
    ag.M = torch.zeros(D, D, device=G.DEV) if accum else None
    ms, ph, ks = [], [], []
    for h in h_all:
        k = (h - ag.mu) if ag.mu is not None else torch.zeros_like(h)
        m = G.Agent.memory(ag, h); ms.append(m); ph.append(G.Agent.feature(ag, m))
        ks.append(k / (k.norm() + 1e-8))
    return torch.stack(ms), torch.stack(ph), torch.stack(ks)
def pr(X):
    s = torch.linalg.svdvals(X - X.mean(0)) ** 2
    return float(s.sum() ** 2 / (s ** 2).sum()), int((torch.cumsum(s, 0) / s.sum() < 0.9).sum()) + 1
for accum in (False, True):
    m, phi, k = replay(accum)
    mh = m[1:] / m[1:].norm(dim=1, keepdim=True)
    cos_prev = (mh[1:] * mh[:-1]).sum(1)
    cos_k = (mh * k[1:]).sum(1)                       # how much of the read is the current key
    p1, k1 = pr(mh); p2, k2 = pr(phi[1:])
    print(f"{'accumulated' if accum else 'trace only '}: m eff.dim {p1:5.1f} (90% in {k2 if False else k1:3d})  phi eff.dim {p2:5.1f} (90% in {k2:3d})  "
          f"cos(m, prev m) median {cos_prev.median():.3f}  cos(m, current key) median {cos_k.median():.3f}  |m| first/last {m[1].norm():.2f}/{m[-1].norm():.2f}")
# recall check on the accumulated memory: does m point at similar past keys rather than only recent ones?
m, phi, k = replay(True)
t = len(k) - 1; sim = (k[1:t] @ k[t]); top = sim.topk(5).indices + 1
print('last turn: 5 most similar past keys at turns', top.tolist(), ' cos', [round(float(x), 2) for x in sim.topk(5).values])
