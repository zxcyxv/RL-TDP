"""Replay saved h through the agent's own memory() (RL-TDP copy) in each mode; compare the read m and the feature phi."""
import sys, math, torch
sys.path.insert(0, '/workspace/gga/local_agents'); sys.path.insert(0, '/workspace/RL-TDP/gga_local/local_agents')
import gdn_q_agent as G
assert 'RL-TDP' in G.__file__
h_all = torch.load('/workspace/gdn_logs/20261206_063129_game1.pt')['h'].float().to(G.DEV)
def replay(mode, cumul):
    G.MEM_MODE, G.MU_CUMUL = mode, cumul
    ag = G.Agent.__new__(G.Agent)
    zs, gs, cs = [], [], []
    for ts, argc in G.BANDS:
        T = max(1.0, round(ts / G.STEP_S)); mag, th = math.exp(-1 / T), math.pi / (3 * T)
        zs.append(complex(mag * math.cos(th), mag * math.sin(th))); gs.append(math.sqrt(1 - mag * mag))
        cs.append(complex(math.cos(math.radians(argc)), math.sin(math.radians(argc))))
    ag.z = torch.tensor(zs, dtype=torch.complex64, device=G.DEV)[:, None]
    ag.g = torch.tensor(gs, dtype=torch.float32, device=G.DEV)
    ag.c = torch.tensor(cs, dtype=torch.complex64, device=G.DEV)
    D = h_all.shape[1]; ag.mu = None; ag.n_mu = 0; ag.xs = torch.zeros(D, device=G.DEV)
    ag.B = torch.zeros(len(G.BANDS), D, dtype=torch.complex64, device=G.DEV)
    ag.M = torch.zeros(D, D, device=G.DEV) if mode == 'accum' else None
    ag.S = torch.zeros(D, D, device=G.DEV) if mode == 'gdn' else None
    ag.xprev = None; ag.mem_err = 0.0
    ms, ph, errs = [], [], []
    for h in h_all:
        m = G.Agent.memory(ag, h); ms.append(m); ph.append(G.Agent.feature(ag, m)); errs.append(ag.mem_err)
    return torch.stack(ms)[2:], torch.stack(ph)[2:], errs[2:]
def pr(X):
    s = torch.linalg.svdvals(X - X.mean(0)) ** 2
    return float(s.sum() ** 2 / (s ** 2).sum()), int((torch.cumsum(s, 0) / s.sum() < 0.9).sum()) + 1
for mode, cumul in (('trace', False), ('accum', False), ('trace', True), ('accum', True), ('gdn', True)):
    m, phi, errs = replay(mode, cumul)
    mh = m / m.norm(dim=1, keepdim=True)
    cp = (mh[1:] * mh[:-1]).sum(1); G2 = mh @ mh.T
    off = G2[~torch.eye(len(mh), dtype=bool, device=G2.device)]
    (p1, k1), (p2, k2) = pr(mh), pr(phi)
    extra = f"  surprise |err| first100 {sum(errs[:100])/100:.3f} last100 {sum(errs[-100:])/100:.3f}" if mode == 'gdn' else ''
    print(f"{mode:5s} mu={'cumul' if cumul else 'slow '}: m eff.dim {p1:5.1f} (90% in {k1:3d})  phi eff.dim {p2:5.1f} (90% in {k2:3d})  "
          f"cos(m_t, m_t-1) median {cp.median():.2f}  cos between turns mean {off.mean():.2f}{extra}")
