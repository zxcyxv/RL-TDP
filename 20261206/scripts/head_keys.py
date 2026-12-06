"""Replay saved h32 through the wps memory and build the head's key x = [h/rms, m/rms]; how much do the keys overlap,
and how many writes can a beta 0.3 delta rule keep apart with them?"""
import math, sys, torch
torch.manual_seed(0)
STEP_S = float(sys.argv[1])
BANDS = [(1.5, 60.0), (5.0, 45.0), (20.0, 30.0), (80.0, 15.0)]
zs, gs, cs = [], [], []
for ts, argc in BANDS:
    T = max(1.0, round(ts / STEP_S)); mag, th = math.exp(-1 / T), math.pi / (3 * T)
    zs.append(complex(mag * math.cos(th), mag * math.sin(th))); gs.append(math.sqrt(1 - mag * mag))
    cs.append(complex(math.cos(math.radians(argc)), math.sin(math.radians(argc))))
z = torch.tensor(zs, dtype=torch.complex64)[:, None]; g = torch.tensor(gs); c = torch.tensor(cs, dtype=torch.complex64)
H = torch.load('/workspace/gdn_logs/20261206_063129_game1.pt')['h'].float()[:600]
N, D = H.shape

def memory_reads(mode, cumul, decay=0.999):
    mu, n, E, M, out = None, 0, torch.zeros(len(BANDS), D, dtype=torch.complex64), None, []
    if mode == 'accum': M = torch.zeros(D, D)
    for h in H:
        if mu is None: mu = h.clone()
        k = h - mu; n += 1
        rate = max(1 / n, 0.001) if cumul else 0.001
        mu = (1 - rate) * mu + rate * h
        k = k / (k.norm() + 1e-8); hc = k.to(torch.complex64)
        P = z * E; E = P + g[:, None].to(torch.complex64) * hc[None]
        if mode == 'accum':
            g2 = (g ** 2)[:, None]
            a = (g2 * (c[:, None] * P).real).sum(0); b = (g2 * (c[:, None] * P.conj()).real).sum(0)
            s = float((g ** 3 * c.real).sum()); w = 1 - decay
            M.mul_(decay); M.addr_(a, k, alpha=w).addr_(k, b, alpha=w).addr_(k, k, alpha=s * w)
            out.append(M @ k)
        else:
            proj = (E.conj() * hc[None]).sum(-1)
            out.append((g[:, None] * (c[:, None] * proj[:, None] * E).real).sum(0))
    return torch.stack(out)

def recall(K, beta=0.3, Dv=64):
    V = torch.randn(len(K), Dv); S = torch.zeros(Dv, K.shape[1])
    for i in range(len(K)): S += beta * torch.outer(V[i] - S @ K[i], K[i])
    R = K @ S.T; cos = (R * V).sum(1) / (R.norm(dim=1) * V.norm(dim=1) + 1e-9)
    return int((cos > 0.5).sum())

def keyx(m):
    rms = lambda t: t / torch.sqrt((t ** 2).mean(1, keepdim=True) + 1e-8)
    return torch.cat([rms(H), rms(m)], 1)

def report(name, K):
    K = K[2:]; K = K / (K.norm(dim=1, keepdim=True) + 1e-12); G = K @ K.T
    off = G[~torch.eye(len(K), dtype=bool)]
    print(f'  {name:58s} mean cos between keys {off.mean():.2f}  kept apart {recall(K):3d}/{len(K)}')

print(f'{N} turns of saved h32; beta 0.3')
mt = memory_reads('trace', True); ma = memory_reads('accum', False)
report('memory half only, trace + centered keys (3-min run 091036)', mt)
report('head key x = [h, m], trace + centered keys (3-min run 091036)', keyx(mt))
report('memory half only, accum, slow centering (10-min run)', ma)
report('head key x = [h, m], accum, slow centering (10-min run)', keyx(ma))

def centered(cumul):
    mu, n, out = None, 0, []
    for h in H:
        if mu is None: mu = h.clone()
        k = h - mu; n += 1
        rate = max(1 / n, 0.001) if cumul else 0.001
        mu = (1 - rate) * mu + rate * h
        out.append(k)
    return torch.stack(out)
def keyx2(hc, m):
    rms = lambda t: t / torch.sqrt((t ** 2).mean(1, keepdim=True) + 1e-8)
    return torch.cat([rms(hc), rms(m)], 1)
print('fix: h half centered with the cumulative mean too')
hc = centered(True); mac = memory_reads('accum', True)
report('h half only, centered (cumulative)', hc)
report('memory half only, accum + centered keys (cumulative)', mac)
report('head key x = [h centered, m accum centered]', keyx2(hc, mac))
report('head key x = [h centered, m trace centered]', keyx2(hc, mt))
