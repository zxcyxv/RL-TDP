"""Spectrum of the accumulated TDP synapse M after one game (CPU, same formula as gdn_q_agent/wps_q_agent accum),
compared with the spectrum of the keys themselves, and the effective dimension of the reads m = M k."""
import math, torch
torch.set_num_threads(8)
h_all = torch.load('/workspace/gdn_logs/20261206_063129_game1.pt')['h'].double()
BANDS = [(1.5, 60.0), (5.0, 45.0), (20.0, 30.0), (80.0, 15.0)]
z, g, c = [], [], []
for ts, argc in BANDS:
    T = max(1.0, round(ts / 0.2)); mag, th = math.exp(-1 / T), math.pi / (3 * T)
    z.append(complex(mag * math.cos(th), mag * math.sin(th))); g.append(math.sqrt(1 - mag * mag))
    c.append(complex(math.cos(math.radians(argc)), math.sin(math.radians(argc))))
z = torch.tensor(z)[:, None]; g = torch.tensor(g, dtype=torch.float64); c = torch.tensor(c)
def pr(s2):  # participation ratio of a variance spectrum, and components for 90%
    return float(s2.sum() ** 2 / (s2 ** 2).sum()), int((torch.cumsum(s2, 0) / s2.sum() < 0.9).sum()) + 1
for cumul in (False, True):
    D = h_all.shape[1]; mu = None; n = 0
    B = torch.zeros(4, D, dtype=torch.complex128); M = torch.zeros(D, D, dtype=torch.float64)
    ks, ms = [], []
    for h in h_all:
        if mu is None: mu = h.clone()
        k = h - mu; n += 1
        rate = max(1 / n, 0.001) if cumul else 0.001
        mu = (1 - rate) * mu + rate * h
        k = k / (k.norm() + 1e-12); kc = k.to(torch.complex128)
        P = z * B; B = P + g[:, None] * kc[None]
        a = ((g ** 2)[:, None] * (c[:, None] * P).real).sum(0)
        b = ((g ** 2)[:, None] * (c[:, None] * P.conj()).real).sum(0)
        s = float((g ** 3 * c.real).sum()); w = 0.001
        M.mul_(0.999); M.add_(w * (torch.outer(a, k) + torch.outer(k, b) + s * torch.outer(k, k)))
        ks.append(k); ms.append(M @ k)
    K = torch.stack(ks[2:]); Mm = torch.stack(ms[2:])
    sv = torch.linalg.svdvals(M)
    tag = 'keys centred on the mean so far' if cumul else 'keys as in the runs (slow mean)'
    pk = pr(torch.linalg.svdvals(K) ** 2); pm = pr(torch.linalg.svdvals(Mm) ** 2)
    print(f'{tag}:')
    print(f'  keys k (uncentred, as written):  eff.dim {pk[0]:5.1f}  90% in {pk[1]:3d}')
    print(f'  synapse M at the end:            eff.rank by singular values {float(sv.sum()**2/(sv**2).sum()):5.1f}  '
          f'by squared {pr(sv**2)[0]:5.1f}  numerical rank {int((sv > sv[0]*1e-6).sum())}  top-5 share of sum of s.v. {float(sv[:5].sum()/sv.sum()):.2f}')
    print(f'  reads m = M k:                   eff.dim {pm[0]:5.1f}  90% in {pm[1]:3d}')
