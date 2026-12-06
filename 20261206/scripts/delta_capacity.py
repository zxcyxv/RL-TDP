"""Delta rule S <- S + beta (v - S k) k^T, beta 0.3: how far back can it recall v_i from k_i? Keys: random vs real game h."""
import torch
torch.manual_seed(0)
def run(K, beta=0.3, Dv=64):
    N, D = K.shape
    V = torch.randn(N, Dv); V /= V.norm(dim=1, keepdim=True)
    S = torch.zeros(Dv, D)
    for i in range(N):
        S += beta * torch.outer(V[i] - S @ K[i], K[i])
    R = (K @ S.T); cos = (R * V).sum(1) / (R.norm(dim=1) * V.norm(dim=1) + 1e-9)
    ok = cos > 0.5                                    # recalled: read points at the stored value
    age = torch.arange(N - 1, -1, -1)
    last_ok = int(ok.sum())
    return last_ok, [round(float(cos[age == a].mean()), 2) for a in (0, 1, 5, 20, 100, 400) if a < N]
h = torch.load('/workspace/gdn_logs/20261206_063129_game1.pt')['h'].float()[:800]
N = len(h)
cases = {
    'random keys, D=5120 (like distinct tokens)': torch.randn(N, h.shape[1]),
    'game h32, raw (every turn nearly the same key)': h.clone(),
    'game h32, mean removed': h - h.mean(0),
}
print(f'{N} writes, beta 0.3; recall cos of the value stored n turns ago (age 0, 1, 5, 20, 100, 400); count recalled (cos > 0.5)')
for name, K in cases.items():
    K = K / K.norm(dim=1, keepdim=True)
    G = K @ K.T; off = G[~torch.eye(N, dtype=bool)]
    n, c = run(K)
    print(f'  {name:48s} mean |cos| between keys {off.abs().mean():.2f}  recalled {n:4d}/{N}  by age {c}')
