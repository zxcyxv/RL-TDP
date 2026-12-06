"""Apply Drex Max's own layer-33 Gated DeltaNet projections (input to that layer = the saved h, output of layer 32)
to the saved h of each game, and measure how diverse the resulting q, k, v are compared with h itself."""
import sys, glob, torch
import torch.nn.functional as F
from safetensors import safe_open
W = '/workspace/weights/drex-max-v1/model-00006-of-00011.safetensors'
P = 'language_model.layers.32.'
with safe_open(W, 'pt') as f:
    ln = f.get_tensor(P + 'input_layernorm.weight').float()
    Wqkv = f.get_tensor(P + 'linear_attn.in_proj_qkv.weight').float()
    conv = f.get_tensor(P + 'linear_attn.conv1d.weight').float()          # [C, 1, 4]
    cbias = f.get_tensor(P + 'linear_attn.conv1d.bias').float() if P + 'linear_attn.conv1d.bias' in f.keys() else None
print('in_proj_qkv', tuple(Wqkv.shape), 'conv', tuple(conv.shape), 'conv bias', cbias is not None, ' norm weight mean %.3f' % ln.mean())
KD, VD, HK, HV = 16 * 128, 48 * 128, 16, 48

def stats(X, name):
    X = X.double()
    Xn = X / X.norm(dim=1, keepdim=True)
    G = Xn @ Xn.T; n = len(X); off = G[~torch.eye(n, dtype=bool)]
    prev = (Xn[1:] * Xn[:-1]).sum(1).median()
    out = {}
    for tag, Y in (('raw', X), ('centred', X - X.mean(0))):
        s = torch.linalg.svdvals(Y) ** 2
        out[tag] = (float(s.sum() ** 2 / (s ** 2).sum()), int((torch.cumsum(s, 0) / s.sum() < 0.9).sum()) + 1)
    Yc = X - X.mean(0); Yc = Yc / Yc.norm(dim=1, keepdim=True); Gc = Yc @ Yc.T; offc = Gc[~torch.eye(n, dtype=bool)]
    print(f'  {name:34s} dim {X.shape[1]:5d} | eff.dim raw {out["raw"][0]:6.1f} (90% in {out["raw"][1]:3d}) '
          f'centred {out["centred"][0]:6.1f} (90% in {out["centred"][1]:3d}) | cos between turns: raw {off.mean():.2f}, '
          f'centred {offc.mean():.3f} | cos with previous turn {prev:.2f}')

def per_head(X, H, name):
    X = X.reshape(len(X), H, -1).double()
    pr, cs = [], []
    for i in range(H):
        Y = X[:, i]; Yn = Y / Y.norm(dim=1, keepdim=True); G = Yn @ Yn.T
        cs.append(float(G[~torch.eye(len(Y), dtype=bool)].mean()))
        s = torch.linalg.svdvals(Y) ** 2; pr.append(float(s.sum() ** 2 / (s ** 2).sum()))
    print(f'  {name:34s} per head ({H}): eff.dim raw mean {sum(pr)/H:.1f} (min {min(pr):.1f}, max {max(pr):.1f}) | cos between turns raw mean {sum(cs)/H:.2f}')

for path in sys.argv[1:]:
    h = torch.load(path)['h'].float()[1:]
    print(path.split('/')[-1], 'turns', len(h))
    x = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + ln)
    mixed = x @ Wqkv.T                                                   # [T, 2 KD + VD], before the token conv
    last_tap = mixed * conv[:, 0, -1] + (cbias if cbias is not None else 0)
    act = F.silu(last_tap)                                               # conv with only the current token's tap, then SiLU
    stats(h, 'h (layer-32 output, as saved)')
    for tag, M in (('projection only', mixed), ('last conv tap + SiLU', act)):
        q, k, v = M.split([KD, KD, VD], -1)
        kn = F.normalize(k.reshape(len(k), HK, -1), dim=-1).reshape(len(k), -1)    # per-head L2 norm, as the kernel
        stats(kn, f'k, {tag}'); stats(v, f'v, {tag}')
        per_head(kn, HK, f'k, {tag}'); per_head(v, HV, f'v, {tag}')
