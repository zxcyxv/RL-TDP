import io, os, sys, types
os.environ["HEAD_MODE"] = "img_window"
sys.path[:0] = [sys.argv[1], sys.argv[2]]          # stubs first, then the real local_agents
import torch
from PIL import Image
import drex_head_agent as H
buf = io.BytesIO(); Image.new("RGB", (1600, 1000)).save(buf, "PNG"); IMG = buf.getvalue()
ag = H.Agent()
xs = []
orig = ag._img_features
def cap(h, r, c):
    x = orig(h, r, c); xs.append(x.clone()); return x
ag._img_features = cap
def obs(t, score, state="playing", last=True):
    return types.SimpleNamespace(elapsed_s=0.2 * t, last_action=last, image=IMG,
        info=dict(game_id='asteroid_capitalist', local_state=state, description='d', controls='c',
                  local_value=score, width=1600, height=1000))
scores = [0, 0] + [0, 0, 10, 10, 10, 30, 30, 0, 0, 0, 20, 20]   # a drop at t=9 ends a life
acts = [ag.step(obs(t + 1, s), None) for t, s in enumerate(scores)]
print("forced first two:", [a.meta.get('forced') for a in acts[:2]])
A = ag.A
print("A", tuple(A.shape), "row sums ok:", torch.allclose(A.sum(1), torch.ones(A.shape[0])),
      "window sizes:", sorted(set((A > 0).sum(1).tolist())))
# click (x, y) -> token row/col for the first and a middle click
for i in (H.CLICK[0], H.CLICK[97], H.CLICK[-1]):
    cx, cy = H.OPTIONS[H.NAMES[i]]; print(H.NAMES[i], "-> row", int(15 * cy), "col", int(24 * cx))
x0 = xs[0]
print("first decision: click keys all zero:", bool((x0[H.CLICK, :ag.hidden] == 0).all()))
x1 = xs[1]
print("second decision: click key norms ~1:", torch.allclose(x1[H.CLICK, :ag.hidden].norm(dim=1), torch.ones(len(H.CLICK)), atol=1e-5))
print("clicks orthogonal to keys:", float((x1[H.CLICK] @ x1[H.OTHER].T).abs().max()))
print("one-hot block ok:", torch.equal(x1[H.OTHER, ag.hidden:], torch.eye(len(H.OTHER))))
print("dims", ag.dim, "n", ag.n, "lives", ag.lives, "|w|", round(float(ag.w.norm()), 4), "b", round(ag.b, 4))
print("metas:", [(a.meta.get('choice', '')[:14], a.meta.get('r'), a.meta.get('delta'), a.meta.get('delta_end')) for a in acts[2:]])
# mu_pos equals the plain mean of the per-decision centred u (n < 1000)
gen = torch.Generator().manual_seed(0); us = []
for _ in range(ag.f.calls):
    torch.randn(255, generator=gen); h = torch.randn(360, 64, generator=gen) + 3.0
    u = h / h.norm(dim=1, keepdim=True); us.append(u - u.mean(0, keepdim=True))
print("mu_pos = mean of centred u:", torch.allclose(ag.mu_pos, torch.stack(us).mean(0), atol=1e-5))
