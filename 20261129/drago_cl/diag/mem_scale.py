"""How big the memory read m is next to h in x = rms_norm([h, m]), and how similar inputs at different positions are."""
import sys, numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, '.')
import run as R
from custom_minigrid_env.NewFourRoomsEnv import NewFourRoomsEnv
rng = np.random.default_rng(0)
A = R.Agent(rng, 0.01, memory=True, mem_norm=len(sys.argv) > 2 and sys.argv[2] == 'mem_norm')
env = R.make_env(NewFourRoomsEnv, 1)
obs, _ = env.reset(seed=10_000); A.reset_memory()
H, Xm, P = [], [], []
for t in range(100):
    h = R.feat(obs); x = A.features(h, learn=True)
    H.append(h); Xm.append(x); P.append((tuple(int(v) for v in env.agent_pos), int(env.agent_dir)))
    obs, *_ = env.step(int(rng.integers(3)))
H, Xm = np.array(H), np.array(Xm)
d = R.X_OBS
hx, mx = np.linalg.norm(Xm[:, :d], axis=1), np.linalg.norm(Xm[:, d:], axis=1)
print('norm of the h part / m part inside x (mean over 100 steps):', round(float(hx.mean()), 2), '/', round(float(mx.mean()), 2))
m_raw = Xm[:, d:] / np.linalg.norm(Xm[:, d:], axis=1, keepdims=True)
hn = H / np.linalg.norm(H, axis=1, keepdims=True)
print('cos(m, current h):', round(float((m_raw * hn).sum(1).mean()), 3))
def sim(V):
    V = V / np.linalg.norm(V, axis=1, keepdims=True); S = V @ V.T
    diff = np.array([[P[i][0] != P[j][0] for j in range(len(P))] for i in range(len(P))])
    return float(S[diff].mean()), float(np.percentile(S[diff], 90))
print('cos between inputs at different positions (mean, 90th pct): h only', [round(v, 3) for v in sim(H)], '| x with memory', [round(v, 3) for v in sim(Xm)])
