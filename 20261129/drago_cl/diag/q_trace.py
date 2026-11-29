import sys, json, numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import run as R
from custom_minigrid_env.NewFourRoomsEnv import NewFourRoomsEnv
start, end = sys.argv[3], sys.argv[4]
NAMES = ['left', 'right', 'forward']
def agent_with(p):
    a = R.Agent(np.random.default_rng(0), 0.01, memory=True)
    a.Wg = np.load(p)['Wg'].astype(np.float32); a.start_task(); return a
A0, A1 = agent_with(start), agent_with(end)
env = R.make_env(NewFourRoomsEnv, 1)
obs, _ = env.reset(seed=10_000)
A0.reset_memory(); A1.reset_memory()
rows = []
for t in range(40):
    h = R.feat(obs)
    x0, x1 = A0.features(h), A1.features(h)
    q0 = R.silu(A0.Wg @ x0).reshape(3, R.K).mean(1)
    q1 = R.silu(A1.Wg @ x1).reshape(3, R.K).mean(1)
    a = int(q1.argmax())
    rows.append((t, tuple(env.agent_pos), int(env.agent_dir), [round(float(v), 3) for v in q0], [round(float(v), 3) for v in q1], NAMES[a]))
    obs, r, *_ = env.step(a)
for row in rows: print(row)
