import sys, numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import run as R
from custom_minigrid_env.NewFourRoomsEnv import NewFourRoomsEnv
A = R.Agent(np.random.default_rng(0), 0.01, memory=True)
A.Wg = np.load(sys.argv[3])['Wg'].astype(np.float32); A.start_task()
env = R.make_env(NewFourRoomsEnv, 1)
obs, _ = env.reset(seed=10_000); A.reset_memory()
tot, seg = 0.0, []
for t in range(100):
    x = A.features(R.feat(obs))
    q = R.silu(A.Wg @ x).reshape(3, R.K).mean(1)
    a = int(q.argmax())
    pos0 = tuple(int(v) for v in env.agent_pos)
    obs, r, *_ = env.step(a)
    tot += r
    seg.append((t, pos0, int(env.agent_dir), ['L','R','F'][a], round(float(r), 3)))
moved = [s for s in seg if s[4] > 0]
print('total reward', round(tot, 3), '| rewarded steps', len(moved))
for s in seg[:20]: print(s)
print('...'); print(seg[-3:])
