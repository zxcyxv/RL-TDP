import sys, time
import numpy as np
sys.path.insert(0, sys.argv[1])
from custom_minigrid_env.NewFourRoomsEnv import NewFourRoomsEnv
env = NewFourRoomsEnv(agent_poses=[[1,1],[25,1],[1,25],[25,25]], goal_poses=[[8,12],[17,12],[12,19],[18,15]],
                      task_idx=0, episode_length=100, size=27, dense_reward=True, goal_radius=12, put_blocks=True)
obs, _ = env.reset(seed=0)
rng = np.random.default_rng(0)
N = 5000
t = time.time()
for i in range(N):
    obs, r, term, trunc, _ = env.step(int(rng.integers(3)))
    if term or trunc:
        obs, _ = env.reset()
dt = time.time() - t
print(f"env only: {N/dt:.0f} steps/s; image {obs['image'].shape}")
# env + one-hot obs + agent math (D=384 units, x ~ 7*7*20+4)
D, X = 384, 7*7*20 + 4
W = np.zeros((D, X), np.float32); ds = np.zeros_like(W); e = np.zeros_like(W)
t = time.time()
for i in range(N):
    obs, r, term, trunc, _ = env.step(int(rng.integers(3)))
    img = obs['image']
    x = np.zeros((7, 7, 20), np.float32)
    ii, jj = np.indices((7, 7))
    x[ii, jj, img[..., 0]] = 1; x[ii, jj, 11 + img[..., 1]] = 1; x[ii, jj, 17 + np.minimum(img[..., 2], 2)] = 1
    x = np.concatenate([x.ravel(), np.eye(4, dtype=np.float32)[obs['direction']]])
    for _ in range(2):
        u = (W + ds) @ x; z = u / (1 + np.exp(-u)); q = z.reshape(3, -1).sum(1)
    e *= 0.891; e += np.outer(z, x); ds += 0.01 * e
    if term or trunc:
        obs, _ = env.reset()
dt = time.time() - t
print(f"env + agent: {N/dt:.0f} steps/s")
