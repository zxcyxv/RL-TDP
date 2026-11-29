import sys, numpy as np
sys.path.insert(0, sys.argv[1])
from custom_minigrid_env.NewFourRoomsEnv import NewFourRoomsEnv
AG=[[1,1],[25,1],[1,25],[25,25]]; GO=[[8,12],[17,12],[12,19],[18,15]]
rng=np.random.default_rng(0)
for k in range(4):
    env=NewFourRoomsEnv(agent_poses=AG, goal_poses=GO, task_idx=k, episode_length=100, size=27, dense_reward=True, goal_radius=12, put_blocks=True)
    hits=[]; rets=[]
    for ep in range(300):
        env.reset(seed=1000+ep); ret=0; hit=None
        for t in range(100):
            _, r, te, tr, _ = env.step(int(rng.integers(3))); ret+=r
            if hit is None and tuple(env.agent_pos)==tuple(GO[k]): hit=t+1
            if te or tr: break
        hits.append(hit); rets.append(ret)
    h=[x for x in hits if x is not None]
    print(f"task {k} uniform random: hit {len(h)/len(hits):.2f} first_hit {np.mean(h) if h else float('nan'):.1f} return {np.mean(rets):.1f}")
