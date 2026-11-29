"""Evaluate saved W_g checkpoints with softmax sampling (dsyn = 0, no learning).

python eval_sample.py --drago <src> --ckpt logs/<run>_after1.npz [--memory] --tau_mode fixed --tau 0.01 --eps 50 --out <jsonl>
"""
import argparse, json, sys, time
import numpy as np
import run as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--drago', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--memory', action='store_true')
    ap.add_argument('--tau_mode', choices=['fixed', 'adaptive'], default='fixed')
    ap.add_argument('--tau', type=float, default=0.01)
    ap.add_argument('--tau_rel', type=float, default=1.0)
    ap.add_argument('--eps', type=int, default=50)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.drago)
    from custom_minigrid_env.NewFourRoomsEnv import NewFourRoomsEnv
    agent = R.Agent(np.random.default_rng(a.seed), a.tau, memory=a.memory, tau_mode=a.tau_mode,
                    tau_rel=a.tau_rel, tau_init='first')
    agent.Wg = np.load(a.ckpt)['Wg'].astype(np.float32)
    agent.start_task()                                   # dsyn = 0
    res, t0 = [], time.time()
    for k in range(4):
        env = R.make_env(NewFourRoomsEnv, k)
        rets, hits = [], []
        for i in range(a.eps):
            ret, first, *_ = R.run_episode(env, agent, learn=False, seed=10_000 + i, sample=True)
            rets.append(ret)
            hits.append(first)
        h = [x for x in hits if x is not None]
        res.append({'task': k, 'return': float(np.mean(rets)), 'success': len(h) / len(hits),
                    'first_hit_mean': float(np.mean(h)) if h else None})
    rec = {'ckpt': a.ckpt, 'memory': a.memory, 'tau_mode': a.tau_mode, 'tau': a.tau, 'tau_rel': a.tau_rel,
           'eps': a.eps, 'sampling': 'softmax', 'sec': round(time.time() - t0, 1), 'results': res}
    with open(a.out, 'a') as f:
        f.write(json.dumps(rec) + '\n')
    print(json.dumps(rec))


if __name__ == '__main__':
    main()
