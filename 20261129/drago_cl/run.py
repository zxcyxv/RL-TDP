"""Sequential four-room tasks (DRAGO MiniGrid setup) with the 11-27 learning rule only.

No prior E, no frozen-model features. Input = egocentric 7x7 view (one-hot)
+ direction, RMS-normalized; --memory adds the H = Q = K = V complex-trace read m (--mem_norm: centered
unit keys, x = [h, m / rms(m)]); --trace_every logs paths (pos, dir, action, Q). u = (W_g + dsyn) x, z = silu(u), Q(a) = mean of the K units of
action a's group (W_g starts at a standard random init so the units of a group differ). TD(lambda) with the trace-norm-normalized step, softmax-expectation bootstrap,
fixed tau, return normalization (as gga_local/local_agents/wps_q_agent.py).
Within a task dsyn is kept; at the task boundary dsyn goes into W_g by --merge
(none: W_g <- W_g + dsyn; wcb: W C = B as 20261121 merge_wg.py) and is cleared.
After each task: greedy evaluation on all four tasks with W_g only (dsyn = 0, no learning).

python run.py --drago /home/user/yixiangsun/drago/src --merge none --out logs/<name>.jsonl
"""
import argparse, collections, json, math, sys, time

import numpy as np

AGENT_POSES = [[1, 1], [25, 1], [1, 25], [25, 25]]
GOAL_POSES = [[8, 12], [17, 12], [12, 19], [18, 15]]
N_ACT, K = 3, 128
D = N_ACT * K
X_OBS = 7 * 7 * 20 + 4
# memory (20261127/결정_미정.md 미정 1): 4 bands, T_r steps, theta_r = pi/(3 T_r), |c_r| = 1, arg c_r
BANDS = [(2, 60.0), (7, 45.0), (28, 30.0), (111, 15.0)]
GAMMA, LAM, BETA, EPS = 0.99, 0.9, 0.3, 1e-6
RET_H, RET_KEEP, RET_RATE = 100, 1000, 0.01
II, JJ = np.indices((7, 7))
DIRS = np.eye(4, dtype=np.float32)


def feat(obs):
    img = obs['image']
    x = np.zeros((7, 7, 20), np.float32)
    x[II, JJ, img[..., 0]] = 1
    x[II, JJ, 11 + img[..., 1]] = 1
    x[II, JJ, 17 + img[..., 2]] = 1
    v = np.concatenate([x.ravel(), DIRS[obs['direction']]])
    return v / math.sqrt(float((v * v).mean()))


def silu(u):
    return u / (1.0 + np.exp(-u))


def softmax(v):
    v = v - v.max()
    p = np.exp(v)
    return p / p.sum()


class Agent:
    def __init__(self, rng, tau, memory=False, tau_mode='fixed', tau_rel=1.0, tau_rate=0.01, tau_init='zero',
                 retnorm=True, beta=BETA, eps_greedy=0.0, mem_norm=False, mu_rate=0.001):
        self.rng, self.tau, self.memory, self.retnorm, self.beta = rng, tau, memory, retnorm, beta
        # epsilon-greedy mixing: pi = (1 - eps) softmax(Q / tau) + eps / N_ACT, used for acting and for the
        # bootstrap V (on-policy expected SARSA); greedy evaluation is unchanged
        self.eps_greedy = eps_greedy
        # mem_norm (as tdp_block.py: unit-length keys/queries): the memory stores k = (h - mu)/|h - mu|,
        # mu = running mean of h (updated while learning); x = [h, m / rms(m)] (h is already RMS 1)
        self.mem_norm, self.mu_rate, self.mu = mem_norm, mu_rate, None
        # adaptive: tau = tau_rel * EMA(std_a Q) + 1e-8 (11-24 결정 2, wps_q_agent.py policy()); the EMA
        # starts at 0 and is kept across tasks, as in that code
        # tau_init 'first': the EMA starts at the first measured spread instead of 0
        self.tau_mode, self.tau_rel, self.tau_rate = tau_mode, tau_rel, tau_rate
        self.tau_s = None if tau_init == 'first' else 0.0
        self.X = X = 2 * X_OBS if memory else X_OBS
        # small random W_g breaks the symmetry between the units of a group (no gate h here)
        self.Wg = rng.normal(0.0, 1.0 / math.sqrt(X), (D, X)).astype(np.float32)
        self.Call = np.zeros((X, X), np.float64)
        self.B = np.zeros((D, X), np.float64)
        zs, gs, cs = [], [], []
        for T, argc in BANDS:
            mag, th = math.exp(-1.0 / T), math.pi / (3 * T)
            zs.append(mag * complex(math.cos(th), math.sin(th)))
            gs.append(math.sqrt(1 - mag * mag))
            cs.append(complex(math.cos(math.radians(argc)), math.sin(math.radians(argc))))
        self.z = np.asarray(zs, np.complex64)[:, None]
        self.g = np.asarray(gs, np.float32)
        self.c = np.asarray(cs, np.complex64)
        self.reset_memory()

    def reset_memory(self):
        self.E = np.zeros((len(BANDS), X_OBS), np.complex64)

    def features(self, h, learn=False):
        """x = h (no memory) or rms_norm([h, m]) with the H = Q = K = V trace memory read m."""
        if not self.memory:
            return h
        if self.mem_norm:
            if self.mu is None:
                self.mu = h.copy()
            hc = h - self.mu
            if learn:
                self.mu = (1 - self.mu_rate) * self.mu + self.mu_rate * h
            k = hc / (float(np.linalg.norm(hc)) + 1e-8)
            self.E = self.z * self.E + self.g[:, None] * k[None]
            proj = (np.conj(self.E) * k[None]).sum(-1)
            m = (self.g[:, None] * (self.c[:, None] * proj[:, None] * self.E).real).sum(0).astype(np.float32)
            return np.concatenate([h, m / (math.sqrt(float((m * m).mean())) + 1e-8)])
        self.E = self.z * self.E + self.g[:, None] * h[None]
        proj = (np.conj(self.E) * h[None]).sum(-1)                      # conj(E_r) . h
        m = (self.g[:, None] * (self.c[:, None] * proj[:, None] * self.E).real).sum(0).astype(np.float32)
        x = np.concatenate([h, m])
        return x / math.sqrt(float((x * x).mean()) + 1e-8)

    def start_task(self):
        self.dsyn = np.zeros((D, self.X), np.float32)
        self.Csum = np.zeros((self.X, self.X), np.float64)
        self.n = 0
        self.rewards = collections.deque(maxlen=RET_H)
        self.returns = collections.deque(maxlen=RET_KEEP)
        self.ret_s = 0.0

    def start_episode(self):
        self.e = np.zeros((D, self.X), np.float32)
        self.q_prev = None
        self.stats = []

    def mix(self, p):
        return (1.0 - self.eps_greedy) * p + self.eps_greedy / N_ACT

    def tau_now(self, spread):
        if self.tau_mode == 'fixed':
            return self.tau
        if self.tau_s is None:
            self.tau_s = spread
        return self.tau_rel * ((1 - self.tau_rate) * self.tau_s + self.tau_rate * spread) + 1e-8

    def norm_reward(self, r):
        if not self.retnorm:
            return r
        self.rewards.append(r)
        if len(self.rewards) == RET_H:
            g = 0.0
            for v in reversed(self.rewards):
                g = v + GAMMA * g
            self.returns.append(g)
            lo, hi = np.percentile(np.asarray(self.returns), [5, 95])
            self.ret_s = (1 - RET_RATE) * self.ret_s + RET_RATE * float(hi - lo)
        return r / max(1.0, self.ret_s)

    def step(self, h, r, act=True, learn=True, sample=None):
        """One step: TD update for the previous action with reward r, then (if act) choose."""
        x = self.features(h, learn=learn)
        u = self.Wg @ x + self.dsyn @ x
        delta = 0.0
        if learn:
            self.t_in = getattr(self, 't_in', 0) + 1
            if not self.memory:
                nz = np.flatnonzero(x)
                self.Csum[np.ix_(nz, nz)] += np.outer(x[nz], x[nz])
                self.n += 1
            elif self.t_in % 4 == 0:                       # dense x: C from every 4th input
                self.Csum += np.outer(x, x)
                self.n += 1
            rn = self.norm_reward(r)
            Q_old = silu(u).reshape(N_ACT, K).mean(1)
            spread = float(Q_old.std())
            V = float(self.mix(softmax(Q_old / self.tau_now(spread))) @ Q_old)
            self.tau_s = (1 - self.tau_rate) * self.tau_s + self.tau_rate * spread
            if self.q_prev is not None:
                delta = rn + GAMMA * V - self.q_prev
                c = self.beta * delta / (float((self.e * self.e).sum()) + EPS)
                self.dsyn += c * self.e
                u = u + c * (self.e @ x)
        if not act:
            return None, delta
        Q = silu(u).reshape(N_ACT, K).mean(1)
        self.last_Q = Q
        spread_now = float(Q.std())
        tau = self.tau_now(spread_now)
        if not learn and self.tau_mode == 'adaptive':          # evaluation with the training tau rule
            self.tau_s = (1 - self.tau_rate) * self.tau_s + self.tau_rate * spread_now
        pi = self.mix(softmax(Q / tau))
        if learn:
            self.stats.append((float(Q.std()), float(-(pi * np.log(pi + 1e-12)).sum()), tau))
        if sample is None:
            sample = learn
        a = int(self.rng.choice(N_ACT, p=pi)) if sample else int(Q.argmax())
        if learn:
            sig = 1.0 / (1.0 + np.exp(-u))
            dsilu = sig * (1.0 + u * (1.0 - sig))
            self.e *= GAMMA * LAM
            g = slice(a * K, (a + 1) * K)
            self.e[g] += np.outer(dsilu[g] / K, x)
            self.q_prev = float(Q[a])
        return a, delta

    def end_task(self, merge):
        teacher = self.Wg + self.dsyn
        info = {'dsyn_norm': float(np.linalg.norm(self.dsyn)), 'n_inputs': self.n}
        if merge == 'none':
            self.Wg = teacher.astype(np.float32)
        else:
            Ck = self.Csum / max(self.n, 1)
            self.Call += Ck
            self.B += teacher.astype(np.float64) @ Ck
            ev, V = np.linalg.eigh(self.Call)
            tol = np.finfo(np.float64).eps * self.X * ev.max()
            inv = np.where(ev > tol, 1.0 / np.where(ev > tol, ev, 1.0), 0.0)
            Cp = (V * inv) @ V.T
            Wn = teacher.astype(np.float64)
            W = Wn + (self.B - Wn @ self.Call) @ Cp
            info.update(rank=int((ev > tol).sum()), residual_max=float(np.abs(W @ self.Call - self.B).max()))
            self.Wg = W.astype(np.float32)
        return info


def make_env(env_cls, task):
    return env_cls(agent_poses=AGENT_POSES, goal_poses=GOAL_POSES, task_idx=task, episode_length=100,
                   size=27, dense_reward=True, goal_radius=12, put_blocks=True)


def run_episode(env, agent, learn, seed, sample=None, trace=None):
    obs, _ = env.reset(seed=seed)
    agent.reset_memory()
    if learn:
        agent.start_episode()
    goal = tuple(GOAL_POSES[env_task(env)])
    ret, first, deltas, r = 0.0, None, [], 0.0
    for t in range(100):
        a, d = agent.step(feat(obs), r, act=True, learn=learn, sample=sample)
        if t > 0:
            deltas.append(abs(d))
        if trace is not None:                                       # (x, y, dir, action, Q[0..2])
            trace.append([int(env.agent_pos[0]), int(env.agent_pos[1]), int(env.agent_dir), a]
                         + [round(float(q), 4) for q in agent.last_Q])
        obs, r, term, trunc, _ = env.step(a)
        ret += r
        if first is None and tuple(env.agent_pos) == goal:
            first = t + 1
        if term or trunc:
            break
    if learn:
        _, d = agent.step(feat(obs), r, act=False, learn=True)    # last reward, bootstrap from the last state
        deltas.append(abs(d))
    st = np.asarray(agent.stats) if learn and agent.stats else np.zeros((1, 3))
    return ret, first, (float(np.mean(deltas)) if deltas else 0.0), float(st[:, 0].mean()), float(st[:, 1].mean()), float(st[:, 2].mean())


def env_task(env):
    return GOAL_POSES.index(list(env.current_goal_pos))


def evaluate(envs, agent, n_eps, seed0):
    dsyn = agent.dsyn
    agent.dsyn = np.zeros_like(dsyn)
    out = []
    for k, env in enumerate(envs):
        rets, hits = [], []
        for i in range(n_eps):
            ret, first, _, _, _, _ = run_episode(env, agent, learn=False, seed=seed0 + i)
            rets.append(ret)
            hits.append(first)
        out.append({'task': k, 'return': float(np.mean(rets)),
                    'success': float(np.mean([h is not None for h in hits])),
                    'first_hit_mean': (float(np.mean([h for h in hits if h is not None]))
                                       if any(h is not None for h in hits) else None)})
    agent.dsyn = dsyn
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--drago', required=True)
    ap.add_argument('--merge', choices=['none', 'wcb'], required=True)
    ap.add_argument('--steps_per_task', type=int, default=100_000)
    ap.add_argument('--tau', type=float, default=0.1, help='fixed tau (--tau_mode fixed)')
    ap.add_argument('--tau_mode', choices=['fixed', 'adaptive'], default='fixed')
    ap.add_argument('--tau_rel', type=float, default=1.0)
    ap.add_argument('--tau_init', choices=['zero', 'first'], default='zero')
    ap.add_argument('--init', default='', help='npz with Wg to start from (e.g. a saved _after0.npz)')
    ap.add_argument('--retnorm', choices=['on', 'off'], default='on', help='reward / max(1, S) as in wps_q_agent.py')
    ap.add_argument('--beta', type=float, default=BETA, help='normalized step size (stable for 0 < beta < 2)')
    ap.add_argument('--ep_offset', type=int, default=0, help='first episode index (resume: env seeds continue)')
    ap.add_argument('--eps_greedy', type=float, default=0.0, help='uniform mixing into the policy (acting and V)')
    ap.add_argument('--mem_norm', action='store_true', help='memory on centered unit-length keys; h and m normalized apart')
    ap.add_argument('--trace_every', type=int, default=0, help='log the path (pos, dir, action, Q) of every N-th training episode')
    ap.add_argument('--eval_eps', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tasks', default='0,1,2,3', help='task order, e.g. 2 or 0,1,2,3')
    ap.add_argument('--memory', action='store_true', help='add the complex-trace memory read m to the input')
    ap.add_argument('--save', default='', help='npz prefix: W_g and C_k saved after each task')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.drago)
    from custom_minigrid_env.NewFourRoomsEnv import NewFourRoomsEnv

    rng = np.random.default_rng(args.seed)
    agent = Agent(rng, args.tau, memory=args.memory, tau_mode=args.tau_mode, tau_rel=args.tau_rel,
                  tau_init=args.tau_init, retnorm=args.retnorm == 'on', beta=args.beta,
                  eps_greedy=args.eps_greedy, mem_norm=args.mem_norm)
    if args.init:
        agent.Wg = np.load(args.init)['Wg'].astype(np.float32)
        assert agent.Wg.shape == (D, agent.X), agent.Wg.shape
    envs = [make_env(NewFourRoomsEnv, k) for k in range(4)]
    eps_per_task = args.steps_per_task // 100
    log = open(args.out, 'w')

    def emit(rec):
        log.write(json.dumps(rec) + '\n')
        log.flush()

    emit({'kind': 'config', **vars(args), 'D': D, 'X': agent.X, 'bands': BANDS if args.memory else None, 'gamma': GAMMA, 'lam': LAM,
          'ret_h': RET_H, 'ret_rate': RET_RATE})
    agent.start_task()
    emit({'kind': 'eval', 'after_task': None, 'results': evaluate(envs, agent, args.eval_eps, 10_000)})
    t0 = time.time()
    for k in [int(v) for v in args.tasks.split(',')]:
        agent.start_task()
        for ep in range(args.ep_offset, args.ep_offset + eps_per_task):
            tr = [] if args.trace_every and ep % args.trace_every == 0 else None
            ret, first, md, qstd, ent, tau_m = run_episode(envs[k], agent, learn=True, seed=args.seed * 1_000_000 + k * 100_000 + ep,
                                                           trace=tr)
            if tr is not None:
                emit({'kind': 'trace', 'task': k, 'ep': ep, 'steps': tr})
            emit({'kind': 'train', 'task': k, 'ep': ep, 'return': ret, 'first_hit': first, 'mean_abs_delta': md,
                  'q_std': qstd, 'pi_entropy': ent, 'tau': tau_m,
                  'ret_s': agent.ret_s, 'dsyn_norm': float(np.linalg.norm(agent.dsyn)),
                  'sec': round(time.time() - t0, 1)})
        Ck = agent.Csum / max(agent.n, 1)
        info = agent.end_task(args.merge)
        if args.save:
            extra = {'mu': agent.mu} if getattr(agent, 'mu', None) is not None else {}   # mem_norm running mean
            np.savez_compressed(f"{args.save}_after{k}.npz", Wg=agent.Wg, Ck=Ck.astype(np.float32), **extra)
        emit({'kind': 'merge', 'task': k, **info})
        agent.start_task()
        emit({'kind': 'eval', 'after_task': k, 'results': evaluate(envs, agent, args.eval_eps, 10_000)})
    emit({'kind': 'done', 'sec': round(time.time() - t0, 1)})


if __name__ == '__main__':
    main()
