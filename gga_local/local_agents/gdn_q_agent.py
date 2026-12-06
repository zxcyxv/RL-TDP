"""Per-action linear Q head on Drex Max with a gated delta-rule write (20261206).

One turn:
  1. Drex Max on the starter's question (same state text with "Previous action", 768 thumbnail, 255 options):
     E(a) and h = layer-32 last-position hidden state [5120] (drex_features.py). The backbone is frozen.
  2. Reward (LOCAL ONLY, GGA_EXPOSE_STATE=1): the harness reader's score; r = symlog(score rise), 0 otherwise.
     A drop of the score ends a run: the last pair gets target 0 and the traces are cleared.
  3. Memory. Input x_t = (h - mu)/|h - mu|, mu the mean of the earlier turns' h: rate max(1/n, 0.001) with MU_CUMUL=1
     (default; the mean of all turns so far for the first 1000), fixed rate 0.001 from the first h with MU_CUMUL=0
     (the earlier runs: mu stayed close to the first turn's h, so every key shared one direction, cosine 0.6).
     MEM_MODE=gdn (default): a gated delta rule with no projections, key x_{t-1} and value x_t (what followed):
       S <- MEM_ALPHA S + MEM_BETA (x_t - MEM_ALPHA S x_{t-1}) x_{t-1}^T,   read m = x_t + S x_t
       (the current input plus what followed situations like it). With key = value at the same step the read would
       be a function of x_t alone (S x -> the familiar part of x), so the value is the next turn's input.
       S is cleared at a new game.
     MEM_MODE=trace or accum: 4 complex trace bands B_r <- z_r B_r + g_r x (as wps_q_agent.py MEM_NORM=1).
     accum: a synapse M [D, D] (real) accumulates the TDP pairings every turn (time-axis TDP):
       with P_r = z_r B_r(before this turn) (the past part of the trace),
       M <- MEM_DECAY M + w sum_r g_r Re(c_r (g_r P_r k^T + g_r k conj(P_r)^T + g_r^2 k k^T)),
       w = 1 - MEM_DECAY (w = 1 when MEM_DECAY = 1), so |M| stays at the scale of one write whatever the inputs,
       read m = M k. Its rank grows with the turns (up to the number of turns), as a Hebbian sum of k k^T does;
       the same-step term alone with MEM_DECAY = 1 is that Hebbian sum. M is cleared at a new game.
     trace: the trace-only read m = sum_r g_r Re(c_r B_r conj(B_r)^T k) of the earlier runs (rank <= 8): it equals
       the accumulation above with the synapse forgetting at |z_r|^2, the traces' own rate.
  4. Feature: x = m; u = direction of the running mean of x (rate 0.001, mean of earlier turns only);
     residual r = x - (x . u) u (the common direction removed), phi = r / |r|.
  5. Q(a) = w_a . phi (one weight vector per option, zero at the start: the policy starts as E).
     Policy pi(a) ∝ E(a) exp(Q(a)/tau), tau fixed (Q_TAU).
  6. Write (true online TD(lambda), van Seijen et al. 2016, with features phi(s, a) = phi in a's block, 0 elsewhere):
       target = r + gamma V(s), V(s) = tau log sum_a E(a) exp(Q_old(a)/tau)  (soft value, Q_old before this write)
       delta  = target - w_{a'} . phi'                 (a', phi': the previous turn's pair)
       e      <- gamma lam e + (1 - beta gamma lam e_{a'} . phi') phi' in a's block   (dutch trace)
       W      <- W + beta (delta + V_pair - V_old) e;  w_{a'} -= beta (V_pair - V_old) phi'
     with V_pair = w_{a'} . phi' and V_old the same pair's value before the previous write.
     Gate (GDN's alpha, fixed): every turn W <- alpha W (and V_old <- alpha V_old), so Q decays to 0 and the policy back
     to E where nothing new is learned.
Logs (meta): Q, KL(pi || E), click mass of pi and E, |W|, cosine of phi with the previous turn's and with the earlier
turns' phi (mean, 90th percentile). Saves h, m and phi (fp16) per game to GDN_LOG_DIR for later measurement.
Menus: with GGA_EXPOSE_STATE=1 the start input is played on menu and terminal screens (as wps_q_agent.py).
"""
from __future__ import annotations

import io
import math
import os
import time

import torch
from PIL import Image

from gga.protocol import Action
from valen_agent import OPTIONS, OPENERS, OPEN_TURNS  # noqa: E402
from drex_agent import QUESTION  # noqa: E402
from drex_features import DrexFeatures as Features  # noqa: E402

NAMES = list(OPTIONS)
DEV = "cuda:0"
GAMMA = 0.99
LAM = float(os.environ.get("GDN_LAM", "0.92"))       # trace decay per turn: 2.5 s at 0.2 s a turn
BETA = float(os.environ.get("GDN_BETA", "0.5"))      # write strength (features are unit norm)
ALPHA = float(os.environ.get("GDN_ALPHA", "0.999"))  # gate: half-life ln 0.5 / ln alpha = 693 turns
TAU = float(os.environ.get("Q_TAU", "0.25"))         # fixed; a kill is r = symlog(10) = 2.4
STEP_S = float(os.environ.get("TURN_S", "0.2"))
PREV_ACTION = os.environ.get("PREV_ACTION", "1") == "1"
SEED = int(os.environ.get("SAMPLE_SEED", "1"))
LOG_DIR = os.environ.get("GDN_LOG_DIR", "/workspace/gdn_logs")
MEM_MODE = os.environ.get("MEM_MODE", "gdn")            # gdn | accum | trace
MEM_DECAY = float(os.environ.get("MEM_DECAY", "1.0"))   # accum: synapse forgetting per turn (1: keep every pairing)
MEM_ALPHA = float(os.environ.get("MEM_ALPHA", "0.999")) # gdn: gate of the memory (half-life 693 turns)
MEM_BETA = float(os.environ.get("MEM_BETA", "0.5"))     # gdn: write strength (unit keys)
MU_CUMUL = os.environ.get("MU_CUMUL", "1") == "1"
BANDS = [(1.5, 60.0), (5.0, 45.0), (20.0, 30.0), (80.0, 15.0)]   # (timescale s, arg c_r deg)
MU_RATE = 0.001
BUF = 1200
CLICK = torch.tensor([n.startswith('click') for n in NAMES], device=DEV)


def symlog(v):
    return math.copysign(math.log1p(abs(v)), v)


class Agent:
    def __init__(self):
        self.w = Features()
        self.D = D = self.w.readout.shape[1]
        zs, gs, cs = [], [], []
        for ts, argc in BANDS:
            T = max(1.0, round(ts / STEP_S))
            mag, th = math.exp(-1 / T), math.pi / (3 * T)
            zs.append(complex(mag * math.cos(th), mag * math.sin(th)))
            gs.append(math.sqrt(1 - mag * mag))
            cs.append(complex(math.cos(math.radians(argc)), math.sin(math.radians(argc))))
        self.z = torch.tensor(zs, dtype=torch.complex64, device=DEV)[:, None]
        self.g = torch.tensor(gs, dtype=torch.float32, device=DEV)
        self.c = torch.tensor(cs, dtype=torch.complex64, device=DEV)
        self.mu = None                                   # running mean of h (memory key), kept across games
        self.n_mu = 0
        self.xs = torch.zeros(D, device=DEV)             # running mean of x (direction removed from the feature)
        self.gen = torch.Generator(device=DEV).manual_seed(SEED)
        self.stamp = time.strftime('%Y%m%d_%H%M%S')
        self.games = -1                                 # new_game() below and the first turn's both count
        self.last_elapsed = float("inf")
        self.log = None
        self.new_game()

    def new_game(self):
        self.flush()
        A, D = len(NAMES), self.D
        self.W = torch.zeros(A, D, device=DEV)
        self.e = torch.zeros(A, D, device=DEV)
        self.B = torch.zeros(len(BANDS), D, dtype=torch.complex64, device=DEV)
        self.M = torch.zeros(D, D, device=DEV) if MEM_MODE == 'accum' else None
        self.S = torch.zeros(D, D, device=DEV) if MEM_MODE == 'gdn' else None
        self.xprev = None
        self.mem_err = 0.0
        self.prev = None                                 # (a, phi) of the last turn
        self.v_old = 0.0
        self.score_prev = None
        self.turn = 0
        self.last_action = "none"
        self.buf = torch.zeros(BUF, D, dtype=torch.float16, device=DEV)
        self.nbuf = 0
        self.games += 1
        self.log = {'h': [], 'm': [], 'phi': [], 'elapsed': [], 'turn': []}

    def flush(self):
        if self.log and self.log['h']:
            os.makedirs(LOG_DIR, exist_ok=True)
            torch.save({k: (torch.stack(v) if k in ('h', 'm', 'phi') else v) for k, v in self.log.items()},
                       f"{LOG_DIR}/{self.stamp}_game{self.games}.pt")

    # -- pieces ---------------------------------------------------------------
    def memory(self, h):
        if self.mu is None:
            self.mu = h.clone()
        k = h - self.mu
        self.n_mu += 1
        rate = max(1.0 / self.n_mu, MU_RATE) if MU_CUMUL else MU_RATE
        self.mu = (1 - rate) * self.mu + rate * h
        k = k / (k.norm() + 1e-8)
        if MEM_MODE == 'gdn':
            if self.xprev is not None:
                self.S.mul_(MEM_ALPHA)
                err = k - self.S @ self.xprev                         # what followed, minus what the memory expected
                self.mem_err = float(err.norm())
                self.S.addr_(err, self.xprev, alpha=MEM_BETA)
            self.xprev = k
            return k + self.S @ k
        kc = k.to(torch.complex64)
        P = self.z * self.B                                          # past part of the trace, before this turn's key
        self.B = P + self.g[:, None].to(torch.complex64) * kc[None]
        if MEM_MODE == 'trace':
            proj = (self.B.conj() * kc[None]).sum(-1)
            return (self.g[:, None] * (self.c[:, None] * proj[:, None] * self.B).real).sum(0)
        g2 = (self.g ** 2)[:, None]
        a = (g2 * (self.c[:, None] * P).real).sum(0)                 # sum_r g_r^2 Re(c_r P_r): row factor of P k^T
        b = (g2 * (self.c[:, None] * P.conj()).real).sum(0)          # sum_r g_r^2 Re(c_r conj(P_r)): of k conj(P)^T
        s = float((self.g ** 3 * self.c.real).sum())                  # same-step weight
        w = 1.0 - MEM_DECAY if MEM_DECAY < 1 else 1.0               # bounded: |M| <= the largest single write
        self.M.mul_(MEM_DECAY)
        self.M.addr_(a, k, alpha=w).addr_(k, b, alpha=w).addr_(k, k, alpha=s * w)
        return self.M @ k

    def feature(self, x):
        n = self.xs.norm()
        r = x - (x @ (self.xs / n)) * (self.xs / n) if n > 1e-8 else x
        self.xs = (1 - MU_RATE) * self.xs + MU_RATE * x
        return r / (r.norm() + 1e-8)

    def update(self, a, phi, target):
        """True online TD(lambda) step for the pair (a, phi) toward target."""
        v = float(self.W[a] @ phi)
        delta = target - v
        ephi = float(self.e[a] @ phi)
        self.e.mul_(GAMMA * LAM)
        self.e[a] += (1 - BETA * GAMMA * LAM * ephi) * phi
        self.W.add_(self.e, alpha=BETA * (delta + v - self.v_old))
        self.W[a] -= BETA * (v - self.v_old) * phi
        return delta

    def terminal(self):
        """End of a run: target 0 for the last pair, then clear the traces."""
        if self.prev is not None:
            self.update(*self.prev, 0.0)
        self.e.zero_()
        self.prev = None
        self.v_old = 0.0
        self.score_prev = None

    # -- one turn ---------------------------------------------------------------
    def step(self, obs, tools):
        if obs.elapsed_s < self.last_elapsed or (obs.elapsed_s == self.last_elapsed and not obs.last_action):
            self.new_game()
        self.last_elapsed = obs.elapsed_s
        self.turn += 1
        opener = OPENERS.get(obs.info.get('game_id'))
        if opener is not None and (self.turn <= OPEN_TURNS or obs.info.get('local_state') in ('menu', 'terminal')):
            if self.turn > OPEN_TURNS:
                self.terminal()
            return Action(opener.tool, dict(opener.params), {'choice': 'start step', 'forced': True})
        t0 = time.time()
        frame = Image.open(io.BytesIO(obs.image)).convert('RGB')
        frame.thumbnail((768, 768))
        state = f"Brief: {obs.info['description']}\nControls: {obs.info['controls']}"
        if PREV_ACTION:
            state += f"\nPrevious action: {self.last_action}"
        probs, h, _ = self.w(state, QUESTION, [frame])
        score = obs.info.get('local_value')
        ended = False
        if score is not None and self.score_prev is not None and score < self.score_prev:
            self.terminal()
            ended = True
        r = 0.0 if score is None or self.score_prev is None else symlog(max(0, score - self.score_prev))
        if score is not None:
            self.score_prev = score
        logE = torch.log(torch.tensor([max(probs[n], 1e-12) for n in NAMES], device=DEV))
        h = h.to(DEV).float()
        m = self.memory(h)
        phi = self.feature(m)

        self.W.mul_(ALPHA)                                              # gate
        self.v_old *= ALPHA
        Q_old = self.W @ phi
        V = float(TAU * torch.logsumexp(logE + Q_old / TAU, -1))
        delta = self.update(*self.prev, r + GAMMA * V) if self.prev is not None else 0.0
        Q = self.W @ phi
        pi = torch.softmax(logE + Q / TAU, -1)
        a = int(torch.multinomial(pi, 1, generator=self.gen))
        self.prev = (a, phi)
        self.v_old = float(Q_old[a])

        # diagnostics
        ph16 = phi.half()
        cos_prev = float(self.buf[(self.nbuf - 1) % BUF].float() @ phi) if self.nbuf else 0.0
        old = self.buf[:max(0, min(self.nbuf, BUF) - 5)] if self.nbuf <= BUF else self.buf
        cs = (old.float() @ phi) if len(old) else torch.zeros(1, device=DEV)
        self.buf[self.nbuf % BUF] = ph16
        self.nbuf += 1
        self.log['h'].append(h.half().cpu()); self.log['m'].append(m.half().cpu()); self.log['phi'].append(ph16.cpu())
        self.log['elapsed'].append(obs.elapsed_s); self.log['turn'].append(self.turn)
        if self.turn % 100 == 0:
            self.flush()
        self.last_action = NAMES[a]
        target = OPTIONS[self.last_action]
        kl = float((pi * (torch.log(pi + 1e-12) - logE)).sum())
        meta = {'choice': self.last_action, 'ended': ended, 'pE': round(float(logE[a].exp()), 4),
                'pi': round(float(pi[a]), 4), 'E_top': NAMES[int(logE.argmax())], 'r': round(r, 4),
                'score_read': score, 'delta': round(delta, 5), 'Q': round(float(Q[a]), 5),
                'Q_max': round(float(Q.abs().max()), 5), 'Q_std': round(float(Q.std()), 6), 'KL': round(kl, 5),
                'click_pi': round(float(pi[CLICK].sum()), 4), 'click_E': round(float(logE.exp()[CLICK].sum()), 4),
                'W_norm': round(float(self.W.norm()), 5), 'm_norm': round(float(m.norm()), 4), 'mem_err': round(self.mem_err, 4), 'cos_prev': round(cos_prev, 4),
                'cos_mean': round(float(cs.mean()), 4), 'cos_p90': round(float(cs.quantile(0.9)), 4),
                'tau': TAU, 'thought_s': round(time.time() - t0, 3)}
        if target is None:
            return Action('wait', {'duration_ms': 1, 'release_inputs': True}, meta)
        if isinstance(target[0], str):
            return Action('sequence', {'steps': [{'keys': [], 'duration_ms': 50}, {'keys': target, 'duration_ms': 0}]}, meta)
        x_, y_ = target
        return Action('click', {'x': round(x_ * (obs.info['width'] - 1)), 'y': round(y_ * (obs.info['height'] - 1))}, meta)
