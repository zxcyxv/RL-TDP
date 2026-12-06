"""Toy task for the plasticity rule of the new Q head: no representation learning, delayed reward, few samples.

Shooting gallery (same action layout as the game agent): 255 actions = wait (0) + 59 holds (1..59, no effect) +
195 clicks (60..254, a 15 x 13 grid). One enemy sits on a cell and drifts (p_move per step to a neighbour cell).
A click within one cell (Chebyshev) of the enemy fires a hit that lands D ~ U{2..13} steps later (0.4..2.6 s at
0.2 s a step, the click-to-kill lag measured in the game on 20261206); the kill gives reward 1 and the enemy
respawns at a random cell. Only the first hit on an enemy counts. One episode = 900 steps (3 min at 0.2 s).

Features (given, linearly sufficient, dense like a transformer state): phi = mu + RFF(enemy position) + noise,
with a large common component mu (as the last-position hidden state is dominated by the fixed prompt).
Prior E (Drex-like): logits = class bias (mass wait 0.065 / holds 0.437 / clicks 0.498, the probe's noprev E)
+ kappa * [click hits the enemy] + N(0, sigma_E^2) per action per step. kappa = ln 2 is the probe's ~2x lift.

Policy for every learner: pi ∝ E exp(Q / tau).
Learners:
  prior   Q = 0
  old     the 11-27..12-06 head: Q(a) = R[a] . (c * silu(u)), u = dsyn x, R a fixed readout with slot-correlated
          rows (cos 0.24 at distance 1, 0.08 at 20, 0.05 far, as Drex Max's readout), TD(lambda) gamma 0.99
          lambda 0.9, NLMS beta 0.3, soft V, adaptive tau (EMA rate 0.01 of std Q) or fixed tau
  new     per-action linear Q(a) = w_a . phi_hat (phi_hat: phi minus its running mean, unit norm),
          pre x post trace e_a <- rho e_a + [a_t = a] phi_hat_t, third factor from
            err=delta  delta = r_t - <W, e>            (delta rule, no bootstrap: prediction of the reward now
                                                         from the recent state-action trace)
            err=td     delta = r_t + gamma V(s_t) - Q(s_{t-1}, a_{t-1}), V soft
            err=pure   delta = r_t                      (reward-gated, no error: plain reward-modulated Hebb)
          optional instructive-signal trace IS <- rho_is IS + delta (the BTSP window after the plateau),
          NLMS step W += eta IS e / |e|^2, weights clipped to [-wmax, wmax], fixed tau.

Usage: python toy.py <sweep>  (sweeps in sweep_configs(); writes results_<sweep>.json next to this file)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"
COLS, ROWS = 15, 13
A = 1 + 59 + COLS * ROWS
CLICK0 = 60


def click_cells():
    cell = torch.full((A, 2), -100, dtype=torch.long)
    for k in range(COLS * ROWS):
        cell[CLICK0 + k] = torch.tensor([k // ROWS, k % ROWS])        # column-major, as the game's option list
    return cell.to(DEV)


CELL = click_cells()
CLS = torch.tensor([0] + [1] * 59 + [2] * (COLS * ROWS), device=DEV)       # 0 wait, 1 hold, 2 click
ONEHOT_CLS = torch.nn.functional.one_hot(CLS, 3).float()


class Env:
    def __init__(self, B, gen, p_move=0.05, dmin=2, dmax=13, refractory=True, noise_rate=0.0, shift=None):
        self.B, self.g, self.p_move, self.dmin, self.dmax = B, gen, p_move, dmin, dmax
        self.noise_rate, self.shift = noise_rate, shift                   # shift: (t0, dcol, drow), the hit cell moves
        self.refractory = refractory
        self.pending = []                                              # non-refractory: (time, mask) of hits in flight
        self.pos = self._rand_pos(B)
        self.kill_at = torch.full((B,), -1, dtype=torch.long, device=DEV)   # -1: no hit in flight
        self.t = 0

    def _rand_pos(self, n):
        return torch.stack([torch.randint(0, COLS, (n,), generator=self.g, device=DEV),
                            torch.randint(0, ROWS, (n,), generator=self.g, device=DEV)], 1)

    def reward(self):
        if not self.refractory:
            r = torch.zeros(self.B, device=DEV)
            keep = []
            for tt, m in self.pending:
                if tt == self.t:
                    r += m.float()
                else:
                    keep.append((tt, m))
            self.pending = keep
            k = r > 0
            if k.any():
                self.pos[k] = self._rand_pos(int(k.sum()))            # each kill respawns the enemy elsewhere
            self._drift()
            return r
        r = (self.kill_at == self.t).float()
        k = r > 0
        if k.any():
            self.pos[k] = self._rand_pos(int(k.sum()))
            self.kill_at[k] = -1
        self._drift()
        if self.noise_rate > 0:                                         # rewards unrelated to any action
            r = r + (torch.rand(self.B, generator=self.g, device=DEV) < self.noise_rate).float()
        return r

    def _drift(self):
        mv = torch.rand(self.B, generator=self.g, device=DEV) < self.p_move
        if mv.any():
            step = torch.randint(-1, 2, (self.B, 2), generator=self.g, device=DEV)
            new = self.pos + step
            new[:, 0].clamp_(0, COLS - 1)
            new[:, 1].clamp_(0, ROWS - 1)
            self.pos = torch.where(mv[:, None], new, self.pos)

    def hits(self):
        """[B, A] bool: the action would hit the enemy now."""
        tgt = self.pos
        if self.shift is not None and self.t >= self.shift[0]:
            tgt = tgt + torch.tensor(self.shift[1:], device=DEV)
        d = (CELL[None] - tgt[:, None]).abs().max(-1).values
        return d <= 1

    def act(self, a):
        if not self.refractory:
            h = self.hits().gather(1, a[:, None])[:, 0]
            D = torch.randint(self.dmin, self.dmax + 1, (self.B,), generator=self.g, device=DEV)
            for d in range(self.dmin, self.dmax + 1):
                m = h & (D == d)
                if m.any():
                    self.pending.append((self.t + d, m))
            self.t += 1
            return h
        h = self.hits().gather(1, a[:, None])[:, 0] & (self.kill_at < 0)
        if h.any():
            D = torch.randint(self.dmin, self.dmax + 1, (self.B,), generator=self.g, device=DEV)
            self.kill_at = torch.where(h, self.t + D, self.kill_at)
        self.t += 1
        return h


class World:
    """Fixed features and prior (shared by all learners and seeds of one sweep)."""

    def __init__(self, D=512, ell=1.5, mu_ratio=3.0, feat_noise=0.3, sigma_E=0.5, seed=0):
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.D = D
        self.Om = (torch.randn(D, 2, generator=g) / ell).to(DEV)
        self.b = (torch.rand(D, generator=g) * 2 * math.pi).to(DEV)
        mu = torch.randn(D, generator=g)
        self.mu = (mu / mu.norm() * mu_ratio).to(DEV)                  # |RFF part| = 1
        self.feat_noise, self.sigma_E = feat_noise, sigma_E
        bias = torch.empty(A)
        bias[0] = math.log(0.065)
        bias[1:CLICK0] = math.log(0.437 / 59)
        bias[CLICK0:] = math.log(0.498 / 195)
        rows = CELL[CLICK0:, 1].float().cpu()
        bias[CLICK0:] += 0.4 * (rows < ROWS / 3).float() - 0.4 * (rows < ROWS / 3).float().mean()   # top bias
        self.bias = bias.to(DEV)
        # Drex-like readout for the old head: common + AR(1) over slot index + iid, unit rows
        a2, b2, rho = 0.0677, 0.2855, 0.9
        c = torch.randn(D, generator=g)
        S = torch.empty(A, D)
        S[0] = torch.randn(D, generator=g)
        for i in range(1, A):
            S[i] = rho * S[i - 1] + math.sqrt(1 - rho * rho) * torch.randn(D, generator=g)
        R = math.sqrt(a2) * c[None] + math.sqrt(b2) * S + torch.randn(A, D, generator=g)
        self.R = (R / R.norm(dim=1, keepdim=True)).to(DEV)
        # semantic action embedding: clicks in the same RFF basis as the state features (holds, wait: none)
        cp = CELL[CLICK0:].float().cpu() + 0.5
        Psi = torch.zeros(A, D)
        Psi[CLICK0:] = math.sqrt(2.0) * torch.cos(cp @ self.Om.cpu().T + self.b.cpu())   # rows of norm ~sqrt(D)
        self.Psi_sem = Psi.to(DEV)
        self.Psi_slot = (self.R * math.sqrt(D))
        Om2 = torch.randn(D, 2, generator=g) / 1.5
        b2 = torch.rand(D, generator=g) * 2 * math.pi
        Psi2 = torch.zeros(A, D)
        Psi2[CLICK0:] = math.sqrt(2.0) * torch.cos(cp @ Om2.T + b2)
        self.Psi_unal = Psi2.to(DEV)
        Prh = self.Psi_sem.clone().cpu()
        rh = torch.randn(CLICK0, D, generator=g)
        Prh[:CLICK0] = rh / rh.norm(dim=1, keepdim=True) * math.sqrt(D)       # holds, wait: random embeddings
        self.Psi_semrh = Prh.to(DEV)
        # population tunings for the 'pop' learner: Psi[a] = how strongly action a drives each plastic unit
        def unit(M):
            return (M / (M.norm(dim=1, keepdim=True) + 1e-8)).to(DEV)
        cc = CELL[CLICK0:].float().cpu()
        eye = torch.eye(CLICK0)
        def grid(centres, sig):
            d2 = ((cc[:, None] - centres[None]) ** 2).sum(-1)
            G = torch.zeros(A, CLICK0 + len(centres))
            G[:CLICK0, :CLICK0] = eye                                   # wait, holds: one unit each
            G[CLICK0:, CLICK0:] = torch.exp(-d2 / (2 * sig * sig))
            return unit(G)
        coarse = torch.stack(torch.meshgrid(torch.linspace(0, COLS - 1, 8), torch.linspace(0, ROWS - 1, 7), indexing='ij'), -1).reshape(-1, 2)
        self.pop = {'onehot': torch.eye(A, device=DEV),
                    'grid': grid(cc, 1.0),
                    'coarse': grid(coarse, 1.5),
                    'random': unit(torch.randn(A, A, generator=g)),
                    'slot': self.R.clone()}
        self.R_sem = self.Psi_sem / (self.Psi_sem.norm(dim=1, keepdim=True) + 1e-8)
        self.R_sem[:CLICK0] = self.R[:CLICK0]                          # holds, wait keep the slot rows

    def features(self, pos, gen):
        p = pos.float() + 0.5
        rff = math.sqrt(2.0 / self.D) * torch.cos(p @ self.Om.T + self.b)          # [B, D], norm ~1
        noise = torch.randn(rff.shape, generator=gen, device=DEV) * (self.feat_noise / math.sqrt(self.D))
        return self.mu[None] + rff + noise

    def prior_logE(self, hits, kappa, gen):
        l = self.bias[None] + kappa * hits.float() + self.sigma_E * torch.randn(hits.shape, generator=gen, device=DEV)
        return torch.log_softmax(l, -1)


def run(world, cfg, B=64, T=900, seed=1):
    g = torch.Generator(device=DEV).manual_seed(seed)
    env = Env(B, g, p_move=cfg.get('p_move', 0.05), refractory=cfg.get('refractory', True), dmax=cfg.get('dmax', 13),
              noise_rate=cfg.get('noise', 0.0), shift=cfg.get('shift'))
    NB = cfg.get('nb', 3)
    D = world.D
    kind = cfg['learner']
    kappa = cfg.get('kappa', math.log(2))
    gamma = 0.99
    mu = None
    if kind == 'new':
        W = torch.zeros(B, A, D, device=DEV)
        Etr = torch.zeros(B, A, D, device=DEV)
        IS = torch.zeros(B, device=DEV)
        q_prev = torch.zeros(B, device=DEV)
    if kind == 'lin':
        Psi = {'sem': world.Psi_sem, 'slot': world.Psi_slot, 'unal': world.Psi_unal, 'semrh': world.Psi_semrh}[cfg['share']]
        use_bias = cfg.get('bias', True)
        g_w = torch.zeros(B, D, device=DEV)
        b_w = torch.zeros(B, A, device=DEV)
        e_g = torch.zeros(B, D, device=DEV)
        e_b = torch.zeros(B, A, device=DEV)
        IS = torch.zeros(B, device=DEV)
        q_prev = torch.zeros(B, device=DEV)
    if kind == 'pop':
        P = world.pop[cfg['tuning']]                                   # [A, J]
        J = P.shape[1]
        W = torch.zeros(B, J, D, device=DEV)
        Etr = torch.zeros(B, J, D, device=DEV)
        IS = torch.zeros(B, device=DEV)
        q_prev = torch.zeros(B, device=DEV)
    if kind == 'gain':
        th = torch.zeros(B, 4, device=DEV)                              # [gain on within-class log E, wait, hold, click]
        e_th = torch.zeros(B, 4, device=DEV)
        P = world.pop[cfg['tuning']] if cfg.get('tuning') else None
        if P is not None:
            W = torch.zeros(B, P.shape[1], D, device=DEV)
            Etr = torch.zeros(B, P.shape[1], D, device=DEV)
        IS = torch.zeros(B, device=DEV)
        q_prev = torch.zeros(B, device=DEV)
    if kind == 'adv':
        use_gain = cfg.get('gain', True)
        P = world.pop[cfg['tuning']] if cfg.get('tuning') else None
        th = torch.zeros(B, 4, device=DEV)
        e_th = torch.zeros(B, 4, device=DEV)
        if P is not None:
            W = torch.zeros(B, P.shape[1], D, device=DEV)
            Etr = torch.zeros(B, P.shape[1], D, device=DEV)
        v = torch.zeros(B, D + 1, device=DEV)                           # value baseline, shared by all actions
        nrm = {}
        e_v = torch.zeros(B, D + 1, device=DEV)
        q_prev = torch.zeros(B, device=DEV)
    if kind == 'old':
        dsyn = torch.zeros(B, D, D, device=DEV)
        Rold = world.R_sem if cfg.get('readout', 'slot') == 'sem' else world.R
        etr = torch.zeros(B, D, D, device=DEV)
        q_prev = None
        tau_s = torch.zeros(B, device=DEV)
    kills = torch.zeros(B, NB, device=DEV)
    clickmass = torch.zeros(B, NB, device=DEV)
    aim = torch.zeros(B, NB, device=DEV)            # pi mass on hitting clicks
    rho, rho_is, eta, wmax = cfg.get('rho', 0.92), cfg.get('rho_is', 0.0), cfg.get('eta', 0.5), cfg.get('wmax', 1e9)
    tau_fixed = cfg.get('tau', 0.3)
    for t in range(T):
        blk = t * NB // T
        r = env.reward()
        kills[:, blk] += r
        hits = env.hits()
        logE = world.prior_logE(hits, kappa, g)
        phi = world.features(env.pos, g)
        if mu is None:
            mu = phi.clone()
        k = phi - mu
        mu = (1 - 0.01) * mu + 0.01 * phi
        ph = k / (k.norm(dim=1, keepdim=True) + 1e-8)                  # [B, D] centred unit
        if kind == 'prior':
            Q = torch.zeros(B, A, device=DEV)
            tau = torch.full((B,), 1.0, device=DEV)
        elif kind == 'new':
            if cfg['err'] == 'delta':
                delta = r - (W * Etr).sum((1, 2))
            elif cfg['err'] == 'td':
                Qs = torch.einsum('bad,bd->ba', W, ph)
                V = tau_fixed * torch.logsumexp(logE + Qs / tau_fixed, -1)
                delta = r + gamma * V - q_prev if t > 0 else torch.zeros(B, device=DEV)
            else:
                delta = r
            IS = rho_is * IS + delta
            gn = (Etr ** 2).sum((1, 2)) + 1e-6
            W = W + (eta * IS / gn)[:, None, None] * Etr
            if wmax < 1e8:
                W.clamp_(-wmax, wmax)
            Q = torch.einsum('bad,bd->ba', W, ph)
            tau = torch.full((B,), tau_fixed, device=DEV)
        elif kind == 'lin':
            if cfg['err'] == 'delta':
                delta = r - (g_w * e_g).sum(1) - (b_w * e_b).sum(1)
            else:
                Qs = (g_w * ph) @ Psi.T + b_w
                V = tau_fixed * torch.logsumexp(logE + Qs / tau_fixed, -1)
                delta = r + gamma * V - q_prev if t > 0 else torch.zeros(B, device=DEV)
            IS = rho_is * IS + delta
            step = eta * (1 - rho_is) if cfg.get('is_eq') else eta
            gn = (e_g ** 2).sum(1) + (e_b ** 2).sum(1) + 1e-6
            g_w = g_w + (step * IS / gn)[:, None] * e_g
            if use_bias:
                b_w = b_w + (step * IS / gn)[:, None] * e_b
            Q = (g_w * ph) @ Psi.T + b_w
            tau = torch.full((B,), tau_fixed, device=DEV)
        elif kind == 'pop':
            Qs = torch.einsum('bjd,bd->bj', W, ph) @ P.T                # [B, A]
            if cfg['err'] == 'delta':
                delta = r - (W * Etr).sum((1, 2))
            else:
                V = tau_fixed * torch.logsumexp(logE + Qs / tau_fixed, -1)
                delta = r + gamma * V - q_prev if t > 0 else torch.zeros(B, device=DEV)
            IS = rho_is * IS + delta
            step = eta * (1 - rho_is) if cfg.get('is_eq') else eta     # is_eq: same total step as without the window
            gn = (Etr ** 2).sum((1, 2)) + 1e-6
            W = W + (step * IS / gn)[:, None, None] * Etr
            if wmax < 1e8:
                W.clamp_(-wmax, wmax)
            Q = torch.einsum('bjd,bd->bj', W, ph) @ P.T
            tau = torch.full((B,), tau_fixed, device=DEV)
        elif kind == 'gain':
            cm = (logE[:, :, None] * ONEHOT_CLS[None]).sum(1) / ONEHOT_CLS.sum(0)[None]   # [B, 3] class mean log E
            F = torch.cat([(logE - cm[:, CLS])[:, :, None], ONEHOT_CLS[None].expand(B, -1, -1)], -1)   # [B, A, 4]
            def qfun():
                q = (F * th[:, None, :]).sum(-1)
                if P is not None:
                    q = q + torch.einsum('bjd,bd->bj', W, ph) @ P.T
                return q
            Qs = qfun()
            V = tau_fixed * torch.logsumexp(logE + Qs / tau_fixed, -1)
            delta = r + gamma * V - q_prev if t > 0 else torch.zeros(B, device=DEV)
            IS = rho_is * IS + delta
            step = eta * (1 - rho_is) if cfg.get('is_eq') else eta
            gn = (e_th ** 2).sum(1) + 1e-6
            if P is not None:
                gn = gn + (Etr ** 2).sum((1, 2))
                W = W + (step * IS / gn)[:, None, None] * Etr
            th = th + (step * IS / gn)[:, None] * e_th
            Q = qfun()
            tau = torch.full((B,), tau_fixed, device=DEV)
        elif kind == 'adv':
            cm = (logE[:, :, None] * ONEHOT_CLS[None]).sum(1) / ONEHOT_CLS.sum(0)[None]
            F = torch.cat([(logE - cm[:, CLS])[:, :, None], ONEHOT_CLS[None].expand(B, -1, -1)], -1)
            ph1 = torch.cat([ph, torch.ones(B, 1, device=DEV)], 1)
            def afun():
                q = (F * th[:, None, :]).sum(-1) if use_gain else torch.zeros(B, A, device=DEV)
                if P is not None:
                    q = q + torch.einsum('bjd,bd->bj', W, ph) @ P.T
                return q
            Aq = afun()
            pis = torch.softmax(logE + Aq / tau_fixed, -1)
            Ac = Aq - (pis * Aq).sum(1, keepdim=True)
            V = (v * ph1).sum(1) + tau_fixed * torch.logsumexp(logE + Ac / tau_fixed, -1)
            delta = r + gamma * V - q_prev if t > 0 else torch.zeros(B, device=DEV)
            if cfg.get('norm', 'shared') in ('group', 'group_ema'):    # each group its own NLMS, step split evenly
                k = 1 + int(use_gain) + int(P is not None)
                ema = cfg['norm'] == 'group_ema'                        # floor: running mean of the group's |e|^2
                def den(n2, key):
                    if not ema:
                        return n2 + 1e-6
                    m = nrm.get(key)
                    nrm[key] = n2.clone() if m is None else 0.99 * m + 0.01 * n2
                    return torch.maximum(n2, nrm[key]) + 1e-6
                if P is not None:
                    W = W + (eta / k * delta / den((Etr ** 2).sum((1, 2)), 'W'))[:, None, None] * Etr
                if use_gain:
                    th = th + (eta / k * delta / den((e_th ** 2).sum(1), 'th'))[:, None] * e_th
                v = v + (eta / k * delta / den((e_v ** 2).sum(1), 'v'))[:, None] * e_v
            else:
                gn = (e_th ** 2).sum(1) * use_gain + (e_v ** 2).sum(1) + 1e-6
                if P is not None:
                    gn = gn + (Etr ** 2).sum((1, 2))
                    W = W + (eta * delta / gn)[:, None, None] * Etr
                if use_gain:
                    th = th + (eta * delta / gn)[:, None] * e_th
                v = v + (eta * delta / gn)[:, None] * e_v
            Aq = afun()
            tau = torch.full((B,), tau_fixed, device=DEV)
            Q = Aq
        else:  # old
            x = ph * math.sqrt(D)                                      # rms 1
            c = x
            u = torch.einsum('bij,bj->bi', dsyn, x)
            Q = torch.einsum('ad,bd->ba', Rold, c * torch.nn.functional.silu(u))
            spread = Q.std(1)
            if cfg.get('tau_mode', 'adaptive') == 'adaptive':
                tau = (0.99 * tau_s + 0.01 * spread) + 1e-8
            else:
                tau = torch.full((B,), tau_fixed, device=DEV)
            tau_s = 0.99 * tau_s + 0.01 * spread
            V = tau * torch.logsumexp(logE + Q / tau[:, None], -1)
            if q_prev is not None:
                delta = r + gamma * V - q_prev
                gn = (etr ** 2).sum((1, 2)) + 1e-6
                dsyn = dsyn + (0.3 * delta / gn)[:, None, None] * etr
                u = torch.einsum('bij,bj->bi', dsyn, x)
                Q = torch.einsum('ad,bd->ba', Rold, c * torch.nn.functional.silu(u))
        pi = torch.softmax(logE + Q / tau[:, None], -1)
        a = torch.multinomial(pi, 1)[:, 0]
        clickmass[:, blk] += pi[:, CLICK0:].sum(1)
        aim[:, blk] += (pi * hits.float()).sum(1)
        if kind == 'new':
            Etr = rho * Etr
            Etr[torch.arange(B, device=DEV), a] += ph
            if cfg['err'] == 'td':
                q_prev = Q.gather(1, a[:, None])[:, 0]
        if kind == 'lin':
            e_g = rho * e_g + ph * Psi[a]
            e_b = rho * e_b
            e_b[torch.arange(B, device=DEV), a] += 1.0
            if cfg['err'] == 'td':
                q_prev = Q.gather(1, a[:, None])[:, 0]
        if kind == 'pop':
            Etr = rho * Etr + P[a][:, :, None] * ph[:, None, :]       # pre (memory) x post (units the executed action drives)
            q_prev = Q.gather(1, a[:, None])[:, 0]
        if kind == 'gain':
            e_th = rho * e_th + F[torch.arange(B, device=DEV), a]
            if P is not None:
                Etr = rho * Etr + P[a][:, :, None] * ph[:, None, :]
            q_prev = Q.gather(1, a[:, None])[:, 0]
        if kind == 'adv':
            ar = torch.arange(B, device=DEV)
            if use_gain:
                e_th = rho * e_th + F[ar, a] - (pi[:, :, None] * F).sum(1)       # centred under the policy
            if P is not None:
                Etr = rho * Etr + (P[a] - pi @ P)[:, :, None] * ph[:, None, :]
            e_v = rho * e_v + ph1
            Ac = Aq - (pi * Aq).sum(1, keepdim=True)
            q_prev = (v * ph1).sum(1) + Ac[ar, a]
        if kind == 'old':
            sig = torch.sigmoid(u)
            dsilu = sig * (1 + u * (1 - sig))
            coef = Rold[a] * c * dsilu                              # [B, D]
            etr = gamma * 0.9 * etr + coef[:, :, None] * x[:, None, :]
            q_prev = Q.gather(1, a[:, None])[:, 0]
        env.act(a)
    n = T / NB
    extra = {'theta': th.mean(0).tolist()} if kind in ('gain', 'adv') else {}
    return {**extra, 'kills': kills.sum(1).tolist(), 'kills_blk': kills.mean(0).tolist(),
            'clickmass_blk': (clickmass.mean(0) / n).tolist(), 'aim_blk': (aim.mean(0) / n).tolist()}


def summarize(name, res, base=None):
    k = torch.tensor(res['kills'])
    m, se = float(k.mean()), float(k.std() / math.sqrt(len(k)))
    s = f"{name:40s} kills {m:6.1f}±{se:3.1f} q25 {float(k.quantile(0.25)):5.1f}  blocks {[round(x, 1) for x in res['kills_blk']]}" \
        f"  aim {[round(x, 2) for x in res['aim_blk']]}  click {[round(x, 2) for x in res['clickmass_blk']]}"
    if base is not None:
        b = torch.tensor(base)
        z = (m - float(b.mean())) / math.sqrt(se ** 2 + float(b.std()) ** 2 / len(b))
        s += f"  vs prior {m - float(b.mean()):+.1f} (z {z:+.1f})"
    if 'theta' in res:
        s += f"  theta {[round(x, 2) for x in res['theta']]}"
    return s


def sweep_configs(name):
    L2, L20 = math.log(2), math.log(20)
    c = {}
    if name == 'first':
        for kq, kn in ((L2, 'drex'), (0.0, 'flat'), (L20, 'good')):
            c[f'prior/{kn}'] = dict(learner='prior', kappa=kq)
            c[f'old-adaptive/{kn}'] = dict(learner='old', kappa=kq, tau_mode='adaptive')
            for err in ('delta', 'td', 'pure'):
                c[f'new-{err}/{kn}'] = dict(learner='new', err=err, kappa=kq, rho=0.92, tau=0.3)
    elif name == 'tau':
        c['prior/drex'] = dict(learner='prior', kappa=L2)
        for err in ('delta', 'td', 'pure'):
            for tau in (0.003, 0.01, 0.03, 0.1):
                for eta in (0.5, 1.0):
                    c[f'new-{err} tau={tau} eta={eta}/drex'] = dict(learner='new', err=err, kappa=L2, rho=0.92, tau=tau, eta=eta)
    elif name == 'share':
        for kq, kn in ((L2, 'drex'), (0.0, 'flat'), (L20, 'good')):
            c[f'prior/{kn}'] = dict(learner='prior', kappa=kq)
            for share in ('sem', 'slot'):
                for err in ('delta', 'td'):
                    for tau in (0.01, 0.03, 0.1):
                        c[f'lin-{share}-{err} tau={tau}/{kn}'] = dict(learner='lin', share=share, err=err, kappa=kq, rho=0.92, tau=tau, eta=0.5)
    elif name == 'checks':
        for refr in (True, False):
            tag = 'refr' if refr else 'norefr'
            for kq, kn in ((L2, 'drex'), (L20, 'good')):
                c[f'prior {tag}/{kn}'] = dict(learner='prior', kappa=kq, refractory=refr)
                for share in ('sem', 'slot', 'unal'):
                    for err in ('delta', 'td'):
                        c[f'lin-{share}-{err} {tag}/{kn}'] = dict(learner='lin', share=share, err=err, kappa=kq, rho=0.92, tau=0.1, eta=0.5, refractory=refr)
                c[f'lin-sem-td nobias {tag}/{kn}'] = dict(learner='lin', share='sem', err='td', kappa=kq, rho=0.92, tau=0.1, eta=0.5, refractory=refr, bias=False)
                for ro in ('slot', 'sem'):
                    for tm in ('adaptive', 'fixed'):
                        c[f'old R={ro} tau={tm} {tag}/{kn}'] = dict(learner='old', readout=ro, tau_mode=tm, tau=0.1, kappa=kq, refractory=refr)
    elif name == 'btsp':
        base = dict(learner='lin', share='sem', err='td', rho=0.92, tau=0.1, eta=0.5, bias=False)
        for kq, kn in ((L2, 'drex'), (-L2, 'bad'), (L20, 'good')):
            c[f'prior/{kn}'] = dict(learner='prior', kappa=kq)
            for rho in (0.0, 0.79, 0.92, 0.97):
                c[f'rho={rho}/{kn}'] = dict(base, kappa=kq, rho=rho)
            c[f'rho=0.92 IS=0.88/{kn}'] = dict(base, kappa=kq, rho_is=0.88)
            for tau in (0.01, 0.03, 0.3):
                c[f'tau={tau}/{kn}'] = dict(base, kappa=kq, tau=tau)
            c[f'semrh nobias/{kn}'] = dict(base, kappa=kq, share='semrh')
            c[f'semrh bias/{kn}'] = dict(base, kappa=kq, share='semrh', bias=True)
            c[f'delta nobias/{kn}'] = dict(base, kappa=kq, err='delta')
        for dmax in (25,):
            c[f'prior dmax={dmax}/drex'] = dict(learner='prior', kappa=L2, dmax=dmax)
            for rho in (0.79, 0.92, 0.97):
                c[f'rho={rho} dmax={dmax}/drex'] = dict(base, kappa=L2, rho=rho, dmax=dmax)
    elif name == 'pop':
        for kq, kn in ((L2, 'drex'), (-L2, 'bad'), (L20, 'good')):
            c[f'prior/{kn}'] = dict(learner='prior', kappa=kq)
            for tun in ('onehot', 'random', 'slot', 'coarse', 'grid'):
                for tau in (0.03, 0.1):
                    c[f'pop-{tun} tau={tau}/{kn}'] = dict(learner='pop', tuning=tun, err='td', kappa=kq, rho=0.92, tau=tau, eta=0.5)
            c[f'aligned-diag (cheat) tau=0.03/{kn}'] = dict(learner='lin', share='sem', err='td', kappa=kq, rho=0.92, tau=0.03, eta=0.5, bias=False)
            c[f'old adaptive/{kn}'] = dict(learner='old', kappa=kq, tau_mode='adaptive')
    elif name == 'gain':
        for kq, kn in ((L2, 'drex'), (-L2, 'bad'), (0.0, 'flat'), (L20, 'good')):
            c[f'prior/{kn}'] = dict(learner='prior', kappa=kq)
            for tau in (0.03, 0.1):
                c[f'gain tau={tau}/{kn}'] = dict(learner='gain', kappa=kq, rho=0.92, tau=tau, eta=0.5)
                c[f'gain+pop-grid tau={tau}/{kn}'] = dict(learner='gain', tuning='grid', kappa=kq, rho=0.92, tau=tau, eta=0.5)
            c[f'pop-grid tau=0.03/{kn}'] = dict(learner='pop', tuning='grid', err='td', kappa=kq, rho=0.92, tau=0.03, eta=0.5)
    elif name == 'window':
        for kq, kn in ((L2, 'drex'), (-L2, 'bad')):
            c[f'prior/{kn}'] = dict(learner='prior', kappa=kq)
            for lab, extra in (('no window', {}), ('window', dict(rho_is=0.88)), ('window, equal step', dict(rho_is=0.88, is_eq=True))):
                c[f'aligned-diag {lab}/{kn}'] = dict(learner='lin', share='sem', err='td', kappa=kq, rho=0.92, tau=0.03, eta=0.5, bias=False, **extra)
                c[f'gain {lab}/{kn}'] = dict(learner='gain', kappa=kq, rho=0.92, tau=0.1, eta=0.5, **extra)
                c[f'pop-grid {lab}/{kn}'] = dict(learner='pop', tuning='grid', err='td', kappa=kq, rho=0.92, tau=0.03, eta=0.5, **extra)
    elif name == 'centre':
        for kq, kn in ((L2, 'drex'), (-L2, 'bad'), (0.0, 'flat'), (L20, 'good')):
            c[f'prior/{kn}'] = dict(learner='prior', kappa=kq)
            for tau in (0.03, 0.1):
                c[f'gain tau={tau}/{kn}'] = dict(learner='gain', kappa=kq, rho=0.92, tau=tau, eta=0.5)
                c[f'gain centred tau={tau}/{kn}'] = dict(learner='adv', kappa=kq, rho=0.92, tau=tau, eta=0.5)
                c[f'gain centred+grid tau={tau}/{kn}'] = dict(learner='adv', tuning='grid', kappa=kq, rho=0.92, tau=tau, eta=0.5)
                c[f'grid centred tau={tau}/{kn}'] = dict(learner='adv', gain=False, tuning='grid', kappa=kq, rho=0.92, tau=tau, eta=0.5)
                c[f'onehot centred tau={tau}/{kn}'] = dict(learner='adv', gain=False, tuning='onehot', kappa=kq, rho=0.92, tau=tau, eta=0.5)
    elif name == 'centre2':
        for kq, kn in ((L2, 'drex'), (-L2, 'bad'), (0.0, 'flat'), (L20, 'good')):
            c[f'prior/{kn}'] = dict(learner='prior', kappa=kq)
            for tau in (0.03, 0.1):
                c[f'gain plain tau={tau}/{kn}'] = dict(learner='gain', kappa=kq, rho=0.92, tau=tau, eta=0.5)
                c[f'gain centred-g tau={tau}/{kn}'] = dict(learner='adv', norm='group_ema', kappa=kq, rho=0.92, tau=tau, eta=0.5)
                c[f'gain centred-g+grid tau={tau}/{kn}'] = dict(learner='adv', norm='group_ema', tuning='grid', kappa=kq, rho=0.92, tau=tau, eta=0.5)
                c[f'grid centred-g tau={tau}/{kn}'] = dict(learner='adv', norm='group_ema', gain=False, tuning='grid', kappa=kq, rho=0.92, tau=tau, eta=0.5)
                c[f'onehot centred-g tau={tau}/{kn}'] = dict(learner='adv', norm='group_ema', gain=False, tuning='onehot', kappa=kq, rho=0.92, tau=tau, eta=0.5)
    elif name == 'stress':
        for lab, extra in (('noise', dict(noise=0.03)), ('shift', dict(shift=(450, 4, 0), nb=6))):
            for kq, kn in ((L2, 'drex'), (L20, 'good')):
                tag = f'{lab}/{kn}'
                c[f'prior {lab}/{kn}'] = dict(learner='prior', kappa=kq, **extra)
                c[f'old adaptive {lab}/{kn}'] = dict(learner='old', kappa=kq, tau_mode='adaptive', **extra)
                c[f'onehot plain tau=0.03 {lab}/{kn}'] = dict(learner='pop', tuning='onehot', err='td', kappa=kq, rho=0.92, tau=0.03, eta=0.5, **extra)
                c[f'onehot centred tau=0.03 {lab}/{kn}'] = dict(learner='adv', gain=False, tuning='onehot', kappa=kq, rho=0.92, tau=0.03, eta=0.5, **extra)
                c[f'gain plain tau=0.03 {lab}/{kn}'] = dict(learner='gain', kappa=kq, rho=0.92, tau=0.03, eta=0.5, **extra)
                c[f'gain centred tau=0.03 {lab}/{kn}'] = dict(learner='adv', kappa=kq, rho=0.92, tau=0.03, eta=0.5, **extra)
                c[f'gain centred+grid tau=0.03 {lab}/{kn}'] = dict(learner='adv', tuning='grid', kappa=kq, rho=0.92, tau=0.03, eta=0.5, **extra)
                c[f'aligned-diag tau=0.03 {lab}/{kn}'] = dict(learner='lin', share='sem', err='td', kappa=kq, rho=0.92, tau=0.03, eta=0.5, bias=False, **extra)
    return c


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'first'
    out = Path(__file__).with_name(f'results_{name}.json')
    world = World()
    configs = sweep_configs(name)
    results = {}
    t0 = time.time()
    for key, cfg in configs.items():
        results[key] = dict(cfg=cfg, **run(world, cfg))
        tag = [w for w in key.split('/')[0].split(' ') if w in ('refr', 'norefr', 'noise', 'shift') or w.startswith('dmax=')]
        prior = results.get(f"prior{' ' + tag[0] if tag else ''}/{key.split('/')[1]}")
        base = prior['kills'] if prior else None
        print(summarize(key, results[key], base), f"[{time.time() - t0:.0f}s]", flush=True)
    json.dump(results, open(out, 'w'))


if __name__ == '__main__':
    main()
