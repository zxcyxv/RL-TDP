"""The 2026-12-12 head: Drex Max fixed, one shared linear head on the option representations g(s, a).

Symbols (RL-TDP/20261212/인수인계.md, section 0):
  E(a|s)    Drex Max's distribution over the 255 options (temperature 1, the model's own)
  g(s, a)   [5120]: option a's text tokens in the prompt, mean of the hidden states after layer 32 of 64
            (drex_features.DrexFeatures.with_g; the code token and the ': ' are left out). Recomputed every decision.
  w         [5120], one vector shared by every option. 0 at the start of a game, kept across lives, back to 0
            when a new game starts (elapsed_s restarts).
  Q(s, a)   = w . g(s, a)
  policy    pi(a|s) ∝ E(a|s) exp(Q(s, a) / tau), the option drawn from pi with random.Random(SAMPLE_SEED) (default 1).
            With w = 0 the weights are E itself, so the draws are those of drex_g_rec_agent.py / drex_agent_sample.py.
  TD error  delta = r + gamma V(s') - Q(s, a),  V(s') = tau log sum_a E(a|s') exp(Q(s', a) / tau)
  trace     e <- gamma lambda e + g(s, a_taken)
  update    w <- w + beta delta e / |e|^2   (no gradient into Drex)
Reward (user, 2026-12-12): r = symlog(score_t - score_{t-1}) when the score rises, else 0; the score is the
harness reader's value (obs.info['local_value'], needs GGA_EXPOSE_STATE=1, local comparison only).
End of a life: the score drops, or a menu / terminal screen comes (the start input is then played, as
drex_agent_sample.py): the last transition's target is 0 (delta = -Q(s, a)), then the trace is cleared.
State text has "Previous action" (as the baseline).

Values: HEAD_GAMMA 0.99, HEAD_LAMBDA 0.8, HEAD_BETA 0.5, HEAD_TAU 1.

HEAD_MODE=raw (default, the 12-12 decision 3): as above.
HEAD_MODE=center_bias (user, 2026-12-12 afternoon): x(s, a) = g(s, a) - mu and one scalar bias b,
  Q(s, a) = b + w . x(s, a)
  mu       the mean of g over every option of every decision of this game so far, updated with the decision's
           255 options before its x is taken: mu <- mu + rho (mean_a g(s, a) - mu), rho = max(1/n, 0.001), n the
           number of decisions (as MU_CUMUL=1 of 12-06). Back to 0 (n = 0) when a new game starts.
  traces   e_x <- gamma lambda e_x + x(s, a_taken),  e_b <- gamma lambda e_b + 1
  updates  each its own normalized delta rule with the same delta:
           w <- w + beta delta e_x / |e_x|^2,  b <- b + beta delta e_b / e_b^2
  b is the same for every option, so it does not change pi; it carries the level of the value that the
  constant part of g carried in raw mode, without taking a share of w's update.
HEAD_MODE=center_bias_unit (user, 2026-12-12 evening): as center_bias with x(s, a) = (g(s, a) - mu) / |g(s, a) - mu|.
  In center_bias, |g - mu| was 47.7 for wait, 23.5 for keys and 11.1 for clicks (071700), so the normalized delta
  rule gave wait and keys most of the trace's credit (20261212/기록_실행.md section 7). With unit x every taken
  action enters the trace with the same size.
HEAD_MODE=center_std_unit (user, 2026-12-12 evening): as center_bias_unit, with each dimension divided by its
  running standard deviation before the unit normalization: x = z / |z|, z = (g - mu) / sigma.
  sigma^2 is the running mean (same rate rho as mu, over the decision's 255 options, after mu's update) of
  (g - mu)^2 per dimension; sigma is floored at 1e-3 times the root mean of sigma^2 over dimensions.
  Why: on 071700 the enemy-cell probe on (g - mu)/|g - mu| was 0.81 top-1 without and 0.95 with per-dimension
  standardization (20261212/기록_실행.md section 9): the information sits in low-variance directions.
  (Later found: that probe drop was the probe's own optimizer on small inputs; scaled, both give 0.96.)

HEAD_UPDATE=ntd (default): the normalized delta rule above (w and b each with beta).
HEAD_UPDATE=rls (user, 2026-12-12 evening): RLS-TD(lambda) (Xu, He and Hu 2002) on phi = [x, 1], one vector
  theta = [w, b] (needs HEAD_MODE other than raw). P is the inverse of the forgetting-weighted TD matrix,
  so the gain is per direction: directions seen often get small gains (averaging), new ones large gains.
    trace   z <- gamma lambda z + phi(s, a_taken)
    d       = phi(s, a) - gamma phi',  phi' = sum_a' pi(a'|s') phi(s', a')  (the gradient of the soft V(s'))
            at a life end phi' = 0 and the target is 0
    gain    K = P z / (MU + d^T P z)
    update  theta <- theta + K delta,   P <- (P - K (d^T P)) / MU
  RLS_MU (default 0.999): forgetting, memory about 1 / (1 - MU) decisions. RLS_P0 (default 0.5): P = P0 I at
  the start of a game (|phi|^2 = 2, so the first update corrects about half of delta, as beta 0.5).
HEAD_MODE=img_window (user, 2026-12-13; restored 2026-12-14 from the 12-13 session's description, the code was lost):
  the key of a click comes from the screen tokens instead of g. Same forward pass, E as above.
  h          [360, 5120] the screen tokens after layer 32 (DrexFeatures.with_img): the 768 x 480 frame, 16 px patches
             48 x 30 merged 2 x 2 into 24 x 15 tokens, row by row from the top left.
  v_j        for each screen token j: u_j = h_j / |h_j|; subtract the mean of u over this screen's 360 tokens; update
             mu_pos[j] <- mu_pos[j] + max(1/n, 0.001) (that - mu_pos[j]) (this screen first, n = decisions so far in this
             game; kept across lives, 0 at a new game); subtract mu_pos[j]; v_j = that / |that|.
             At the first decision of a game the result is 0, so every click's key is 0.
  p(c)       for each of the 195 clicks c (page fractions x, y): the token holding the click is row int(15 y), col
             int(24 x); p(c) is the mean of v over the 5 x 5 token window around it (IMG_R = 2), tokens off the page
             left out (a corner click averages 3 x 3). x(c) = p(c) / |p(c)|.
  x(s, a)    [5120 + 60]: a click is [x(c); 0 x 60]; wait and the 59 key options are [0 x 5120; one-hot 60]. Clicks and
             keys use different coordinates, so their inner product is always 0. g is not used (not computed).
  Q, pi      Q(s, a) = b + w . x(s, a), w [5180] and b 0 at the start of a game, kept across lives; pi ∝ E exp(Q / tau).
  update     as center_bias: traces e <- gamma lambda e + x(s, a_taken), e_b <- gamma lambda e_b + 1;
             w <- w + beta delta e / |e|^2, b <- b + beta delta / e_b. Only HEAD_UPDATE=ntd.
G_DIR (optional): if set, g of every decision is saved as in drex_g_rec_agent.py (not in img_window mode).
"""
from __future__ import annotations

import io
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gga.protocol import Action
from drex_agent import QUESTION, OPTIONS, OPENERS, OPEN_TURNS
from drex_features import DrexFeatures

NAMES = list(OPTIONS)
GAMMA = float(os.environ.get("HEAD_GAMMA", "0.99"))
LAMBDA = float(os.environ.get("HEAD_LAMBDA", "0.8"))
BETA = float(os.environ.get("HEAD_BETA", "0.5"))
TAU = float(os.environ.get("HEAD_TAU", "1.0"))
MODE = os.environ.get("HEAD_MODE", "raw")
assert MODE in ("raw", "center_bias", "center_bias_unit", "center_std_unit", "img_window"), MODE
UPDATE = os.environ.get("HEAD_UPDATE", "ntd")
assert UPDATE in ("ntd", "rls"), UPDATE
assert not (UPDATE == "rls" and MODE == "raw"), "rls needs a centered mode"
assert not (UPDATE == "rls" and MODE == "img_window"), "img_window uses the normalized delta rule only"
RLS_MU = float(os.environ.get("RLS_MU", "0.999"))
RLS_P0 = float(os.environ.get("RLS_P0", "0.5"))
EPS = 1e-12
IMG_R = int(os.environ.get("IMG_R", "2"))                 # img_window: window radius in screen tokens (5 x 5)
CLICK = [i for i, nm in enumerate(NAMES) if OPTIONS[nm] is not None and not isinstance(OPTIONS[nm][0], str)]
OTHER = [i for i in range(len(NAMES)) if i not in set(CLICK)]   # wait and the key options (one-hot in img_window)


def symlog(x: float) -> float:
    return math.copysign(math.log1p(abs(x)), x)


class Agent:
    def __init__(self):
        self.f = DrexFeatures()
        self.dev = self.f.readout.device
        self.hidden = self.f.readout.shape[1]
        self.dim = self.hidden + (len(OTHER) if MODE == "img_window" else 0)
        self.A = None                                   # img_window: [195, rows * cols] window means, built once
        self.rng = random.Random(int(os.environ.get("SAMPLE_SEED", "1")))
        gd = os.environ.get("G_DIR")
        self.gdir = Path(gd) if gd else None
        if self.gdir:
            self.gdir.mkdir(parents=True, exist_ok=True)
        self.k = 0
        self.last_elapsed = float('inf')
        self.new_game()

    def new_game(self):
        self.w = torch.zeros(self.dim, device=self.dev)
        self.e = torch.zeros(self.dim, device=self.dev)
        self.b = 0.0
        self.eb = 0.0
        if UPDATE == "rls":
            self.theta = torch.zeros(self.dim + 1, device=self.dev)
            self.P = RLS_P0 * torch.eye(self.dim + 1, device=self.dev)
            self.z = torch.zeros(self.dim + 1, device=self.dev)
            self.phi_prev = None
        self.mu = torch.zeros(self.dim, device=self.dev)
        self.var = torch.zeros(self.dim, device=self.dev)
        self.mu_pos = None                              # img_window: [rows * cols, hidden] running mean per token
        self.n = 0
        self.q_prev = None
        self.score_prev = None
        self.turn = 0
        self.last_action = 'none'
        self.lives = 0

    def _window_matrix(self, rows: int, cols: int) -> torch.Tensor:
        """A [195, rows * cols]: row c averages the 5 x 5 token window around the token holding click c."""
        A = torch.zeros(len(CLICK), rows * cols, device=self.dev)
        for k, i in enumerate(CLICK):
            cx, cy = OPTIONS[NAMES[i]]
            r0, c0 = min(int(rows * cy), rows - 1), min(int(cols * cx), cols - 1)
            js = [r * cols + c for r in range(max(0, r0 - IMG_R), min(rows, r0 + IMG_R + 1))
                  for c in range(max(0, c0 - IMG_R), min(cols, c0 + IMG_R + 1))]
            A[k, js] = 1.0 / len(js)
        return A

    def _img_features(self, h: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        """x(s, a) [255, hidden + 60] from the screen tokens h [rows * cols, hidden] (HEAD_MODE=img_window)."""
        if self.A is None or self.A.shape[1] != rows * cols:
            self.A = self._window_matrix(rows, cols)
        u = h / h.norm(dim=1, keepdim=True).clamp_min(1e-6)
        u = u - u.mean(0, keepdim=True)                 # the part every token of this screen shares
        self.n += 1
        if self.mu_pos is None:
            self.mu_pos = torch.zeros_like(u)
        self.mu_pos += max(1.0 / self.n, 0.001) * (u - self.mu_pos)
        v = u - self.mu_pos                             # the part each position carries in this game
        v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-6)
        pc = self.A @ v
        xc = pc / pc.norm(dim=1, keepdim=True).clamp_min(1e-6)
        x = torch.zeros(len(NAMES), self.dim, device=self.dev)
        x[CLICK, :self.hidden] = xc
        x[OTHER, self.hidden + torch.arange(len(OTHER), device=self.dev)] = 1.0
        return x

    def _update(self, delta: float):
        en = float(self.e @ self.e)
        if en > EPS:
            self.w += (BETA * delta / en) * self.e
        if MODE != "raw" and self.eb * self.eb > EPS:
            self.b += BETA * delta / self.eb

    def _rls(self, delta: float, phi_next):
        """One RLS-TD(lambda) step for the transition ending now; phi_next None at a life end."""
        d = self.phi_prev if phi_next is None else self.phi_prev - GAMMA * phi_next
        Pz = self.P @ self.z
        den = RLS_MU + float(d @ Pz)
        if abs(den) < 1e-6:
            return
        K = Pz / den
        self.theta += K * delta
        self.P = (self.P - torch.outer(K, d @ self.P)) / RLS_MU

    def end_life(self):
        """Target 0 for the last transition, then clear the trace."""
        delta = None
        if self.q_prev is not None:
            delta = -self.q_prev
            if UPDATE == "rls":
                self._rls(delta, None)
            else:
                self._update(delta)
            self.lives += 1
        self.e.zero_()
        self.eb = 0.0
        if UPDATE == "rls":
            self.z.zero_()
        self.q_prev = None
        self.score_prev = None
        return delta

    def step(self, obs, tools):
        if obs.elapsed_s < self.last_elapsed or (obs.elapsed_s == self.last_elapsed and not obs.last_action):
            self.new_game()
        self.last_elapsed = obs.elapsed_s
        self.turn += 1
        opener = OPENERS.get(obs.info.get('game_id'))
        if opener is not None and (self.turn <= OPEN_TURNS or obs.info.get('local_state') in ('menu', 'terminal')):
            d = self.end_life() if self.turn > OPEN_TURNS else None
            self.last_action = 'none' if self.turn <= OPEN_TURNS else self.last_action
            meta = {'choice': 'start step', 'forced': True}
            if d is not None:
                meta['delta_end'] = round(d, 4)
            return Action(opener.tool, dict(opener.params), meta)
        start = time.time()
        frame = Image.open(io.BytesIO(obs.image)).convert('RGB')
        frame.thumbnail((768, 768))
        state = (f"Brief: {obs.info['description']}\nControls: {obs.info['controls']}\n"
                 f"Previous action: {self.last_action}")
        if MODE == "img_window":
            p, h_img, (rows, cols) = self.f.with_img(state, QUESTION, [frame])
        else:
            p, g, _, _, _ = self.f.with_g(state, QUESTION, [frame])
            if self.gdir:
                np.save(self.gdir / f"g_{self.k:05d}.npy", g.half().cpu().numpy())

        # reward and the TD update of the transition that ends here
        score = obs.info.get('local_value')
        info = {}
        if score is not None and self.score_prev is not None and score < self.score_prev:
            d = self.end_life()                            # the life ended between the two readings
            if d is not None:
                info['delta_end'] = round(d, 4)
        r = 0.0 if score is None or self.score_prev is None else symlog(max(0.0, score - self.score_prev))
        if score is not None:
            self.score_prev = score
        if MODE == "img_window":
            x = self._img_features(h_img, rows, cols)
            bias = lambda: self.b
        elif MODE != "raw":
            self.n += 1
            self.mu += max(1.0 / self.n, 0.001) * (g.mean(0) - self.mu)
            rho = max(1.0 / self.n, 0.001)
            x = g - self.mu
            if MODE == "center_std_unit":
                self.var += rho * (x.pow(2).mean(0) - self.var)
                sd = self.var.sqrt()
                x = x / sd.clamp_min(1e-3 * float(self.var.mean().sqrt()) + 1e-12)
            if MODE in ("center_bias_unit", "center_std_unit"):
                x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-6)
            bias = lambda: self.b
        else:
            x = g
            bias = lambda: 0.0
        logE = torch.tensor(p, device=self.dev).clamp_min(1e-30).log()
        if UPDATE == "rls":
            phi = torch.cat([x, torch.ones(x.shape[0], 1, device=self.dev)], 1)
            qfun = lambda: phi @ self.theta
        else:
            qfun = lambda: bias() + x @ self.w
        if self.q_prev is not None:
            q_now = qfun()
            v = TAU * float(torch.logsumexp(logE + q_now / TAU, 0))
            delta = r + GAMMA * v - self.q_prev
            if UPDATE == "rls":
                pi_now = torch.softmax(logE + q_now / TAU, 0)
                self._rls(delta, pi_now @ phi)
            else:
                self._update(delta)
            info.update(r=round(r, 4), V=round(v, 4), delta=round(delta, 4))

        # act: pi ∝ E exp(Q / tau) with the updated w
        Q = qfun()
        qs = (Q / TAU).tolist()
        top = max(qs)
        wts = [pi * math.exp(q - top) for pi, q in zip(p, qs)]
        k = self.rng.choices(range(len(p)), weights=wts)[0]
        z = sum(wts)
        self.e = GAMMA * LAMBDA * self.e + x[k]
        self.eb = GAMMA * LAMBDA * self.eb + 1.0
        if UPDATE == "rls":
            self.z = GAMMA * LAMBDA * self.z + phi[k]
            self.phi_prev = phi[k].clone()
        self.q_prev = float(Q[k])
        self.last_action, target = NAMES[k], OPTIONS[NAMES[k]]
        order_pi = sorted(range(len(p)), key=wts.__getitem__, reverse=True)
        meta = {'choice': self.last_action, 'pE': round(p[k], 4), 'pi': round(wts[k] / z, 4),
                'Q': round(self.q_prev, 4), 'Q_range': [round(min(qs) * TAU, 4), round(max(qs) * TAU, 4)],
                'w_norm': round(float((self.theta[:-1] if UPDATE == 'rls' else self.w).norm()), 6),
                'b': round(float(self.theta[-1]) if UPDATE == 'rls' else self.b, 4), 'mode': MODE, 'update': UPDATE, 'life': self.lives, 'g_idx': self.k,
                'E_top': NAMES[max(range(len(p)), key=p.__getitem__)],
                'pi_top': [[NAMES[i], round(wts[i] / z, 4)] for i in order_pi[:5]],
                'thought_s': round(time.time() - start, 3), **info}
        self.k += 1
        if target is None:
            return Action('wait', {'duration_ms': 1, 'release_inputs': True}, meta)
        if isinstance(target[0], str):
            return Action('sequence', {'steps': [{'keys': [], 'duration_ms': 50}, {'keys': target, 'duration_ms': 0}]}, meta)
        x, y = target
        return Action('click', {'x': round(x * (obs.info['width'] - 1)), 'y': round(y * (obs.info['height'] - 1))}, meta)
