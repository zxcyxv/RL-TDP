"""Basic form (설계_첫구상.md 2절) on wps-decision-1 (FEATURES=drex: Drex Max 8-bit, drex_features.py), with Qwen3.5 reading the score.

One turn (one model call; the turn interval is the models' latency, 결정_미정.md):
  1. wps action question: E(a) over the starter's 255 options, h = layer-16 last-position hidden [D].
  2. REWARD_SRC=reader (LOCAL ONLY, needs GGA_EXPOSE_STATE=1): the score is the harness reader's value
     (no Qwen loaded). Default: Qwen3.5 reads the score on the frame; r = symlog(score_t) - symlog(score_{t-1}) (0 when
     either is missing, and on the first reading of a game).
  3. Memory (2.3): 4 complex trace bands E_r <- z_r E_r + g_r h, then m = sum_r g_r Re(c_r (conj(E_r).h) E_r).
     MEM_NORM=1 (default, as 20261129/drago_cl/run.py --mem_norm): the memory writes and reads the
     centered unit key k = (h - mu)/|h - mu| (mu = running mean of h, rate MU_RATE, kept across games)
     instead of h. MU_CUMUL=1 (20261206): mu is the mean of all earlier turns' h for the first 1/MU_RATE turns (rate
     max(1/n, MU_RATE)); MU_CUMUL=0 (default, the earlier runs): rate MU_RATE from the first h, so mu stayed close to the
     first turn's h and every key shared one direction (mean key length 0.78, cosine between keys 0.6).
     MEM_MODE=accum (20261206): the traces are kept, and a synapse M [D, D] (real) accumulates the TDP pairings every
     turn (time-axis TDP); with P_r = z_r E_r(before this turn) (the past part of the trace) and k the key,
       M <- MEM_DECAY M + w sum_r g_r Re(c_r (g_r P_r k^T + g_r k conj(P_r)^T + g_r^2 k k^T)),  w = 1 - MEM_DECAY,
     so |M| stays at the scale of one write; read m = M k. MEM_MODE=trace (default): the trace-only read above, which
     equals that accumulation with the synapse forgetting at |z_r|^2 (rank <= 8). M is cleared at a new game.
  4. x = rms_norm([h, m]) (MEM_NORM=0), or x = [h/rms(h), m/rms(m)] (MEM_NORM=1, h and m apart); c' = h (Z_LAYER=last: c' = h_last, the readout's input), u = (W_g + dsyn) x, z = c' * silu(u), Q(a) = R[a] . z
     (R: wps readout rows [255, D]).
  5. TD (qagent.py of 11-20/21): delta = r + gamma V(s) - Q_prev(s_prev, a_prev),
     V(s) = sum_a pi(a|s) Q(s, a) with the old dsyn; dsyn += beta delta / (|e|^2 + eps) e;
     e <- gamma lam e + dQ(s, a)/d dsyn for the action taken, with the updated dsyn.
  6. Policy pi(a) ∝ E(a) exp(Q(a)/tau), E sharpened to E^(1/E_TEMP) (renormalized) when E_TEMP < 1. tau fixed at Q_TAU (default 0.01; 20261129/결정과_후보.md: tau is
     fixed, value 0.01 from the DRAGO runs). Q_TAU=adaptive: tau = tau_rel * EMA(std_a Q) + 1e-8 (11-27 code).
     ACT=sample (default, the design) or ACT=argmax.
Teacher (LOCAL ONLY, needs GGA_EXPOSE_STATE=1): for the first TEACH_S seconds of game time the action is
forced to the click cell nearest the on-screen enemy closest to the player (Asteroid Capitalist reader
details, game frame 1600x900 -> click fractions); learning (TD, traces) runs on the forced action as usual.
With no player or no on-screen enemy the policy acts. After TEACH_S the policy acts.
Oracle then release (20261206, LOCAL ONLY, needs GGA_EXPOSE_STATE=1): for the first ORACLE_S seconds of game time Q is
pulled toward the same oracle (the teacher's click) while the policy still acts and TD still runs: after the TD step,
with a* the oracle's action and pi the policy from the updated dsyn, if pi(a*) < ORACLE_P,
  dsyn += c v x^T / (|v|^2 |x|^2),  v = (R[a*] - sum_a pi(a) R[a]) * c' * silu'(u),  c = ORACLE_BETA tau (log ORACLE_P - log pi(a*)),
which raises Q(a*) - sum_a pi(a) Q(a) by c, i.e. log pi(a*) by c / tau, to first order: each turn closes ORACLE_BETA of the
gap between log pi(a*) and log ORACLE_P. After ORACLE_S only TD runs. The oracle's action and pi(a*) are logged on every
turn, after ORACLE_S too (measurement only).
Game boundary (new game: elapsed_s restarts): dsyn, traces and eligibility are cleared. W_g stays 0
in this first version (no merge across games yet).
Menus: with GGA_EXPOSE_STATE=1 (local comparison only) the start input is played on menu/terminal.
"""
from __future__ import annotations

import collections, io, math, os, re, time

import numpy as np

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from gga.protocol import Action
from valen_agent import OPTIONS, OPENERS, OPEN_TURNS  # noqa: E402
FEATURES = os.environ.get("FEATURES", "wps")       # wps (wps-decision-1) or drex (Drex Max 8-bit)
if FEATURES == "drex":
    from drex_agent import QUESTION  # noqa: E402
    from drex_features import DrexFeatures as Features  # noqa: E402
else:
    from wps_agent import QUESTION  # noqa: E402
    from wps_features import WpsFeatures as Features  # noqa: E402

NAMES = list(OPTIONS)
DEV = "cuda:0"
GAMMA, LAM, BETA, EPS = 0.99, 0.9, float(os.environ.get("Q_BETA", "0.3")), 1e-6
TAU_REL, TAU_RATE = float(os.environ.get("Q_TAU_REL", "1.0")), 0.01
TAU_FIXED = None if os.environ.get("Q_TAU", "0.01") == "adaptive" else float(os.environ.get("Q_TAU", "0.01"))
ACT = os.environ.get("ACT", "sample")
# 결정_미정.md 미정 1: seconds -> steps at the turn interval STEP_S
STEP_S = float(os.environ.get("TURN_S", "0.72"))
BANDS = [(1.5, 60.0), (5.0, 45.0), (20.0, 30.0), (80.0, 15.0)]   # (timescale s, arg c_r deg)
# Return normalization (설계_첫구상.md 7.2, DreamerV3 retnorm perc 5-95, rate 0.01, limit 1):
# returns are the discounted sums of the next RET_H real rewards within the game; S tracks the
# 5-95 percentile range of the last RET_KEEP of them; rewards enter TD as r / max(1, S).
RET_H, RET_KEEP, RET_RATE = 100, 1000, 0.01
# RETNORM=1: rewards enter TD as r / max(1, S) (11-27). RETNORM=policy: TD learns raw rewards and the
# policy divides Q by max(1, S) (pi ∝ E exp(Q / (tau max(1, S))), as DreamerV3 normalizes only in the actor).
# RETNORM=0: off.
RETNORM_MODE = os.environ.get("RETNORM", "1")
# REWARD_MODE=level (11-27): r = symlog(score_t) - symlog(score_{t-1}); a reset to 0 is a large negative reward.
# REWARD_MODE=delta: r = symlog(score_t - score_{t-1}) for a rise, 0 otherwise. A drop of the score, or a
# menu / terminal screen (GGA_EXPOSE_STATE=1), ends the run: the last transition is terminal (target 0, no
# bootstrap) and learning restarts from the next playing state.
REWARD_MODE = os.environ.get("REWARD_MODE", "level")
# PREV_ACTION=0: leave "Previous action" out of the state text given to the decision model
PREV_ACTION = os.environ.get("PREV_ACTION", "1") == "1"
# V_MODE=expected (11-27): V = sum_a pi(a) Q(a). V_MODE=soft: V = tau log sum_a E(a) exp(Q(a)/tau), the value of
# max_pi [sum pi Q - tau KL(pi || E)], the objective whose maximizer is the policy pi ∝ E exp(Q/tau) (soft Q-learning).
V_MODE = os.environ.get("V_MODE", "expected")
# Z_LAYER=mid (11-27, default): the gated carrier in Q(a) = R[a] . (h * silu(u)) is h, the middle-layer state the
# memory reads. Z_LAYER=last: the carrier is h_last, the final normed last-position state that the readout R is
# trained on, so Q(a) = R[a] . (h_last * silu(u)) re-weights the model's own logit R[a] . h_last per dimension
# (a uniform gate c gives Q = c * logit, i.e. a sharper E). Memory and gate input x stay on the middle layer.
Z_LAYER = os.environ.get("Z_LAYER", "mid")
# E_TEMP (default 1, off): the prior in the policy, the soft value and the logs is E^(1/E_TEMP), renormalized. The
# starter's competence is its argmax with "Previous action" (top-1 = previous action), not the diffuse E it samples
# from (20261206: H(E) 4.0 nats, top-1 p 0.23); E_TEMP=0.3 puts the median top-1 at 0.97 (Drex-alone frames).
E_TEMP = float(os.environ.get("E_TEMP", "1.0"))
RETNORM = RETNORM_MODE in ("1", "policy")
MEM_NORM = os.environ.get("MEM_NORM", "1") == "1"
MU_RATE = 0.001
MEM_MODE = os.environ.get("MEM_MODE", "trace")              # trace | accum
MU_CUMUL = os.environ.get("MU_CUMUL", "0") == "1"
X_CENTER = os.environ.get("X_CENTER", "0") == "1"   # head key x = [h - mu, m]: the same running mean as the memory keys
MEM_DECAY = float(os.environ.get("MEM_DECAY", "0.999"))     # accum: synapse forgetting per turn
SEED = int(os.environ.get("SAMPLE_SEED", "1"))
TEACH_S = float(os.environ.get("TEACH_S", "0"))
ORACLE_S = float(os.environ.get("ORACLE_S", "0"))       # game seconds of pulling Q toward the oracle
ORACLE_P = float(os.environ.get("ORACLE_P", "0.5"))     # target policy probability of the oracle action
ORACLE_BETA = float(os.environ.get("ORACLE_BETA", "0.3"))
GAME_W, GAME_H = 1600, 900
REWARD_SRC = os.environ.get("REWARD_SRC", "qwen")
ASK = ("Read the game's current score shown on the screen. Answer with the number only "
       "(digits only, no currency signs, commas or spaces). If no score is visible, answer none.")


def symlog(v):
    return math.copysign(math.log1p(abs(v)), v)


class Agent:
    def __init__(self):
        self.w = Features()
        qp = os.environ.get("QWEN_MODEL", "/workspace/weights/qwen3.5-4b")
        if REWARD_SRC == "reader":
            self.proc = self.qwen = None
        elif os.environ.get("QWEN_8BIT") == "1":
            self.proc = AutoProcessor.from_pretrained(qp)
            from transformers import BitsAndBytesConfig
            self.qwen = AutoModelForImageTextToText.from_pretrained(
                qp, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": DEV},
                quantization_config=BitsAndBytesConfig(load_in_8bit=True,
                                                       llm_int8_skip_modules=["visual", "lm_head"])).eval()
        else:
            self.proc = AutoProcessor.from_pretrained(qp)
            self.qwen = AutoModelForImageTextToText.from_pretrained(
                qp, dtype=torch.bfloat16, attn_implementation="sdpa").to(DEV).eval()
        self.R = self.w.readout.to(DEV)                      # [A, D]
        D = self.R.shape[1]
        self.D = D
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
        self.Wg = torch.zeros(D, 2 * D, device=DEV)
        self.tau_s = 0.0
        self.mu = None                                                  # MEM_NORM running mean of h
        self.n_mu = 0
        self.gen = torch.Generator(device=DEV).manual_seed(SEED)
        self.last_elapsed = float("inf")
        self.new_game()

    def new_game(self):
        D = self.D
        self.dsyn = torch.zeros(D, 2 * D, device=DEV)
        self.e = torch.zeros(D, 2 * D, device=DEV)
        self.E = torch.zeros(len(BANDS), D, dtype=torch.complex64, device=DEV)
        self.M = torch.zeros(D, D, device=DEV) if MEM_MODE == "accum" else None
        self.q_prev = None
        self.score_prev = None
        self.turn = 0
        self.last_action = "none"
        self.rewards = collections.deque(maxlen=RET_H)
        self.returns = collections.deque(maxlen=RET_KEEP)
        self.ret_s = 0.0

    # -- pieces ---------------------------------------------------------------
    def read_score(self, frame, info):
        brief = f"Brief: {info['description']}\nControls: {info['controls']}\n\n"
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": brief + ASK}]}]
        prompt = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                               enable_thinking=False)
        inputs = self.proc(text=[prompt], images=[frame], return_tensors="pt").to(DEV)
        with torch.inference_mode():
            out = self.qwen.generate(**inputs, max_new_tokens=12, do_sample=False)
        text = self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        t = text.strip().lower()
        if t.startswith("none"):
            return None
        digits = re.sub(r"[^0-9]", "", t.split("\n")[0])
        return int(digits) if digits else None

    def memory(self, h):
        if MEM_NORM:
            if self.mu is None:
                self.mu = h.clone()
            k = h - self.mu
            self.hc = k
            self.n_mu += 1
            rate = max(1.0 / self.n_mu, MU_RATE) if MU_CUMUL else MU_RATE
            self.mu = (1 - rate) * self.mu + rate * h
            h = k / (k.norm() + 1e-8)
        hc = h.to(torch.complex64)
        P = self.z * self.E                                             # past part of the trace
        self.E = P + self.g[:, None].to(torch.complex64) * hc[None]
        if MEM_MODE == "accum":
            k = h.float()
            g2 = (self.g ** 2)[:, None]
            a = (g2 * (self.c[:, None] * P).real).sum(0)                # row factor of P k^T
            b = (g2 * (self.c[:, None] * P.conj()).real).sum(0)         # column factor of k conj(P)^T
            s = float((self.g ** 3 * self.c.real).sum())                 # same-step weight
            w = 1.0 - MEM_DECAY if MEM_DECAY < 1 else 1.0
            self.M.mul_(MEM_DECAY)
            self.M.addr_(a, k, alpha=w).addr_(k, b, alpha=w).addr_(k, k, alpha=s * w)
            return self.M @ k
        proj = (self.E.conj() * hc[None]).sum(-1)                       # conj(E_r) . h  [R]
        m = (self.g[:, None] * (self.c[:, None] * proj[:, None] * self.E).real).sum(0)
        return m

    def qvalues(self, h, x, dsyn):
        u = (self.Wg + dsyn) @ x                                        # [D]
        zf = h * torch.nn.functional.silu(u)
        return self.R @ zf, u                                           # [A], [D]

    def policy(self, logE, Q):
        spread = float(Q.std())
        if TAU_FIXED is not None:
            tau = TAU_FIXED
        else:
            tau = TAU_REL * ((1 - TAU_RATE) * self.tau_s + TAU_RATE * spread) + 1e-8
        scale = max(1.0, self.ret_s) if RETNORM_MODE == "policy" else 1.0
        return torch.softmax(logE + Q / (tau * scale), -1), tau, spread

    def teacher(self, info):
        det = info.get('local_details') or {}
        p = det.get('player')
        ents = [(x, y) for x, y, *_ in (det.get('enemies') or []) if 0 <= x <= GAME_W and 0 <= y <= GAME_H]
        if not p or not ents or not (0 <= p[0] <= GAME_W and 0 <= p[1] <= GAME_H):   # off-screen = dead
            return None
        ex, ey = min(ents, key=lambda e: (e[0] - p[0]) ** 2 + (e[1] - p[1]) ** 2)
        fx, fy = ex / GAME_W, ey / GAME_H
        best = min((n for n in NAMES if n.startswith('click')),
                   key=lambda n: (OPTIONS[n][0] - fx) ** 2 + (OPTIONS[n][1] - fy) ** 2)
        return NAMES.index(best)

    def teach(self, hz, x, u, pi, a_star, tau):
        """One oracle step: raise log pi(a*) toward log ORACLE_P by ORACLE_BETA of the gap (first order)."""
        sig = torch.sigmoid(u)
        dsilu = sig * (1 + u * (1 - sig))
        v = ((self.R[a_star] - pi.to(self.R.dtype) @ self.R).float() * hz.float() * dsilu.float())
        x = x.float()
        c = ORACLE_BETA * tau * (math.log(ORACLE_P) - math.log(max(float(pi[a_star]), 1e-12)))
        self.dsyn += (c / (float(v @ v) * float(x @ x) + EPS)) * torch.outer(v, x)

    def terminal(self):
        """End of a run (REWARD_MODE=delta): TD target 0 for the last transition, then clear the traces."""
        if self.q_prev is not None:
            delta = -self.q_prev
            gn = float((self.e ** 2).sum()) + EPS
            self.dsyn += (BETA * delta / gn) * self.e
            self.last_terminal_delta = delta
        self.e.zero_()
        self.q_prev = None
        self.score_prev = None

    # -- one turn ---------------------------------------------------------------
    def step(self, obs, tools):
        if obs.elapsed_s < self.last_elapsed or (obs.elapsed_s == self.last_elapsed and not obs.last_action):
            self.new_game()
        self.last_elapsed = obs.elapsed_s
        self.turn += 1
        opener = OPENERS.get(obs.info.get('game_id'))
        if opener is not None and (self.turn <= OPEN_TURNS or obs.info.get('local_state') in ('menu', 'terminal')):
            # level: the transition from the last state before the menu continues to the first one after
            # it, with the score change between them (a reset to 0 is a negative reward). delta: terminal.
            if REWARD_MODE == "delta" and self.turn > OPEN_TURNS:
                self.terminal()
            return Action(opener.tool, dict(opener.params), {'choice': 'start step'})
        t0 = time.time()
        frame = Image.open(io.BytesIO(obs.image)).convert('RGB')
        frame.thumbnail((768, 768))
        state = f"Brief: {obs.info['description']}\nControls: {obs.info['controls']}"
        if PREV_ACTION:
            state += f"\nPrevious action: {self.last_action}"
        probs, h, h_last = self.w(state, QUESTION, [frame])
        t1 = time.time()
        score = obs.info.get('local_value') if REWARD_SRC == "reader" else self.read_score(frame, obs.info)
        t2 = time.time()
        ended = False
        if REWARD_MODE == "delta":
            if score is not None and self.score_prev is not None and score < self.score_prev:
                self.terminal()                 # score dropped: the run ended between the two readings
                ended = True
            r = 0.0 if score is None or self.score_prev is None else symlog(max(0, score - self.score_prev))
        else:
            r = 0.0 if score is None or self.score_prev is None else symlog(score) - symlog(self.score_prev)
        if score is not None:
            self.score_prev = score
        r_raw = r
        if RETNORM:
            self.rewards.append(r)
            if len(self.rewards) == RET_H:
                g = 0.0
                for x in reversed(self.rewards):
                    g = x + GAMMA * g
                self.returns.append(g)
                lo, hi = np.percentile(np.asarray(self.returns), [5, 95])
                self.ret_s = (1 - RET_RATE) * self.ret_s + RET_RATE * float(hi - lo)
            if RETNORM_MODE == "1":
                r = r / max(1.0, self.ret_s)
        logE = torch.log(torch.tensor([max(probs[n], 1e-12) for n in NAMES], device=DEV))
        logE_raw = logE
        if E_TEMP != 1.0:
            logE = torch.log_softmax(logE / E_TEMP, -1)                 # the sharpened prior
        h = h.to(DEV)
        hz = h_last.to(DEV) if Z_LAYER == "last" else h                # the gated carrier in Q
        m = self.memory(h)
        if MEM_NORM:
            hx = self.hc if X_CENTER else h
            x = torch.cat([hx / torch.sqrt((hx ** 2).mean() + 1e-8), m / torch.sqrt((m ** 2).mean() + 1e-8)])
        else:
            x = torch.cat([h, m])
            x = x / torch.sqrt((x ** 2).mean() + 1e-8)

        # TD with the old fast synapse
        Q_old, _ = self.qvalues(hz, x, self.dsyn)
        pi_old, tau, spread = self.policy(logE, Q_old)
        self.tau_s = (1 - TAU_RATE) * self.tau_s + TAU_RATE * spread
        if V_MODE == "soft":
            t_eff = tau * (max(1.0, self.ret_s) if RETNORM_MODE == "policy" else 1.0)
            V = float(Q_old.max()) if t_eff < 1e-6 else float(t_eff * torch.logsumexp(logE + Q_old / t_eff, -1))
        else:
            V = float((pi_old * Q_old).sum())
        delta = 0.0
        if self.q_prev is not None:
            delta = r + GAMMA * V - self.q_prev
            gn = float((self.e ** 2).sum()) + EPS
            self.dsyn += (BETA * delta / gn) * self.e

        # act with the updated fast synapse
        Q, u = self.qvalues(hz, x, self.dsyn)
        pi, tau, _ = self.policy(logE, Q)
        oracle = self.teacher(obs.info)                                # None without the reader's details
        pi_oracle = None if oracle is None else float(pi[oracle])
        taught = False
        if oracle is not None and obs.elapsed_s < ORACLE_S and pi_oracle < ORACLE_P:
            self.teach(hz, x, u, pi, oracle, tau)
            taught = True
            Q, u = self.qvalues(hz, x, self.dsyn)
            pi, tau, _ = self.policy(logE, Q)
        a = int(torch.multinomial(pi, 1, generator=self.gen)) if ACT == "sample" else int(pi.argmax())
        forced = False
        if obs.elapsed_s < TEACH_S:
            t = self.teacher(obs.info)
            if t is not None:
                a, forced = t, True
        sig = torch.sigmoid(u)
        dsilu = sig * (1 + u * (1 - sig))
        coef = self.R[a] * hz * dsilu                                   # [D]
        self.e = GAMMA * LAM * self.e + coef[:, None] * x[None, :]
        self.q_prev = float(Q[a])
        self.last_action = NAMES[a]
        target = OPTIONS[self.last_action]
        meta = {'choice': self.last_action, 'z_layer': Z_LAYER, 'forced': forced, 'ended': ended, 'pE': round(float(logE[a].exp()), 4), 'pE_raw': round(float(logE_raw[a].exp()), 4), 'e_temp': E_TEMP, 'pi': round(float(pi[a]), 4),
                'E_top': NAMES[int(logE.argmax())], 'r': round(r, 4), 'r_raw': round(r_raw, 4), 'ret_s': round(self.ret_s, 4), 'score_read': score,
                'delta': round(delta, 5), 'Q': round(float(Q[a]), 5), 'Q_std': round(float(Q.std()), 6),
                'tau': round(tau, 6), 'dsyn_norm': round(float(self.dsyn.norm()), 6),
                'oracle': None if oracle is None else NAMES[oracle], 'pi_oracle': None if pi_oracle is None else round(pi_oracle, 4),
                'pE_oracle': None if oracle is None else round(float(logE[oracle].exp()), 4), 'taught': taught,
                't_action': round(t1 - t0, 3), 't_reward': round(t2 - t1, 3), 'thought_s': round(time.time() - t0, 3)}
        if target is None:
            return Action('wait', {'duration_ms': 1, 'release_inputs': True}, meta)
        if isinstance(target[0], str):
            return Action('sequence', {'steps': [{'keys': [], 'duration_ms': 50}, {'keys': target, 'duration_ms': 0}]}, meta)
        x_, y_ = target
        return Action('click', {'x': round(x_ * (obs.info['width'] - 1)), 'y': round(y_ * (obs.info['height'] - 1))}, meta)
