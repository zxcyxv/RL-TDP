"""Basic form (설계_첫구상.md 2절) on wps-decision-1 (FEATURES=drex: Drex Max 8-bit, drex_features.py), with Qwen3.5 reading the score.

One turn (one model call; the turn interval is the models' latency, 결정_미정.md):
  1. wps action question: E(a) over the starter's 255 options, h = layer-16 last-position hidden [D].
  2. REWARD_SRC=reader (LOCAL ONLY, needs GGA_EXPOSE_STATE=1): the score is the harness reader's value
     (no Qwen loaded). Default: Qwen3.5 reads the score on the frame; r = symlog(score_t) - symlog(score_{t-1}) (0 when
     either is missing, and on the first reading of a game).
  3. Memory (2.3): 4 complex trace bands E_r <- z_r E_r + g_r h, then m = sum_r g_r Re(c_r (conj(E_r).h) E_r).
     MEM_NORM=1 (default, as 20261129/drago_cl/run.py --mem_norm): the memory writes and reads the
     centered unit key k = (h - mu)/|h - mu| (mu = running mean of h, rate MU_RATE, kept across games)
     instead of h.
  4. x = rms_norm([h, m]) (MEM_NORM=0), or x = [h/rms(h), m/rms(m)] (MEM_NORM=1, h and m apart); c' = h, u = (W_g + dsyn) x, z = c' * silu(u), Q(a) = R[a] . z
     (R: wps readout rows [255, D]).
  5. TD (qagent.py of 11-20/21): delta = r + gamma V(s) - Q_prev(s_prev, a_prev),
     V(s) = sum_a pi(a|s) Q(s, a) with the old dsyn; dsyn += beta delta / (|e|^2 + eps) e;
     e <- gamma lam e + dQ(s, a)/d dsyn for the action taken, with the updated dsyn.
  6. Policy pi(a) ∝ E(a) exp(Q(a)/tau). tau fixed at Q_TAU (default 0.01; 20261129/결정과_후보.md: tau is
     fixed, value 0.01 from the DRAGO runs). Q_TAU=adaptive: tau = tau_rel * EMA(std_a Q) + 1e-8 (11-27 code).
     ACT=sample (default, the design) or ACT=argmax.
Teacher (LOCAL ONLY, needs GGA_EXPOSE_STATE=1): for the first TEACH_S seconds of game time the action is
forced to the click cell nearest the on-screen enemy closest to the player (Asteroid Capitalist reader
details, game frame 1600x900 -> click fractions); learning (TD, traces) runs on the forced action as usual.
With no player or no on-screen enemy the policy acts. After TEACH_S the policy acts.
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
RETNORM = RETNORM_MODE in ("1", "policy")
MEM_NORM = os.environ.get("MEM_NORM", "1") == "1"
MU_RATE = 0.001
TEACH_S = float(os.environ.get("TEACH_S", "0"))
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
        self.last_elapsed = float("inf")
        self.new_game()

    def new_game(self):
        D = self.D
        self.dsyn = torch.zeros(D, 2 * D, device=DEV)
        self.e = torch.zeros(D, 2 * D, device=DEV)
        self.E = torch.zeros(len(BANDS), D, dtype=torch.complex64, device=DEV)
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
            self.mu = (1 - MU_RATE) * self.mu + MU_RATE * h
            h = k / (k.norm() + 1e-8)
        hc = h.to(torch.complex64)
        self.E = self.z * self.E + self.g[:, None].to(torch.complex64) * hc[None]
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
        probs, h, _ = self.w(state, QUESTION, [frame])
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
        h = h.to(DEV)
        m = self.memory(h)
        if MEM_NORM:
            x = torch.cat([h / torch.sqrt((h ** 2).mean() + 1e-8), m / torch.sqrt((m ** 2).mean() + 1e-8)])
        else:
            x = torch.cat([h, m])
            x = x / torch.sqrt((x ** 2).mean() + 1e-8)

        # TD with the old fast synapse
        Q_old, _ = self.qvalues(h, x, self.dsyn)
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
        Q, u = self.qvalues(h, x, self.dsyn)
        pi, tau, _ = self.policy(logE, Q)
        a = int(torch.multinomial(pi, 1)) if ACT == "sample" else int(pi.argmax())
        forced = False
        if obs.elapsed_s < TEACH_S:
            t = self.teacher(obs.info)
            if t is not None:
                a, forced = t, True
        sig = torch.sigmoid(u)
        dsilu = sig * (1 + u * (1 - sig))
        coef = self.R[a] * h * dsilu                                    # [D]
        self.e = GAMMA * LAM * self.e + coef[:, None] * x[None, :]
        self.q_prev = float(Q[a])
        self.last_action = NAMES[a]
        target = OPTIONS[self.last_action]
        meta = {'choice': self.last_action, 'forced': forced, 'ended': ended, 'pE': round(float(logE[a].exp()), 4), 'pi': round(float(pi[a]), 4),
                'E_top': NAMES[int(logE.argmax())], 'r': round(r, 4), 'r_raw': round(r_raw, 4), 'ret_s': round(self.ret_s, 4), 'score_read': score,
                'delta': round(delta, 5), 'Q': round(float(Q[a]), 5), 'Q_std': round(float(Q.std()), 6),
                'tau': round(tau, 6), 'dsyn_norm': round(float(self.dsyn.norm()), 6),
                't_action': round(t1 - t0, 3), 't_reward': round(t2 - t1, 3), 'thought_s': round(time.time() - t0, 3)}
        if target is None:
            return Action('wait', {'duration_ms': 1, 'release_inputs': True}, meta)
        if isinstance(target[0], str):
            return Action('sequence', {'steps': [{'keys': [], 'duration_ms': 50}, {'keys': target, 'duration_ms': 0}]}, meta)
        x_, y_ = target
        return Action('click', {'x': round(x_ * (obs.info['width'] - 1)), 'y': round(y_ * (obs.info['height'] - 1))}, meta)
