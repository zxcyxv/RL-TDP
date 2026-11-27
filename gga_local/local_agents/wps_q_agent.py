"""Basic form (설계_첫구상.md 2절) on wps-decision-1, with Qwen3.5 reading the score.

One turn (one model call; the turn interval is the models' latency, 결정_미정.md):
  1. wps action question: E(a) over the starter's 255 options, h = layer-16 last-position hidden [D].
  2. Qwen3.5 reads the score on the frame; r = symlog(score_t) - symlog(score_{t-1}) (0 when
     either is missing, and on the first reading of a game).
  3. Memory (2.3): 4 complex trace bands E_r <- z_r E_r + g_r h, then m = sum_r g_r Re(c_r (conj(E_r).h) E_r).
  4. x = rms_norm([h, m]) (xnorm), c' = h, u = (W_g + dsyn) x, z = c' * silu(u), Q(a) = R[a] . z
     (R: wps readout rows [255, D]).
  5. TD (qagent.py of 11-20/21): delta = r + gamma V(s) - Q_prev(s_prev, a_prev),
     V(s) = sum_a pi(a|s) Q(s, a) with the old dsyn; dsyn += beta delta / (|e|^2 + eps) e;
     e <- gamma lam e + dQ(s, a)/d dsyn for the action taken, with the updated dsyn.
  6. Policy pi(a) ∝ E(a) exp(Q(a)/tau), tau = tau_rel * EMA(std_a Q) + 1e-8 (결정_미정.md 미정 3).
     ACT=sample (default, the design) or ACT=argmax.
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
from wps_agent import QUESTION  # noqa: E402
from wps_features import WpsFeatures  # noqa: E402

NAMES = list(OPTIONS)
DEV = "cuda:0"
GAMMA, LAM, BETA, EPS = 0.99, 0.9, float(os.environ.get("Q_BETA", "0.3")), 1e-6
TAU_REL, TAU_RATE = float(os.environ.get("Q_TAU_REL", "1.0")), 0.01
ACT = os.environ.get("ACT", "sample")
# 결정_미정.md 미정 1: seconds -> steps at the turn interval STEP_S
STEP_S = float(os.environ.get("TURN_S", "0.72"))
BANDS = [(1.5, 60.0), (5.0, 45.0), (20.0, 30.0), (80.0, 15.0)]   # (timescale s, arg c_r deg)
# Return normalization (설계_첫구상.md 7.2, DreamerV3 retnorm perc 5-95, rate 0.01, limit 1):
# returns are the discounted sums of the next RET_H real rewards within the game; S tracks the
# 5-95 percentile range of the last RET_KEEP of them; rewards enter TD as r / max(1, S).
RET_H, RET_KEEP, RET_RATE = 100, 1000, 0.01
RETNORM = os.environ.get("RETNORM", "1") == "1"
ASK = ("Read the game's current score shown on the screen. Answer with the number only "
       "(digits only, no currency signs, commas or spaces). If no score is visible, answer none.")


def symlog(v):
    return math.copysign(math.log1p(abs(v)), v)


class Agent:
    def __init__(self):
        self.w = WpsFeatures()
        qp = os.environ.get("QWEN_MODEL", "/workspace/weights/qwen3.5-4b")
        self.proc = AutoProcessor.from_pretrained(qp)
        if os.environ.get("QWEN_8BIT") == "1":
            from transformers import BitsAndBytesConfig
            self.qwen = AutoModelForImageTextToText.from_pretrained(
                qp, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": DEV},
                quantization_config=BitsAndBytesConfig(load_in_8bit=True,
                                                       llm_int8_skip_modules=["visual", "lm_head"])).eval()
        else:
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
        tau = TAU_REL * ((1 - TAU_RATE) * self.tau_s + TAU_RATE * spread) + 1e-8
        return torch.softmax(logE + Q / tau, -1), tau, spread

    # -- one turn ---------------------------------------------------------------
    def step(self, obs, tools):
        if obs.elapsed_s < self.last_elapsed or (obs.elapsed_s == self.last_elapsed and not obs.last_action):
            self.new_game()
        self.last_elapsed = obs.elapsed_s
        self.turn += 1
        opener = OPENERS.get(obs.info.get('game_id'))
        if opener is not None and (self.turn <= OPEN_TURNS or obs.info.get('local_state') in ('menu', 'terminal')):
            # the transition from the last state before the menu continues to the first one after
            # it, with the score change between them (a reset to 0 is a negative reward)
            return Action(opener.tool, dict(opener.params), {'choice': 'start step'})
        t0 = time.time()
        frame = Image.open(io.BytesIO(obs.image)).convert('RGB')
        frame.thumbnail((768, 768))
        state = (f"Brief: {obs.info['description']}\nControls: {obs.info['controls']}\n"
                 f"Previous action: {self.last_action}")
        probs, h, _ = self.w(state, QUESTION, [frame])
        t1 = time.time()
        score = self.read_score(frame, obs.info)
        t2 = time.time()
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
            r = r / max(1.0, self.ret_s)
        logE = torch.log(torch.tensor([max(probs[n], 1e-12) for n in NAMES], device=DEV))
        h = h.to(DEV)
        m = self.memory(h)
        x = torch.cat([h, m])
        x = x / torch.sqrt((x ** 2).mean() + 1e-8)

        # TD with the old fast synapse
        Q_old, _ = self.qvalues(h, x, self.dsyn)
        pi_old, tau, spread = self.policy(logE, Q_old)
        self.tau_s = (1 - TAU_RATE) * self.tau_s + TAU_RATE * spread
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
        sig = torch.sigmoid(u)
        dsilu = sig * (1 + u * (1 - sig))
        coef = self.R[a] * h * dsilu                                    # [D]
        self.e = GAMMA * LAM * self.e + coef[:, None] * x[None, :]
        self.q_prev = float(Q[a])
        self.last_action = NAMES[a]
        target = OPTIONS[self.last_action]
        meta = {'choice': self.last_action, 'pE': round(float(logE[a].exp()), 4), 'pi': round(float(pi[a]), 4),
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
