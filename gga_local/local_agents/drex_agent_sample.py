"""The prior alone, sampled: drex_agent.py with its argmax replaced by a draw from E.

Same state text (Brief, Controls, "Previous action"), question, 768 thumbnail and action mapping as drex_agent.py;
the one change is that the option is drawn from Drex Max's distribution E instead of taken as its argmax. This is
the floor for the Q agent (wps_q_agent.py), whose policy pi ∝ E exp(Q/tau) is this policy when Q = 0.

Also as wps_q_agent.py: with GGA_EXPOSE_STATE=1 (local comparison only) the start input is played on menu and
terminal screens. The draws use random.Random(SAMPLE_SEED) (default 1). Meta, as drex_agent_rec.py: the top 10
options, E mass on click / hold / wait and H(E), plus pE (E of the drawn option) and E_top (the argmax).
E_TEMP (default 1, off): the draw is from E^(1/E_TEMP) renormalized (probabilities floored at 1e-12 first), as the
sharpened prior of wps_q_agent.py; pE is then the sharpened probability and pE_raw the model's.
"""
from __future__ import annotations

import io
import math
import os
import random
import time

from PIL import Image

from gga.protocol import Action
from drex_agent import Agent as _Base, QUESTION, OPTIONS, OPENERS, OPEN_TURNS

NAMES = list(OPTIONS)
E_TEMP = float(os.environ.get("E_TEMP", "1.0"))


class Agent(_Base):
    def __init__(self):
        super().__init__()
        self.rng = random.Random(int(os.environ.get("SAMPLE_SEED", "1")))

    def step(self, obs, tools):
        if obs.elapsed_s < self.last_elapsed or (obs.elapsed_s == self.last_elapsed and not obs.last_action):
            self.turn, self.last_action = 0, 'none'
        self.last_elapsed = obs.elapsed_s
        self.turn += 1
        opener = OPENERS.get(obs.info.get('game_id'))
        if opener is not None and (self.turn <= OPEN_TURNS or obs.info.get('local_state') in ('menu', 'terminal')):
            return Action(opener.tool, dict(opener.params), {'choice': 'start step', 'forced': True})
        start = time.time()
        frame = Image.open(io.BytesIO(obs.image)).convert('RGB')
        frame.thumbnail((768, 768))
        state = (f"Brief: {obs.info['description']}\nControls: {obs.info['controls']}\n"
                 f"Previous action: {self.last_action}")
        p = [float(q) for q in self.model.predict([{'state': state, 'question': QUESTION, 'images': [frame]}])[0]]
        w = p
        if E_TEMP != 1.0:
            lw = [math.log(max(q, 1e-12)) / E_TEMP for q in p]
            top = max(lw)
            w = [math.exp(v - top) for v in lw]
            z = sum(w)
            w = [v / z for v in w]
        k = self.rng.choices(range(len(p)), weights=w)[0]
        self.last_action, target = NAMES[k], OPTIONS[NAMES[k]]
        self.probability = p[k]
        self.thought_s = time.time() - start
        order = sorted(range(len(p)), key=p.__getitem__, reverse=True)
        mass = {'click': 0.0, 'hold': 0.0, 'wait': 0.0}
        for name, q in zip(NAMES, p):
            mass[name.split(' ')[0]] += q
        meta = {'choice': self.last_action, 'pE': round(w[k], 4), 'pE_raw': round(p[k], 4), 'e_temp': E_TEMP, 'E_top': NAMES[order[0]], 'sampled': True,
                'top': [[NAMES[i], round(p[i], 4)] for i in order[:10]],
                'mass': {a: round(v, 4) for a, v in mass.items()},
                'H': round(-sum(q * math.log(q) for q in p if q > 0), 4), 'thought_s': round(self.thought_s, 3)}
        if target is None:
            return Action('wait', {'duration_ms': 1, 'release_inputs': True}, meta)
        if isinstance(target[0], str):
            return Action('sequence', {'steps': [{'keys': [], 'duration_ms': 50}, {'keys': target, 'duration_ms': 0}]}, meta)
        x, y = target
        return Action('click', {'x': round(x * (obs.info['width'] - 1)), 'y': round(y * (obs.info['height'] - 1))}, meta)
