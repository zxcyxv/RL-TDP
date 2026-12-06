"""drex_agent.py with Drex Max's distribution E written into each step's notes, for the annotated video.

The decisions are drex_agent.Agent's, unchanged (same state text, question, image and argmax). This file
only wraps model.predict to keep the probabilities of the call and adds to meta:
  top     the 10 most probable options as [name, p]
  mass    total E on click / hold / wait
  H       entropy of E in nats (uniform over 255 = 5.54)
"""
from __future__ import annotations

import math

from drex_agent import Agent as _Base, OPTIONS  # noqa: F401

NAMES = list(OPTIONS)


class Agent(_Base):
    def __init__(self):
        super().__init__()
        self._probs = None
        predict = self.model.predict

        def recorded(batch):
            out = predict(batch)
            self._probs = list(out[0])
            return out

        self.model.predict = recorded

    def step(self, obs, tools):
        self._probs = None
        action = super().step(obs, tools)
        p = self._probs
        if p is not None:
            order = sorted(range(len(p)), key=p.__getitem__, reverse=True)
            action.meta['top'] = [[NAMES[i], round(float(p[i]), 4)] for i in order[:10]]
            mass = {'click': 0.0, 'hold': 0.0, 'wait': 0.0}
            for name, q in zip(NAMES, p):
                mass[name.split(' ')[0]] += float(q)
            action.meta['mass'] = {k: round(v, 4) for k, v in mass.items()}
            action.meta['H'] = round(-sum(float(q) * math.log(q) for q in p if q > 0), 4)
        return action
