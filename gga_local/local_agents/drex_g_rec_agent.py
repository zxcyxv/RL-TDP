"""Baseline (E only, sampled) that also saves g(s, a) of every decision, for the 2026-12-12 linearity probe.

Same policy as drex_agent_sample.py with E_TEMP 1: state text with "Previous action", the option drawn from
Drex Max's E with random.Random(SAMPLE_SEED) (default 1), start input on menu and terminal screens when
GGA_EXPOSE_STATE=1. The one difference is that E comes from drex_features.DrexFeatures.with_g (one forward pass
that also returns g), not DecisionModel.predict; E is the same quantity.

G_DIR (default /workspace/gdata/<time>): g of decision k is saved as G_DIR/g_{k:05d}.npy, fp16 [255, 5120];
meta carries g_idx = k so steps.jsonl rows can be joined with it.
"""
from __future__ import annotations

import io
import math
import os
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

from gga.protocol import Action
from drex_agent import QUESTION, OPTIONS, OPENERS, OPEN_TURNS
from drex_features import DrexFeatures

NAMES = list(OPTIONS)


class Agent:
    def __init__(self):
        self.f = DrexFeatures()
        self.rng = random.Random(int(os.environ.get("SAMPLE_SEED", "1")))
        self.gdir = Path(os.environ.get("G_DIR", time.strftime("/workspace/gdata/%Y%m%d_%H%M%S")))
        self.gdir.mkdir(parents=True, exist_ok=True)
        self.k = 0
        self.last_action = 'none'
        self.last_elapsed = float('inf')
        self.turn = 0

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
        p, g, _, _, _ = self.f.with_g(state, QUESTION, [frame])
        np.save(self.gdir / f"g_{self.k:05d}.npy", g.half().cpu().numpy())
        k = self.rng.choices(range(len(p)), weights=p)[0]
        self.last_action, target = NAMES[k], OPTIONS[NAMES[k]]
        thought = time.time() - start
        order = sorted(range(len(p)), key=p.__getitem__, reverse=True)
        mass = {'click': 0.0, 'hold': 0.0, 'wait': 0.0}
        for name, q in zip(NAMES, p):
            mass[name.split(' ')[0]] += q
        meta = {'choice': self.last_action, 'pE': round(p[k], 4), 'E_top': NAMES[order[0]], 'sampled': True,
                'g_idx': self.k, 'E': [round(q, 6) for q in p],
                'top': [[NAMES[i], round(p[i], 4)] for i in order[:10]],
                'mass': {a: round(v, 4) for a, v in mass.items()},
                'H': round(-sum(q * math.log(q) for q in p if q > 0), 4), 'thought_s': round(thought, 3)}
        self.k += 1
        if target is None:
            return Action('wait', {'duration_ms': 1, 'release_inputs': True}, meta)
        if isinstance(target[0], str):
            return Action('sequence', {'steps': [{'keys': [], 'duration_ms': 50}, {'keys': target, 'duration_ms': 0}]}, meta)
        x, y = target
        return Action('click', {'x': round(x * (obs.info['width'] - 1)), 'y': round(y * (obs.info['height'] - 1))}, meta)
