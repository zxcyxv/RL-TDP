"""Baseline (E only): the organizer's Drex Max starter agent, run locally.

Same options, question, state text, 768 thumbnail and action mapping as the
starter notebook (martynaplomecka/gga-starter-drex-max-decision-model, cell 3),
with these local differences: the backbone in 8-bit (32 GB GPU), no
REPLY_SECONDS wait, and the same start step as valen_agent.py.
"""
from __future__ import annotations

import io, os, sys, time

from PIL import Image

from gga.protocol import Action

sys.path.insert(0, "/workspace/drex-decision-models")
from drex_max.model import DecisionModel  # noqa: E402
from valen_agent import KEYS, GRID, CELLS, OPTIONS, OPENERS, OPEN_TURNS  # noqa: E402,F401

QUESTION = {'type': 'choice', 'criteria': dict.fromkeys(OPTIONS), 'instructions': (
    'You are playing the video game in the image. Choose the input that best makes progress in the game. '
    'hold X holds key X until your next choice, and choosing it again presses it again. '
    'click X% Y% clicks X% across and Y% down the screen. wait lets go of every key and button.')}


class Agent:
    def __init__(self):
        self.model = DecisionModel(os.environ.get("DREX_MODEL", "/workspace/weights/drex-max-v1"),
                                   load_in_8bit=True)
        self.last_action = 'none'
        self.probability = 0.0
        self.thought_s = 0.0
        self.last_elapsed = float('inf')
        self.turn = 0

    def step(self, obs, tools):
        if obs.elapsed_s < self.last_elapsed or (obs.elapsed_s == self.last_elapsed and not obs.last_action):
            self.turn, self.last_action = 0, 'none'
        self.last_elapsed = obs.elapsed_s
        self.turn += 1
        opener = OPENERS.get(obs.info.get('game_id'))
        if opener is not None and self.turn <= OPEN_TURNS:
            return Action(opener.tool, dict(opener.params), {'choice': 'start step'})
        start = time.time()
        frame = Image.open(io.BytesIO(obs.image)).convert('RGB')
        frame.thumbnail((768, 768))
        state = (f"Brief: {obs.info['description']}\nControls: {obs.info['controls']}\n"
                 f"Previous action: {self.last_action}")
        probabilities = self.model.predict([{'state': state, 'question': QUESTION, 'images': [frame]}])[0]
        best = max(range(len(OPTIONS)), key=probabilities.__getitem__)
        self.last_action, target = list(OPTIONS.items())[best]
        self.probability = probabilities[best]
        self.thought_s = time.time() - start
        meta = {'choice': self.last_action, 'p': round(self.probability, 4), 'thought_s': round(self.thought_s, 3)}
        if target is None:
            return Action('wait', {'duration_ms': 1, 'release_inputs': True}, meta)
        if isinstance(target[0], str):
            return Action('sequence', {'steps': [{'keys': [], 'duration_ms': 50}, {'keys': target, 'duration_ms': 0}]}, meta)
        x, y = target
        return Action('click', {'x': round(x * (obs.info['width'] - 1)), 'y': round(y * (obs.info['height'] - 1))}, meta)
