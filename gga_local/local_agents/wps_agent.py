"""Baseline (E only): wps-decision-1 (d3-flash fine-tune, 255-code decision readout) picks
the most probable of the starter's 255 actions. Same options, question, state text, 768
thumbnail, action mapping and start step as drex_agent.py. Model directory from WPS_MODEL.
"""
from __future__ import annotations

import io, os, time

from PIL import Image
from transformers import AutoModel

from gga.protocol import Action
from valen_agent import OPTIONS, OPENERS, OPEN_TURNS  # noqa: E402

QUESTION = {'type': 'choice', 'criteria': {k: k for k in OPTIONS}, 'instructions': (
    'You are playing the video game in the image. Choose the input that best makes progress in the game. '
    'hold X holds key X until your next choice, and choosing it again presses it again. '
    'click X% Y% clicks X% across and Y% down the screen. wait lets go of every key and button.')}
if os.environ.get("WPS_CRITERIA_NONE") == "1":
    QUESTION['criteria'] = dict.fromkeys(OPTIONS)


class Agent:
    def __init__(self):
        self.model = AutoModel.from_pretrained(os.environ.get("WPS_MODEL", "/workspace/weights/wps-decision-1"),
                                               trust_remote_code=True, device_map="cuda:0")
        self.last_action = 'none'
        self.probability = 0.0
        self.thought_s = 0.0
        self.last_elapsed = float('inf')
        self.turn = 0

    def decide(self, image_bytes, info):
        frame = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        frame.thumbnail((768, 768))
        state = (f"Brief: {info['description']}\nControls: {info['controls']}\n"
                 f"Previous action: {self.last_action}")
        ans = self.model.system_one(state=state, questions={'action': QUESTION}, images=[frame])['answers']['action']
        probs = ans['probabilities']
        best = max(probs, key=probs.get)
        return best, float(probs[best])

    def step(self, obs, tools):
        if obs.elapsed_s < self.last_elapsed or (obs.elapsed_s == self.last_elapsed and not obs.last_action):
            self.turn, self.last_action = 0, 'none'
        self.last_elapsed = obs.elapsed_s
        self.turn += 1
        opener = OPENERS.get(obs.info.get('game_id'))
        if opener is not None and (self.turn <= OPEN_TURNS
                                   or obs.info.get('local_state') in ('menu', 'terminal')):
            return Action(opener.tool, dict(opener.params), {'choice': 'start step'})
        start = time.time()
        self.last_action, self.probability = self.decide(obs.image, obs.info)
        target = OPTIONS[self.last_action]
        self.thought_s = time.time() - start
        meta = {'choice': self.last_action, 'p': round(self.probability, 4), 'thought_s': round(self.thought_s, 3)}
        if target is None:
            return Action('wait', {'duration_ms': 1, 'release_inputs': True}, meta)
        if isinstance(target[0], str):
            return Action('sequence', {'steps': [{'keys': [], 'duration_ms': 50}, {'keys': target, 'duration_ms': 0}]}, meta)
        x, y = target
        return Action('click', {'x': round(x * (obs.info['width'] - 1)), 'y': round(y * (obs.info['height'] - 1))}, meta)
