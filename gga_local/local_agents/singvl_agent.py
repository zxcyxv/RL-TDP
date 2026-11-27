"""Baseline (E only): Sing VL S1 4B picks the most probable of the starter's 255 actions.

Same options, question, state text, 768 thumbnail, action mapping and start step
as drex_agent.py / valen_agent.py; the model is inclusionAI/SingVL_S1_4B through
its own readout (inference/model.py: last-position LM-head logits over 256
two-letter code tokens). Model directory from SINGVL_MODEL.
"""
from __future__ import annotations

import io, os, sys, time

from PIL import Image

from gga.protocol import Action
from valen_agent import OPTIONS, OPENERS, OPEN_TURNS  # noqa: E402

MODEL = os.environ.get("SINGVL_MODEL", "/workspace/weights/singvl-s1-4b")
sys.path.insert(0, os.path.join(MODEL, "inference"))
from model import SingVLS1  # noqa: E402

QUESTION = {'type': 'choice', 'criteria': dict.fromkeys(OPTIONS), 'instructions': (
    'You are playing the video game in the image. Choose the input that best makes progress in the game. '
    'hold X holds key X until your next choice, and choosing it again presses it again. '
    'click X% Y% clicks X% across and Y% down the screen. wait lets go of every key and button.')}


class Agent:
    def __init__(self):
        self.model = SingVLS1(MODEL)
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
        result, _details = self.model.predict(state, {'action': QUESTION}, images=[frame])
        ans = result['answers']['action']
        probs = ans['probabilities']
        self.last_action = max(probs, key=probs.get)
        target = OPTIONS[self.last_action]
        self.probability = float(probs[self.last_action])
        self.thought_s = time.time() - start
        meta = {'choice': self.last_action, 'p': round(self.probability, 4), 'thought_s': round(self.thought_s, 3)}
        if target is None:
            return Action('wait', {'duration_ms': 1, 'release_inputs': True}, meta)
        if isinstance(target[0], str):
            return Action('sequence', {'steps': [{'keys': [], 'duration_ms': 50}, {'keys': target, 'duration_ms': 0}]}, meta)
        x, y = target
        return Action('click', {'x': round(x * (obs.info['width'] - 1)), 'y': round(y * (obs.info['height'] - 1))}, meta)
