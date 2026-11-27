"""Baseline (E only): Valen-Decision picks the most probable of the starter's 255 actions.

Same as the organizer's Drex Max starter (options, state text, 768 thumbnail,
action mapping), with the model swapped and no REPLY_SECONDS wait: the reply
goes out as soon as it is ready. Candidates: see QUESTION below.
Model directory from VALEN_MODEL (default /workspace/weights/valen-4b).
"""
from __future__ import annotations

import base64, io, os, time

import torch
from PIL import Image
from transformers import AutoModel

from gga.protocol import Action

KEYS = [['Space'], ['Enter'], ['ArrowLeft'], ['ArrowRight'], ['ArrowUp'], ['ArrowDown'], ['w'], ['a'], ['s'], ['d'],
        ['Shift'], ['Control'], ['Escape'], ['Tab'], ['Backspace'], *[[k] for k in 'bcefghijklmnopqrtuvxyz0123456789'],
        *[[v, h] for v in ['ArrowUp', 'ArrowDown'] for h in ['ArrowLeft', 'ArrowRight']],
        *[[v, h] for v in 'ws' for h in 'ad'], *[[k, 'Space'] for k in ['ArrowLeft', 'ArrowRight', 'a', 'd']]]
GRID = 15, 13
CELLS = [((c + 0.5) / GRID[0], (r + 0.5) / GRID[1]) for r in range(GRID[1]) for c in range(GRID[0])]
OPTIONS = {'wait': None,
           **{'hold ' + ' and '.join(keys): keys for keys in KEYS},
           **{f'click {x:.0%} {y:.0%}': (x, y) for x, y in CELLS}}
NAMES = list(OPTIONS)
# Candidate names: the option text itself, description the same text (format (b) of
# RL-TDP/20261127/drex/valen_wait_diag.py). VALEN_NAMES=index names them '0'..'254' instead.
INDEX = os.environ.get('VALEN_NAMES') == 'index'
KEYS_OF = [str(i) for i in range(len(NAMES))] if INDEX else NAMES
QUESTION = {'type': 'choice', 'criteria': {k: name for k, name in zip(KEYS_OF, NAMES)}, 'instructions': (
    'You are playing the video game in the image. Choose the input that best makes progress in the game. '
    'hold X holds key X until your next choice, and choosing it again presses it again. '
    'click X% Y% clicks X% across and Y% down the screen. wait lets go of every key and button.')}
assert len(OPTIONS) == 255


# Start step (local comparison only, the same for every model): the first OPEN_TURNS turns of a
# published game play its known start input, then the model plays. Restarts after a death are the model's.
OPEN_TURNS = 2
OPENERS = {'asteroid_capitalist': Action('click', {'x': 800, 'y': 625}),   # PLAY button
           'cavebots': Action('click', {'x': 800, 'y': 335}),              # PLAY button
           'off_line': Action('press_key', {'key': 'Space'}),
           'blarglike': Action('press_key', {'key': 'Space'})}


class Agent:
    def __init__(self):
        path = os.environ.get("VALEN_MODEL", "/workspace/weights/valen-4b")
        self.model = AutoModel.from_pretrained(path, trust_remote_code=True, dtype="auto",
                                               attn_implementation="sdpa").to("cuda").eval()
        self.last_action = 'none'
        self.probability = 0.0
        self.thought_s = 0.0
        self.last_elapsed = float('inf')
        self.turn = 0

    def step(self, obs, tools):
        if obs.elapsed_s < self.last_elapsed or (obs.elapsed_s == self.last_elapsed and not obs.last_action):
            self.turn, self.last_action = 0, 'none'      # a new game
        self.last_elapsed = obs.elapsed_s
        self.turn += 1
        opener = OPENERS.get(obs.info.get('game_id'))
        if opener is not None and self.turn <= OPEN_TURNS:
            return Action(opener.tool, dict(opener.params), {'choice': 'start step'})
        start = time.time()
        frame = Image.open(io.BytesIO(obs.image)).convert('RGB')
        frame.thumbnail((768, 768))
        buf = io.BytesIO(); frame.save(buf, 'JPEG', quality=90)
        url = 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()
        text = (f"Brief: {obs.info['description']}\nControls: {obs.info['controls']}\n"
                f"Previous action: {self.last_action}")
        state = {'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': url}},
                                                           {'type': 'text', 'text': text}]}]}
        probs = self.model.predict({'state': state, 'questions': {'action': QUESTION}})['answers']['action']['probabilities']
        best = max(range(len(NAMES)), key=lambda i: probs[KEYS_OF[i]])
        self.last_action = NAMES[best]
        target = OPTIONS[self.last_action]
        self.probability = float(probs[KEYS_OF[best]])
        self.thought_s = time.time() - start
        meta = {'choice': self.last_action, 'p': round(self.probability, 4), 'thought_s': round(self.thought_s, 3)}
        if target is None:
            return Action('wait', {'duration_ms': 1, 'release_inputs': True}, meta)
        if isinstance(target[0], str):   # keys: let go of everything for a frame, then hold these until the next turn
            return Action('sequence', {'steps': [{'keys': [], 'duration_ms': 50}, {'keys': target, 'duration_ms': 0}]}, meta)
        x, y = target
        return Action('click', {'x': round(x * (obs.info['width'] - 1)), 'y': round(y * (obs.info['height'] - 1))}, meta)
