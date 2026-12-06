"""Oracle alone (LOCAL ONLY, needs GGA_EXPOSE_STATE=1), no model: each turn click the option cell nearest the on-screen
enemy closest to the player (wps_q_agent.teacher); with no player or no on-screen enemy, wait. Used to check how good the
oracle of the oracle-then-release experiment (20261206) is before teaching a Q head with it.
ORACLE_MODE=click (default): one click per turn on the option cell (the 255-option action space).
ORACLE_MODE=hold: outside the option set, hold the left button with the pointer on the enemy's exact position (the game
fires continuously while the button is held), via one sequence step; measures how much the option set itself costs."""
from __future__ import annotations

import os

from gga.protocol import Action
from valen_agent import OPTIONS, OPENERS, OPEN_TURNS  # noqa: E402

NAMES = list(OPTIONS)
GAME_W, GAME_H = 1600, 900
MODE = os.environ.get('ORACLE_MODE', 'click')


def nearest(info):
    det = info.get('local_details') or {}
    p = det.get('player')
    ents = [(x, y) for x, y, *_ in (det.get('enemies') or []) if 0 <= x <= GAME_W and 0 <= y <= GAME_H]
    if not p or not ents or not (0 <= p[0] <= GAME_W and 0 <= p[1] <= GAME_H):
        return None
    return min(ents, key=lambda e: (e[0] - p[0]) ** 2 + (e[1] - p[1]) ** 2)


def oracle(info):
    det = info.get('local_details') or {}
    p = det.get('player')
    ents = [(x, y) for x, y, *_ in (det.get('enemies') or []) if 0 <= x <= GAME_W and 0 <= y <= GAME_H]
    if not p or not ents or not (0 <= p[0] <= GAME_W and 0 <= p[1] <= GAME_H):
        return None
    ex, ey = min(ents, key=lambda e: (e[0] - p[0]) ** 2 + (e[1] - p[1]) ** 2)
    fx, fy = ex / GAME_W, ey / GAME_H
    return min((n for n in NAMES if n.startswith('click')),
               key=lambda n: (OPTIONS[n][0] - fx) ** 2 + (OPTIONS[n][1] - fy) ** 2)


class Agent:
    def __init__(self):
        self.turn, self.last_elapsed = 0, float('inf')

    def step(self, obs, tools):
        if obs.elapsed_s < self.last_elapsed:
            self.turn = 0
        self.last_elapsed = obs.elapsed_s
        self.turn += 1
        opener = OPENERS.get(obs.info.get('game_id'))
        if opener is not None and (self.turn <= OPEN_TURNS or obs.info.get('local_state') in ('menu', 'terminal')):
            return Action(opener.tool, dict(opener.params), {'choice': 'start step'})
        if MODE == 'hold':
            e = nearest(obs.info)
            if e is None:
                return Action('wait', {'duration_ms': 1, 'release_inputs': True}, {'choice': 'wait'})
            x = round(e[0] / GAME_W * (obs.info['width'] - 1)); y = round(e[1] / GAME_H * (obs.info['height'] - 1))
            return Action('sequence', {'steps': [{'buttons': ['left'], 'x': x, 'y': y, 'duration_ms': 0}]},
                          {'choice': f'hold fire {x} {y}'})
        name = oracle(obs.info)
        if name is None:
            return Action('wait', {'duration_ms': 1, 'release_inputs': True}, {'choice': 'wait'})
        x_, y_ = OPTIONS[name]
        return Action('click', {'x': round(x_ * (obs.info['width'] - 1)), 'y': round(y_ * (obs.info['height'] - 1))},
                      {'choice': name})
