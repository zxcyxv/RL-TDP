"""The public scripted Asteroid Capitalist solver (Tong Hui Kang, Kaggle dataset huikang/gga-scripted-solvers,
release7: ext/ac_solver.py, unchanged) as an oracle, in two modes:
  SOLVER_MODE=full     its own action (hold fire + lead aim + steering, one sequence step a turn)
  SOLVER_MODE=options  the same decisions in the 255-option set of the Q heads (valen_agent.OPTIONS), no hold fire:
                       when its movement keys differ from the keys held now, 'hold <keys>' (or 'wait' for none), so the
                       ship moves as the solver plans; otherwise 'click' on the option cell nearest its aim point
                       (a click keeps the held keys, gga/inputs.py baseline). Menus: its own Play click / skip.
Pixels only (no reader state). Meta: choice (the option name in options mode), aim, cmd."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ext'))
from gga.protocol import Action  # noqa: E402
import ac_solver  # noqa: E402

MODE = os.environ.get('SOLVER_MODE', 'options')
GRID = 15, 13
CELLS = [((c + 0.5) / GRID[0], (r + 0.5) / GRID[1]) for r in range(GRID[1]) for c in range(GRID[0])]
HOLDS = {(): 'wait', ('w',): 'hold w', ('a',): 'hold a', ('s',): 'hold s', ('d',): 'hold d',
         ('w', 'a'): 'hold w and a', ('w', 'd'): 'hold w and d', ('s', 'a'): 'hold s and a', ('s', 'd'): 'hold s and d'}


class Agent:
    def __init__(self):
        self.solver, self.last_elapsed, self.held = None, float('inf'), ()

    def step(self, obs, tools):
        if self.solver is None or obs.elapsed_s < self.last_elapsed:
            self.solver, self.held = ac_solver.Solver(), ()
        self.last_elapsed = obs.elapsed_s
        act = self.solver.step(obs, tools)
        if act.tool != 'sequence':                                  # menu: Play, or skip while dead
            self.held = ()
            return Action(act.tool, act.params, {'choice': 'solver ' + act.tool})
        st = act.params['steps'][0]
        keys, aim = tuple(st['keys']), (st['x'], st['y'])
        meta = {'aim': aim, 'cmd': list(keys)}
        if MODE == 'full':
            self.held = keys
            return Action(act.tool, act.params, {**meta, 'choice': 'solver full'})
        if keys != self.held:
            self.held = keys
            name = HOLDS[keys]
            if not keys:
                return Action('wait', {'duration_ms': 1, 'release_inputs': True}, {**meta, 'choice': name})
            return Action('sequence', {'steps': [{'keys': [], 'duration_ms': 50}, {'keys': list(keys), 'duration_ms': 0}]},
                          {**meta, 'choice': name})
        W, H = obs.info['width'], obs.info['height']
        fx, fy = aim[0] / W, aim[1] / H
        cx, cy = min(CELLS, key=lambda c: (c[0] - fx) ** 2 + (c[1] - fy) ** 2)
        return Action('click', {'x': round(cx * (W - 1)), 'y': round(cy * (H - 1))},
                      {**meta, 'choice': f'click {cx:.0%} {cy:.0%}'})
