"""Random baseline for local runs: each turn one random click or key press.

Keys are the union of the four published games' controls. Seeded per process
from GGA_RANDOM_SEED (default 0).
"""
from __future__ import annotations

import os
import random

from gga.protocol import Action, Observation, ToolSpec

KEYS = ["Space", "Enter", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight",
        "w", "a", "s", "d", "q", "e", "r", "R"]


class Agent:
    def __init__(self) -> None:
        self.rng = random.Random(int(os.environ.get("GGA_RANDOM_SEED", "0")))

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        w, h = obs.info["width"], obs.info["height"]
        u = self.rng.random()
        if u < 0.4:
            return Action("click", {"x": self.rng.randrange(w), "y": self.rng.randrange(h),
                                    "button": self.rng.choice(["left", "left", "right"])})
        if u < 0.8:
            return Action("press_key", {"key": self.rng.choice(KEYS)})
        return Action("hold_keys", {"keys": [self.rng.choice(KEYS[2:6])], "duration_ms": 200})
