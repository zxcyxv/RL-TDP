"""Drex Max with the quantities the design needs, in the same shape as wps_features.WpsFeatures.

One call gives, for the starter's action question (drex_agent.QUESTION, same state text and image):
  probs   E(a): Drex Max's probabilities over the 255 options, as a dict keyed by option name
  h_mid   the last-position hidden state after layer MID (default 32 of 64, half way as wps 16 of 32), [5120]
  h_last  the final normed last-position hidden state, [5120] (probs = softmax(h_last @ R.T / T))
and `readout` R [255, 5120] (fp32): R[a] is option a's row. Backbone in 8-bit (32 GB GPU), as drex_agent.py.
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, "/workspace/drex-decision-models")
from drex_max.model import DecisionModel, options  # noqa: E402

MODEL = os.environ.get("DREX_MODEL", "/workspace/weights/drex-max-v1")
MID = int(os.environ.get("DREX_MID_LAYER", "32"))     # 1-based: output of layer MID


class DrexFeatures:
    def __init__(self, path: str = MODEL, mid: int = MID):
        self.model = DecisionModel(path, load_in_8bit=True)
        lm = self.model.backbone.language_model
        self._cap: dict[str, torch.Tensor] = {}
        lm.layers[mid - 1].register_forward_hook(self._grab("mid"))
        lm.norm.register_forward_hook(self._grab("last"))
        self.readout = self.model.readout.weight.detach().float()     # [255, hidden]
        self.temperature = self.model.temperature

    def _grab(self, key):
        def hook(_mod, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            self._cap[key] = h[:, -1].detach().float()[0].clone()
        return hook

    def __call__(self, state: str, question: dict, images: list):
        self._cap.clear()
        probs = self.model.predict([{'state': state, 'question': question, 'images': images}])[0]
        keys, _ = options(question)
        return dict(zip(keys, probs)), self._cap["mid"], self._cap["last"]
