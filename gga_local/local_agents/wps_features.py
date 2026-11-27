"""wps-decision-1 with the quantities the design needs (설계_첫구상.md 결정 9·10).

One call gives, for the starter's action question:
  probs   E(a): the model's probabilities over the 255 options (readout on the final hidden)
  h_mid   the last-position hidden state after layer MID (default 16 of 32), [4096]
  h_last  the final normed last-position hidden state, [4096] (probs = softmax(h_last @ R.T / T))
and `readout` R [255, 4096] (fp32), the fixed per-code rows: R[a] is option a's row.
Hooks on the HF layer modules (the runtime's PromptEncoder runs them); checked to reproduce
the model's probabilities from h_last within 4e-9.
"""
from __future__ import annotations

import os

import torch
from transformers import AutoModel

MODEL = os.environ.get("WPS_MODEL", "/workspace/weights/wps-decision-1")
MID = int(os.environ.get("WPS_MID_LAYER", "16"))     # 1-based: output of layer MID


class WpsFeatures:
    def __init__(self, path: str = MODEL, mid: int = MID):
        self.model = AutoModel.from_pretrained(path, trust_remote_code=True, device_map="cuda:0")
        self.rt = self.model._require()
        lm = self.rt.backbone.language_model
        self._cap: dict[str, torch.Tensor] = {}
        lm.layers[mid - 1].register_forward_hook(self._grab("mid"))
        lm.norm.register_forward_hook(self._grab("last"))
        self.readout = self.rt.readout.float()            # [255, hidden]
        self.temperature = float(self.rt.temperature)

    def _grab(self, key):
        def hook(_mod, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            self._cap[key] = h[:, -1].detach().float()[0].clone()
        return hook

    def __call__(self, state: str, question: dict, images: list):
        self._cap.clear()
        ans = self.model.system_one(state=state, questions={"q": question}, images=images)["answers"]["q"]
        return ans["probabilities"], self._cap["mid"], self._cap["last"]
