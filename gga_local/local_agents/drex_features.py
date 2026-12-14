"""Drex Max with the quantities the design needs, in the same shape as wps_features.WpsFeatures.

One call gives, for the starter's action question (drex_agent.QUESTION, same state text and image):
  probs   E(a): Drex Max's probabilities over the 255 options, as a dict keyed by option name
  h_mid   the last-position hidden state after layer MID (default 32 of 64, half way as wps 16 of 32), [5120]
  h_last  the final normed last-position hidden state, [5120] (probs = softmax(h_last @ R.T / T))
and `readout` R [255, 5120] (fp32): R[a] is option a's row. Backbone in 8-bit (32 GB GPU), as drex_agent.py.

`with_g(...)` (2026-12-12 head) also gives
  g       [n_options, 5120] fp32: for each option a, the mean over the tokens of option a's text in the prompt
          (the line "CODE: click 60% 40%" of the Options list, without the code token and the ": " after it)
          of the hidden states after layer MID, from the same forward pass that gives E.

`with_img(...)` (2026-12-13 head, HEAD_MODE=img_window) gives
  h_img   [360, 5120] fp32: the screen tokens' hidden states after layer MID (24 x 15 tokens, row by row from the
          top left), from the same forward pass that gives E, and the grid (rows 15, cols 24).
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
        self._full_mid = False
        lm.layers[mid - 1].register_forward_hook(self._grab("mid"))
        lm.norm.register_forward_hook(self._grab("last"))
        self.readout = self.model.readout.weight.detach().float()     # [255, hidden]
        self.temperature = self.model.temperature
        self.tok = self.model.processor.tokenizer
        self._spans_cache: dict[int, tuple] = {}
        self._span_lens: list[int] = []

    def _grab(self, key):
        def hook(_mod, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            self._cap[key] = h[:, -1].detach().float()[0].clone()
            if key == "mid" and self._full_mid:
                self._cap["mid_all"] = h[0].detach()          # [L, hidden], bf16, kept on the GPU
        return hook

    def __call__(self, state: str, question: dict, images: list):
        self._cap.clear()
        probs = self.model.predict([{'state': state, 'question': question, 'images': images}])[0]
        keys, _ = options(question)
        return dict(zip(keys, probs)), self._cap["mid"], self._cap["last"]

    def option_spans(self, input_ids: list[int], question: dict) -> list[list[int]]:
        """Token positions of each option's text (code token and the ': ' after it left out).

        The Options block is the last part of the prompt that lists "CODE: label" lines; we find it from the
        end of the sequence, decode token by token to get character offsets, and assign each token to the
        line it falls in. A token is kept for option i when its characters lie inside label i or the space
        before it (a token that also covers the code, the ':' or the newline is left out)."""
        _, labels = options(question)
        n = len(labels)
        codes = self.model.codes[:n]
        # the Options block text exactly as the prompt has it
        block = "\n".join(f"{c}: {lab}" for c, lab in zip(codes, labels))
        # character spans of each label inside the block
        lab_spans, pos = [], 0
        for c, lab in zip(codes, labels):
            start = pos + len(c) + 2
            lab_spans.append((start, start + len(lab)))
            pos = start + len(lab) + 1
        # find the block in the token sequence: decode a growing tail until it contains the block
        ids = input_ids
        L = len(ids)
        hit = self._spans_cache.get(n)          # positions counted from the end, with the ids they held
        if hit is not None:
            rel, want = hit
            if all(ids[L + r] == w for r, w in zip(rel, want)):
                out, k = [], 0
                for sp_len in self._span_lens:
                    out.append([L + r for r in rel[k:k + sp_len]])
                    k += sp_len
                return out
        pieces = [self.tok.decode([t]) for t in ids]
        text = "".join(pieces)
        at = text.rfind("Options:\n" + block)
        if at < 0:
            raise ValueError("options block not found in the decoded prompt")
        base = at + len("Options:\n")
        offs, p = [], 0
        for s in pieces:
            offs.append((p, p + len(s)))
            p += len(s)
        spans: list[list[int]] = [[] for _ in range(n)]
        j = 0
        for t, (a, b) in enumerate(offs):
            if b <= base or a >= base + len(block) or a == b:
                continue
            a, b = a - base, b - base
            while j < n and a >= lab_spans[j][1]:
                j += 1
            if j < n and lab_spans[j][0] - 1 <= a and b <= lab_spans[j][1]:     # -1: the space after ':'
                spans[j].append(t)
        for i, sp in enumerate(spans):
            got = "".join(pieces[t] for t in sp)
            if not sp or got.strip() not in labels[i] or len(got.strip()) < len(labels[i]) - 2:
                raise ValueError(f"option {i} span mismatch: {got!r} vs {labels[i]!r}")
        rel = [t - L for sp in spans for t in sp]
        self._spans_cache[n] = (rel, [ids[t] for sp in spans for t in sp])
        self._span_lens = [len(sp) for sp in spans]
        return spans

    def _forward_all(self, state: str, question: dict, images: list):
        """One forward pass keeping the hidden states after layer MID at every position: batch, logits, H [L, hidden]."""
        self._cap.clear()
        self._full_mid = True
        try:
            batch = self.model.prepare([{'state': state, 'question': question, 'images': images}])
            logits = self.model(batch)
        finally:
            self._full_mid = False
        return batch, logits, self._cap.pop("mid_all")

    def image_positions(self, batch) -> tuple[torch.Tensor, int, int]:
        """Positions of the screen tokens in the prompt, and the token grid (rows, cols).

        The 768 x 480 frame is cut into 16 px patches (48 x 30) and merged 2 x 2 into 24 x 15 = 360 tokens, laid out
        row by row from the top left (rows 15, cols 24). The positions are found by the image token id, not by a fixed
        offset; the grid comes from image_grid_thw when the processor gives it, else IMG_ROWS x IMG_COLS (15 x 24)."""
        ids = batch.inputs["input_ids"][0]
        proc = self.model.processor
        img_id = getattr(proc, "image_token_id", None)
        if img_id is None:
            img_id = self.tok.convert_tokens_to_ids(getattr(proc, "image_token", "<|image_pad|>"))
        pos = (ids == img_id).nonzero().flatten()
        thw = batch.inputs["image_grid_thw"] if "image_grid_thw" in batch.inputs else None
        if thw is not None:
            merge = int(getattr(getattr(proc, "image_processor", None), "merge_size", 2))
            rows, cols = int(thw[0][1]) // merge, int(thw[0][2]) // merge
        else:
            rows, cols = int(os.environ.get("IMG_ROWS", "15")), int(os.environ.get("IMG_COLS", "24"))
        if len(pos) != rows * cols:
            raise ValueError(f"screen tokens: found {len(pos)} with id {img_id}, grid {rows} x {cols}")
        return pos, rows, cols

    @torch.inference_mode()
    def with_img(self, state: str, question: dict, images: list):
        """probs (list, option order), h_img [rows * cols, hidden] fp32 on the GPU (the screen tokens after layer MID,
        row by row from the top left), (rows, cols). Same forward pass and E as with_g; g is not computed."""
        batch, logits, H = self._forward_all(state, question, images)
        n = batch.counts[0]
        probs = (logits / self.temperature).softmax(-1)[0, :n].cpu().tolist()
        pos, rows, cols = self.image_positions(batch)
        return probs, H[pos].float(), (rows, cols)

    @torch.inference_mode()
    def with_g(self, state: str, question: dict, images: list):
        """probs (list, option order), g [n, hidden] fp32 on the GPU, h_mid, h_last, token spans."""
        batch, logits, H = self._forward_all(state, question, images)
        n = batch.counts[0]
        probs = (logits / self.temperature).softmax(-1)[0, :n].cpu().tolist()
        ids = batch.inputs["input_ids"][0].tolist()
        spans = self.option_spans(ids, question)
        idx = torch.tensor([t for sp in spans for t in sp], device=H.device)
        seg = torch.tensor([i for i, sp in enumerate(spans) for _ in sp], device=H.device)
        g = torch.zeros(n, H.shape[1], device=H.device, dtype=torch.float32)
        g.index_add_(0, seg, H[idx].float())
        g /= torch.tensor([len(sp) for sp in spans], device=H.device, dtype=torch.float32)[:, None]
        return probs, g, self._cap["mid"], self._cap["last"], spans
