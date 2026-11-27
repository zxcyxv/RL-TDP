"""Valen-Decision-1.5-4B latency on this GPU with the starter's action question
(255 options, latency_starter.py) and the fine score-reading question
(252 options, ../reward/read_score.py), alone and together in one request
(the model's shared_state execution: questions share the state's image/text).
Frame: thumbnail((768, 768)), passed as a local JPEG path.
"""
import json, os, statistics, sys, time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoModel

here = Path(__file__).parent
sys.path.insert(0, str(here.parent / "reward"))
os.environ["READ_BINS"] = "fine"
from read_score import QUESTION as READ_Q  # noqa: E402
src = (here / "latency_starter.py").read_text()
ns = {}
exec(src.split("assert len(OPTIONS) == 255")[0].split("from drex_max.model import DecisionModel")[1], ns)
def filled(q):
    """Valen needs a nonempty description per candidate; use the name (the starter leaves it None)."""
    if os.environ.get("VALEN_NAMES") == "index":   # short names, the text only once (as the description)
        return {**q, "criteria": {str(i): (v or k) for i, (k, v) in enumerate(q["criteria"].items())}}
    return {**q, "criteria": {k: (v or k) for k, v in q["criteria"].items()}}


ACT_Q = filled(ns["QUESTION"])
READ_Q = filled(READ_Q)

frame_src, out = sys.argv[1], sys.argv[2]
tmp = Path("/tmp/claude-0/-workspace/df653519-c9d4-428e-99cd-f919bbe814fb/scratchpad/frame768.jpg")
im = Image.open(frame_src).convert("RGB"); im.thumbnail((768, 768)); im.save(tmp, quality=90)

t0 = time.perf_counter()
model = AutoModel.from_pretrained("/workspace/weights/valen-4b", trust_remote_code=True, dtype="auto",
                                  attn_implementation="sdpa").to("cuda").eval()
torch.cuda.synchronize(); load_s = time.perf_counter() - t0
g = json.load(open("/workspace/gga/games.json"))["games"]["asteroid_capitalist"]
text = f"Brief: {g['description']}\nControls: {g.get('controls')}\nPrevious action: none"
state = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": str(tmp)}},
                                                     {"type": "text", "text": text}]}]}
res = {"load_s": load_s, "mem_loaded_gib": torch.cuda.memory_allocated() / 2**30}
for name, qs in [("action", {"action": ACT_Q}), ("read", {"score": READ_Q}),
                 ("action+read", {"action": ACT_Q, "score": READ_Q})]:
    ts = []
    for k in range(6):
        torch.cuda.synchronize(); a = time.perf_counter()
        r = model.predict({"state": state, "questions": qs}, execution=os.environ.get("VALEN_EXEC"))
        torch.cuda.synchronize(); ts.append(time.perf_counter() - a)
    res[name] = {"median_s": statistics.median(ts[1:]), "min": min(ts[1:]), "max": max(ts[1:]),
                 "usage": r.get("usage"), "internal": r.get("internal_usage")}
    if "score" in r["answers"]:
        a = r["answers"]["score"]; res[name]["read_top"] = a.get("choice")
    if "action" in r["answers"]:
        res[name]["action_top"] = r["answers"]["action"].get("choice")
    print(name, json.dumps(res[name]), flush=True)
res["peak_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
Path(out).write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ("load_s", "mem_loaded_gib", "peak_mem_gib")}))
