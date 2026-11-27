"""Drex Max 8-bit latency on this machine (batch 1 unless noted).

Requests: the repo example (3 questions), and a game frame with one choice
question of 255 options (the size of the starter's action list: wait 1 + keys 59
+ clicks 195; option texts here are placeholders, not the starter's).
Frame sizes: the harness viewport 1600x1000 and halves of it.
"""
import argparse, io, json, statistics, sys, time
from pathlib import Path

import torch
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/workspace/weights/drex-max-v1")
ap.add_argument("--frame", required=True)
ap.add_argument("--repeat", type=int, default=5)
ap.add_argument("--out", required=True)
args = ap.parse_args()
sys.path.insert(0, "/workspace/drex-decision-models")
from drex_max.model import DecisionModel, answer  # noqa: E402

def sync():
    torch.cuda.synchronize()

t0 = time.perf_counter()
model = DecisionModel(args.model, load_in_8bit=True)
sync()
load_s = time.perf_counter() - t0
mem_loaded = torch.cuda.memory_allocated() / 2**30

example = json.loads(Path("/workspace/drex-decision-models/examples/request.json").read_text())
ex_rows = [{"state": example["state"], "question": q} for q in example["questions"].values()]

opts = {"wait": "do nothing this turn"}
opts.update({f"key_{i}": f"press key {i}" for i in range(59)})
opts.update({f"click_{i}": f"click grid cell {i}" for i in range(195)})
action_q = {"type": "choice", "instructions": "Which action should the player take now to raise the score?",
            "criteria": opts}

def frame_url(scale):
    im = Image.open(args.frame).convert("RGB")
    if scale != 1:
        im = im.resize((int(im.width * scale), int(im.height * scale)))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=90)
    import base64
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(), im.size

def timed(rows, batch_size=8):
    times, prep = [], []
    for k in range(args.repeat + 1):
        sync(); a = time.perf_counter()
        batch = model.prepare(rows)
        sync(); b = time.perf_counter()
        with torch.inference_mode():
            p = (model(batch) / model.temperature).softmax(-1)
        sync(); c = time.perf_counter()
        if k:   # first is warm-up
            prep.append(b - a); times.append(c - a)
    return {"tokens": int(batch.inputs["input_ids"].shape[1]), "n_rows": len(rows),
            "prepare_s_median": statistics.median(prep), "total_s_median": statistics.median(times),
            "total_s_min": min(times), "total_s_max": max(times)}

res = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "load_s": load_s,
       "mem_loaded_gib": mem_loaded, "repeat": args.repeat}
res["example_answers"] = {name: answer(q, p) for (name, q), p in
                          zip(example["questions"].items(), model.predict(ex_rows))}
res["example_3q_batch"] = timed(ex_rows)
for scale in (1, 0.5, 0.25):
    url, size = frame_url(scale)
    r = timed([{"state": {"game": "Cavebots"}, "question": action_q, "images": [url]}])
    r["image_size"] = size
    res[f"frame_x{scale}_255opt"] = r
    print(json.dumps({k: res[k] for k in list(res)[-1:]}), flush=True)
res["text_only_255opt"] = timed([{"state": {"game": "Cavebots"}, "question": action_q}])
res["peak_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
Path(args.out).write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
