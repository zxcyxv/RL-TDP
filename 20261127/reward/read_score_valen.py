"""Valen-Decision-1.5-4B reads the score (same fine bins and frames as read_score.py).

Candidates are named by index ("0".."251") with the label as description (the text
once). --with-action adds the starter's action question to the same request
(shared state), as the agent would ask both. Output rows match read_score.py
(p in label order, 'none' last) so analyze_read.py / analyze_reward.py apply.
"""
import argparse, json, os, sys, time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoModel

os.environ["READ_BINS"] = "fine"
here = Path(__file__).parent
sys.path.insert(0, str(here))
from read_score import QUESTION as READ_Q  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/workspace/data/reward_probe")
ap.add_argument("--games", default="off_line,asteroid_capitalist,blarglike,cavebots")
ap.add_argument("--stride", type=int, default=5)
ap.add_argument("--with-action", action="store_true")
ap.add_argument("--out", required=True)
args = ap.parse_args()

def indexed(q):
    return {**q, "criteria": {str(i): (v or k) for i, (k, v) in enumerate(q["criteria"].items())}}

ns = {}
src = (here.parent / "drex" / "latency_starter.py").read_text()
exec(src.split("assert len(OPTIONS) == 255")[0].split("from drex_max.model import DecisionModel")[1], ns)
ACT_Q, RQ = indexed(ns["QUESTION"]), indexed(READ_Q)
n_opt = len(RQ["criteria"])

model = AutoModel.from_pretrained(os.environ.get("VALEN_MODEL", "/workspace/weights/valen-4b"), trust_remote_code=True, dtype="auto",
                                  attn_implementation="sdpa").to("cuda").eval()
games = json.load(open("/workspace/gga/games.json"))["games"]
tmp = Path("/tmp/claude-0/-workspace/df653519-c9d4-428e-99cd-f919bbe814fb/scratchpad/valen_frames")
tmp.mkdir(parents=True, exist_ok=True)
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
for gid in args.games.split(","):
    g = games[gid]
    d = Path(args.data) / gid
    rows = [json.loads(l) for l in (d / "log.jsonl").open()][::args.stride]
    text = f"Brief: {g['description']}\nControls: {g.get('controls')}" + ("\nPrevious action: none" if args.with_action else "")
    t0 = time.time(); times = []
    with (out / f"{gid}.jsonl").open("w") as f:
        for r in rows:
            im = Image.open(d / "frames" / f"{r['step']:04d}.jpg").convert("RGB"); im.thumbnail((768, 768))
            path = tmp / f"{gid}_{r['step']:04d}.jpg"; im.save(path, quality=90)
            state = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": str(path)}},
                                                                 {"type": "text", "text": text}]}]}
            qs = {"score": RQ, **({"action": ACT_Q} if args.with_action else {})}
            torch.cuda.synchronize(); a = time.perf_counter()
            ans = model.predict({"state": state, "questions": qs})["answers"]["score"]
            torch.cuda.synchronize(); times.append(time.perf_counter() - a)
            probs = ans["probabilities"]
            p = [float(probs[str(i)]) for i in range(n_opt)]
            f.write(json.dumps({"step": r["step"], "elapsed_s": r["elapsed_s"], "state": r["state"],
                                "value": r["value"], "p": [round(x, 6) for x in p]}) + "\n")
    times.sort()
    print(gid, len(rows), "frames", round(time.time() - t0), "s, median call", round(times[len(times)//2], 3), flush=True)
