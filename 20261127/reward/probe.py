"""Ask Drex Max (8-bit) about the score change between two frames 1 s apart,
and compare with the local reader.

Pairs: steps (i, i + GAP) for i = 0, GAP, 2*GAP, ... from collect.py's log.
Truth: d = value(i + GAP) - value(i) (a new attempt resets the value, d < 0).
State and image handling follow the organizer starter: Brief + Controls text,
frames shrunk with thumbnail((768, 768)). Images: [earlier, later].
The three questions are scored in one batch per pair.
"""
import argparse, json, sys, time
from pathlib import Path
from PIL import Image
import torch

sys.path.insert(0, "/workspace/drex-decision-models")
from drex_max.model import DecisionModel, answer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/workspace/data/reward_probe")
ap.add_argument("--games", default="off_line,asteroid_capitalist,blarglike,cavebots")
ap.add_argument("--gap", type=int, default=5)
ap.add_argument("--out", required=True)
args = ap.parse_args()

PAIR = ("The first image is the game screen one second ago and the second image is the screen now. ")
QUESTIONS = {
    "noul": {"type": "noul", "instructions": PAIR + "Did the game's score increase between the two images?"},
    "choice": {"type": "choice", "instructions": PAIR + "How did the game's score change between the two images?",
               "criteria": {"increased": "The score went up",
                            "unchanged": "The score stayed the same",
                            "decreased": "The score went down, or a new attempt started"}},
    "score": {"type": "score", "instructions": PAIR + "How much did the game's score increase between the two images?",
              "criteria": ["It did not increase", "It increased a little", "It increased a lot"]},
}
games = json.load(open("/workspace/gga/games.json"))["games"]
model = DecisionModel("/workspace/weights/drex-max-v1", load_in_8bit=True)


def frame(path):
    im = Image.open(path).convert("RGB")
    im.thumbnail((768, 768))
    return im


out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
for gid in args.games.split(","):
    g = games[gid]
    d = Path(args.data) / gid
    rows = [json.loads(l) for l in (d / "log.jsonl").open()]
    state = f"Brief: {g['description']}\nControls: {g.get('controls')}"
    t0 = time.time()
    with (out / f"{gid}.jsonl").open("w") as f:
        for i in range(0, len(rows) - args.gap, args.gap):
            a, b = rows[i], rows[i + args.gap]
            ims = [frame(d / "frames" / f"{a['step']:04d}.jpg"), frame(d / "frames" / f"{b['step']:04d}.jpg")]
            batch = [{"state": state, "question": q, "images": ims} for q in QUESTIONS.values()]
            probs = model.predict(batch, batch_size=3)
            rec = {"i": a["step"], "j": b["step"], "state_i": a["state"], "state_j": b["state"],
                   "v_i": a["value"], "v_j": b["value"],
                   "d": (b["value"] or 0) - (a["value"] or 0)}
            for (name, q), p in zip(QUESTIONS.items(), probs):
                rec[name] = answer(q, p)
            f.write(json.dumps(rec) + "\n")
    print(gid, "pairs", len(rows) // args.gap, "time", round(time.time() - t0), flush=True)
