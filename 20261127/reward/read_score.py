"""Drex Max (8-bit) reads the score on one frame into symlog-spaced ranges.

Bins: integers 0..14, then ranges with edges growing x1.25 from 15 to 1e6
(64 bins), plus 'no score visible'. One choice question per frame, the frame
shrunk with thumbnail((768, 768)), state text Brief + Controls (starter style).

Per frame we keep the probabilities. Derived (in analyze_read.py):
  l_t = sum_k p_k symlog(m_k) / (1 - p_none)   (m_k: bin midpoint, geometric for ranges)
  s_t = sum_k p_k m_k / (1 - p_none)
Frames: every --stride-th step of collect.py's log.
"""
import argparse, json, math, os, sys, time
from pathlib import Path
from PIL import Image

sys.path.insert(0, "/workspace/drex-decision-models")


def bins(n_int=15, ratio=1.25, top=1_000_000):
    out = [(v, v) for v in range(n_int)]
    lo = n_int
    while lo <= top:
        hi = max(lo, math.floor(lo * ratio))
        out.append((lo, hi))
        lo = hi + 1
    return out


# coarse: 15 integers + x1.25 ranges (65 bins); fine: 50 integers + x1.05 ranges to 1e6
FINE = os.environ.get("READ_BINS", "fine") == "fine"
BINS = bins(50, 1.0497) if FINE else bins()
LABELS = [f"{lo}" if lo == hi else f"{lo}-{hi}" for lo, hi in BINS]
MIDS = [lo if lo == hi else math.sqrt(lo * hi) for lo, hi in BINS]
NONE = "no score is visible on the screen"
QUESTION = {"type": "choice",
            "instructions": ("You are looking at a video game screen. Read the game's current score shown on "
                             "the screen and choose the range that contains it."),
            "criteria": {**{lab: None for lab in LABELS}, NONE: None}}

if __name__ == "__main__":
    import torch  # noqa: F401
    from drex_max.model import DecisionModel

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/workspace/data/reward_probe")
    ap.add_argument("--games", default="off_line,asteroid_capitalist,blarglike,cavebots")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    games = json.load(open("/workspace/gga/games.json"))["games"]
    model = DecisionModel("/workspace/weights/drex-max-v1", load_in_8bit=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print("options", len(QUESTION["criteria"]), "tokens",
          model.prepare([{"state": "x", "question": QUESTION}]).inputs["input_ids"].shape[1], flush=True)
    for gid in args.games.split(","):
        g = games[gid]
        d = Path(args.data) / gid
        rows = [json.loads(l) for l in (d / "log.jsonl").open()][::args.stride]
        state = f"Brief: {g['description']}\nControls: {g.get('controls')}"
        t0 = time.time()
        with (out / f"{gid}.jsonl").open("w") as f:
            for k in range(0, len(rows), args.batch):
                chunk = rows[k:k + args.batch]
                batch = []
                for r in chunk:
                    im = Image.open(d / "frames" / f"{r['step']:04d}.jpg").convert("RGB")
                    im.thumbnail((768, 768))
                    batch.append({"state": state, "question": QUESTION, "images": [im]})
                for r, p in zip(chunk, model.predict(batch, batch_size=args.batch)):
                    f.write(json.dumps({"step": r["step"], "elapsed_s": r["elapsed_s"], "state": r["state"],
                                        "value": r["value"], "p": [round(x, 6) for x in p]}) + "\n")
        print(gid, len(rows), "frames", round(time.time() - t0), "s", flush=True)
