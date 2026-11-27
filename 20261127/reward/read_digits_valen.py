"""Valen-Decision reads the score digit by digit (one request, shared state).

Questions in one request (the frame and state text are encoded once):
  ndigits : how many digits the score has: 1..7, or no score visible
  place_k : the digit at place k (k = 0 ones, 1 tens, ... 6 millions): 0-9, or no such digit
Readings per frame (exact integers):
  a: ndigits' answer n, then places 0..n-1
  b: the highest place whose answer is a digit, then places 0..that
Frames and state text as read_score_valen.py (every 5th step, thumbnail 768, Brief + Controls).
"""
import argparse, json, os, sys, time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoModel

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/workspace/data/reward_probe")
ap.add_argument("--games", default="off_line,asteroid_capitalist,blarglike,cavebots")
ap.add_argument("--stride", type=int, default=5)
ap.add_argument("--model", default="/workspace/weights/valen-4b")
ap.add_argument("--out", required=True)
ap.add_argument("--order", default="right", choices=["right", "left"])
args = ap.parse_args()

PLACES = ["ones", "tens", "hundreds", "thousands", "ten-thousands", "hundred-thousands", "millions"]
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
NONE_SCORE, NO_DIGIT = "no score is visible on the screen", "the score has no digit at this place"
LEAD = "Read the game's current score shown on the screen. "
QS = {"ndigits": {"type": "choice",
                  "instructions": LEAD + "How many digits does the score have?",
                  "criteria": {**{f"n{n}": f"{n} digit" + ("s" if n > 1 else "") for n in range(1, 8)},
                               "none": NONE_SCORE}}}
ORD = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh"]
for k, place in enumerate(PLACES):
    text = (f"What is the {place} digit of the score (place {k + 1} counting from the right)?" if args.order == "right"
            else f"Reading the score from left to right, what is its {ORD[k]} digit?")
    QS[f"place{k}"] = {"type": "choice", "instructions": LEAD + text,
                       "criteria": {**{w: str(d) for d, w in enumerate(WORDS)}, "none": NO_DIGIT}}


def reading(ans):
    def top(q):
        p = ans[q]["probabilities"]
        return max(p, key=p.get), p
    nd, _ = top("ndigits")
    digits = [top(f"place{k}")[0] for k in range(len(PLACES))]
    dig = lambda w: WORDS.index(w)
    if args.order == "left":   # digits[k] is the (k+1)-th digit from the left
        n = None if nd == "none" else int(nd[1:])
        a = None if n is None else int("".join(str(dig(w)) if w != "none" else "0" for w in digits[:n]))
        lead = [w for w in digits if w != "none"]
        last = max([k for k, w in enumerate(digits) if w != "none"], default=None)
        b = None if last is None else int("".join(str(dig(w)) if w != "none" else "0" for w in digits[:last + 1]))
        return a, b, nd, digits
    a = None
    if nd != "none":
        n = int(nd[1:])
        a = sum(dig(digits[k]) * 10 ** k for k in range(n) if digits[k] != "none")
    hi = max([k for k, w in enumerate(digits) if w != "none"], default=None)
    b = None if hi is None else sum(dig(digits[k]) * 10 ** k for k in range(hi + 1) if digits[k] != "none")
    return a, b, nd, digits


model = AutoModel.from_pretrained(args.model, trust_remote_code=True, dtype="auto",
                                  attn_implementation="sdpa").to("cuda").eval()
games = json.load(open("/workspace/gga/games.json"))["games"]
tmp = Path("/tmp/claude-0/-workspace/df653519-c9d4-428e-99cd-f919bbe814fb/scratchpad/valen_frames")
tmp.mkdir(parents=True, exist_ok=True)
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
for gid in args.games.split(","):
    g = games[gid]
    d = Path(args.data) / gid
    rows = [json.loads(l) for l in (d / "log.jsonl").open()][::args.stride]
    text = f"Brief: {g['description']}\nControls: {g.get('controls')}"
    times = []
    with (out / f"{gid}.jsonl").open("w") as f:
        for r in rows:
            path = tmp / f"{gid}_{r['step']:04d}.jpg"
            if not path.exists():
                im = Image.open(d / "frames" / f"{r['step']:04d}.jpg").convert("RGB"); im.thumbnail((768, 768))
                im.save(path, quality=90)
            state = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": str(path)}},
                                                                 {"type": "text", "text": text}]}]}
            torch.cuda.synchronize(); t = time.perf_counter()
            res = model.predict({"state": state, "questions": QS})
            torch.cuda.synchronize(); times.append(time.perf_counter() - t)
            a, b, nd, digits = reading(res["answers"])
            f.write(json.dumps({"step": r["step"], "state": r["state"], "value": r["value"],
                                "a": a, "b": b, "ndigits": nd, "digits": digits,
                                "tokens": res.get("usage", {}).get("input_tokens")}) + "\n")
    times.sort()
    print(gid, len(rows), "frames, median call", round(times[len(times) // 2], 3), "s", flush=True)
