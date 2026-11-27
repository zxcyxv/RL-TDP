"""Qwen3.5 (generative VLM) writes the score it sees on one frame.

Same frames as read_score.py (every 5th step, thumbnail 768) and the same state
text (Brief + Controls). Thinking off, greedy, at most 12 new tokens. The answer
is parsed to an integer (digits only, separators dropped) or None for 'none' /
no digits. Output rows: step, state, value (reader), text, a (parsed reading).
analyze_digits.py applies (it reads key 'a').
"""
import argparse, json, re, time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/workspace/data/reward_probe")
ap.add_argument("--games", default="off_line,asteroid_capitalist,blarglike,cavebots")
ap.add_argument("--stride", type=int, default=5)
ap.add_argument("--model", default="/workspace/weights/qwen3.5-4b")
ap.add_argument("--out", required=True)
ap.add_argument("--currency-hint", action="store_true")
ap.add_argument("--8bit", dest="eightbit", action="store_true")
args = ap.parse_args()

ASK = ("Read the game's current score shown on the screen. Answer with the number only "
       "(digits only, no currency signs, commas or spaces). If no score is visible, answer none.")

if args.currency_hint:
    ASK += (" The score may be preceded by a currency sign such as $, which in some game fonts looks like"
            " the digit 5; do not read that sign as a digit.")
proc = AutoProcessor.from_pretrained(args.model)
if args.eightbit:
    from transformers import BitsAndBytesConfig
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"},
        quantization_config=BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=["visual", "lm_head"])).eval()
else:
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16,
                                                        attn_implementation="sdpa").to("cuda").eval()
games = json.load(open("/workspace/gga/games.json"))["games"]


def parse(text):
    t = text.strip().lower()
    if t.startswith("none"):
        return None
    digits = re.sub(r"[^0-9]", "", t.split("\n")[0])
    return int(digits) if digits else None


out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
for gid in args.games.split(","):
    g = games[gid]
    d = Path(args.data) / gid
    rows = [json.loads(l) for l in (d / "log.jsonl").open()][::args.stride]
    brief = f"Brief: {g['description']}\nControls: {g.get('controls')}\n\n"
    times = []
    with (out / f"{gid}.jsonl").open("w") as f:
        for r in rows:
            im = Image.open(d / "frames" / f"{r['step']:04d}.jpg").convert("RGB"); im.thumbnail((768, 768))
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": brief + ASK}]}]
            prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
            inputs = proc(text=[prompt], images=[im], return_tensors="pt").to("cuda")
            torch.cuda.synchronize(); t = time.perf_counter()
            with torch.inference_mode():
                gen = model.generate(**inputs, max_new_tokens=12, do_sample=False)
            torch.cuda.synchronize(); times.append(time.perf_counter() - t)
            text = proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            f.write(json.dumps({"step": r["step"], "state": r["state"], "value": r["value"], "text": text,
                                "a": parse(text), "tokens": int(inputs["input_ids"].shape[1])}) + "\n")
    times.sort()
    print(gid, len(rows), "frames, median call", round(times[len(times) // 2], 3), "s", flush=True)
