"""Why Valen-Decision picks 'wait' on every turn: the same playing frames, four option formats.

a: names '0'..'254', descriptions = starter option text (what valen_agent.py sent)
b: names = option text, descriptions = the same text
c: as a, with 'wait' moved to the end of the list
d: as a, without 'wait' (254 options)
Frames: 20 'playing' frames per game from the reward probe data (thumbnail 768),
state text = Brief + Controls + 'Previous action: none' (as the agent).
"""
import base64, io, json, sys
from collections import Counter
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoModel

sys.path.insert(0, "/workspace/gga/local_agents")
sys.path.insert(0, "/workspace/gga")
from valen_agent import NAMES, QUESTION  # noqa: E402

model_path = sys.argv[1] if len(sys.argv) > 1 else "/workspace/weights/valen-4b"
model = AutoModel.from_pretrained(model_path, trust_remote_code=True, dtype="auto",
                                  attn_implementation="sdpa").to("cuda").eval()
games = json.load(open("/workspace/gga/games.json"))["games"]
instr = QUESTION["instructions"]


def fmt(kind):
    names = NAMES[1:] + ["wait"] if kind == "c" else NAMES[1:] if kind == "d" else NAMES
    if kind == "b":
        crit = {n: n for n in names}
    else:
        crit = {str(i): n for i, n in enumerate(names)}
    return {"type": "choice", "instructions": instr, "criteria": crit}, names


res = {}
for gid in ["off_line", "asteroid_capitalist", "blarglike"]:
    d = Path("/workspace/data/reward_probe") / gid
    rows = [json.loads(l) for l in (d / "log.jsonl").open()]
    rows = [r for r in rows if r["state"] == "playing"][::5][:20]
    g = games[gid]
    text = f"Brief: {g['description']}\nControls: {g.get('controls')}\nPrevious action: none"
    for kind in "abcd":
        q, names = fmt(kind)
        tops, pw = Counter(), []
        for r in rows:
            im = Image.open(d / "frames" / f"{r['step']:04d}.jpg").convert("RGB"); im.thumbnail((768, 768))
            buf = io.BytesIO(); im.save(buf, "JPEG", quality=90)
            url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
            state = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                                 {"type": "text", "text": text}]}]}
            probs = model.predict({"state": state, "questions": {"a": q}})["answers"]["a"]["probabilities"]
            keys = list(q["criteria"])
            top = max(keys, key=lambda k: probs[k])
            tops[names[keys.index(top)]] += 1
            if "wait" in names:
                pw.append(probs[keys[names.index("wait")]])
        res[f"{gid}/{kind}"] = {"top": tops.most_common(4),
                                "p_wait_mean": round(sum(pw) / len(pw), 3) if pw else None}
        print(gid, kind, res[f"{gid}/{kind}"], flush=True)
out = Path(__file__).with_name("valen_wait_diag_" + Path(model_path).name + ".json")
out.write_text(json.dumps(res, indent=1))
