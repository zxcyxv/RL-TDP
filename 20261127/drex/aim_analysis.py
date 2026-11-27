"""Does the agent aim its clicks at enemies? (Asteroid Capitalist, runs with GGA_LOG_DETAILS=1)

For every model decision that is a click while playing, with at least one entity on screen
(other than player, bullets, background, power-ups) in the reading logged one step
earlier (the state the decision saw, S=1):
  aim angle  = direction from the player to the click point
  error      = angle to the nearest on-screen entity by angle (degrees, 0..180)
Null: the same clicks paired with other steps' entity layouts (shuffle, 200 times).
If the agent aims, its errors are smaller than the shuffled ones.
Also: how often the chosen click direction changes, and the share of steps with
an entity within 30 degrees of the aim.
Usage: python3 aim_analysis.py <run dir>/asteroid_capitalist/steps.jsonl
"""
import json, math, random, statistics, sys

rows = [json.loads(l) for l in open(sys.argv[1])]
W, H = 1600, 900
CLICK_W, CLICK_H = 1600, 1000   # click coordinates are in the 1600x1000 viewport


def ang(dx, dy):
    return math.degrees(math.atan2(dy, dx))


def diff(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


samples = []
for prev, r in zip(rows, rows[1:]):
    det = prev.get("details") or {}
    if prev.get("state") != "playing" or r.get("tool") != "click" or not det.get("player"):
        continue
    if (r.get("meta") or {}).get("choice") in (None, "start step"):
        continue
    px, py = det["player"]
    ents = [(x, y) for x, y, *_ in det.get("enemies", []) if 0 <= x <= W and 0 <= y <= H]
    if not ents:
        continue
    cx, cy = r["params"]["x"], r["params"]["y"]
    aim = ang(cx - px, cy - py)
    e_angles = [ang(x - px, y - py) for x, y in ents]
    samples.append((aim, e_angles))

if not samples:
    sys.exit("no click decisions with entities on screen")
err = [min(diff(a, e) for e in es) for a, es in samples]
rng = random.Random(0)
null_means, null_within = [], []
for _ in range(200):
    layouts = [es for _, es in samples]
    rng.shuffle(layouts)
    e2 = [min(diff(a, e) for e in es) for (a, _), es in zip(samples, layouts)]
    null_means.append(statistics.mean(e2))
    null_within.append(sum(x <= 30 for x in e2) / len(e2))
aims = [a for a, _ in samples]
changes = sum(diff(a, b) > 10 for a, b in zip(aims, aims[1:])) / max(1, len(aims) - 1)
print(json.dumps({
    "decisions_with_targets": len(samples),
    "mean_error_deg": round(statistics.mean(err), 1),
    "median_error_deg": round(statistics.median(err), 1),
    "shuffled_mean_error_deg": [round(min(null_means), 1), round(statistics.mean(null_means), 1), round(max(null_means), 1)],
    "p_shuffle_mean_le_actual": sum(m <= statistics.mean(err) for m in null_means) / len(null_means),
    "within_30deg": round(sum(x <= 30 for x in err) / len(err), 3),
    "shuffled_within_30deg_mean": round(statistics.mean(null_within), 3),
    "aim_changes_over_10deg": round(changes, 3),
    "mean_entities_on_screen": round(statistics.mean(len(es) for _, es in samples), 1),
}, indent=1))
