"""Per-game KL(pi||E) and H(pi) from a wps_q_agent steps.jsonl (used in FEP_보상_tau_조사.md, 4절).

a ~ pi, so KL(pi||E) = E_{a~pi}[ln pi(a) - ln E(a)] is estimated by the mean of ln(meta.pi / meta.pE) over the
policy's own turns (teacher-forced turns and non-playing turns are skipped); H(pi) by the mean of -ln(meta.pi).
meta.pi and meta.pE are rounded to 4 decimals; values below 1e-4 are set to 1e-4.
Usage: python kl_from_logs.py <run>/asteroid_capitalist/steps.jsonl [...]
"""
import collections, json, math, sys

for path in sys.argv[1:]:
    game, prev_state = 0, None
    stats = collections.defaultdict(lambda: collections.defaultdict(list))
    for line in open(path):
        r = json.loads(line)
        st = r.get("state")
        if prev_state == "playing" and st != "playing":
            game += 1
        prev_state = st
        m = r.get("meta") or {}
        if "pi" not in m or m.get("forced") or st != "playing":
            continue
        pi, pE = max(m["pi"], 1e-4), max(m["pE"], 1e-4)
        s = stats[game]
        s["kl"].append(math.log(pi / pE)); s["h"].append(-math.log(pi))
        s["score"].append(m.get("score_read") or 0)
    print(path)
    print(" game  turns  KL(pi||E) mean (thirds)      H(pi)  max read score")
    for g, s in sorted(stats.items()):
        kl, n = s["kl"], len(s["kl"])
        thirds = [sum(kl[i * n // 3:(i + 1) * n // 3]) / max(1, len(kl[i * n // 3:(i + 1) * n // 3])) for i in range(3)]
        print(f" {g + 1:4d}  {n:5d}  {sum(kl) / n:5.2f} ({thirds[0]:.2f}/{thirds[1]:.2f}/{thirds[2]:.2f})   "
              f"{sum(s['h']) / n:5.2f}  {max(s['score']):.0f}")
