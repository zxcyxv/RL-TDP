"""Split a game record into runs (a run ends when the score drops = death) and summarize each run."""
import json, glob, sys, collections, math
for run in sys.argv[1:]:
    st = [json.loads(l) for l in open(glob.glob(run + '/*/steps.jsonl')[0])]
    segs, cur, prev = [], [], None
    for s in st:
        v = s.get('value')
        if v is not None and prev is not None and v < prev:
            segs.append(cur); cur = []
        cur.append(s)
        if v is not None: prev = v
    segs.append(cur)
    print(run[16:])
    for i, sg in enumerate(segs):
        play = [s for s in sg if s.get('state') == 'playing']
        ms = [s['meta'] for s in sg if 'KL' in s.get('meta', {})]
        best = max((s.get('value') or 0) for s in sg)
        rises = sum(1 for a, b in zip(sg, sg[1:]) if (b.get('value') or 0) > (a.get('value') or 0))
        t0, t1 = sg[0]['elapsed_s'], sg[-1]['elapsed_s']
        died = i < len(segs) - 1
        line = f'  run {i+1}: {t0:5.1f}-{t1:5.1f}s ({t1-t0:5.1f}s, {len(play)} playing turns) {"died" if died else "cut by the time limit"}  best {best}  rises {rises}'
        if ms:
            n = len(ms); avg = lambda k: sum(m[k] for m in ms) / n
            boosted = sum(1 for m in ms if m['pE'] > 0 and m['pi'] / m['pE'] > 10) / n
            clicks = sum(1 for m in ms if m['choice'].startswith('click')) / n
            top = collections.Counter(m['choice'] for m in ms).most_common(3)
            line += (f'\n      KL {avg("KL"):.2f}  Q_max {avg("Q_max"):.2f}  |W| {ms[0]["W_norm"]:.1f}->{ms[-1]["W_norm"]:.1f}  '
                     f'chosen pE mean {avg("pE"):.3f}  turns with pi/E > 10 for the chosen action {boosted:.0%}  clicks {clicks:.0%}  top {top}')
        print(line)
