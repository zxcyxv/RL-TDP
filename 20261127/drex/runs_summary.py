"""Per-life summary of an Asteroid Capitalist run (steps.jsonl with readings every step)."""
import json, sys
from collections import Counter
rows = [json.loads(l) for l in open(sys.argv[1])]
reads = [(i, x.get('value'), x.get('state')) for i, x in enumerate(rows) if x.get('value') is not None]
runs, cur = [], None
for i, v, s in reads:
    if s == 'playing' and cur is None: cur = [i, i, v]
    if s == 'playing': cur[1] = i; cur[2] = max(cur[2], v)
    if s != 'playing' and cur: runs.append(cur); cur = None
if cur: runs.append(cur)
m = [x['meta'] for x in rows if (x.get('meta') or {}).get('choice') not in (None, 'start step')]
print(f"game time {rows[-1]['elapsed_s']:.0f}s, steps {len(rows)}, model turns {len(m)}")
print('lives (best $):', [v for _, _, v in runs], '| best', max(v for _, _, v in runs))
print('policy==E_top', sum(x['choice'] == x['E_top'] for x in m), '/', len(m))
print('final tau', m[-1].get('tau'), 'Q_std', m[-1].get('Q_std'), 'dsyn', m[-1].get('dsyn_norm'), 'ret_s', m[-1].get('ret_s'))
print('choices', Counter(x['choice'] for x in m).most_common(5))
