"""For each score rise, find the enemy that vanished and its distance from the player just before: near = rammed."""
import json, glob, sys, math, collections
NEAR = float(sys.argv[2]) if len(sys.argv) > 2 else 100.0
st = [json.loads(l) for l in open(glob.glob(sys.argv[1] + '/*/steps.jsonl')[0])]
life, prev_v, out = 1, None, collections.defaultdict(lambda: {'rises': 0, 'near': 0, 'far': 0, 'unk': 0, 'd': [], 'acts': collections.Counter()})
for i in range(1, len(st)):
    a, b = st[i - 1], st[i]
    va, vb = a.get('value'), b.get('value')
    if va is not None and vb is not None and vb < va:
        life += 1; continue
    m = b.get('meta', {})
    if 'choice' in m and m.get('choice') != 'start step':
        out[life]['acts'][m['choice'].split(' ')[0]] += 1
    if va is None or vb is None or vb <= va:
        continue
    o = out[life]; o['rises'] += 1
    da, db = a.get('details') or {}, b.get('details') or {}
    p = da.get('player'); ea = [e[:2] for e in da.get('enemies') or []]; eb = [e[:2] for e in db.get('enemies') or []]
    if not p or not ea or len(eb) >= len(ea):
        o['unk'] += 1; continue
    gone = max(ea, key=lambda e: min((math.dist(e, f) for f in eb), default=1e9))
    d = math.dist(gone, p); o['d'].append(d)
    o['near' if d < NEAR else 'far'] += 1
print(sys.argv[1][16:], f'(near = vanished enemy within {NEAR:.0f} px of the player)')
for k in sorted(out):
    o = out[k]; ds = sorted(o['d']); tot = sum(o['acts'].values()) or 1
    med = ds[len(ds) // 2] if ds else float('nan')
    print(f"  life {k}: rises {o['rises']:3d}  rammed {o['near']:3d}  shot {o['far']:3d}  unclear {o['unk']:3d}  "
          f"median distance {med:5.0f}  actions: click {o['acts']['click']/tot:.0%} hold {o['acts']['hold']/tot:.0%} wait {o['acts']['wait']/tot:.0%}")
