"""Separate draw for the one-dimensional 40 percent cells that shared seeds."""
from trials import sample,csv,Path,summary
from collections import defaultdict
original=Path('trials.csv')
out=Path('distinct.csv')
with out.open('x',newline='') as f:
    w=csv.writer(f)
    w.writerow('set n dim pct s mode seed trial case method error'.split())
    w.writerows(sample('fresh',distinct=True))
print('replacement cells')
summary(out)
ids=defaultdict(set)
rows=list(csv.DictReader(original.open()))+list(csv.DictReader(out.open()))
totals=defaultdict(list)
for r in rows:
    if r['set']!='fresh': continue
    if r['pct']=='40' and r['dim']=='1' and int(r['seed'])<83000000: continue
    ids[r['seed']].add((r['n'],r['pct'],r['dim']))
    if r['pct']=='40': totals[r['mode'],r['method']].append(float(r['error'])<=1.e-5)
assert len(ids)==18 and max(map(len,ids.values()))==1
for k,v in sorted(totals.items()):
    assert len(v)==48
    print(*k,sum(v),len(v))
