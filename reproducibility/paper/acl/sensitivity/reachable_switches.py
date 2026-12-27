"""Exact finite support audit for unweighted fractions and the paper's strict gate.
Enumerates ALL per-cell scores permitted by the rubric, not just observed outcomes.
The two-SE comparisons use integer/fraction arithmetic, including the variance.
No model calls, no labels. The optional k-repeat check only changes the test grid.
"""
from fractions import Fraction as F
from itertools import product
from math import sqrt
from pathlib import Path
import csv,json
OUT=Path(__file__).resolve().parent
P=OUT.parents[1]
A=P/'acl'/'analysis'
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as inp:
        return list(csv.DictReader(inp))
def avg(values):
    a=list(values)
    return sum(a,F(0))/len(a)
def fit(scores):
    languages=sorted({l for t,l,j in scores})
    judges=sorted({j for t,l,j in scores})
    tasks=sorted({t for t,l,j in scores})
    cells=list(product(languages,judges))
    assert len(tasks)*len(cells)==len(scores)
    def centered(t,l,j):
        return (scores[t,l,j] - avg(scores[t,l,k] for k in judges)
            -avg(scores[t,h,j] for h in languages)+avg(scores[t,h,k] for h,k in cells))
    result={}
    for l,j in cells:
        z=[centered(t,l,j) for t in tasks]
        b=avg(z)
        u2=avg((v-b)**2 for v in z)/(len(tasks)-1)
        result[l,j]=b,u2
    return result
def audit(f,n,k=1):
    up=[];down=[]
    options=set()
    for (l,j),(b,u2) in f.items():
        for a in range(n*k+1):
            x=F(100*a,n*k)
            g=x-b-25
            # No raw tie. Compare the positive distance to two SE by squaring.
            if (x-25)*g<0 and g*g>4*u2:
                (up if x<25 else down).append([l,j,str(x)])
                options.add((l,j))
    return dict(requirements=n,replicates_averaged=k,cell_score_options=len(f)*(n*k+1),
                eligible_cells=len(options),possible_up=up,possible_down=down)
def extrema(f):
    return {name:max([float(sign*b)-2*sqrt(float(u2)),l,j,str(b),str(u2)] for (l,j),(b,u2) in f.items())
        for name,sign in [('max_upward_room',-1),('max_downward_room',1)]}
def summary(audits):
    return {'cell_score_options':sum(k['cell_score_options'] for k in audits),
            'cells_permitting_any_change':sum(k['eligible_cells']for k in audits),
            'upward_combinations':sum(len(k['possible_up']) for k in audits),
            'downward_combinations':sum(len(k['possible_down']) for k in audits)}
eight=read(A/'controls/eight_language_scores.csv')
nine=[r for r in eight if r['panel']=='nine']
pilot=[r for r in eight if r['panel']=='pilot']
sizes={r['case']:int(r['total']) for r in eight}
assert all(sizes[r['case']]==int(r['total']) for r in eight)
def score(r):
    return F(100*int(r['satisfied']),int(r['total']))
full={(r['case'],r['language'],r['judge']):score(r) for r in nine}
f=fit(full)
assert len(f)==32 and len(full)==288
grid=sorted({int(r['n'])for r in read(OUT/'criteria_inventory.csv')})
new_results={}
for k in [1,2,3,4,5,10]:
    audits=[audit(f,n,k) for n in grid]
    new_results[k]={'by_size':audits,'summary':summary(audits)}
print('Frozen nine-case calibration',extrema(f))
print('All sizes (one call per cell)',grid,new_results[1]['summary'])
for k,res in new_results.items():
    print('test calls pooled',k,[(s['requirements'],s['eligible_cells']) for s in res['by_size'] if s['eligible_cells']])
prior_checks={c:audit(fit({k:v for k,v in full.items() if k[0]!=c}),sizes[c])for c in sorted(set(r['case'] for r in nine))}
pilot_checks={c:audit(f,sizes[c]) for c in sorted(set(r['case']for r in pilot))}
early=read(A/'controls/scores.csv')
t0=sorted(set(r['case']for r in early if r['cohort']=='prior'))
tall=sorted(set(r['case']for r in early))
cells=set((r['case'],r['language'],r['judge']) for r in early)
v={k:avg(score(r) for r in early if (r['case'],r['language'],r['judge'])==k) for k in cells}
assert all(sizes[r['case']]==int(r['total']) for r in early)
early_checks={c:audit(fit({k:w for k,w in v.items() if k[0] in t0 and k[0]!=c}),sizes[c]) for c in tall}
print('Earlier bilingual, counting each distinct cell once before its three test draws:',summary(early_checks.values()))
print('Eight languages, LOO:',summary(prior_checks.values()))
print('Pilot',summary(pilot_checks.values()))
for c,t in prior_checks.items():
    if t['eligible_cells']:print(c,t)
assert sum(a['eligible_cells']for a in pilot_checks.values())==0
assert new_results[1]['summary']['cells_permitting_any_change']==0
result={'all_supported_rubric_sizes':grid,'max_room_in_points_then_language_judge_offset_variance':extrema(f),
    'earlier_bilingual':early_checks,'eight_language_loo':prior_checks,'pilot':pilot_checks,
    'nine_fit_hypothetical_test_repeats':new_results}
(OUT/'reachable_switches.json').write_text(json.dumps(result,indent=2)+'\n')
