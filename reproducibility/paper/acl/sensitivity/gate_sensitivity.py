"""Exploratory controls for a strict gate. Independent arithmetic on saved tables.
Equal-budget checks use the number of switches on test scores. These are descriptive.
No labels, network access, or optimized hyperparameters.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from itertools import combinations
OUT=Path(__file__).resolve().parent
P=OUT.parents[1]
D=P/'analysis'
eps=1e-9
def reshape(df):
    j='backbone' if 'backbone'in df else 'evaluator'
    v=df.pivot(index='task',columns=['language',j],values='score').sort_index().sort_index(axis=1)
    assert v.notna().all().all()
    return v.to_numpy().reshape(-1,8,6),sorted(df[j].unique())
def dc(y):
    return y-y.mean(-1,keepdims=True)-y.mean(-2,keepdims=True)+y.mean((-1,-2),keepdims=True)
def run(y,ref=None,cut=25):
    n=len(y)
    if ref is None:
        q=np.stack([np.delete(y,k,axis=0) for k in range(n)])
    else:
        q=np.broadcast_to(ref,(n,)+ref.shape)
    z=dc(q)
    b=z.mean(1)
    se=z.std(axis=1,ddof=1)/np.sqrt(z.shape[1])
    primary=y>cut+eps
    corrected=y-b>cut+eps
    movable=abs(y-cut)>eps
    d=abs(y-b-cut)
    tie_protected=(primary!=corrected)&movable
    vetoed=~tie_protected | (d<=2*se+eps)
    cons=~vetoed
    def common(m):
        return np.where(tie_protected & (d>m+eps),corrected,primary)
    def count(s):
        return dict(disagreements=int((s.sum(1)*(y.shape[1]-s.sum(1))).sum()),changes=int((primary!=s).sum()))
    common_margin=2*np.median(se,axis=(1,2),keepdims=True)
    norm=(b**2).sum((1,2),keepdims=True)
    shrink=np.maximum(0,1-(se**2).sum((1,2),keepdims=True)/np.maximum(norm,1e-14))
    cell=q.mean(1)-q.mean((1,2))[:,None,:]
    out={'pairs':int(combinations_count(y)), 'strict_gate':cut,
        'raw':count(primary),'cbc':count(corrected),'cell':count(y-cell>cut+eps),
        'shrunk':count(y-shrink*b>cut+eps),
        'common_margin':count(common(common_margin)),
        'cons':count(np.where(cons,corrected,primary))}
    # On this batch, choose exactly as many protected-tie CBC switches as
    # Conservative CBC, favoring the largest corrected distance past the gate.
    # No access to resulting disagreements. This is not a prospective threshold.
    k=int(cons.sum())
    if k:
        # Require all corrected values to cross strictly to avoid ambiguous score equality.
        candidates=tie_protected & (d>eps)
        key=d.round(9)
        threshold=sorted(key[candidates],reverse=True)[k-1]
        high=candidates&(key>threshold)
        ties=np.flatnonzero(candidates&(key==threshold))
        choices=int(k-high.sum())
        assert len(ties)<20
        values=[]
        for choice in combinations(ties,choices):
            selected=high.copy()
            selected.flat[list(choice)]=True
            assert selected.sum()==k
            values.append(count(np.where(selected,corrected,primary))['disagreements'])
        out['equal_budget_descriptive']={'threshold':float(threshold),'switches':k,
            'ties':int(len(ties)),'take':choices,'allocations':len(values),'mean_disagreement_count':float(np.mean(values)),
            'range':[min(values),max(values)]}
    return out
def combinations_count(y):
    return len(y)*y.shape[-1]*y.shape[1]*(y.shape[1]-1)//2
x,j=reshape(pd.read_csv(D/'task_level_scores.csv'))
rr=pd.read_csv(D/'archive/results/replication_scores.csv').query("framework=='MetaGPT'")
arch=pd.read_csv(D/'run_level_scores.csv').query("framework=='MetaGPT'")
ref,jj=reshape(arch[~arch.task.isin(rr.task)])
assert jj==j and len(ref)==45
r=[]
for label,t in rr.groupby('repeat'):
    v,jj=reshape(t)
    assert jj==j and len(v)==10
    r.append(v)
r=np.stack(r)
q={}
for label,subset in {'all':j,'omit_GPT4o':[s for s in j if s!='GPT-4o'],'omit_Qwen':[s for s in j if s!='Qwen'],'omit_both':[s for s in j if s not in ['GPT-4o','Qwen']]}.items():
    cols=[j.index(s)for s in subset]
    q[label]={}
    for cut in (10,25,50):
        a=x[:,:,cols]
        b=ref[:,:,cols]
        e=r[:,:,:,cols]
        block={'archive':run(a,cut=cut),'later_pooled':run(e.mean(0),b,cut),
               'later_separate':[run(t,b,cut) for t in e]}
        q[label][str(cut)]=block
        if label in ['all','omit_GPT4o']:
            for k in ('archive','later_pooled'):
                w=block[k]
                print(label,cut,k, *[str(w[m]['disagreements'])+'/'+str(w[m]['changes']) for m in ('raw','cbc','shrunk','cell','common_margin','cons')],w.get('equal_budget_descriptive',{}).get('range'))
evidence=json.loads((OUT/'decision_audit.json').read_text())
for s in ['archive','later_pooled']:
    for key,tag in [('cbc','cbc'),('cons','two_se'),('cell','cell_centering'),('common_margin','common_margin')]:
        t=q['all']['25'][s][key]; c=evidence[s]['methods'][tag]
        assert (t['disagreements'],t['changes'])==(c['disagree'],c['flips'])
(OUT/'gate_sensitivity.json').write_text(json.dumps(q,indent=2)+'\n')
