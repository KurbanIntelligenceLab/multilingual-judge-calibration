"""Recompute the margin and offsets on every training set. Offline sensitivity only.
No duplicated tasks in training. No later scores in any archive fit.
"""
from pathlib import Path
import sys,json
import numpy as np
OUT=Path(__file__).resolve().parent
P=OUT.parents[1]
A=P/'acl'/'analysis'
sys.path.insert(0,str(A))
from conservative import load_cube,dc,EPS
def counts(v):
    k=v.sum(-2)
    return (k*(v.shape[-2]-k)).sum(axis=-1)
def stats(train,test):
    b=dc(train).mean(0)
    se=dc(train).std(0,ddof=1)/np.sqrt(len(train))
    return compute(b,se,test)
def compute(b,se,x):
    raw=x>25+EPS
    y=x-b
    standard=y>25+EPS
    def guarded(m):
        return raw ^ (((x<25-EPS)&(y>25+m+EPS))|((x>25+EPS)&(y<25-m-EPS)))
    policies={'raw':raw,'cbc':standard,'one_se':guarded(se),'two_se':guarded(2*se),
              'common_margin':guarded(2*np.median(se,axis=(-2,-1),keepdims=True))}
    return {k:np.column_stack([counts(p),np.sum(p!=raw,axis=(-1,-2))])for k,p in policies.items()}
def leave_one_out(y):
    q=dc(y)
    n=len(y)-1
    b=(q.sum(0)-q)/n
    ss=(q*q).sum(0)-q*q-n*b*b
    se=np.sqrt(np.maximum(ss,0)/(n*(n-1)))
    return {k:v.sum(0) for k,v in compute(b,se,y).items()}
def summary(a):
    pair_den=len(a)*6*28
    v=leave_one_out(a)
    return dict(N_pairs=pair_den,**{k:dict(disagreement=int(c),changes=int(s),reduction_pp=float((v['raw'][0]-c)*100/pair_den))for k,(c,s) in v.items()})
def repeated_folds(y,r=500):
    rows=[]
    rng=np.random.default_rng(20261224)
    for _ in range(r):
        total={}
        for test in np.array_split(rng.permutation(len(y)),5):
            fit=np.delete(y,test,axis=0)
            for key,v in stats(fit,y[test]).items():
                total[key]=total.get(key,0)+v.sum(0)
        rows.append(total)
    return rows
def aggregate(obs,size):
    r={}
    for k in obs[0]:
        counts=np.stack([s[k] for s in obs])
        raw=np.stack([s['raw'] for s in obs])
        change=100*(raw[:,0]-counts[:,0])/(size*6*28)
        r[k]=dict(changes=float(counts[:,1].mean()),mean_reduction_pp=float(change.mean()),
            quantile_025_975=np.percentile(change,[2.5,97.5]).tolist(),
            min_max=[float(change.min()),float(change.max())],better=int((change>0).sum()))
    return r
d=P/'analysis'
x,t,l,j=load_cube(d/'task_level_scores.csv')
labels={}
for z in ['MetaGPT','OpenHands','GPT-Pilot']:
    a,ta,la,ja=load_cube(d/'run_level_scores.csv',framework=z)
    assert (ta,la,ja)==(t,l,j)
    labels[z]=a
np.testing.assert_allclose(np.stack(list(labels.values())).mean(0),x)
res={'archive_mean':summary(x),'individual_labels':{k:summary(v)for k,v in labels.items()}}
for name,summary_ in [('archive',res['archive_mean']),*res['individual_labels'].items()]:
    print(name, [(k,v['disagreement'],v['changes']) for k,v in summary_.items()if k!='N_pairs'])
assert res['archive_mean']['two_se']['disagreement']==1342
deleted=[leave_one_out(np.delete(x,i,axis=0))for i in range(55)]
res['removing_one_task_and_refitting_on_53']=aggregate(deleted,54)
res['fivefold_500_partitions']=aggregate(repeated_folds(x),55)
for key in ['removing_one_task_and_refitting_on_53','fivefold_500_partitions']:
    for method in ['cbc','two_se','common_margin']:
        print(key,method,res[key][method])
(OUT/'refit_check.json').write_text(json.dumps(res,indent=2)+'\n')
