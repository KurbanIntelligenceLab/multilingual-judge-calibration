"""Compare raw and corrected cross-language inconsistency against same-language
repeat disagreement. Match task, judge and unordered repeat pair. Contrast both
cross-language directions per pair, using task-clustered descriptive intervals.
"""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
P=OUT.parents[1]
A=P/'acl'/'analysis'
sys.path.insert(0,str(A))
from conservative import Fit,load_cube
from openhands import panel
D=P/'analysis'
old,t,l,j=load_cube(D/'run_level_scores.csv',framework='MetaGPT')
rep,rt,rl,rj=load_cube(D/'archive/results/replication_scores.csv',framework='MetaGPT',repeats=True)
assert l==rl and j==rj
def frozen(mask):
    fit=Fit(old[[k not in rt for k in t]][:,:,mask])
    assert fit.n==45
    r=fit.policies(rep[:,:,:,mask])
    return {k:r[k] for k in ['raw','cbc','two_se']}
def rates(g):
    R,T,L,J=g.shape
    i,j=np.triu_indices(R,1)
    # compare all languages l of repeat i to all languages m of repeat j.
    v=g[i,:,:,None,:]!=g[j,:,None,:,:]
    same=v[:,:,np.eye(L,dtype=bool),:].sum((0,2,3))
    diff=v[:,:,~np.eye(L,dtype=bool),:].sum((0,2,3))
    den=len(i)*L*J
    e=(diff/(L-1)-same)/den*100
    # Independent combinatorial count using per-language pass totals.
    a=g.sum(axis=0)
    match=(a*(R-a)).sum(axis=(1,2))
    b=a.sum(axis=1)
    cross=(b*(R*L-b)).sum(1)-match-(g.sum(2)*(L-g.sum(2))).sum((0,2))
    assert np.array_equal(match,same) and np.array_equal(cross,diff)
    return {'same_count':int(same.sum()),'same_n':T*den,'cross_count':int(diff.sum()),'cross_n':T*den*(L-1),
            'same_pct':float(same.mean()/den*100),'cross_pct':float(diff.mean()/den/(L-1)*100),
            'excess_by_task_pp':e.tolist()}
def summary(pred):
    out={k:rates(g) for k,g in pred.items()}
    raw=np.array(out['raw']['excess_by_task_pp'])
    draws=np.random.default_rng(20261224).integers(0,len(raw),size=(10000,len(raw)))
    for k,a in out.items():
        e=np.array(a['excess_by_task_pp'])
        for s,delta in [('excess',e),('excess_reduction_from_raw',raw-e)]:
            a[s+'_pp']=float(delta.mean())
            a[s+'_paired_task_percentiles']=np.percentile(delta[draws].mean(1),[2.5,97.5]).tolist()
        print(k, a['same_count'],a['same_n'],a['cross_count'],a['cross_n'],*[round(x,3) for x in
           [a['same_pct'],a['cross_pct'],a['excess_pp'],*a['excess_paired_task_percentiles'],
            a['excess_reduction_from_raw_pp'],*a['excess_reduction_from_raw_paired_task_percentiles']]])
    return out
r={}
for tag,drop in [('all',set()),('no_4o',{'GPT-4o'}),('no_Qwen',{'Qwen'}),('neither',{'GPT-4o','Qwen'})]:
    print(tag)
    r[tag]=summary(frozen([i for i,name in enumerate(j)if name not in drop]))
early=pd.read_csv(A/'controls/scores.csv')
arr=np.stack([panel(s.assign(task=s['case']),['English','Spanish'],sorted(early.judge.unique()))[0] for _,s in early.groupby('repeat')])
assert arr.shape==(3,9,2,4)
print('nine bilingual')
r['nine_bilingual']=summary({'raw':arr>25+1e-9})
(OUT/'repeat_control.json').write_text(json.dumps(r,indent=2)+'\n')
