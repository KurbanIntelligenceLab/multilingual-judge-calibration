"""Exploratory source-shift check. One frozen archive calibration across both eight-language
OpenHands panels. Exclude ALL twelve evaluation task IDs and two placeholder-only tasks.
Compare refitting on just four matched columns with retaining all six judges in the fit.
"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
P=OUT.parents[1]
A=P/'acl'/'analysis'
sys.path.insert(0,str(A))
from conservative import Fit, load_cube, EPS
from openhands import panel,summarize
data=pd.read_csv(A/'controls/eight_language_scores.csv',dtype={'task':str})
langs,judges=sorted(data.language.unique()),sorted(data.judge.unique())
x,c,t=panel(data[data.panel=='nine'],langs,judges)
y,d,p=panel(data[data.panel=='pilot'],langs,judges)
assert len(set(t)|set(p))==12
ref=pd.read_csv(A/'controls/references.csv').set_index('case').loc[c]
labels=100*ref.satisfied.to_numpy()/ref.total.to_numpy()>25+EPS
old,task,l,j=load_cube(P/'analysis'/'task_level_scores.csv')
assert l==langs
ids=np.array([i[:2]for i in task])
names={'Claude Sonnet 4.6':'Sonnet','Gemini 3 Flash Preview':'Gemini','GPT-4o (2024-08-06)':'GPT-4o'}
ix=[j.index(names.get(a,a))for a in judges]
excl=set(t)|{'04','52'}
def check_source(source,scores,order,case_task,truth=None):
    f=Fit(source)
    sel=ix if source.shape[-1]==6 else list(range(4))
    b,u=f.beta[:,sel],f.se[:,sel]
    raw=scores>25+EPS
    adj=scores-b
    cb=adj>25+EPS
    accept=((scores<25-EPS)&(adj>25+2*u+EPS))|((scores>25+EPS)&(adj<25-2*u-EPS))
    co=raw^accept
    pred={'raw':raw,'cbc':cb,'two_se':co}
    stats=summarize(scores,pred,truth)
    for key,z in pred.items():
        n=z.astype(int)-raw.astype(int)
        signed=n.sum((1,2))
        stats[key]['max_net_correct']=int(abs(signed).sum())
        stats[key]['informative_cases']={case:int(k) for k,case in zip(signed,order) if k}
        stats[key]['affected_task_ids']=sorted(set(case_task[(raw!=z).any((1,2))]))
    return stats
results={}
for n,exclude in [(44,excl),(41,excl|set(p))]:
    fit=old[[i not in exclude for i in ids]]
    assert len(fit)==n
    if n==44:
        v,check,l0,j0=load_cube(A/'controls/archive_scores.csv')
        assert (l0,j0)==(l,j)
        np.testing.assert_allclose(fit,v,atol=1e-7,rtol=0)
    for label,f in [('six',fit),('four',fit[:,:,ix])]:
        key=f'archive{n}_{label}'
        block={'nine':check_source(f,x,c,t,labels)}
        if n==41:
            block['pilot']=check_source(f,y,d,p)
        results[key]=block
        for panelname,s in block.items():
            for rule in ['raw','cbc','two_se']:
                z=s[rule]
                print(key,panelname,rule,z['switches'],z['disagreements'],z.get('matches_assisted_sheet','none'),z['max_net_correct'],z['informative_cases'])
assert [results['archive44_six']['nine'][a]['disagreements']for a in ('raw','cbc','two_se')]==[41,53,45]
(OUT/'archive_transport.json').write_text(json.dumps(results,indent=2)+'\n')
