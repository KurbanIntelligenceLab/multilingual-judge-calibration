"""Offline sensitivity analyses for the logged comparison and the fixed-criteria runs."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
P=OUT.parents[1]
A=P/'acl'/'analysis'
sys.path.insert(0,str(A))
from conservative import Fit, dc, load_cube, EPS
from decisions import simultaneous
from openhands import panel
x,t,l,j=load_cube(P/'analysis/task_level_scores.csv')
log=json.loads((OUT/'logged_inputs.json').read_text())
assert not log["logged_variation_across_copies"]
def descriptive(y):
    a,b=np.triu_indices(y.shape[-1],k=1)
    c,d=np.triu_indices(y.shape[-2],k=1)
    g=y[...,a]-y[...,b]
    gaps=g.mean(0)
    r=(gaps.min(0)<-EPS)&(gaps.max(0)>EPS)
    delta=abs(g[:,c,:]-g[:,d,:]).mean((1,2))
    return dict(reversals=int(r.sum()),peak=float(abs(dc(y.mean(0))).max()),mean_pair_gap_shift=float(delta.mean()))
def eval_set(y,cal=None):
    fit=[Fit(np.delete(y,i,axis=0) if cal is None else cal) for i in range(len(y))]
    p=[f.policies(s) for f,s in zip(fit,y)]
    c,d=np.triu_indices(y.shape[-2],k=1)
    out=dict(tasks=len(y),pairs=len(c)*len(y)*y.shape[-1],**descriptive(y))
    for method in ['raw','cbc','two_se']:
        v=np.stack([row[method] for row in p])
        out[method]={'changes':int(np.count_nonzero(v!=(y>25+EPS))),'disagreements':int(np.count_nonzero(v[:,c]!=v[:,d]))}
    out['adjusted_summary']=descriptive(y-np.stack([f.beta for f in fit]))
    return out
def filtered(ids):
    v=x[[k[:2] not in ids for k in t]]
    return dict(exclusions=ids,**eval_set(v),simultaneous=simultaneous(v))
res={key:filtered(log[key]['affected_tasks'] if key!='full' else []) for key in ['full','backticks_on_disk','backticks_as_logged','logged_criteria']}
assert res['full']['reversals']==7 and res['full']['cbc']['changes']==155
raw=pd.read_csv(A/'controls/eight_language_scores.csv',dtype={'task':str})
langs,judges=sorted(raw.language.unique()),sorted(raw.judge.unique())
nine,cases,tasks=panel(raw[raw.panel=='nine'],langs,judges)
pilot,checks,ids=panel(raw[raw.panel=='pilot'],langs,judges)
res['nine_instructions']=eval_set(nine)
res['nine_except_task39']=eval_set(nine[tasks!='39'])
res['pilot_with_nine_fit']=eval_set(pilot,nine)
# A common four-judge panel for an eight-language descriptive comparison.
formal={'GPT-4o (2024-08-06)':'GPT-4o','Claude Sonnet 4.6':'Sonnet','Gemini 3 Flash Preview':'Gemini','GPT-5.4':'GPT-5.4'}
assert set(judges)==set(formal)
archive=x[:,[l.index(s) for s in langs]][:,:,[j.index(formal[s]) for s in judges]]
matched=archive[[[i[:2]for i in t].index(id_) for id_ in tasks]]
res['same_nine_task_ids_archived']=eval_set(matched)
res['same_eight_task_ids_archived']=eval_set(matched[tasks!='39'])
by_label={}
for lab in ['MetaGPT','OpenHands','GPT-Pilot']:
    h,ht,hl,hj=load_cube(P/'analysis/run_level_scores.csv',framework=lab)
    assert (ht,hl,hj)==(t,l,j)
    h=h[:,[l.index(s) for s in langs]][:,:,[j.index(formal[s]) for s in judges]]
    h=h[[[i[:2]for i in t].index(id_) for id_ in tasks]]
    by_label[lab]=eval_set(h)
res['same_nine_task_ids_archived_by_label']=by_label
(OUT/'exclusion_check.json').write_text(json.dumps(res,indent=2)+'\n')
for k,r in res.items():
    if 'raw' in r:print(k, r['reversals'],round(r['peak'],3),r.get('simultaneous',''),r['pairs'],*[r[m]['disagreements']for m in ['raw','cbc','two_se']],round(r['mean_pair_gap_shift'],2),round(r['adjusted_summary']['mean_pair_gap_shift'],2))
for k,r in by_label.items():print(k,r['reversals'],round(r['peak'],3),r['pairs'],*[r[m]['disagreements']for m in ['raw','cbc','two_se']],round(r['mean_pair_gap_shift'],2),round(r['adjusted_summary']['mean_pair_gap_shift'],2))
