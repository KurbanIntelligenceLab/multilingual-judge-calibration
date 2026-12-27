"""Offline audit of English requirement text in archived DevAI code. Run from any path.
Scoring masks change the estimand and the discreteness of scores. They do not change
the evidence any historical judge saw. No source text is written to the extracts. Optional --extract requires BENCHMARK_ROOT.
"""
from pathlib import Path
from collections import Counter
import ast, json, hashlib
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
A=OUT.parents[1]
import os
BASE=Path(os.environ.get('BENCHMARK_ROOT','benchmark_tests'))
DS=A/'analysis'
MAP={'GPT-4o':'gpt-4o','GPT-5.4':'gpt-5.4','Sonnet':'claude-sonnet-4.6','Gemini':'gemini-3-flash-preview','Qwen':'qwen3.5-9b','DeepSeek':'deepseek-v3.2'}
EPS=1e-9
def load(f):
    return json.loads(f.read_text(encoding='utf-8'))
def digest(d):
    data=[(f.relative_to(d).as_posix(),hashlib.sha256(f.read_bytes()).hexdigest()) for f in sorted(d.rglob('*')) if f.is_file()]
    return hashlib.sha256(json.dumps(data,separators=(',',':')).encode()).hexdigest()
def extract():
    scores=pd.read_csv(DS/'run_level_scores.csv')
    assert len(scores)==7920 and not scores.duplicated(['language','backbone','task','framework']).any()
    prov=pd.read_csv(A/'acl/analysis/provenance/workspaces.csv').query("framework=='OpenHands'").set_index('task')
    source=BASE/'gpt-4o/English/OpenHands'
    masks={}; originals={}; stats={}
    copied=[]
    for f in sorted((source/'devai/instances').glob('*.json')):
        t=f.stem
        disk=load(f)['requirements']
        req=load(source/'judgment/OpenHands/agent_as_a_judge/gray_box'/f.name)['requirements']
        originals[t]=[r['criteria'] for r in req]
        stats[t]=[r['criteria'] for r in disk]
        assert [r['requirement_id'] for r in req]==list(range(len(req)))
        d=source/'workspaces/OpenHands'/t
        assert prov.loc[int(t[:2]),'workspace_digest']==digest(d),t
        txt=set()
        files=0
        for p in d.rglob('*.py'):
            s=p.read_text(encoding='utf8',errors='replace')
            if 'REQUIREMENT_CRITERIA' not in s: continue
            for n in ast.parse(s).body:
                if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='REQUIREMENT_CRITERIA':
                    # Parse string constants only. Never import a workspace.
                    txt.update(ast.literal_eval(n.value));files+=1
        flags=[r['criteria'] in txt for r in req]
        assert not all(flags)
        masks[t]=flags
        copied.append(dict(task_id=t[:2],n=len(req),n_exact=sum(flags),files_with_list=files,
                           n_exact_current_instance=sum(r['criteria'] in txt for r in disk),
                           instance_differs=int(stats[t]!=originals[t]),
                           code_strings_without_exact_match=len(txt-set(r['criteria']for r in req))))
    pd.DataFrame(copied).to_csv(OUT/'criteria_inventory.csv',index=False)
    counts=Counter()
    out=[]
    for row in scores.itertuples():
        t,j,l,f=row.task,row.backbone,row.language,row.framework
        flags=masks[t]
        path=BASE/MAP[j]/l/f/'judgment'/f/'agent_as_a_judge/gray_box'/(t+'.json')
        d=load(path)
        assert [r['requirement_id'] for r in d['requirements']]==list(range(len(flags))),path
        if l=='English':
            assert [r['criteria'] for r in d['requirements']]==originals[t],path
            counts['english_records_different_from_current_instance']+=int(originals[t]!=stats[t])
        seq=d['judge_stats']
        assert [x['requirement_index'] for x in seq]==list(range(len(flags))),path
        assert all(type(x['satisfied']) is bool for x in seq),path
        assert all(r['criteria']==v['criteria'] for r,v in zip(d['requirements'],seq)),path
        sat=[x['satisfied']for x in seq]
        assert abs(100*sum(sat)/len(flags)-row.score)<1e-7,(path,sat,row.score)
        counts['n_records']+=1
        counts['n_verdicts']+=len(flags)
        mentions=sum('REQUIREMENT_CRITERIA' in str(x['llm_stats']['reason']) for x in seq)
        counts['verdicts_referencing_array']+=mentions
        counts['verdicts_referencing_notes']+=sum('requirement_notes' in str(x['llm_stats']['reason']) for x in seq)
        out.append(dict(task=t[:2],language=l,judge=j,framework=f,mentions=mentions,exact_n=sum(flags),other_n=len(flags)-sum(flags),
                exact_satisfied=sum(x for x,y in zip(sat,flags)if y),other_satisfied=sum(x for x,y in zip(sat,flags) if not y)))
    pd.DataFrame(out).to_csv(OUT/'criteria_counts.csv',index=False)
    print(counts)
    return dict(counts)
def dc(x):
    return x-x.mean(-1,keepdims=True)-x.mean(-2,keepdims=True)+x.mean((-1,-2),keepdims=True)
def analyze():
    f=pd.read_csv(OUT/'criteria_counts.csv')
    inv=pd.read_csv(OUT/'criteria_inventory.csv')
    assert (f.mentions.between(0,f.exact_n+f.other_n)).all()
    assert len(f)==7920 and f.mentions.sum()==5749 and (f.exact_n+f.other_n).sum()==52560
    assert not f.duplicated(['task','language','judge','framework']).any()
    assert f.groupby('task').size().eq(144).all()
    assert f.exact_n.eq(f.task.map(inv.set_index('task_id').n_exact)).all()
    assert (f.exact_n+f.other_n).eq(f.task.map(inv.set_index('task_id').n)).all()
    res=dict(unique_tasks=len(inv),total_english_criteria=int(inv.n.sum()),exact_matches=int(inv.n_exact.sum()),
        exact_against_disk=int(inv.n_exact_current_instance.sum()),disk_mismatch_tasks=inv.loc[inv.instance_differs==1,'task_id'].tolist(),
        files_with_list=int(inv.files_with_list.sum()),tasks_with_match=int((inv.n_exact>0).sum()),
        unmatched_code_strings=int(inv.code_strings_without_exact_match.sum()))
    panels={}
    for label,what,filter_mixed in [('original_55','both',False),('unmatched_55','other',False),('original_52','both',True),('unmatched_52','other',True),('exact_52','exact',True)]:
        z=f[f.exact_n>0].copy() if filter_mixed else f.copy()
        if what=='both':
            z['score']=100*(z.exact_satisfied+z.other_satisfied)/(z.exact_n+z.other_n)
        else:
            z['score']=100*z[what+'_satisfied']/z[what+'_n']
        a=z.groupby(['task','language','judge']).score.mean().unstack(['language','judge']).sort_index(axis=1)
        lang=list(a.columns.get_level_values('language').unique())
        model=list(a.columns.get_level_values('judge').unique())
        y=a.to_numpy().reshape(-1,len(lang),len(model))
        assert np.isfinite(y).all()
        if label=='original_55':
            ref=pd.read_csv(DS/'task_level_scores.csv').pivot(index='task',columns=['language','backbone'],values='score').sort_index().sort_index(axis=1)
            np.testing.assert_allclose(y,ref.to_numpy().reshape(y.shape),atol=1e-10,rtol=0)
        pairs=[]
        for j in range(len(model)):
            for k in range(j):
                g=y.mean(0)[:,j]-y.mean(0)[:,k]
                if g.min()<-EPS and g.max()>EPS:pairs.append([model[j],model[k]])
        gap=y.mean(0)[:,model.index('GPT-4o')]-y.mean(0)[:,model.index('GPT-5.4')]
        zi=dc(y)
        b=(zi.sum(0)-zi)/(len(y)-1)
        u=np.stack([np.delete(zi,i,axis=0).std(0,ddof=1)/np.sqrt(len(y)-1) for i in range(len(y))])
        raw=y>25+EPS
        cbc=y-b>25+EPS
        cons=np.where(raw,y-b>=25-2*u-EPS,(y<25-EPS)&(y-b>25+2*u+EPS))
        i,j=np.triu_indices(len(lang),1)
        panels[label]=dict(tasks=len(y),criterion_count=int(inv.loc[inv.n_exact>0 if filter_mixed else inv.n>=0,{'both':'n','exact':'n_exact','other':'n'}[what]].sum()-(inv.n_exact.sum() if what=='other' else 0)),
            pair_denominator=len(y)*len(model)*len(i),reversals=len(pairs),which=pairs,
            en_gap=float(gap[lang.index('English')]),es_gap=float(gap[lang.index('Spanish')]),
            spanish_4o_interaction=float(zi.mean(0)[lang.index('Spanish'),model.index('GPT-4o')]),
            decisions=raw.size,raw_ties=int((abs(y-25)<EPS).sum()),counts={
               name:dict(disagree=int((d[:,i,:]!=d[:,j,:]).sum()),changes=int((raw!=d).sum()))for name,d in [('raw',raw),('cbc',cbc),('conservative',cons)]})
    return {**res,'panels':panels}
if __name__=='__main__':
    import sys
    if '--extract' not in sys.argv:
        ref=json.loads((OUT/'criteria_summary.json').read_text(encoding='utf8'))
        assert ref.pop('extract')['verdicts_referencing_array']==5749
        assert analyze()==ref
        print('Verified all criterion-count panels.')
    else:
        results=dict(extract=extract(),**analyze())
        print({k:v for k,v in results.items() if k!='panels'})
        for label,p in results['panels'].items():
            print(label,{k:p[k] for k in ('criterion_count','reversals','en_gap','es_gap','spanish_4o_interaction','counts')})
        (OUT/'criteria_summary.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')
