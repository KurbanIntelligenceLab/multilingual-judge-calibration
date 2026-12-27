"""Task-held-out tests on score cubes. No model calls. Historical labels are used only in a negative control."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[1] / 'analysis'
RES = DATA / 'archive/results'
EPS = 1e-9


def center(x):
    return x-x.mean(-1, keepdims=True)-x.mean(-2, keepdims=True)+x.mean((-1,-2), keepdims=True)


def split_tau(x):
    """All language pairs, tau-b with scores equal to 9 decimals treated as ties."""
    a, b = np.triu_indices(x.shape[-1], 1)
    d = (x[..., a]-x[..., b])
    d = np.where(abs(d)<EPS, 0, np.sign(d))
    i, j = np.triu_indices(x.shape[-2], 1)
    lengths = np.sqrt((d*d).sum(-1))
    with np.errstate(invalid='ignore',divide='ignore'):
        taus = (d[...,i,:]*d[...,j,:]).sum(-1)/(lengths[...,i]*lengths[...,j])
    return np.nanmean(taus,axis=-1)


def disagreement(y, gate=25):
    i,j = np.triu_indices(y.shape[-2],1)
    p = y > gate+EPS
    return p[...,i,:]!=p[...,j,:]


def decisions(y,z,gate=25):
    d,e = disagreement(y, gate),disagreement(z, gate)
    return dict(n=d.size,raw=int(d.sum()),adjusted=int(e.sum()),
                resolved=int((d & ~e).sum()),introduced=int((~d & e).sum()),
                scores_flipped=int(((y>gate+EPS)!=(z>gate+EPS)).sum()),
                per_judge_before=d.sum((0,1)).tolist(),per_judge_after=e.sum((0,1)).tolist())


def offset(y):
    m = (y.sum(0)-y)/(len(y)-1)
    return center(m)


def spread(y):
    return 100*np.ptp((y>25+EPS).mean(0),axis=0).mean()


def resample(y):
    # Same split stream on every subset, with all 55 task IDs kept together across cells.
    rng = np.random.default_rng(7)
    raw, corr, diffs, retained = [], [], [], []
    for _ in range(1000):
        ids = rng.integers(0,55,55)
        for _ in range(8):
            rng.permutation(6)
        x = y[np.bincount(ids,minlength=55)==0]
        b = center(y[ids].mean(0))
        raw.append(x.mean(0))
        corr.append(x.mean(0)-b)
        diffs.append(100*(disagreement(x).mean()-disagreement(x-b).mean()))
        q = center(x.mean(0))
        retained.append((q*b).sum()/(b*b).sum())
    def summ(a):
        return [float(np.mean(a)), *np.percentile(a,[2.5,97.5]).tolist()]
    return dict(tau_raw=summ(split_tau(np.array(raw))),tau_cbc=summ(split_tau(np.array(corr))),
                disagreement_reduction_pp=summ(diffs),projection=summ(retained))


def analyze(y,judges,languages,bootstrap=True):
    m = y.mean(0)
    a,b = np.triu_indices(len(judges),1)
    gaps = m[:,a]-m[:,b]
    r = (gaps.max(0)>EPS)&(gaps.min(0)<-EPS)
    z = y-offset(y)
    def gap_drift(v):
        i,j = np.triu_indices(len(languages),1)
        d = v[:,:,a]-v[:,:,b]
        return np.abs(d[:,i]-d[:,j]).mean((1,2))
    d,e=gap_drift(y),gap_drift(z)
    report=dict(judges=judges,languages=languages,tasks=len(y),
                reversals=int(r.sum()),pairs=len(r),peak=float(abs(center(m)).max()),
                means=m.tolist(),beta=center(m).tolist(),zero_rates=(y==0).mean((0,1)).tolist(),
                raw_pass_rate=(y>25+EPS).mean(0).tolist(),
                drift=[float(d.mean()),float(e.mean()),int((d-e>EPS).sum())],
                gates={str(g):decisions(y,z,g) for g in (10,25,50)})
    if bootstrap:
        report['splits']=resample(y)
    return report


def simultaneous(y):
    # A common half-width for every language-specific pairwise judge gap.
    # The max absolute deviation preserves dependence within each task.
    i,j=np.triu_indices(y.shape[-1],1)
    gaps=(y[:,:,i]-y[:,:,j])
    g=gaps.mean(0)
    delta=np.random.default_rng(316).multinomial(len(y),[1/len(y)]*len(y),size=10000)/len(y)
    ranges=(delta @ (gaps-g).reshape(len(y),-1))
    v=float(np.percentile(np.abs(ranges).max(1),95))
    durable=(g.max(0)>v)&(g.min(0)<-v)
    return dict(radius=v,n=int(durable.sum()),pairs=[[int(i[k]),int(j[k])] for k in np.where(durable)[0]])


def repeat_check(df,table):
    orig=pd.read_csv(DATA/'run_level_scores.csv').query("framework=='MetaGPT'")
    order=sorted(df.task.unique())
    base=orig.pivot(index='task',columns=['language','backbone'],values='score').reindex(columns=table.columns)
    fit=center(base.loc[~base.index.isin(order)].values.reshape(45,8,6).mean(0))
    r=np.stack([df[df.repeat==i].pivot(index='task',columns=['language','evaluator'],values='score')
                .reindex(index=order,columns=table.columns).values.reshape(10,8,6) for i in range(3)])
    assert np.isfinite(base.values).all() and np.isfinite(r).all()
    old=base.loc[order].values.reshape(10,8,6)
    draw=np.random.default_rng(20261121).integers(0,10,size=(10000,10))
    delta=[]
    out={'mean_cell_sd':float(r.std(axis=0,ddof=1).mean())}
    for label,x in [('original',old),('mean',r.mean(0))]+[(f'run_{i+1}',v) for i,v in enumerate(r)]:
        z=x-fit
        d=disagreement(x).mean((1,2))-disagreement(z).mean((1,2))
        coefs=(center(x)*fit).sum((1,2))/(fit*fit).sum()
        delta.append(coefs)
        out[label]=dict(counts=decisions(x,z),spread=[float(spread(x)),float(spread(z))],
                        tau=[float(split_tau(x.mean(0))),float(split_tau(z.mean(0)))],
                        reduction_pp=100*float(d.mean()),
                        conditional_interval_pp=(100*np.percentile(d[draw].mean(1),[2.5,97.5])).tolist())
    dc=delta[1]-delta[0]
    out['change_in_projection']=[float(dc.mean()),*np.percentile(dc[draw].mean(1),[2.5,97.5]).tolist()]
    return out


def main():
    df=pd.read_csv(DATA/'task_level_scores.csv')
    tbl=df.pivot(index='task',columns=['language','backbone'],values='score').sort_index().sort_index(axis=1)
    y=tbl.values.reshape(55,8,6)
    assert np.isfinite(y).all()
    raw=pd.read_csv(DATA/'run_level_scores.csv')
    assert len(raw)==7920 and not raw.duplicated(['task','framework','language','backbone']).any()
    np.testing.assert_allclose(raw.pivot_table(index='task',columns=['language','backbone'],values='score').values,tbl.values,atol=EPS)
    L=sorted(df.language.unique()); J=sorted(df.backbone.unique())
    result={}
    for name,js,ls in [('all',J,L),('no_4o',[j for j in J if j!='GPT-4o'],L),
                      ('no_qwen',[j for j in J if j!='Qwen'],L),
                      ('neither',[j for j in J if j not in ['GPT-4o','Qwen']],L),
                      ('en_es',['GPT-4o','GPT-5.4','Sonnet','Gemini'],['English','Spanish']),
                      ('en_es_3',['GPT-5.4','Sonnet','Gemini'],['English','Spanish']),
                      ('earlier',J,['English','Arabic','Turkish','Chinese','Hindi']),
                      ('added',J,['Japanese','Spanish','Swahili'])]:
        v=y[:,[L.index(l) for l in ls]][:,:,[J.index(j) for j in js]]
        result[name]=analyze(v,js,ls)
    result['literal_check']=analyze(y[[i for i,t in enumerate(tbl.index) if int(t[:2]) not in [9,21,29,52]]],J,L,False)
    result['omit_trace_task']=analyze(y[[not t.startswith('39_') for t in tbl.index]],J,L,False)
    # Negative control only. These historical ratings refer to unverified workspaces.
    labels=pd.read_csv(DATA/'archive/data/human_gold.csv')
    assert len(labels)==1098 and labels.satisfied.dtype==bool
    keep=~tbl.index.str.startswith('52_')
    ref=labels.groupby('task').satisfied.mean().loc[tbl.index[keep]].values[:,None,None]*100
    a=y[keep]
    adjusted=a-offset(a)
    result['unmatched_reference_diagnostic']={}
    for label,v in [('ids',ref),('reverse_ids',ref[::-1]),('all_zero',0*ref),('all_hundred',100+0*ref)]:
        result['unmatched_reference_diagnostic'][label]={
            'mse_decrease':float(np.mean((a-v)**2-(adjusted-v)**2)),
            'mae':[float(abs(z-v).mean()) for z in [a,adjusted]],
            'gate':[float(((z>25+EPS)==(v>25+EPS)).mean()) for z in [a,adjusted]]}
    assert np.ptp([r['mse_decrease'] for r in result['unmatched_reference_diagnostic'].values()])<EPS
    result['simultaneous']=simultaneous(y)
    train=(y.sum(0)-y)/(len(y)-1)
    shift=train.mean(2,keepdims=True)-train.mean((1,2),keepdims=True)
    result['loto_methods']={}
    for m,b in [('raw',0.),('shared',shift),('cbc',center(train)),('cell',center(train)+shift)]:
        result['loto_methods'][m]={str(g):decisions(y,y-b,g) for g in [10,25,50]}
    cases=pd.read_csv(OUT/'controls/scores.csv')
    v=cases[(cases.case=='POH-C')&(cases.judge=='GPT-4o')]
    f=center(y[[int(t[:2]) not in (4,21,30,39,44,52,54) for t in tbl.index]].mean(0))
    result['task54']={}
    for lang,s in v.groupby('language'):
        m=float((100*s.satisfied/s.total).mean())
        result['task54'][lang]=[m,float(m-f[L.index(lang),J.index('GPT-4o')])]
    assert len(v)==6
    check=pd.read_csv(OUT/'controls/task39.csv')
    fit=center(y[[int(t[:2])!=39 for t in tbl.index]].mean(0))
    for r in check.itertuples():
        j={'Claude Sonnet 4.6':'Sonnet','Gemini 3 Flash Preview':'Gemini'}.get(r.judge,r.judge)
        assert abs(r.archive_offset-fit[L.index(r.language),J.index(j)])<EPS
    repeat_scores=pd.read_csv(RES/'replication_scores.csv')
    result['replication']=repeat_check(repeat_scores,tbl)
    # A single missing criterion. The stored 0/2 is also 0/3 if unsatisfied.
    mask=(repeat_scores.task.str.startswith('51_') & (repeat_scores.language=='Hindi') &
          (repeat_scores.evaluator=='Qwen') & (repeat_scores.repeat==0))
    assert mask.sum()==1 and repeat_scores.loc[mask,'score'].item()==0
    repeat_scores.loc[mask,'score']=100/3
    result['missing_criterion_satisfied']=repeat_check(repeat_scores,tbl)
    assert result['replication']['mean']['counts']['adjusted']==221
    assert result['en_es']['gates']['25']['adjusted']==40
    assert result['all']['gates']['25']['adjusted']==1340
    # Check whether a gate-change flag detects another-language disagreement, compared with
    # looking just as often at scores nearest the threshold for each judge. Fractional ties.
    def flag(v,b):
        risk=disagreement_per_score(v)
        f=(v>25+EPS)!=(v-b>25+EPS)
        total=0.
        for j,k in enumerate(f.sum((0,1))):
            if k==0: continue
            proximity=abs(v[:,:,j]-25).round(9)
            cut=np.sort(proximity.ravel())[k-1]
            total+=risk[:,:,j][proximity<cut].sum()+(k-(proximity<cut).sum())*risk[:,:,j][proximity==cut].mean()
        return dict(n=int(f.sum()),base=float(risk.mean()),cbc=float(risk[f].mean()),threshold=float(total/f.sum()))
    def disagreement_per_score(v):
        g=v>25+EPS
        return (g[:,:,None,:]!=g[:,None,:,:]).sum(2)/(v.shape[1]-1)
    result['triage_archive']=flag(y,offset(y))
    df_rep=pd.read_csv(RES/'replication_scores.csv').rename(columns={'evaluator':'backbone'})
    fit=center(raw[(raw.framework=='MetaGPT')&(~raw.task.isin(df_rep.task))].pivot(
        index='task',columns=['language','backbone'],values='score').reindex(columns=tbl.columns).values.reshape(45,8,6).mean(0))
    data=[frame.pivot(index='task',columns=['language','backbone'],values='score').reindex(columns=tbl.columns)
          .sort_index().values.reshape(10,8,6) for _,frame in df_rep.groupby('repeat')]
    result['triage_repeat']=[flag(v,fit) for v in [*data,np.mean(data,axis=0)]]
    beta=center(y.mean(0))
    result['transforms']={}
    for name,v,inv in [('linear',y,lambda x:x),('arcsine',np.arcsin(np.sqrt(y/100)),lambda x:100*np.sin(np.clip(x,0,np.pi/2))**2),
                       ('logit',logit(np.clip(y/100,1e-4,1-1e-4)),lambda x:100*expit(x))]:
        b=center(v.mean(0))
        result['transforms'][name]=dict(rho=float(spearmanr(b.ravel(),beta.ravel()).statistic),
             flips=int(((b*beta<0)&(abs(beta)>=1)&(abs(b)>EPS)).sum()),
             in_sample_spread=float(spread(inv(v-b))),loto=decisions(y,inv(v-offset(v))))
    parse=pd.read_csv(RES/'parse_failure_cells.csv')
    valid=parse.satisfied_tag+parse.unsatisfied_tag
    assert np.all((valid+parse['empty']+parse.failed_step+parse.missing_tag+parse.both_tags)==parse.n_requirements)
    result['parse']=dict(total=int(parse.n_requirements.sum()),valid=int(valid.sum()),
        qwen_empty=int(parse[parse.backbone=='Qwen']['empty'].sum()),
        qwen_valid=valid[parse.backbone=='Qwen'].tolist())
    (OUT/'decisions.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
    for n,v in result.items():
        if 'gates' in v:
            g=v['gates']['25']
            print(n,v['reversals'],round(v['peak'],3),g['raw'],g['adjusted'],g['resolved'],g['introduced'],v.get('splits',{}).get('disagreement_reduction_pp'))
    print(result['simultaneous'],result['replication']['change_in_projection'])


if __name__=='__main__':
    main()
