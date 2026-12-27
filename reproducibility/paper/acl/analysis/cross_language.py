"""Cross-language comparison of pointwise response scores.

No reference preference is used to estimate offsets. Retain all rows for one
prompt in the same fold. Evaluate both directions for each pair of languages.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
INPUT = OUT/'preference'
EPS = 1e-9


def read():
    f = pd.read_csv(INPUT/'pairs.csv')
    assert not f.duplicated(['item_id','language','judge']).any()
    assert f.groupby('item_id').prompt_group.nunique().max()==1
    meta=f.groupby('item_id')[['prompt_group','subset']].first().sort_index()
    langs,judges=sorted(f.language.unique()),sorted(f.judge.unique())
    cols=pd.MultiIndex.from_product([['chosen','rejected'],langs,judges])
    scores=f.pivot(index='item_id',columns=['language','judge'],values=['chosen','rejected']).reindex(index=meta.index,columns=cols)
    x=scores.values.reshape(-1,2,len(langs),len(judges))
    assert x.shape==(2000,2,7,5)
    return x,meta,langs,judges


def held_out_mean(x,group):
    """Mean on other prompts. x has one row per item. Missing values optional."""
    sums=np.zeros((group.max()+1,)+x.shape[1:])
    n=np.zeros_like(sums)
    np.add.at(sums,group,np.nan_to_num(x))
    np.add.at(n,group,np.isfinite(x))
    return (sums.sum(0)-sums[group])/(n.sum(0)-n[group])


def methods(x,group):
    # The unordered average is invariant to swapping a pair's labels.
    mu=held_out_mean(x.mean(1),group)
    per=mu-mu.mean(1,keepdims=True)
    shared=per.mean(2,keepdims=True)
    beta=per-shared
    np.testing.assert_allclose(beta.sum(1),0,atol=1e-10)
    np.testing.assert_allclose(beta.sum(2),0,atol=1e-10)
    sd=np.sqrt(held_out_mean((x*x).mean(1),group)-mu**2)
    assert sd.min()>0
    # Mid-distribution function: training mass below score + half mass at it.
    mid=np.zeros_like(x)
    for k in range(1,6):
        z=(x<k)+.5*(x==k)
        z[np.isnan(x)]=np.nan
        mid+=np.where(x==k,held_out_mean(z.mean(1),group)[:,None],0.)
    mid[~np.isfinite(x)]=np.nan
    return {'raw':x, 'shared':x-shared[:,None], 'cbc':x-beta[:,None],
            'cell':x-per[:,None],'standardized':(x-mu[:,None])/sd[:,None],'percentile':mid}


def score(d):
    return np.where(np.isnan(d),np.nan,(d>EPS)+.5*(np.abs(d)<=EPS))


def evaluate(x,meta,langs,judges,detail=False):
    groups=meta.prompt_group.to_numpy()
    i,j=np.where(~np.eye(len(langs),dtype=bool))
    out={'n_items':len(x),'n_prompts':len(set(groups)),'subsets':meta.subset.value_counts().to_dict()}
    rows={}
    paired={}
    original=x[:,0,i]-x[:,1,j]
    valid=np.isfinite(original)
    group_index=np.unique(groups,return_inverse=True)[1]
    den=np.bincount(group_index)
    # Paired percentile bootstrap of performance on fixed predictions.
    rng=np.random.default_rng(20261223)
    w=rng.multinomial(len(den),np.full(len(den),1/len(den)),size=5000) if detail else None
    for method,z in methods(x,groups).items():
        margins=z[:,0,i]-z[:,1,j]
        r=score(margins)
        within=score(z[:,0]-z[:,1])
        assert np.array_equal(within,score(x[:,0]-x[:,1]),equal_nan=True)
        assert np.array_equal(valid,np.isfinite(margins))
        item=np.nanmean(r,axis=(1,2))
        paired[method]=item
        vals={'agreement':float(item.mean()),'within':float(np.nanmean(within)),
              'strict':float(np.nanmean(np.where(valid,margins>EPS,np.nan))),
              'ties':float((abs(margins[valid])<=EPS).mean())}
        if detail:
            improvement=item-paired['raw']
            vals['gain_interval']=(np.percentile((w@np.bincount(group_index,weights=improvement))/(w@den),[2.5,97.5])).tolist()
            vals['subset_means']={s:float(item[meta.subset==s].mean()) for s in meta.subset.unique()}
            vals['judge_means']=dict(zip(judges,np.mean(r,axis=(0,1)).tolist()))
            vals['ordered_language_means']=np.mean(r,axis=(0,2)).tolist()
            vals['same_raw_nontie']=float(r[abs(original)>EPS].mean())
            vals['raw_tie_subset']=float(r[abs(original)<=EPS].mean())
            vals['wins_lost']=int(((original>EPS)&(margins< -EPS)).sum())
            vals['losses_won']=int(((original< -EPS)&(margins>EPS)).sum())
            vals['n_tied_at_start']=int((abs(original)<=EPS).sum())
            vals['n_ties_won']=int(((abs(original)<=EPS)&(margins>EPS)).sum())
            vals['n_ties_lost']=int(((abs(original)<=EPS)&(margins< -EPS)).sum())
        rows[method]=vals
    if detail:
        for name in ('shared','cell','standardized','percentile'):
            gains=paired['cbc']-paired[name]
            out['cbc_minus_'+name]=[float(gains.mean()),*np.percentile((w@np.bincount(group_index,weights=gains))/(w@den),[2.5,97.5]).tolist()]
        out['ordered_pairs']=[[langs[l],langs[k]] for l,k in zip(i,j)]
        out['better_directions']=int((np.array(rows['cbc']['ordered_language_means'])>rows['raw']['ordered_language_means']).sum())
        out['n_comparisons']=int(valid.sum())
    out['methods']=rows
    if detail:
        # Unlike the offsets, the two agreement-based selectors use training labels.
        # Compare selectors on the same prompts and score with the unadjusted
        # within-language preference. Additive corrections cannot change this outcome.
        correct=score(x[:,0]-x[:,1])
        rates=held_out_mean(correct,groups)
        leniency=held_out_mean(x.mean(1),groups)
        selected={}
        for name,values in [('global',rates.mean(1,keepdims=True)),('local',rates),
                            ('lenient_global',leniency.mean(1,keepdims=True)),('lenient_local',leniency)]:
            best=(values>=values.max(axis=2,keepdims=True)-EPS)
            selected[name]=((correct*best).sum(2)/best.sum(2)).mean(1)
        out['judge_selection']={k:float(v.mean()) for k,v in selected.items()}
        gains=selected['local']-selected['global']
        out['selection_gain']=[float(gains.mean()),*np.percentile((w@np.bincount(group_index,weights=gains))/(w@den),[2.5,97.5]).tolist()]
    return out


def main():
    x,meta,l,j=read()
    good=np.isfinite(x).all((1,2,3))
    source=json.loads((INPUT/'export_report.json').read_text())
    identical=source['identical_candidate_item_ids']
    strict=good & ~meta.index.isin(source['fallback_item_ids']+identical)
    clean=good & ~meta.index.isin(identical)
    report={'complete':evaluate(x[good],meta[good],l,j,True),
            'strict_parse':evaluate(x[strict],meta[strict],l,j),
            'exclude_identical':evaluate(x[clean],meta[clean],l,j),
            'all_available':evaluate(x,meta,l,j),
            'protocol':{'uncertainty':'5000 bootstrap resamples of English prompt groups, conditional on fitted leave-one-prompt-out predictions, seed 20261223',
                        'comparison':'one point for positive difference, half for absolute difference <=1e-9, zero for negative',
                        'incomplete':'fit means on complete candidate pairs per judge and language. Compare available scores, average within item first.'}}
    assert report['complete']['n_items']==1822
    (OUT/'cross_language.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    for label,r in report.items():
        if 'methods' not in r: continue
        print(label,r['n_items'],r['n_prompts'],r['subsets'],r.get('better_directions'))
        for m,v in r['methods'].items():
            print(m,*[round(v[t]*100,3) for t in ('agreement','strict','ties','within')],v.get('gain_interval',''))


if __name__=='__main__':
    main()
