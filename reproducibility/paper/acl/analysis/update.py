"""Re-estimation on later runs. Exhaustive, overlapping task splits, no label use."""
import json
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from decisions import center,disagreement,split_tau,spread,DATA,RES

OUT=Path(__file__).resolve().parent
scores=pd.read_csv(RES/'replication_scores.csv').rename(columns={'evaluator':'backbone'})
base=pd.read_csv(DATA/'run_level_scores.csv').query("framework=='MetaGPT'")
ids=sorted(scores.task.unique())
assert len(ids)==10
def cube(d):
    tab=d.pivot(index='task',columns=['language','backbone'],values='score').sort_index().sort_index(axis=1)
    assert tab.notna().all().all() and tab.shape[1]==48
    return tab.values.reshape(-1,8,6)
b=center(cube(base[~base.task.isin(ids)]).mean(0))
later=np.array([cube(rows) for _,rows in scores.groupby('repeat')])
out={}
for count in (1,2,3,5):
    for label,data in [('pooled',later.mean(0))]+[(f'run{i+1}',v) for i,v in enumerate(later)]:
        values=[]
        for indices in combinations(range(10),count):
            hold=np.delete(data,indices,axis=0)
            train=center(data[list(indices)].mean(0))
            coef=float(np.clip((train*b).sum()/(b*b).sum(),0,1))
            for name,offset in [('raw',0*b),('frozen',b),('half',0.5*b),('rescaled',coef*b),('refit',train)]:
                y=hold-offset
                values.append(dict(method=name,scale=coef,
                    disagreement=100*float(disagreement(y).mean()),spread=float(spread(y)),
                    ms_interaction=float(np.mean(center(y)**2)),tau=float(split_tau(y.mean(0)))))
        df=pd.DataFrame(values)
        g=df.groupby('method')
        out[f'{label}_{count}']=dict(splits=len(values)//5,
            coefficient=g.scale.mean()['rescaled'],means=g.mean(numeric_only=True).drop(columns='scale').T.to_dict())
(OUT/'update.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
for key in ('pooled_1','pooled_5','run1_5','run2_5','run3_5'):
    print(key,round(out[key]['coefficient'],3),{m:[round(row[t],2) for t in ['disagreement','ms_interaction','tau']] for m,row in out[key]['means'].items()})
