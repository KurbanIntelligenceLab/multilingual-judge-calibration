"""Deletion, threshold and review-priority checks using archived ratings.
Uses the paper's fitting and threshold implementation and independent counts.
"""
import json
from pathlib import Path
import sys
import numpy as np
OUT = Path(__file__).resolve().parent
P = OUT.parents[1]
sys.path.insert(0, str(P/"acl"/"analysis"))
from conservative import Fit, dc, load_cube, EPS, GATE
D = P/"analysis"
orig, tasks, languages, judges = load_cube(D/"task_level_scores.csv")
meta, tm, lm, jm = load_cube(D/"run_level_scores.csv",framework="MetaGPT")
rep, tr, lr, jr = load_cube(D/"archive/results/replication_scores.csv",framework="MetaGPT",repeats=True)
assert (tm,lm,jm)==(tasks,languages,judges) and (lr,jr)==(languages,judges)
train = meta[[t not in tr for t in tasks]]
assert train.shape==(45,8,6) and rep.shape==(3,10,8,6)
ii, jj = np.triu_indices(8, k=1)
def pairs(d):
    return d[...,ii,:]!=d[...,jj,:]
def predict_one(a,x):
    f=Fit(a)
    p=f.policies(x)
    # Simple common margin across 48 cells, fixed using training data alone.
    b=f.beta
    common = 2*np.median(f.se)
    p["common_margin"]=np.where((abs(x-GATE)>EPS)&(abs(x-b-GATE)>common+EPS),p['cbc'],p['raw'])
    p["cell_centering"]=(x-(a.mean(0)-a.mean((0,1),keepdims=False)))>GATE+EPS
    # Same score, reapply both rules after EVERY single training-task omission.
    changed=p["two_se"]!=p["raw"]
    revoked=np.zeros_like(changed)
    for k in range(len(a)):
        g=Fit(np.delete(a,k,axis=0))
        q=g.policies(x)
        delta=g.beta-b
        np.testing.assert_allclose(g.se**2,len(a)/(len(a)-2)*(f.se**2-delta**2),rtol=1.e-8,atol=1.e-9)
        assert not ((q['one_se']!=p['two_se']) & changed).any()
        revoked|=(q['two_se']!=p['two_se']) & changed
    return p, revoked, common
def select(x,raw,f):
    # Agreement with other languages PRIOR to any correction. Use equal per-judge
    # budgets, averaging over random selections at the boundary of an exact tie.
    risk=(raw[..., :,None,:]!=raw[...,None,:,:]).sum(-2)/7
    cost=abs(x-GATE).round(9)
    total=0.0
    for j in range(raw.shape[-1]):
        k=f[...,j].sum()
        if not k:continue
        v=cost[...,j]
        cut=np.sort(v.ravel())[k-1]
        total+=risk[...,j][v<cut].sum()+(k-(v<cut).sum())*risk[...,j][v==cut].mean()
    return {"n":int(f.sum()),"pair_risk_pct":float(risk[f].mean()*100) if f.any() else None,
            "near_25_pct":float(100*total/f.sum()) if f.any() else None}
def assess(x, historical):
    # shape tasks x repetitions x languages x judges
    if historical:
        m=[predict_one(np.delete(orig,k,axis=0),x[k]) for k in range(len(x))]
        p={key:np.stack([q[0][key] for q in m]) for key in m[0][0]}
        revoked=np.stack([q[1] for q in m])
        margins=[q[2] for q in m]
    else:
        p,revoked,c=predict_one(train,x)
        margins=[c]
    raw=p["raw"]
    cb=p["cbc"]!=raw
    cons=p["two_se"]!=raw
    assert not (cons & ~cb).any()
    res=dict(N=raw.size,pairs=pairs(raw).size,raw_pass=int(raw.sum()),min_max_common_margin=[min(margins),max(margins)],
             two_se_switches_revoked_by_some_deletion=int(revoked.sum()),
             triage={k:select(x,raw,v) for k,v in {"all_CBC_switches":cb, "blocked":cb & ~cons,"accepted":cons}.items()},methods={})
    for name,d in p.items():
        flips=(d!=raw)
        net=(d.astype(int)-raw.astype(int)).sum((1,2,3))
        # One fixed reference per task. Improvement for a ref bit h is
        # (2*h-1)*net. Equality in the bound is attainable by choosing h per task.
        res["methods"][name]=dict(disagree=int(pairs(d).sum()),flips=int(flips.sum()),
                switched_tasks=int(flips.any((1,2,3)).sum()),positive_switches=int((flips&d).sum()),
                informative_tasks=int(np.count_nonzero(net)),max_net_gain=int(abs(net).sum()),
                max_abs_change_pp=float(100*abs(net).sum()/raw.size),net_task_pass_change=net.tolist())
    return res
r={"archive":assess(orig[:,None],True),"later_single":assess(rep.transpose(1,0,2,3),False),
   "later_pooled":assess(rep.mean(0)[:,None],False)}
for i,v in enumerate(rep):
    r["repeat_"+str(i+1)]=assess(v[:,None],False)
for key,expected in (("archive",(1503,1340,1342)),("later_pooled",(205,221,224)),("later_single",(833,773,819))):
    assert tuple(r[key]["methods"][name]["disagree"] for name in ("raw","cbc","two_se"))==expected
r["task_order"]={"archive":tasks,"later":tr}
(OUT/"decision_audit.json").write_text(json.dumps(r,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
for name,data in r.items():
    if name=="task_order":continue
    print(name, data["min_max_common_margin"], "revoked", data["two_se_switches_revoked_by_some_deletion"])
    for k in ("raw","cbc","two_se","common_margin","cell_centering"):
        a=data["methods"][k]
        print(k,*[a[m] for m in ("disagree","flips","switched_tasks","informative_tasks","max_net_gain")],round(a['max_abs_change_pp'],3))
    print(data['triage'])
