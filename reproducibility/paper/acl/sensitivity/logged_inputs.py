"""Compare logged queries and criteria to currently archived instances and to each other."""
from criteria_audit import BASE, DS, MAP, OUT, load
from collections import Counter
import json
import pandas as pd
import re
from collections import defaultdict

def inputs(o):
    return (o.get("query",""),tuple(r.get("criteria","") for r in o["requirements"]))
def tokens(v):
    return Counter(re.findall(r"\x60[^\x60]+\x60","\n".join([v[0],*v[1]])))
def compare(base,keys,part='both'):
    def sub(v):
        if part=='query':return tokens((v[0],()))
        if part=='criteria':return tokens(('',v[1]))
        return tokens(v)
    bad=[]; n_bad=0
    for t,l in sorted(keys):
        if l=="English": continue
        mismatch=[sub(a)!=sub(b) for a,b in zip(base[t,"English"],base[t,l],strict=True)]
        if any(mismatch):
            n_bad+=sum(mismatch)
            bad.append([t[:2],l,sum(mismatch)])
    return {"task_language_pairs_with_at_least_one_mismatch":len(bad),
        "total_mismatches":n_bad,"affected_tasks":sorted(set(i[0] for i in bad)),"details":bad}
g=pd.read_csv(DS/'run_level_scores.csv').sort_values(['task','language','backbone','framework'])
logged=defaultdict(list)
disk=defaultdict(list)
n=Counter()
mismatches=Counter()
for row in g.itertuples():
    t,j,l,f=row.task,row.backbone,row.language,row.framework
    folder=BASE/MAP[j]/l/f
    h=inputs(load(folder/'judgment'/f/'agent_as_a_judge/gray_box'/(t+'.json')))
    v=inputs(load(folder/'devai/instances'/(t+'.json')))
    logged[t,l].append(h)
    disk[t,l].append(v)
    n["records"]+=1
    n["different_query"]+=int(h[0]!=v[0])
    n["different_criteria"]+=int(h[1]!=v[1])
    if h!=v:mismatches[(t[:2],l)]+=1
assert len(g)==7920 and len(logged)==440 and all(len(c)==18 for c in logged.values())
r=dict(n=n,logged_variation_across_copies=[[t[:2],l,len(set(v))] for (t,l),v in logged.items() if len(set(v))>1],
       disk_variation_across_copies=[[t[:2],l,len(set(v))] for (t,l),v in disk.items() if len(set(v))>1],
       differing_copies=[[t,l,c]for (t,l),c in mismatches.items()],
       backticks_as_logged=compare(logged,logged), backticks_on_disk=compare(disk,disk))
for name,base in [('logged',logged),('disk',disk)]:
    for part in ['query','criteria']:
        r[name+'_'+part]=compare(base,base,part)
    assert not r[name+'_variation_across_copies']
assert all(len(v)==18 for v in disk.values())
(OUT/'logged_inputs.json').write_text(json.dumps(r,indent=2)+'\n',encoding='utf8')
print(n,len(r['logged_variation_across_copies']),len(r['disk_variation_across_copies']),len(mismatches))
print(r['backticks_as_logged'])
print(r['backticks_on_disk'])
