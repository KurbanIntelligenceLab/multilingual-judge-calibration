"""Reproduce exploratory diagnostics from anonymous scores. No model calls."""
import argparse
from collections import Counter
from itertools import combinations
import json
from math import comb
from pathlib import Path

import numpy as np

from reproduce import EPS, GATE, Fit, prepare, archive_policies
from conservative import dc, predict

HERE = Path(__file__).resolve().parent


def check(condition, message):
    if not condition:
        raise ValueError(message)


def run():
    doc = json.loads((HERE / "counts.json").read_bytes())
    extra = json.loads((HERE / "diagnostic_inputs.json").read_bytes())
    check(extra["format"] == "post-hoc-diagnostics-v1", "Unknown format")
    x, cases, projects, y, z, cols = prepare(doc)
    fit = Fit(y)
    p = archive_policies(fit, x, cols)
    raw = p["raw"]
    v = np.array(extra["verdict_bits"])
    check(v.shape == x.shape and np.issubdtype(v.dtype, np.integer) and (v >= 0).all(),
          "Invalid verdict bits")
    counts = {(c,l,j):(s,n) for c,l,j,s,n in doc["decisions"]}
    for i,c in enumerate(cases):
        for l,lang in enumerate(doc["languages"]):
            for j,judge in enumerate(doc["judges"]):
                s,n = counts[c,lang,judge]
                bits = int(v[i,l,j])
                check(bits < 2**n and bits.bit_count() == s, "Verdicts differ from counts")
    u,w = np.triu_indices(8, 1)

    def conflicts(a):
        return a[:,u,:] != a[:,w,:]

    base = conflicts(raw)
    same = v[:,u,:] == v[:,w,:]
    equal = abs(x[:,u,:] - x[:,w,:]) < EPS
    check(not (same & ~equal).any(), "Verdict equality inconsistent with scores")
    b = fit.beta[:,cols]
    margin = 2 * np.median(fit.se)
    p["common"] = np.where(raw, x-b >= GATE-margin-EPS,
                           (x < GATE-EPS) & (x-b > GATE+margin+EPS))
    eligible = p["protect_ties"] != raw
    distance = np.where(eligible, abs(x-b-GATE), -1)
    k = int((p["two_se"] != raw).sum())
    ranked = np.sort(distance.ravel())[::-1]
    check(ranked[k-1] > 0, "Insufficient eligible changes")
    strict = raw ^ (distance > ranked[k-1] + EPS)
    ties = np.flatnonzero(abs(distance-ranked[k-1]) <= EPS)
    need = k - int((strict != raw).sum())
    check(0 <= need <= len(ties) and len(ties) <= 20, "Unexpected distance tie size")
    distance_results = []
    for choice in combinations(ties, need):
        selected = strict.copy()
        selected.flat[list(choice)] = ~selected.flat[list(choice)]
        check((selected != raw).sum() == k, "Wrong number of switches")
        distance_results.append(int(conflicts(selected).sum()))

    def stats(pred):
        d = conflicts(pred)
        new = d & ~base
        delta = pred.astype(int)-raw.astype(int)
        block = (d.astype(int)-base.astype(int)).reshape(7,-1).sum(1)
        return dict(switches=int((delta != 0).sum()), disagreements=int(d.sum()),
                    promotions=int((delta>0).sum()), demotions=int((delta<0).sum()),
                    checkpoints=int((delta != 0).any((1,2)).sum()),
                    resolved=int((~d & base).sum()), introduced=int(new.sum()),
                    introduced_same_vector=int((new & same).sum()),
                    introduced_same_score=int((new & equal).sum()),
                    by_project_net=block.tolist(),
                    by_judge_net=dict(zip(doc["judges"],
                        (d.sum((0,1))-base.sum((0,1))).tolist())),
                    switches_by_judge=dict(zip(doc["judges"],(delta != 0).sum((0,1)).tolist())),
                    leave_one_out_increase_pp=((block.sum()-block)*100/(6*224)).round(4).tolist(),
                    shared_label_bound_pp=float(abs(delta.sum((1,2))).sum()*100/raw.size),
                    different_from_two_se=int((pred != p["two_se"]).sum()))

    def partition(scores, methods):
        eq = abs(scores[:,u,:]-scores[:,w,:]) < EPS
        return {label: {"total": int(mask.sum()), **{
            name: int((conflicts(methods[name]) & mask).sum())
            for name in ("raw","cbc","two_se")}}
            for label,mask in (("equal",eq),("different",~eq))}

    def projection(scores, offset):
        q = dc(scores.mean(0))
        a = float((q*offset).sum()/(offset*offset).sum())
        rms = lambda t: float(np.sqrt(np.mean(t*t)))
        check(np.isclose((q*q).sum()-((q-offset)**2).sum(),
                         (2*a-1)*(offset*offset).sum()), "Projection identity failed")
        return dict(a=a, test_rms=rms(q), offset_rms=rms(offset), residual_rms=rms(q-offset),
                    project_a=[float((dc(pair.mean(0))*offset).sum()/(offset*offset).sum())
                               for pair in np.split(scores, 7)] if len(scores)==14 else [])

    def thinning(methods):
        eligible = methods["protect_ties"] != methods["raw"]
        k = int((methods["two_se"] != methods["raw"]).sum())
        n = int(eligible.sum())
        check(not ((methods["two_se"] != methods["raw"]) & ~eligible).any(),
              "Conservative changes outside eligible set")
        edges = eligible[:,u,:].astype(int) + eligible[:,w,:].astype(int)
        old = conflicts(methods["raw"])
        flip = np.choose(edges, [0., k/n, 2*k*(n-k)/(n*(n-1))])
        mean = float(np.where(old,1-flip,flip).sum())
        observed = int(conflicts(methods["two_se"]).sum())
        dist = Counter({(0,0):1})
        for i,j in np.argwhere(eligible.any(1)):
            status = methods["raw"][i,:,j]
            mask = eligible[i,:,j]
            pos,neg = int((mask & status).sum()),int((mask & ~status).sum())
            start = int(status.sum())
            steps = Counter()
            for down in range(pos+1):
                for up in range(neg+1):
                    end = start-down+up
                    steps[up+down,end*(8-end)-start*(8-start)] += comb(pos,down)*comb(neg,up)
            result = Counter()
            for (taken,gap),weight in dist.items():
                for (t,g),freq in steps.items():
                    if taken+t <= k:
                        result[taken+t,gap+g] += weight*freq
            dist = result
        final = {int(old.sum())+gap:weight for (taken,gap),weight in dist.items() if taken==k}
        denominator = comb(n,k)
        check(sum(final.values())==denominator and
              abs(sum(f*weight for f,weight in final.items())/denominator-mean)<1e-8,
              "Enumeration and pairwise expectation differ")
        return dict(eligible=n, kept=k, expected_conflicts=mean, actual_conflicts=observed,
                    fraction_no_worse=sum(weight for f,weight in final.items() if f<=observed)/denominator)

    out = dict(format="post-hoc-results-v1", methods={key:stats(pred) for key,pred in p.items()},
               common_margin=float(margin), matched_distance_counts=dict(cutoff_ties=len(ties),
                   needed=need, totals=sorted(distance_results)),
               projected_archive=projection(x,dc(b)), matched9=projection(x,Fit(z).beta))
    for label,training in (("four",y[:,:,cols]),("matched9",z)):
        for key,pred in Fit(training).policies(x).items():
            if key in ("cbc","two_se"):
                out["methods"][label+"_"+key] = stats(pred)
    archive = np.array(extra["archive55"])
    check(archive.shape == (55,8,6) and np.isfinite(archive).all(), "Invalid archive")
    archive_methods = predict(archive, [Fit(np.delete(archive, i, axis=0)) for i in range(55)])

    def archive_partition(scores, methods):
        eq = abs(scores[:,u,:] - scores[:,w,:]) < EPS
        return {label: {"total": int(mask.sum()), **{
            name: int((conflicts(methods[name]) & mask).sum())
            for name in ("raw","cbc","two_se")}}
            for label,mask in (("equal",eq),("different",~eq))}

    out["archive_partition"] = archive_partition(archive, archive_methods)
    out["uniform_archive"] = thinning(archive_methods)
    check(out["archive_partition"]["equal"]["two_se"] == 41 and
          out["uniform_archive"]["actual_conflicts"] == 1342, "Archive results differ")
    out["score_partition"] = partition(x,p)
    out["by_raw_score"] = {}
    for value in np.unique(x):
        mask = abs(x-value) < EPS
        out["by_raw_score"][f"{value:.3f}"] = dict(total=int(mask.sum()), **{
            name:int((mask & (raw != p[name])).sum()) for name in ("cbc","two_se")})
    out["restricted_offset_shared_rms"] = float(np.sqrt(np.mean((b-dc(b))**2)))
    out["restricted_offset_shared_max_abs"] = float(abs(b.mean(1)).max())
    out["same_vector_pairs"] = int(same.sum())
    unanimous = (v==v[:,0:1,:]).all(1,keepdims=True)
    out["unanimous"] = dict(groups=int(unanimous.sum()), total=int(unanimous.size))
    for key in ("cbc","two_se"):
        out["unanimous"][key] = dict(conflicts=int((conflicts(p[key]) & unanimous).sum()),
            groups_split=int((conflicts(p[key]).any(1,keepdims=True) & unanimous).sum()))
    out["same_seven_specs"] = {}
    for name,values in extra["matched_archive"].items():
        a = np.array(values)
        check(a.shape == (7,8,6) and np.isfinite(a).all(), "Invalid matched archive")
        pred = archive_policies(fit,a[:,:,cols],cols)
        out["same_seven_specs"][name] = dict(projection=projection(a[:,:,cols],dc(b)),
            conflicts={key:int(conflicts(pred[key]).sum()) for key in ("raw","cbc","two_se")},
            partition=partition(a[:,:,cols],pred))
    for stage,i in (("A",0),("B",1)):
        subset = x[i::2]
        out["same_seven_specs"][stage] = dict(projection=projection(subset,dc(b)),
            conflicts={key:int(conflicts(p[key][i::2]).sum()) for key in ("raw","cbc","two_se")})
    out["uniform_prospective"] = thinning(p)
    blocked = raw ^ ((raw != p["cbc"]) & (raw == p["two_se"]))
    check(not ((raw != p["two_se"]) & (raw == p["cbc"])).any(),
          "Conservative changes outside ordinary CBC")
    out["blocked"] = stats(blocked)
    check(out["methods"]["two_se"]["disagreements"]==240 and
          out["methods"]["two_se"]["introduced_same_vector"]==100 and
          out["methods"]["cbc"]["disagreements"]==314, "Unexpected results")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = (json.dumps(run(), indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if args.check:
        check(payload == (HERE / "diagnostic_results.json").read_bytes(), "Results differ")
        print("Verified all exploratory diagnostics.")
    else:
        with args.output.open("xb") as stream:
            stream.write(payload)
        print("Wrote diagnostics to a new file.")


if __name__ == "__main__":
    main()
