"""Replay exploratory transfer diagnostics from anonymous saved inputs."""
import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from conservative import EPS, Fit, dc
from prospective.reproduce import prepare

U, V = np.triu_indices(8, 1)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def conservative(x, b, se, threshold=25):
    """Apply the frozen two-standard-error rule, including threshold ties."""
    return np.where(x > threshold + EPS, x-b >= threshold-2*se-EPS,
                    (x < threshold-EPS) & (x-b > threshold+2*se+EPS))


def conflicts(p):
    return p[..., U, :] != p[..., V, :]


def safeguard(x, p):
    # If the rule splits a group of equal raw scores, retain the group's raw
    # decisions. This uses all language scores for the same item and judge.
    split = ((abs(x[..., :, None, :] - x[..., None, :, :]) < EPS)
             & (p[..., :, None, :] != p[..., None, :, :]))
    return np.where(split.any(-2), x > 25+EPS, p)


def panel(x, p):
    raw = x > 25+EPS
    safe = safeguard(x, p)
    return dict(raw=int(conflicts(raw).sum()), conservative=int(conflicts(p).sum()),
                switches=int((p != raw).sum()), safeguard_switches=int((safe != raw).sum()),
                safeguard_conflicts=int(conflicts(safe).sum()))


def permutations(x, offset, se, valid):
    """Move language rows jointly across judges, carrying each SE with its offset."""
    pairs = valid[:, U] & valid[:, V]

    def count(p):
        return (conflicts(p) & pairs).sum(axis=(-1, -2, -3))

    counts = []
    for batch in np.array_split(np.array(list(itertools.permutations(range(8)))), 320):
        def permute(w):
            if w.ndim == 2:
                return w[batch][:, None]
            return w.transpose(1, 0, 2)[batch].transpose(0, 2, 1, 3)
        counts.extend(count(conservative(x[None], permute(offset), permute(se))).tolist())
    counts = np.array(counts)
    return dict(pairs=int(pairs.sum()), raw=int(count(x > 25+EPS)), actual=int(counts[0]),
                mean=float(counts.mean()), minimum=int(counts.min()), maximum=int(counts.max()),
                permutations=len(counts), at_most_actual=int((counts <= counts[0]).sum()))


def project_bounds(case, b, se, four):
    """Enumerate missing verdicts within one workspace, preserving pair dependence."""
    w = np.array(case["votes"], dtype=object)
    missing = np.where(w == None)  # noqa: E711
    z = np.broadcast_to(w, (2**len(missing[0]),) + w.shape).copy()
    if len(missing[0]):
        z[(slice(None),) + missing] = list(itertools.product([0, 1], repeat=len(missing[0])))
    z = z.astype(int)
    x = z.mean(-1)*100
    raw = x > 25+EPS
    p = conservative(x, b, se)
    check((p == p[0]).all() and (raw == raw[0]).all(), "Unstable gates")
    old, new = conflicts(raw), conflicts(p)
    eq = abs(x[:, U] - x[:, V]) < EPS
    ident = (z[:, U] == z[:, V]).all(-1)
    safe = safeguard(x, p)
    four_pred = four.policies(x)["two_se"]
    q = dict(equal_pairs=eq, identical_pairs=ident, equal_new=new & eq,
             identical_new=new & ident, raw_conflicts=old, conservative_conflicts=new, introduced=new & ~old,
             resolved=old & ~new, changes=raw != p,
             safeguard_changes=raw != safe, safeguard_conflicts=conflicts(safe),
             four_judge_conflicts=conflicts(four_pred), four_judge_changes=raw != four_pred)
    stats = {key: value.sum((1, 2)) for key, value in q.items()}
    for t in (10, 25, 50):
        r = x > t+EPS
        for key, pred in (("raw", r), ("conservative", conservative(x, b, se, t)),
                          ("cbc", x-b > t+EPS)):
            stats[f"{t}_{key}"] = conflicts(pred).sum((1, 2))
            stats[f"{t}_{key}_change"] = stats[f"{t}_{key}"] - conflicts(r).sum((1, 2))
    return {k: [int(v.min()), int(v.max())] for k, v in stats.items()}, x[0], x[-1]


def run():
    cal = json.loads((HERE.parent / "prospective/counts.json").read_bytes())
    doc = json.loads((HERE / "inputs.json").read_bytes())
    extra = json.loads((HERE.parent / "prospective/diagnostic_inputs.json").read_bytes())
    check(doc["format"] == "controlled-v1" and len(doc["cases"]) == 24, "Invalid controlled inputs")
    check(extra["format"] == "post-hoc-diagnostics-v1", "Invalid diagnostic inputs")
    train = np.array(cal["archive25"])
    cols = cal["archive_columns"]
    fit = Fit(train)
    b, se = fit.beta[:, cols], fit.se[:, cols]
    four = Fit(train[:, :, cols])
    summaries = [project_bounds(c, b, se, four) for c in doc["cases"]]
    bounds = {k: [sum(r[0][k][i] for r in summaries) for i in range(2)] for k in summaries[0][0]}
    x = np.array([r[1] for r in summaries])
    high = np.array([r[2] for r in summaries])
    raw = x > 25+EPS
    corrected = conservative(x, b, se)
    check(np.array_equal(raw, high > 25+EPS)
          and np.array_equal(corrected, conservative(high, b, se)), "Unstable project gates")
    old, new = conflicts(raw), conflicts(corrected)
    project = []
    for i, case in enumerate(doc["cases"]):
        project.append(dict(index=i+1, criteria=len(case["requirements"]),
                            raw=int(old[i].sum()), conservative=int(new[i].sum()),
                            introduced=int((new[i] & ~old[i]).sum()),
                            resolved=int((old[i] & ~new[i]).sum()),
                            switches=int((raw[i] != corrected[i]).sum()),
                            net=int(new[i].sum()-old[i].sum())))
    delta = np.array([r["net"] for r in project])
    # Sorting makes the seeded Monte Carlo interval independent of the
    # anonymized case order. Each draw resamples whole projects with fixed fits.
    ordered = np.sort(delta)
    rng = np.random.default_rng(20261224)
    draws = rng.integers(0, len(delta), size=(10_000, len(delta)))
    bootstrap = np.quantile(100*ordered[draws].sum(1)/2688, [.025, .975]).tolist()
    loo = (100*(delta.sum()-delta)/(23*112)).tolist()
    sensitivity = dict(projects=project, worse=int((delta > 0).sum()),
                       tied=int((delta == 0).sum()), better=int((delta < 0).sum()),
                       increase_pp=100*float(delta.sum())/2688,
                       bootstrap_95_pp=bootstrap, leave_one_out_pp=loo,
                       bootstrap_seed=20261224, bootstrap_draws=10_000)
    check((sensitivity["worse"], sensitivity["tied"], sensitivity["better"]) == (17, 6, 1)
          and np.allclose(bootstrap, [4.129464285714286, 9.449404761904763], atol=1e-10, rtol=0)
          and np.allclose([min(loo), max(loo)], [5.8229813664596275, 6.909937888198757],
                          atol=1e-10, rtol=0), "Unexpected project sensitivity")
    # The projection is for full CBC on the four deployed columns only.
    # The gate calculations above retain the original six-judge offsets.
    direction = dc(b)
    projection = [float((direction * y.mean(0)).sum() / (direction**2).sum())
                  for y in (np.where(direction > 0, x, high), np.where(direction > 0, high, x))]
    c_perm = permutations(x, b, se, x == high)
    z = np.array(extra["archive55"])
    fits = [Fit(np.delete(z, i, axis=0)) for i in range(len(z))]
    arc = panel(z, np.array([m.policies(z[i])["two_se"] for i, m in enumerate(fits)]))
    arc["permutations"] = permutations(z, np.stack([m.beta for m in fits]),
                                       np.stack([m.se for m in fits]), np.ones_like(z, bool))
    y = prepare(cal)[0]
    p = conservative(y, b, se)
    study_b = panel(y, p)
    new = conflicts(p) & ~conflicts(y > 25+EPS)
    bits = np.array(extra["verdict_bits"])
    study_b["new_identical_verdicts"] = int((new & (bits[:, U] == bits[:, V])).sum())
    study_b["permutations"] = permutations(y, b, se, np.ones_like(y, bool))
    study_b["threshold_conflicts"] = {
        str(t): [int(conflicts(y > t+EPS).sum()), int(conflicts(conservative(y, b, se, t)).sum())]
        for t in (10, 25, 50)}
    votes = np.array(doc["cases"][0]["votes"], dtype=object)[:, 1, :]
    check(not (votes == None).any() and (votes == votes[0]).all()
          and votes.shape == (8, 6) and votes[0].sum() == 2, "Example differs")  # noqa: E711
    english = cal["languages"].index("English")
    raw_score = 100*2/6
    example = dict(case=1, judge=cal["judges"][1], raw_score=raw_score,
                   english_offset=float(b[english, 1]), english_se=float(se[english, 1]),
                   english_adjusted=raw_score-float(b[english, 1]),
                   failing_languages=[cal["languages"][j] for j in np.where(~conservative(x, b, se)[0, :, 1])[0]])
    check(bounds["conservative_conflicts"] == [253, 253]
          and bounds["identical_new"] == [173, 174] and bounds["introduced"] == [190, 190]
          and c_perm["actual"] == 250 and arc["permutations"]["actual"] == 1342
          and study_b["new_identical_verdicts"] == 100, "Unexpected diagnostic results")
    pass_change = (corrected.astype(int)-raw.astype(int)).sum((1,2))
    accuracy_bound = int(abs(pass_change).sum())
    check(accuracy_bound == 25 and np.count_nonzero(pass_change) == 17, "Unexpected pass counts")
    judge_counts = {name:dict(changes=int((corrected[:,:,j]!=raw[:,:,j]).sum()),
                              raw=int(old[:,:,j].sum()), conservative=int(conflicts(corrected)[:,:,j].sum()))
                    for j,name in enumerate(cal["judges"])}
    check(sum(v["conservative"] for v in judge_counts.values()) == 253, "Invalid judge totals")
    return dict(format="transfer-checks-v1", archive=arc, study_b=study_b,
                study_c=dict(bounds=bounds, projection=projection, judges=judge_counts,
                             accuracy_bound_numerator=accuracy_bound,
                             nonzero_pass_change_projects=int(np.count_nonzero(pass_change)),
                             permutations_complete_pairs=c_perm, example=example,
                             project_sensitivity=sensitivity,
                             raw_unanimous_workspace_judge_groups=int((~conflicts(x > 25+EPS).any(1)).sum())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run()
    payload = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if args.check:
        expected = json.loads((HERE / "transfer_checks.json").read_bytes())
        def matches(actual, saved):
            if type(actual) is not type(saved):
                return False
            if isinstance(actual, dict):
                return actual.keys() == saved.keys() and all(matches(actual[k], saved[k]) for k in actual)
            if isinstance(actual, list):
                return len(actual) == len(saved) and all(matches(a, b) for a, b in zip(actual, saved))
            if isinstance(actual, float):
                return bool(np.isclose(actual, saved, atol=1e-10, rtol=0))
            return actual == saved
        check(matches(result, expected), "Results differ")
        print("Verified exploratory transfer checks.")
    else:
        with args.output.open("xb") as stream:
            stream.write(payload)


if __name__ == "__main__":
    main()
