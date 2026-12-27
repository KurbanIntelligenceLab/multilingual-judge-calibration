"""Compare frozen decisions to the curated executable examples for Study C.

Run with --test-sources to execute the trusted, packaged examples. Each
requirement passes when all its examples pass. A workspace passes when more
than 25 percent of its requirements pass. No model calls are made.

Bounds are exact marginal extrema over missing criterion verdicts. The
frozen fit is independent of each workspace, so workspace extrema add.
Differences are computed on the same completions for both methods.
"""
import argparse
import ast
import csv
import itertools
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check import test_source
from conservative import Fit
from prospective.reproduce import archive_policies


def analyze():
    cases = json.loads((HERE / "inputs.json").read_bytes())["cases"]
    calibration = json.loads((HERE.parent / "prospective/counts.json").read_bytes())
    fit = Fit(np.array(calibration["archive25"]))
    cols = calibration["archive_columns"]
    all_rows = []
    paired_counts = []
    labels = []
    with (HERE.parent / "ratings/counts.csv").open(newline="") as stream:
        ratings = [r for r in csv.DictReader(stream) if r["panel"] == "C"]
    differences = 0
    present_count = absent_count = presence_matches = 0
    presence_discrepancies = []
    # The two illustrations in Sections 7 and 9 use one fixed judge.
    judge = calibration["judges"].index("GPT-4o (2024-08-06)")
    languages = calibration["languages"]
    examples = {}
    for index, (case, rating) in enumerate(zip(cases, ratings, strict=True), 1):
        names, tests = case["functions"], case["tests"]
        if not all(test_source(case["reference"], names, tests)):
            raise ValueError("A reference implementation failed its examples")
        outcomes = test_source(case["partial"], names, tests)
        successes = sum(outcomes)
        defined = {node.name for node in ast.parse(case["partial"]).body
                   if isinstance(node, ast.FunctionDef)}
        for name, passed in zip(names, outcomes, strict=True):
            present = name in defined
            present_count += int(present)
            absent_count += int(not present)
            presence_matches += int(present == passed)
            if present != passed:
                presence_discrepancies.append(
                    {"case": index, "function": name, "present": present, "passed": passed}
                )
        n = len(case["requirements"])
        label = 4 * successes > n
        assert int(rating["case"]) == index
        yes, no, unsure, disputed = [int(rating[k]) for k in ("yes", "no", "unsure", "disputed")]
        assert yes + no + unsure + disputed == n
        assert 4*yes > n or 4*(n-no) <= n
        assert (4*yes > n) == label
        differences += int(yes != successes)
        labels.append(label)
        votes = case["votes"]
        lower = np.array([[sum(v is True for v in row) for row in lang] for lang in votes])
        missing = [(l, j, sum(v is None for v in row))
                   for l, lang in enumerate(votes) for j, row in enumerate(lang)
                   if any(v is None for v in row)]
        rows = []
        # Pair each corrected decision with its own raw prediction and test label.
        # The two counts can differ even if total agreement is unchanged.
        changes = []
        for counts in itertools.product(*(range(m + 1) for _, _, m in missing)):
            num = lower.copy()
            for (l, j, _), count in zip(missing, counts):
                num[l, j] += count
            pred = archive_policies(fit, (100 * num / n)[None], cols)
            raw = pred["raw"][0]
            row = []
            for method in ("raw", "cbc", "two_se"):
                p = pred[method][0]
                row.append(int((p == label).sum()))
            assert int(raw.sum()) == int(rating["raw_pass"])
            assert int(pred["two_se"].sum()) == int(rating["conservative_pass"])
            rows.append(row)
            right = raw == label
            now = pred["two_se"][0] == label
            changes.append((int((~right & now).sum()), int((right & ~now).sum())))
        # In Study C these counts are invariant to every missing-vote assignment.
        assert len(set(changes)) == 1
        paired_counts.append(changes[0])
        if index in (1, 6):
            assert not missing and n == 6
            credited = [[i+1 for i, v in enumerate(lang[judge]) if v] for lang in votes]
            assert all(ids == credited[0] for ids in credited) and len(credited[0]) == 2
            assert raw[:, judge].all()
            failures = [lang for lang, decision in zip(languages, pred["two_se"][0, :, judge],
                                                      strict=True) if not decision]
            assert failures == ["English"]
            assert successes == (1 if index == 1 else 2)
            examples[index] = {"query": case["query"], "credited_requirements": credited[0],
                               "functions_passing": successes, "test_pass": label,
                               "conservative_failures": failures, "raw_failures": []}
        cbc_passes = [r[1] if label else 32-r[1] for r in rows]
        assert min(cbc_passes) == int(rating["cbc_min"])
        assert max(cbc_passes) == int(rating["cbc_max"])
        all_rows.append(np.array(rows, dtype=int))
    labels = np.array(labels, dtype=bool)
    assert len(labels) == 24 and int(labels.sum()) == 14
    assert all(r.shape[1] == 3 for r in all_rows)
    result = {"workspaces": len(labels), "pass": int(labels.sum()),
              "fail": int((~labels).sum()), "decisions_per_workspace": 32,
              "methods": {}}
    n_pass, n_fail = int(labels.sum()) * 32, int((~labels).sum()) * 32
    result["constants"] = {
        "always_fail": {"pass_matches": 0, "fail_matches": n_fail, "balanced": .5},
        "always_pass": {"pass_matches": n_pass, "fail_matches": 0, "balanced": .5},
    }
    for col, method in enumerate(("raw", "cbc", "two_se")):
        per = [r[:, col] for r in all_rows]
        low = np.array([x.min() for x in per])
        high = np.array([x.max() for x in per])
        p = [int(low[labels].sum()), int(high[labels].sum())]
        f = [int(low[~labels].sum()), int(high[~labels].sum())]
        diff = [r[:, col] - r[:, 0] for r in all_rows]
        dlow = np.array([d.min() for d in diff])
        dhigh = np.array([d.max() for d in diff])
        # Leave-one-workspace-out differences use paired completions.
        loo = [[int(dlow.sum() - dlow[i]), int(dhigh.sum() - dhigh[i])]
               for i in range(len(labels))]
        signs = [sorted(set(int(np.sign(x)) for x in d)) for d in diff]
        result["methods"][method] = {
            "matches": [int(low.sum()), int(high.sum())],
            "pass_matches": p, "fail_matches": f,
            "pass_agreement": [v / n_pass for v in p],
            "fail_agreement": [v / n_fail for v in f],
            "balanced_agreement": [(p[i] / n_pass + f[i] / n_fail) / 2 for i in (0, 1)],
            "paired_change": [int(dlow.sum()), int(dhigh.sum())],
            "improved_workspaces": [sum(s == [1] for s in signs), sum(1 in s for s in signs)],
            "tied_workspaces": [sum(s == [0] for s in signs), sum(0 in s for s in signs)],
            "worsened_workspaces": [sum(s == [-1] for s in signs), sum(-1 in s for s in signs)],
            "leave_one_out_paired_change": [min(x[0] for x in loo), max(x[1] for x in loo)],
        }
    corrected, introduced = map(sum, zip(*paired_counts))
    assert (corrected, introduced) == (4, 27)
    assert result["methods"]["two_se"]["paired_change"] == [corrected - introduced] * 2
    result["methods"]["two_se"]["errors_corrected"] = corrected
    result["methods"]["two_se"]["errors_introduced"] = introduced
    assert result["methods"]["raw"]["matches"] == [682, 682]
    assert result["methods"]["cbc"]["matches"] == [613, 615]
    assert result["methods"]["two_se"]["matches"] == [659, 659]
    assert result["methods"]["two_se"]["leave_one_out_paired_change"] == [-24, -18]
    print("Table 7. Correct passes, correct failures, overall and balanced agreement (%)", file=sys.stderr)
    total = n_pass + n_fail
    for key, item in result["constants"].items():
        passed, failed = item["pass_matches"], item["fail_matches"]
        print(key, passed, failed, f"{100*(passed+failed)/total:.1f}", f"{100*item['balanced']:.1f}", file=sys.stderr)
    for key, item in result["methods"].items():
        for i in sorted({0, 1} if item["matches"][0] != item["matches"][1] else {0}):
            print(key, item["pass_matches"][i], item["fail_matches"][i],
                  f"{100*item['matches'][i]/total:.1f}", f"{100*item['balanced_agreement'][i]:.1f}", file=sys.stderr)
    assert differences == 1
    result["different_success_counts"] = differences
    result["matching_case_labels"] = len(labels)
    assert (present_count, absent_count, presence_matches) == (57, 102, 159)
    assert not presence_discrepancies and len(examples) == 2
    result["worked_examples"] = examples
    result["function_presence"] = {
        "present": present_count,
        "absent": absent_count,
        "matches_test_outcome": presence_matches,
        "discrepancies": presence_discrepancies,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-sources", action="store_true",
                        help="Execute the trusted packaged source examples")
    args = parser.parse_args()
    if not args.test_sources:
        parser.error("Pass --test-sources to execute the packaged examples")
    print(json.dumps(analyze(), indent=2))


if __name__ == "__main__":
    main()
