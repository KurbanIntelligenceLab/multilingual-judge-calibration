"""Replay the paired Study C follow-up without API calls.

Use --test-sources only after inspecting the supplied programs. The default
checks the packaged test outcomes without running the programs. For each
library, enumerate all binary assignments of missing votes. Compute every
contrast before taking extrema, so both methods use the same assignment.
"""

import argparse
import ast
from copy import deepcopy
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from check import Fit, archive_policies, test_source

HERE = Path(__file__).resolve().parent
METHODS = ("raw", "cbc", "two_se")
L, R = np.array(list(combinations(range(8), 2))).T
SEED = 20261227


def read(name):
    return json.loads((HERE / name).read_bytes())


def definitions(code):
    nodes = ast.parse(code).body
    assert all(isinstance(node, ast.FunctionDef) for node in nodes)
    return {node.name: ast.dump(node) for node in nodes}


def verify(case, base, execute):
    names = base["functions"]
    n = len(names)
    target = case["changed_function"]
    k = names.index(target)
    good, bad = case["pass"], case["fail"]
    tests = deepcopy(base["tests"])
    assert len(case["extra_tests"]) == 2
    tests[k].extend(case["extra_tests"])
    a, b = definitions(good["code"]), definitions(bad["code"])
    assert a.keys() == b.keys() and len(a) == n // 4 + 1
    assert {f for f in a if a[f] != b[f]} == {target}
    assert (
        sum(
            x != y
            for x, y in zip(
                good["code"].splitlines(), bad["code"].splitlines(), strict=True
            )
        )
        == 1
    )
    original = definitions(base["partial"])
    assert set(a) == set(original) | {target}
    assert all(a[name] == original[name] for name in original)
    assert a[target] == definitions(base["reference"])[target]
    assert good["outcomes"] == [name in a for name in names]
    assert bad["outcomes"] == [name in a and name != target for name in names]
    assert 4 * sum(good["outcomes"]) > n >= 4 * sum(bad["outcomes"])
    if execute:
        assert all(test_source(base["reference"], names, tests))
        for row in (good, bad):
            assert test_source(row["code"], names, tests) == row["outcomes"]
        for example, expected in zip(case["extra_tests"], [True, False]):
            assert test_source(bad["code"], [target], [[example]]) == [expected]
    return n, k, sum(map(len, tests))


def stats(x, k, fit, columns):
    """Each array is ordered by variant (passing first), language, judge."""
    policy = archive_policies(fit, 100 * x.mean(-1), columns)
    raw = policy["raw"]
    correct = np.array([True, False])[:, None, None]
    base_match = raw == correct
    base_pair = base_match.all(0)
    raw_conflict = raw[:, L] != raw[:, R]
    changed = x[0, :, :, k] & ~x[1, :, :, k]
    out = {
        "target_both": changed.sum(),
        "target_working": x[0, :, :, k].sum(),
        "target_faulty": (~x[1, :, :, k]).sum(),
    }
    for tag in METHODS:
        pred = policy[tag]
        match = pred == correct
        both = match.all(0)
        conflict = pred[:, L] != pred[:, R]
        s = dict(
            paired=both.sum(),
            gained=(both & ~base_pair).sum(),
            lost=(~both & base_pair).sum(),
            difference=both.sum() - base_pair.sum(),
            working=match[0].sum(),
            faulty=match[1].sum(),
            correct=match.sum(),
            false_pass=pred[1].sum(),
            false_fail=(~pred[0]).sum(),
            fixed=(match & ~base_match).sum(),
            harmed=(~match & base_match).sum(),
            switched=(raw != pred).sum(),
            new_pass=(pred & ~raw).sum(),
            new_fail=(~pred & raw).sum(),
            conflicts=conflict.sum(),
            resolved=(raw_conflict & ~conflict).sum(),
            new=(conflict & ~raw_conflict).sum(),
            net_conflicts=conflict.sum() - raw_conflict.sum(),
        )
        for j, val in enumerate(both.sum(0)):
            s[f"judge_{j}"] = val
        for l, val in enumerate(both.sum(1)):
            s[f"language_{l}"] = val
        out.update({tag + "." + key: int(v) for key, v in s.items()})
    return out


def run(execute=False):
    d = read("paired_inputs.json")
    c = read("../prospective/counts.json")
    original = read("inputs.json")["cases"]
    assert d["judges"] == c["judges"] and d["languages"] == c["languages"]
    fit = Fit(np.asarray(c["archive25"]))
    assert fit.n == 25 and fit.beta.shape == (8, 6)
    ids = [
        i
        for i, b in enumerate(original, 1)
        if len(definitions(b["partial"]))
        in (len(b["functions"]) // 4, len(b["functions"]) // 4 + 1)
    ]
    assert ids == [case["library"] for case in d["cases"]] and len(ids) == 15
    per_library = {}
    n_examples = n_missing = n_requirements = n_incomplete = 0
    for case in d["cases"]:
        i = case["library"]
        n, k, examples = verify(case, original[i - 1], execute)
        n_examples += examples
        n_requirements += n
        cells = np.array([case[a]["votes"] for a in ("pass", "fail")], dtype=object)
        assert cells.shape == (2, 8, 4, n)
        assert all(v is None or type(v) is bool for v in cells.flat)
        missing = [idx for idx in np.ndindex(cells.shape) if cells[idx] is None]
        n_missing += len(missing)
        n_incomplete += len({x[:3] for x in missing})
        outcomes = []
        for bits in product([False, True], repeat=len(missing)):
            for idx, bit in zip(missing, bits):
                cells[idx] = bit
            outcomes.append(stats(cells.astype(bool), k, fit, c["archive_columns"]))
        per_library[i] = {
            key: [
                int(min(s[key] for s in outcomes)),
                int(max(s[key] for s in outcomes)),
            ]
            for key in outcomes[0]
        }
    assert n_requirements == 96 and n_examples == 162
    bounds = {
        k: np.asarray([r[k] for r in per_library.values()]) for k in per_library[ids[0]]
    }
    totals = {k: v.sum(0).tolist() for k, v in bounds.items()}
    draws = np.random.default_rng(SEED).integers(0, 15, size=(10000, 15))
    uncertainty = {}
    for method in METHODS:
        for field in ("paired", "difference"):
            key = method + "." + field
            x = bounds[key]
            boot = 100 * x[draws].sum(1) / 480
            loo = 100 * (x.sum(0) - x) / 448
            uncertainty[key] = {
                "percent": (100 * x.sum(0) / 480).tolist(),
                "bootstrap_outer_95": [
                    np.quantile(boot[:, 0], 0.025),
                    np.quantile(boot[:, 1], 0.975),
                ],
                "omit_one_range": [loo[:, 0].min(), loo[:, 1].max()],
                "negative_zero_positive_ranges": [
                    [int((x[:, 1] < 0).sum()), int((x[:, 0] < 0).sum())],
                    [
                        int((x == 0).all(1).sum()),
                        int(((x[:, 0] <= 0) & (x[:, 1] >= 0)).sum()),
                    ],
                    [int((x[:, 0] > 0).sum()), int((x[:, 1] > 0).sum())],
                ],
            }
    return dict(
        libraries=ids,
        languages=d["languages"],
        judges=d["judges"],
        requirements_per_arm=n_requirements,
        examples_per_arm=n_examples,
        criterion_slots=n_requirements * 64,
        missing=n_missing,
        decisions_with_missing=n_incomplete,
        pairs=480,
        decisions=960,
        language_pairs=3360,
        controls={
            "always_pass": [0, 480],
            "always_fail": [0, 480],
            "presence": [0, 480],
        },
        totals=totals,
        uncertainty=uncertainty,
        by_library={str(i): metrics for i, metrics in per_library.items()},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-sources", action="store_true")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--check", action="store_true")
    target.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args.test_sources)
    if args.check:
        assert result == read("paired_results.json")
        print("Verified 15 paired libraries, 480 comparisons, 960 decisions.")
    else:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(result, f, sort_keys=True, indent=2)
            f.write("\n")
