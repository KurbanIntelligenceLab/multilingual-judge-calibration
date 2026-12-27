"""Reproduce the controlled study using anonymous inputs and the frozen fit."""
import argparse
import ast
import itertools
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from conservative import EPS, Fit
from prospective.reproduce import archive_policies


def check(ok, message):
    if not ok:
        raise ValueError(message)


def test_source(source, names, tests):
    # These curated examples contain only function definitions. Reject imports,
    # top-level statements, dynamic execution and private attribute access.
    tree = ast.parse(source)
    check(all(isinstance(n, ast.FunctionDef) and not n.decorator_list
              for n in tree.body), "Unexpected top-level code")
    prohibited = {"eval", "exec", "compile", "open", "__import__", "input",
                  "globals", "locals", "getattr", "setattr", "delattr"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            raise ValueError("Unexpected code in example")
        if isinstance(node, ast.Name):
            check(node.id not in prohibited and not node.id.startswith("__"), "Unsafe name")
        if isinstance(node, ast.Attribute):
            check(not node.attr.startswith("_"), "Unsafe attribute")
    ns = {}
    exec(compile(tree, "<curated-example>", "exec"), ns)
    passed = []
    for name, examples in zip(names, tests, strict=True):
        fn = ns.get(name)
        ok = callable(fn)
        for args, expected in examples:
            if not ok:
                break
            try:
                actual = json.loads(json.dumps(fn(*args), allow_nan=False))
                ok = actual == expected
            except (TypeError, ValueError, IndexError, KeyError, NameError, ArithmeticError):
                ok = False
        passed.append(bool(ok))
    return passed


def run(test_sources=False):
    doc = json.loads((HERE / "inputs.json").read_bytes())
    cal = json.loads((HERE.parent / "prospective/counts.json").read_bytes())
    check(doc["format"] == "controlled-v1" and len(doc["cases"]) == 24, "Invalid inputs")
    fit = Fit(np.array(cal["archive25"]))
    cols = cal["archive_columns"]
    check(fit.beta.shape == (8,6) and len(cols) == 4, "Invalid calibration axes")
    total = np.zeros((24,8,4), int)
    lo = total.copy()
    missing = total.copy()
    test_counts = []
    for i,case in enumerate(doc["cases"]):
        n = len(case["requirements"])
        check(n == len(case["functions"]) == len(case["tests"]), "Invalid rubric")
        check(all(isinstance(r,str) and r for r in case["requirements"]), "Empty criterion")
        if test_sources:
            check(all(test_source(case["reference"], case["functions"], case["tests"])),
                  "Reference failed a test")
            test_counts.append(sum(test_source(case["partial"], case["functions"], case["tests"])))
        check(len(case["votes"]) == 8, "Invalid language axis")
        for l,group in enumerate(case["votes"]):
            check(len(group) == 4, "Invalid judge axis")
            for j,row in enumerate(group):
                check(len(row) == n and all(v is None or type(v) is bool for v in row),
                      "Invalid criterion outcomes")
                total[i,l,j] = n
                lo[i,l,j] = sum(v is True for v in row)
                missing[i,l,j] = sum(v is None for v in row)
    check(missing.sum() == 17 and total.sum() == 5088, "Invalid missingness")
    u,v = np.triu_indices(8, 1)
    keys = ("raw","cbc","two_se")
    def measure(num, den):
        x = 100 * num / den
        p = archive_policies(fit,x,cols)
        raw = p["raw"]
        check(np.array_equal(raw,4*num>den), "Strict gate mismatch")
        base = raw[:,u,:] != raw[:,v,:]
        out = {}
        for key in keys:
            a = p[key]
            d = a[:,u,:] != a[:,v,:]
            diff = a != raw
            out[key] = dict(passes=int(a.sum()), switches=int(diff.sum()),
                promotions=int((diff & a).sum()), demotions=int((diff & raw).sum()),
                conflicts=int(d.sum()), resolved=int((base & ~d).sum()),
                introduced=int((~base & d).sum()), net=int(d.sum()-base.sum()))
        return out
    # Each integer score can take 0 through the number of missing criteria
    # in that cell. Enumerate within projects and add attainable extrema.
    bounds = {k:{q:[0,0] for q in measure(lo,total)[k]} for k in keys}
    for i in range(24):
        locations = list(zip(*np.where(missing[i]>0)))
        values = []
        for assignment in itertools.product(*(range(1+missing[i][loc]) for loc in locations)):
            num = lo[i:i+1].copy()
            for loc,value in zip(locations,assignment):
                num[(0,*loc)] += value
            values.append(measure(num,total[i:i+1]))
        for key in keys:
            for q,interval in bounds[key].items():
                observed = [v[key][q] for v in values]
                interval[0] += min(observed)
                interval[1] += max(observed)
    check(bounds["raw"]["conflicts"] == [76,76] and bounds["two_se"]["conflicts"] == [253,253]
          and bounds["cbc"]["conflicts"] == [477,489] and bounds["two_se"]["switches"] == [31,31]
          and bounds["cbc"]["switches"] == [83,85], "Unexpected Study C results")
    if test_sources:
        bins = [0] * 5
        for count,case in zip(test_counts,doc["cases"]):
            n = len(case["requirements"])
            check(0 <= count <= n, "Unexpected partial behavior")
            index = next(i for i,upper in enumerate((.15,.25,.40,.70,1.0)) if count/n <= upper)
            bins[index] += 1
        check(bins == [3,7,7,4,3], "Unexpected construction strata")
        print("Verified reference examples and construction strata in all 24 workspaces.")
    return dict(format="controlled-results-v1", workspaces=24, decisions=768, pairs=2688,
                missing_criteria=int(missing.sum()), possible_binary_completions=2**int(missing.sum()),
                bounds=bounds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--output", type=Path)
    parser.add_argument("--test-sources", action="store_true",
                        help="Execute curated source examples. Only use for trusted inputs.")
    args = parser.parse_args()
    payload = (json.dumps(run(args.test_sources), indent=2, sort_keys=True) + "\n").encode()
    if args.check:
        check(payload == (HERE / "results.json").read_bytes(), "Results differ")
        print("Verified controlled Study C results.")
    else:
        with args.output.open("xb") as stream:
            stream.write(payload)


if __name__ == "__main__":
    main()
