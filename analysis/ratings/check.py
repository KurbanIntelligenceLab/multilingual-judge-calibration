"""Recompute Section 9 agreement from anonymous case counts."""
import csv
from itertools import product
from pathlib import Path

panels = {}
with Path(__file__).with_name("counts.csv").open(newline="") as stream:
    for name, *fields in list(csv.reader(stream))[1:]:
        case, yes, no, unsure, disputed, n, raw, low, high, cons = map(int, fields)
        total = yes + no + unsure + disputed
        assert 0 <= low <= high <= n and 0 <= raw <= n and 0 <= cons <= n
        labels = [1] if 4*yes > total else [0] if 4*(total-no) <= total else [0, 1]
        panels.setdefault(name, []).append((labels, n, raw, low, high, cons, total, disputed))

def matches(rows, labels):
    # A failure reverses the endpoints of the CBC pass-count interval.
    result = [0]*4
    for (_, n, raw, low, high, cons, _, _), label in zip(rows, labels, strict=True):
        counts = [raw, low, high, cons] if label else [n-raw, n-high, n-low, n-cons]
        result = [a+b for a,b in zip(result, counts)]
    return result

expected = {"single":[1157,1189,1189,1169], "pooled":[403,403,403,400],
            "B":[221,242,242,233], "C":[682,613,615,659]}
for name, rows in panels.items():
    resolved = [r for r in rows if len(r[0]) == 1]
    labels = [r[0][0] for r in resolved]
    scores = matches(resolved, labels)
    assert scores == expected[name]
    print(name, "requirements", sum(r[6] for r in rows), "disputed", sum(r[7] for r in rows),
          "pass/fail/open", sum(labels), labels.count(0), len(rows)-len(resolved),
          "decisions", sum(r[1] for r in resolved), "raw/CBC low/high/conservative", scores)
    n_resolved = sum(r[1] for r in resolved)
    rates = [f"{100 * hits / n_resolved:.1f}" for hits in scores]
    interval = rates[1] if rates[1] == rates[2] else f"{rates[1]}-{rates[2]}"
    print(f"Section 9 ratings {name} (n={n_resolved}) raw {rates[0]}%, CBC {interval}%, Conservative CBC {rates[3]}%")
    if name != "C":
        assert sum(labels) == 0
    if name == "B":
        changes = []
        always_fail_margins = []
        for choices in product(*(r[0] for r in rows)):
            raw, low, high, cons = matches(rows, choices)
            assert low == high
            changes.append((low-raw, cons-raw))
            always_fail = sum(r[1] for r, label in zip(rows, choices, strict=True) if not label)
            always_fail_margins.append((always_fail - low, always_fail - cons))
        assert len(changes) == 8 and min(changes) == (18,12) and max(changes) == (24,12)
        assert all(c == 12 for _,c in changes)
        print("B changes from raw across all assignments", changes)
        assert len(always_fail_margins) == 8
        assert min(always_fail_margins) == (20, 28)
        assert max(always_fail_margins) == (200, 210)
        print("B extra matches for always failing over CBC and Conservative CBC", always_fail_margins)
assert panels.keys() == expected.keys()
