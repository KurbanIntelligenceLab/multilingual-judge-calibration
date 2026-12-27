"""Recompute fixed English criterion gate comparisons using Python's standard library."""
import csv
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
JUDGES = ("GPT-4o", "GPT-5.4", "Claude Sonnet 4.6", "Gemini 3 Flash Preview")
LANGS = ("English", "Spanish")


def mean(values):
    values = list(values)
    return sum(values, Fraction(0)) / len(values)


def main():
    with (ROOT / "scores.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (ROOT / "references.csv").open(encoding="utf-8", newline="") as stream:
        refs = {r["case"]: Fraction(100 * int(r["satisfied"]), int(r["total"]))
                for r in csv.DictReader(stream)}
    prior = {r["case"] for r in rows if r["cohort"] == "prior"}
    fresh = {r["case"] for r in rows if r["cohort"] == "fresh"}
    assert len(prior) == 5 and len(fresh) == 4 and prior.isdisjoint(fresh)
    cells = defaultdict(list)
    for r in rows:
        cells[r["case"], r["language"], r["judge"]].append(
            (int(r["repeat"]), Fraction(100 * int(r["satisfied"]), int(r["total"]))))
    assert len(rows) == 216 and len(cells) == 9 * 2 * 4
    assert all(sorted(n for n, _ in values) == [1, 2, 3] for values in cells.values())

    def offsets(training):
        grid = {(l, j): mean(mean(v for _, v in cells[t, l, j]) for t in training)
                for l in LANGS for j in JUDGES}
        lm = {l: mean(grid[l, j] for j in JUDGES) for l in LANGS}
        jm = {j: mean(grid[l, j] for l in LANGS) for j in JUDGES}
        return {(l, j): v - lm[l] - jm[j] + mean(grid.values())
                for (l, j), v in grid.items()}

    records = []
    for t in sorted(prior | fresh):
        training = prior - {t} if t in prior else prior
        beta = offsets(training)
        for l in LANGS:
            for j in JUDGES:
                for repeat, raw in sorted(cells[t, l, j]):
                    corrected = raw - beta[l, j]
                    gold = refs[t]
                    records.append((t, l, j, repeat, raw, corrected, gold))
    def summarize(group):
        raw_err = [abs(r[4] - r[6]) for r in group]
        cbc_err = [abs(r[5] - r[6]) for r in group]
        raw_ok = [(r[4] > 25) == (r[6] > 25) for r in group]
        cbc_ok = [(r[5] > 25) == (r[6] > 25) for r in group]
        return {"judgments": len(group), "raw_mae": float(mean(raw_err)),
                "cbc_mae": float(mean(cbc_err)), "raw_correct": sum(raw_ok),
                "cbc_correct": sum(cbc_ok),
                "fixes": sum(not a and b for a, b in zip(raw_ok, cbc_ok)),
                "harms": sum(a and not b for a, b in zip(raw_ok, cbc_ok)),
                "closer": sum(b < a for a, b in zip(raw_err, cbc_err)),
                "farther": sum(b > a for a, b in zip(raw_err, cbc_err))}
    result = {"prior_leave_one_task_out": summarize([r for r in records if r[0] in prior]),
              "fresh_disjoint_five_task_fit": summarize([r for r in records if r[0] in fresh]),
              "by_case": {t: summarize([r for r in records if r[0] == t])
                          for t in sorted(prior | fresh)}}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
    with (ROOT / "task39.csv").open(encoding="utf-8", newline="") as stream:
        task39 = list(csv.DictReader(stream))
    gold = Fraction(500, 7)
    print("Task 39 archive fit", json.dumps({
        "judgments": len(task39),
        "raw_mae": float(mean(abs(Fraction(100 * int(r["satisfied"]), int(r["total"])) - gold)
                              for r in task39)),
        "cbc_mae": float(mean(abs(Fraction(100 * int(r["satisfied"]), int(r["total"]))
                                   - Fraction(r["archive_offset"]) - gold) for r in task39)),
    }, indent=2))
    with (ROOT / "rubric_scores.csv").open(encoding="utf-8", newline="") as stream:
        scores = list(csv.DictReader(stream))
    with (ROOT / "offsets.csv").open(encoding="utf-8", newline="") as stream:
        offset_rows = list(csv.DictReader(stream))
        offsets = {(r["method"], r["language"], r["judge"]): Fraction(r["offset"])
                   for r in offset_rows}
        assert len(offsets) == len(offset_rows)
    ref = {r["case"]: Fraction(100 * int(r["satisfied"]), int(r["total"]))
           for r in csv.DictReader((ROOT / "references.csv").open(encoding="utf-8"))}
    result = {}
    for method in ("raw", "same_protocol_5", "archive_full_44"):
        correct, fixes, harms = 0, 0, 0
        groups = defaultdict(list)
        for r in scores:
            judge = {"gpt4o": "GPT-4o", "gpt54": "GPT-5.4"}[r["judge"]]
            raw = Fraction(100 * int(r["satisfied"]), int(r["total"]))
            value = raw if method == "raw" else raw - offsets[method, r["language"], judge]
            ok = (value > 25) == (ref[r["case"]] > 25)
            raw_ok = (raw > 25) == (ref[r["case"]] > 25)
            correct += ok
            fixes += ok and not raw_ok
            harms += raw_ok and not ok
            groups[r["case"], r["rubric"], r["language"], judge].append(value)
        discrepancies = []
        flips=[]
        for case in sorted({r["case"] for r in scores}):
            for rubric in sorted({r["rubric"] for r in scores}):
                gaps = {l: mean(groups[case, rubric, l, "GPT-4o"]) -
                           mean(groups[case, rubric, l, "GPT-5.4"]) for l in LANGS}
                discrepancies.append(abs(gaps["English"] - gaps["Spanish"]))
                if gaps["English"]*gaps["Spanish"] < 0:
                    flips.append([case, rubric, float(gaps['English']), float(gaps['Spanish'])])
        result[method] = {"judgments": len(scores), "correct": correct,
                          "fixes": fixes, "harms": harms,
                          "task_rubric_blocks": len(discrepancies), "reversals": flips,
                          "mean_gap_discrepancy": float(mean(discrepancies))}
    print("Fresh translation study", json.dumps(result, indent=2))
