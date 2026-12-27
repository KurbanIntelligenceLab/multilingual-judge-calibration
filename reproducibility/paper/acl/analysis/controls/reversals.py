"""Summarize strict reversals of mean scores across instruction languages."""
import csv
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LANGUAGES = ("English", "Spanish")
TASKS = {"P39": 39, "POH-A": 21, "POH-B": 30, "POH-C": 54, "POH-D": 44,
         "FOH-A": 2, "FOH-B": 13, "FOH-C": 22, "FOH-D": 50}


def load_means(name, group_keys):
    groups = defaultdict(list)
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in group_keys)
            groups[key].append(Fraction(100 * int(row["satisfied"]), int(row["total"])))
    assert all(len(values) == 3 for values in groups.values())
    return {key: sum(values) / len(values) for key, values in groups.items()}


def report(label, means):
    judges = sorted({key[1] for key in means})
    pairs = list(combinations(judges, 2))
    reversals = []
    ties = 0
    for a, b in pairs:
        gaps = [means[lang, a] - means[lang, b] for lang in LANGUAGES]
        if gaps[0] * gaps[1] < 0:
            reversals.append(f"{a} - {b} {float(gaps[0]):+.2f} to {float(gaps[1]):+.2f}")
        elif 0 in gaps:
            ties += 1
    print(f"{label}: {len(reversals)}/{len(pairs)} strict reversals, {ties} pairs with ties")
    for reversal in reversals:
        print(f"  {reversal} score points")


def main():
    scores = load_means("scores.csv", ("case", "language", "judge"))
    print("Fixed English criteria")
    for case, task in TASKS.items():
        means = {(lang, judge): value for (c, lang, judge), value in scores.items() if c == case}
        report(f"{case} (task {task:02})", means)
    print("Task 39 factorial")
    factorial = load_means("task39_factorial.csv", ("rubric", "language", "judge"))
    for rubric in ("english", "archived_spanish", "sonnet_spanish"):
        means = {(lang, judge): value for (r, lang, judge), value in factorial.items() if r == rubric}
        report(rubric, means)
        for judge in ("GPT-4o", "GPT-5.4"):
            shift = means["Spanish", judge] - means["English", judge]
            print(f"  {judge} Spanish minus English {float(shift):+.2f} points")


if __name__ == "__main__":
    main()
