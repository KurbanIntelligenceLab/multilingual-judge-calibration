"""Evaluate the complete fixed English criterion cohorts and archive transfer."""
import csv
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LANGS = ("English", "Spanish")
JUDGES = ("GPT-4o", "GPT-5.4", "Claude Sonnet 4.6", "Gemini 3 Flash Preview")


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def mean(values):
    values = list(values)
    return sum(values, F(0)) / len(values)


def main():
    rows = read("scores.csv")
    refs = {r["case"]: F(100 * int(r["satisfied"]), int(r["total"]))
            for r in read("references.csv")}
    scores = {(r["case"], r["language"], r["judge"], int(r["repeat"])):
              F(100 * int(r["satisfied"]), int(r["total"])) for r in rows}
    assert len(scores) == len(rows) == 216
    prior = sorted({r["case"] for r in rows if r["cohort"] == "prior"})
    fresh = sorted({r["case"] for r in rows if r["cohort"] == "fresh"})
    assert len(prior) == 5 and len(fresh) == 4
    assert all((t, l, j, k) in scores for t in prior + fresh
               for l in LANGS for j in JUDGES for k in (1, 2, 3))

    def fit(tasks):
        grid = {(l, j): mean(scores[t, l, j, k] for t in tasks for k in (1, 2, 3))
                for l in LANGS for j in JUDGES}
        return {(l, j): grid[l, j] - mean(grid[l, b] for b in JUDGES)
                - mean(grid[a, j] for a in LANGS) + mean(grid.values())
                for l in LANGS for j in JUDGES}

    earlier = {(r["language"], r["judge"]): F(r["offset"]) for r in read("offsets.csv")
               if r["method"] == "same_protocol_5"}
    assert len(earlier) == 8 and all(abs(fit(prior)[k]-earlier[k]) < F(1,10**9) for k in earlier)
    saved = {(r["language"], r["judge"]): F(r["offset"]) for r in read("offsets.csv")
             if r["method"] == "archive_full_44"}
    archive = read("archive_scores.csv")
    tasks = {r["task"] for r in archive}
    assert len(archive) == 2112 and len(tasks) == 44
    assert not tasks.intersection({"02", "04", "13", "21", "22", "30",
                                   "39", "44", "50", "52", "54"})
    cells = defaultdict(list)
    for r in archive:
        cells[r["language"], r["judge"]].append(F(r["score"]).limit_denominator(10000))
    assert len(cells) == 48 and all(len(v) == 44 for v in cells.values())
    grid = {key: mean(v) for key, v in cells.items()}
    al = {l: mean(v for (a, _), v in grid.items() if a == l) for l, _ in grid}
    aj = {j: mean(v for (_, b), v in grid.items() if b == j) for _, j in grid}
    all_offsets = {(l, j): v - al[l] - aj[j] + mean(grid.values())
                   for (l, j), v in grid.items()}
    names = {"Claude Sonnet 4.6": "Sonnet", "Gemini 3 Flash Preview": "Gemini"}
    archived = {(l, j): all_offsets[l, names.get(j, j)] for l in LANGS for j in JUDGES}
    assert len(saved) == 8 and all(abs(archived[k] - saved[k]) < F(1, 10**9)
                                   for k in saved)

    def summary(tasks, method):
        raw, corrected = [], []
        by_key = {}
        for t in tasks:
            offsets = (fit([x for x in prior if x != t]) if t in prior else fit(prior))
            if method == "archive":
                offsets = archived
            if method == "raw":
                offsets = {key: F(0) for key in archived}
            for l in LANGS:
                for j in JUDGES:
                    for k in (1, 2, 3):
                        v = scores[t, l, j, k] - offsets[l, j]
                        truth = refs[t] > 25
                        raw.append((scores[t, l, j, k], refs[t], truth))
                        corrected.append((v, refs[t], truth))
                        by_key[t, l, j, k] = v > 25
        raw_ok = [(v > 25) == truth for v, _, truth in raw]
        ok = [(v > 25) == truth for v, _, truth in corrected]
        n = len(ok)
        agree = sum(by_key[t, "English", j, k] == by_key[t, "Spanish", j, k]
                    for t in tasks for j in JUDGES for k in (1, 2, 3))
        def gap_discrepancy(values):
            return mean(abs(
                mean(values[t, "English", a, k] - values[t, "English", b, k] for k in (1, 2, 3))
                - mean(values[t, "Spanish", a, k] - values[t, "Spanish", b, k] for k in (1, 2, 3)))
                for t in tasks for a, b in combinations(JUDGES, 2))

        adjusted_scores = {}
        for t in tasks:
            offsets = fit([x for x in prior if x != t]) if t in prior else fit(prior)
            if method == "archive":
                offsets = archived
            if method == "raw":
                offsets = {key: F(0) for key in archived}
            for l in LANGS:
                for j in JUDGES:
                    for k in (1, 2, 3):
                        adjusted_scores[t, l, j, k] = scores[t, l, j, k] - offsets[l, j]
        discrepancy = gap_discrepancy(adjusted_scores)

        return (f"n={n} correct={sum(ok)} false_accepts="
                f"{sum(v > 25 and not truth for v, _, truth in corrected)} false_rejects="
                f"{sum(v <= 25 and truth for v, _, truth in corrected)} "
                f"fixes={sum(not a and b for a,b in zip(raw_ok,ok))} "
                f"harms={sum(a and not b for a,b in zip(raw_ok,ok))} "
                f"MAE={float(mean(abs(v-g) for v,g,_ in corrected)):.6f} "
                f"language_agreement={agree}/{n//2} gap_discrepancy={float(discrepancy):.6f}")

    for label, tasks, methods in (("prior", prior, ("raw", "same")),
                                  ("fresh", fresh, ("raw", "same", "archive"))):
        for method in methods:
            print(label, method, summary(tasks, method))
    # A gate that never changes cannot improve for *any* fixed reference.
    # Group changes by artifact so repeats cannot be mistaken for corroboration.
    for name, collection in (("fixed", [r for r in rows if r["case"] in fresh]),
                             ("rubric", read("rubric_scores.csv"))):
        changed = defaultdict(int)
        for row in collection:
            j = {"gpt4o":"GPT-4o", "gpt54":"GPT-5.4"}.get(row["judge"],row["judge"])
            s = F(100*int(row["satisfied"]),int(row["total"]))
            adj = s-archived[row["language"],j]
            if (s > 25) != (adj > 25):
                changed[row["case"]] += 1
        assert dict(changed) == {"FOH-B": 3 if name == "fixed" else 8}
        print("changed_by_archive_fit",name,dict(changed))
    overlap = read("overlap.csv")
    for rubric in ("English", "ArchivedSpanish", "IndependentSpanish"):
        group = [r for r in overlap if r["rubric"] == rubric]
        print("factorial_vs_main", rubric, "arms", len(group),
              "same_verdict_vectors", sum(int(r["same_verdict_vector"]) for r in group),
              "identical_request_sequences", sum(int(r["all_requests_same"]) for r in group),
              "matching_requests", sum(int(r["matching_requests"]) for r in group),
              "/", sum(int(r["compared_requests"]) for r in group))


if __name__ == "__main__":
    main()
