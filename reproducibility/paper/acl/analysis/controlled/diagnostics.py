"""Post hoc checks of decision ties and the paired Study C follow-up.

Reads only the released analysis inputs in this folder and its parent folders.
No provider calls are made. The checker does not execute supplied code.
"""

from __future__ import annotations

import argparse
import csv
from itertools import product
import json
from math import fsum, sqrt
from pathlib import Path
from statistics import stdev

HERE = Path(__file__).resolve().parent
EPS = 1e-9
METHODS = ("raw", "cbc", "conservative", "tie_alternative")


def read(path: Path):
    return json.loads(path.read_bytes())


def mean(values):
    values = list(values)
    return fsum(values) / len(values)


def double_center(matrix, lang, judge):
    return (
        matrix[lang][judge]
        - mean(row[judge] for row in matrix)
        - mean(matrix[lang])
        + mean(mean(row) for row in matrix)
    )


def fit(z):
    return mean(z), stdev(z) / sqrt(len(z))


def decisions(score, offset, se, threshold):
    raw = score > threshold + EPS
    adjusted = score - offset
    cbc = adjusted > threshold + EPS
    if raw:
        conservative = adjusted >= threshold - 2 * se - EPS
    else:
        conservative = score < threshold - EPS and adjusted > threshold + 2 * se + EPS
    tied_promotion = (
        abs(score - threshold) <= EPS and adjusted > threshold + 2 * se + EPS
    )
    alternative = conservative or tied_promotion
    return {
        "raw": raw,
        "cbc": cbc,
        "conservative": conservative,
        "tie_alternative": alternative,
    }


def conflict_count(panel, fits, threshold):
    # A panel is language x judge. Count unordered cross-language pairs.
    result = {}
    for method in METHODS:
        by_judge = []
        for judge in range(len(fits[0])):
            outcomes = [
                decisions(panel[lang][judge], *fits[lang][judge], threshold)[method]
                for lang in range(len(panel))
            ]
            passed = sum(outcomes)
            by_judge.append(passed * (len(outcomes) - passed))
        result[method] = sum(by_judge)
    return result


def switch_count(panel, fits, threshold):
    counts = {method: 0 for method in METHODS}
    for lang, row in enumerate(panel):
        for judge, score in enumerate(row):
            prediction = decisions(score, *fits[lang][judge], threshold)
            for method in METHODS:
                counts[method] += int(prediction[method] != prediction["raw"])
    return counts


def summarize_panels(panels, fit_panels, threshold):
    total_conflicts = {method: 0 for method in METHODS}
    total_switches = {method: 0 for method in METHODS}
    for panel, fits in zip(panels, fit_panels, strict=True):
        c = conflict_count(panel, fits, threshold)
        s = switch_count(panel, fits, threshold)
        for method in METHODS:
            total_conflicts[method] += c[method]
            total_switches[method] += s[method]
    return {"conflicts": total_conflicts, "switches": total_switches}


def archive_check(root, languages, judges):
    path = root.parents[2] / "analysis" / "task_level_scores.csv"
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    tasks = sorted({r["task"] for r in rows})
    lookup = {
        (r["task"], r["language"], r["backbone"]): float(r["score"]) for r in rows
    }
    assert len(tasks) == 55 and len(lookup) == 55 * 8 * 6
    cubes = [
        [[lookup[(task, lang, judge)] for judge in judges] for lang in languages]
        for task in tasks
    ]
    outputs = []
    all_fits = []
    for holdout, panel in enumerate(cubes):
        calibration = [task for i, task in enumerate(cubes) if i != holdout]
        z = {
            (lang, judge): [double_center(m, lang, judge) for m in calibration]
            for lang in range(8)
            for judge in range(6)
        }
        fits = [[fit(z[lang, judge]) for judge in range(6)] for lang in range(8)]
        outputs.append(panel)
        all_fits.append(fits)
    result = summarize_panels(outputs, all_fits, 25.0)
    assert result["conflicts"]["raw"] == 1503
    assert result["conflicts"]["cbc"] == 1340
    assert result["conflicts"]["conservative"] == 1342
    assert result["conflicts"]["tie_alternative"] == 1345
    assert result["switches"]["conservative"] == 73
    assert result["switches"]["tie_alternative"] == 80
    return result


def fit_four(c):
    assert len(c["archive25"]) == 25
    selected = c["archive_columns"]
    z = {
        (lang, judge): [
            double_center(matrix, lang, source_judge) for matrix in c["archive25"]
        ]
        for lang in range(8)
        for judge, source_judge in enumerate(selected)
    }
    return [[fit(z[lang, judge]) for judge in range(4)] for lang in range(8)], z


def study_b(c, fits):
    cases = sorted({row[0] for row in c["decisions"]})
    assert len(cases) == 14
    lookup = {
        (case, language, judge): (k, n)
        for case, language, judge, k, n in c["decisions"]
    }
    panels = []
    for case in cases:
        panels.append(
            [
                [
                    100
                    * lookup[(case, language, judge)][0]
                    / lookup[(case, language, judge)][1]
                    for judge in c["judges"]
                ]
                for language in c["languages"]
            ]
        )
    result = summarize_panels(panels, [fits] * len(panels), 25.0)
    assert result["conflicts"]["raw"] == 146
    assert result["conflicts"]["cbc"] == 314
    assert result["conflicts"]["conservative"] == 240
    assert result["conflicts"]["tie_alternative"] == 245
    assert result["switches"]["cbc"] == 46
    assert result["switches"]["conservative"] == 22
    assert result["switches"]["tie_alternative"] == 29
    return result, lookup, cases


def study_c(cases, fits):
    per_case = []
    missing_votes = 0
    for case in cases:
        n = len(case["requirements"])
        missing_votes += sum(
            value is None
            for language in case["votes"]
            for judge in language
            for value in judge
        )
        ranges = [
            [
                range(
                    sum(v is True for v in case["votes"][lang][judge]),
                    sum(v is True for v in case["votes"][lang][judge])
                    + sum(v is None for v in case["votes"][lang][judge])
                    + 1,
                )
                for judge in range(4)
            ]
            for lang in range(8)
        ]
        minima = {}
        maxima = {}
        options = [ranges[lang][judge] for lang in range(8) for judge in range(4)]
        for counts in product(*options):
            panel = [
                [100 * counts[lang * 4 + judge] / n for judge in range(4)]
                for lang in range(8)
            ]
            c = conflict_count(panel, fits, 25.0)
            s = switch_count(panel, fits, 25.0)
            for method in METHODS:
                for key, values in (("conflicts", c), ("switches", s)):
                    name = method + "." + key
                    minima.setdefault(name, values[method])
                    maxima.setdefault(name, values[method])
                    minima[name] = min(minima[name], values[method])
                    maxima[name] = max(maxima[name], values[method])
        per_case.append((minima, maxima))
    bounds = {}
    for method in METHODS:
        bounds[method] = {}
        for key in ("conflicts", "switches"):
            name = method + "." + key
            bounds[method][key] = [
                sum(row[0][name] for row in per_case),
                sum(row[1][name] for row in per_case),
            ]
    assert bounds["raw"]["conflicts"] == [76, 76]
    assert bounds["cbc"]["conflicts"] == [477, 489]
    assert bounds["conservative"]["conflicts"] == [253, 253]
    assert bounds["conservative"]["switches"] == [31, 31]
    assert bounds["tie_alternative"]["conflicts"] == [291, 291]
    assert bounds["tie_alternative"]["switches"] == [43, 43]
    assert len(cases) * 32 == 768 and missing_votes == 17
    return {
        "decisions": len(cases) * 32,
        "missing_criterion_votes": missing_votes,
        "all_missing_assignments": 2**missing_votes,
        "metric_bounds": bounds,
    }


def pair_stats(votes, truth, fits, threshold):
    missing = [
        (arm, idx)
        for arm, row in enumerate(votes)
        for idx, value in enumerate(row)
        if value is None
    ]
    metrics = []
    for assignment in product((False, True), repeat=len(missing)):
        completed = [row.copy() for row in votes]
        for (arm, idx), value in zip(missing, assignment, strict=True):
            completed[arm][idx] = value
        scores = [100 * mean(row) for row in completed]
        pred = [decisions(x, *fits, threshold) for x in scores]
        row = {}
        for method in METHODS:
            ok = pred[0][method] and not pred[1][method]
            raw_ok = pred[0]["raw"] and not pred[1]["raw"]
            row[method + ".paired"] = int(ok)
            row[method + ".difference"] = int(ok) - int(raw_ok)
            row[method + ".lost"] = int(raw_ok and not ok)
            row[method + ".gained"] = int(ok and not raw_ok)
            exact = completed == truth
            row[method + ".lost_perfect"] = int(exact and raw_ok and not ok)
        metrics.append(row)
    bounds = {
        key: [min(r[key] for r in metrics), max(r[key] for r in metrics)]
        for key in metrics[0]
    }
    complete = missing == []
    return bounds, (metrics[0] if complete else None), len(missing)


def paired_followup(pairs, fits, refit_fits):
    totals = []
    by_judge = {j: [] for j in range(4)}
    by_language = {i: [] for i in range(8)}
    complete_count = perfect_count = perfect_lost = false_pass = false_fail = 0
    persistent = persistent_one_margin = persistent_two_margin = 0
    details = []
    complete_metrics = []
    missing_count = 0
    for case in pairs["cases"]:
        n = len(case["pass"]["outcomes"])
        truth = [case[arm]["outcomes"] for arm in ("pass", "fail")]
        assert 4 * sum(truth[0]) > n >= 4 * sum(truth[1])
        for lang in range(8):
            for judge in range(4):
                votes = [
                    case[arm]["votes"][lang][judge].copy() for arm in ("pass", "fail")
                ]
                bounds, exact, miss = pair_stats(votes, truth, fits[lang][judge], 25.0)
                missing_count += miss
                totals.append(bounds)
                by_judge[judge].append(bounds)
                by_language[lang].append(bounds)
                if exact is None:
                    continue
                complete_metrics.append(exact)
                complete_count += 1
                exact_votes = [[x is True for x in row] for row in votes]
                if exact_votes == truth:
                    perfect_count += 1
                if exact["conservative.lost_perfect"]:
                    perfect_lost += 1
                    raw_good, raw_bad = [100 * mean(row) for row in exact_votes]
                    cons_good = decisions(raw_good, *fits[lang][judge], 25.0)[
                        "conservative"
                    ]
                    cons_bad = decisions(raw_bad, *fits[lang][judge], 25.0)[
                        "conservative"
                    ]
                    assert cons_good == cons_bad
                    wrong_score = raw_bad if cons_bad else raw_good
                    direction = 1 if cons_bad else -1
                    crosses = clears_one = clears_two = 0
                    for deleted in refit_fits[(lang, judge)]:
                        offset, se = deleted
                        distance = direction * (wrong_score - offset - 25.0)
                        crosses += int(distance > EPS)
                        clears_one += int(distance > se + EPS)
                        clears_two += int(distance > 2 * se + EPS)
                    assert crosses == 25
                    persistent += crosses == 25
                    persistent_one_margin += clears_one == 25
                    persistent_two_margin += clears_two == 25
                    false_pass += int(cons_bad)
                    false_fail += int(not cons_bad)
                    details.append((case["library"], lang, judge, crosses, clears_two))
    assert len(totals) == 480 and missing_count == 16
    assert complete_count == 465 and perfect_count == 242
    assert perfect_lost == 19 and false_pass == 6 and false_fail == 13
    assert persistent == 19 and persistent_one_margin == 19
    assert persistent_two_margin == 16
    keys = totals[0]
    aggregate = {
        key: [sum(row[key][i] for row in totals) for i in (0, 1)] for key in keys
    }
    assert aggregate["conservative.paired"] == [255, 261]
    assert aggregate["conservative.difference"] == [-23, -19]
    assert aggregate["conservative.lost"] == [21, 24]
    assert aggregate["conservative.gained"] == [1, 2]
    assert aggregate["conservative.lost_perfect"] == [19, 20]
    complete_aggregate = {
        method: {
            metric: sum(row[method + "." + metric] for row in complete_metrics)
            for metric in ("paired", "lost", "gained")
        }
        for method in METHODS
    }
    assert complete_aggregate["raw"]["paired"] == 274
    assert complete_aggregate["cbc"]["paired"] == 229
    assert complete_aggregate["conservative"] == {
        "paired": 254,
        "lost": 21,
        "gained": 1,
    }
    # Scoring-only deletion leaves the original fit and every retained score intact.
    without = {}
    for omitted in range(4):
        keep = [r for j, group in by_judge.items() if j != omitted for r in group]
        without[pairs["judges"][omitted]] = [
            sum(row["conservative.difference"][i] for row in keep) for i in (0, 1)
        ]
    assert without[pairs["judges"][1]] == [-7, -7]
    by_omitted_language = {}
    for omitted, name in enumerate(pairs["languages"]):
        keep = [r for lang, group in by_language.items() if lang != omitted for r in group]
        assert len(keep) == 420
        bounds = [sum(r["conservative.difference"][i] for r in keep) for i in (0, 1)]
        assert bounds[1] < 0
        by_omitted_language[name] = bounds
    losses_by_judge = {
        name: sum(x[2] == i for x in details) for i, name in enumerate(pairs["judges"])
    }
    assert list(losses_by_judge.values()) == [0, 11, 6, 2]
    assert aggregate["tie_alternative.difference"] == [-22, -18]
    return {
        "pairs": 480,
        "decisions": 960,
        "missing_criterion_votes": missing_count,
        "complete_pairs": complete_count,
        "complete_pairs_with_every_criterion_correct": perfect_count,
        "complete_case_results": complete_aggregate,
        "all_assignment_bounds": aggregate,
        "conservative_losses_with_all_votes_correct": perfect_lost,
        "those_losses_false_pass": false_pass,
        "those_losses_false_fail": false_fail,
        "crossing_survives_each_calibration_task_deletion": persistent,
        "clears_one_se_after_each_calibration_task_deletion": persistent_one_margin,
        "also_clears_full_two_se_margin_after_each_deletion": persistent_two_margin,
        "scoring_only_omit_one_judge": without,
        "scoring_only_omit_one_language": by_omitted_language,
        "complete_losses_with_all_votes_correct_by_judge": losses_by_judge,
        "loss_library_ids": sorted({x[0] for x in details}),
    }


def p04_inversion(c, lookup, cases):
    results = []
    bits = read(HERE.parent / "prospective" / "diagnostic_inputs.json")["verdict_bits"]
    case_index = {name: idx for idx, name in enumerate(cases)}
    for name in ("P04.1", "P04.2"):
        k, n = lookup[(name, "Spanish", "GPT-4o (2024-08-06)")]
        mask = bits[case_index[name]][c["languages"].index("Spanish")][
            c["judges"].index("GPT-4o (2024-08-06)")
        ]
        assert mask.bit_count() == k and 0 <= mask < 2**n
        language = c["languages"].index("Spanish")
        judge = c["judges"].index("GPT-4o (2024-08-06)")
        score = 100 * k / n
        source_judge = c["archive_columns"][judge]
        offset, se = fit(
            [double_center(panel, language, source_judge) for panel in c["archive25"]]
        )
        prediction = decisions(score, offset, se, 25.0)
        results.append((name, k, n, mask, score, offset, se, prediction))
    assert results[0][1:3] == (1, 8) and results[1][1:3] == (2, 8)
    assert results[0][3] & results[1][3] == results[0][3]
    assert results[0][7]["raw"] is False and results[0][7]["conservative"] is True
    assert results[1][7]["raw"] is False and results[1][7]["conservative"] is False
    return results


def run():
    c = read(HERE.parent / "prospective" / "counts.json")
    reference = read(HERE / "paired_results.json")
    originals = read(HERE / "inputs.json")["cases"]
    pairs = read(HERE / "paired_inputs.json")
    assert c["judges"] == pairs["judges"] and c["languages"] == pairs["languages"]
    fits, z = fit_four(c)
    refits = {
        (lang, judge): [
            fit([value for i, value in enumerate(z[lang, judge]) if i != deleted])
            for deleted in range(25)
        ]
        for lang in range(8)
        for judge in range(4)
    }
    archive = archive_check(HERE, c["languages"], c["archive_judges"])
    b, lookup, case_names = study_b(c, fits)
    c_bounded = study_c(originals, fits)
    paired = paired_followup(pairs, fits, refits)
    for method, reference_name in (
        ("raw", "raw"),
        ("cbc", "cbc"),
        ("conservative", "two_se"),
    ):
        assert paired["all_assignment_bounds"][method + ".paired"] == reference[
            "totals"
        ][reference_name + ".paired"]
    inversion = p04_inversion(c, lookup, case_names)

    thresholds = []
    for threshold in (25.0, 26.0, 27.0, 28.0):
        maximum_fail = max(
            100 * mean(case["fail"]["outcomes"]) for case in pairs["cases"]
        )
        minimum_pass = min(
            100 * mean(case["pass"]["outcomes"]) for case in pairs["cases"]
        )
        assert maximum_fail <= threshold < minimum_pass
        pair_rows = []
        for case in pairs["cases"]:
            truth = [case[arm]["outcomes"] for arm in ("pass", "fail")]
            for lang in range(8):
                for judge in range(4):
                    v = [
                        case[arm]["votes"][lang][judge].copy()
                        for arm in ("pass", "fail")
                    ]
                    bounds, _, _ = pair_stats(v, truth, fits[lang][judge], threshold)
                    pair_rows.append(bounds)
        totals = pair_rows
        delta = {
            method: [
                sum(row[method + ".difference"][i] for row in totals) for i in (0, 1)
            ]
            for method in METHODS
        }
        success = {
            method: [sum(row[method + ".paired"][i] for row in totals) for i in (0, 1)]
            for method in METHODS
        }
        thresholds.append(
            {
                "threshold_percent": int(threshold),
                "raw_paired_successes": success["raw"],
                "cbc_paired_successes": success["cbc"],
                "conservative_paired_successes": success["conservative"],
                "conservative_change_from_raw": delta["conservative"],
                "conservative_losses_despite_all_votes_correct": [
                    sum(row["conservative.lost_perfect"][i] for row in totals)
                    for i in (0, 1)
                ],
            }
        )
    assert [row["conservative_change_from_raw"] for row in thresholds] == [
        [-23, -19],
        [-26, -22],
        [-40, -35],
        [-41, -36],
    ]
    return {
        "status": "post-hoc diagnostic, not prospectively specified",
        "fit": "same frozen 25-task six-judge archive fit, four retained scoring judges",
        "gate": "strictly greater than threshold, percentage points",
        "archive_leave_one_task_out": archive,
        "study_b": b,
        "study_b_spanish_gpt4o_inversion": [
            {
                "checkpoint": name,
                "credited": f"{k}/{n}",
                "raw_score_percent": score,
                "frozen_offset": offset,
                "frozen_standard_error": se,
                "predictions_at_25": prediction,
                "requirement_mask": mask,
            }
            for name, k, n, mask, score, offset, se, prediction in inversion
        ],
        "original_study_c": c_bounded,
        "paired_study_c": paired,
        "paired_study_c_threshold_sensitivity": thresholds,
    }


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--check", action="store_true")
    target.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run()
    if args.check:
        expected = read(HERE / "diagnostics.json")
        assert result == expected
        print(
            "Verified tie handling, paired outcomes, deletion checks and scoring-only sensitivity."
        )
    else:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(result, f, sort_keys=True, indent=2)
            f.write("\n")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
