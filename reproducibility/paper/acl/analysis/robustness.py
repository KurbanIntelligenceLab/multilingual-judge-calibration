"""Offline sensitivity analysis for the complete task score panel.

Run with Python 3 and NumPy: python robustness.py
Inputs are analysis/task_level_scores.csv and
acl/analysis/provenance/workspaces.csv relative to the paper directory.
The JSON output is written beside this script. No model calls are made.
"""
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
SEED = 20261223
N_MASK = 1000
N_BOOT = 5000
EPS = 1e-9


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def center(y):
    return (y - y.mean(axis=-1, keepdims=True)
            - y.mean(axis=-2, keepdims=True)
            + y.mean(axis=(-2, -1), keepdims=True))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def stats(values):
    a = np.asarray(values, dtype=float)
    return dict(mean=float(a.mean()), median=float(np.median(a)),
                p95=float(np.quantile(a, .95)), maximum=float(a.max()))


def load():
    rows = read(PAPER / "analysis/task_level_scores.csv")
    tasks = sorted({r["task"] for r in rows})
    langs = sorted({r["language"] for r in rows})
    judges = sorted({r["backbone"] for r in rows})
    assert (len(tasks), len(langs), len(judges)) == (55, 8, 6)
    ti, li, ji = ({v: i for i, v in enumerate(vals)} for vals in (tasks, langs, judges))
    y = np.full((55, 8, 6), np.nan)
    for r in rows:
        idx = ti[r["task"]], li[r["language"]], ji[r["backbone"]]
        assert np.isnan(y[idx])
        y[idx] = float(r["score"])
    assert np.isfinite(y).all() and y.min() >= 0 and y.max() <= 100
    metadata = {}
    for r in read(HERE / "provenance/workspaces.csv"):
        k = int(r["task"])
        entry = (int(r["criterion_ids"]), int(r["gold_ids"]), int(r["ids_equal"]))
        assert k not in metadata or metadata[k] == entry
        metadata[k] = entry
    assert set(metadata) == set(range(1, 56))
    return y, tasks, langs, judges, metadata


def compare_ranks(candidate, reference):
    # Strict pair reversal within each language for evaluator severity.
    pairs = list(combinations(range(reference.shape[-1]), 2))
    n = 0
    for a, b in pairs:
        d0 = reference[:, a] - reference[:, b]
        d1 = candidate[:, a] - candidate[:, b]
        n += int(np.sum((d0 * d1 < 0) & (abs(d0) > EPS) & (abs(d1) > EPS)))
    return n


def masks(y, rng, rate, dependent):
    full_mean = y.mean(axis=0)
    full = center(full_mean)
    out = {"interaction_rms_error": [], "peak_absolute_error": [],
           "max_absolute_fitted_interaction": [], "strict_rank_reversals": [],
           "severity_rank_reversals": []}
    n = int(round(y.size * rate))
    # Higher probability of removal for lower scores in the dependent case.
    # Sampling without replacement fixes the exact number removed.
    weights = np.exp(-y.ravel() / 20.0) if dependent else np.ones(y.size)
    weights /= weights.sum()
    failed = 0
    for _ in range(N_MASK):
        keep = np.ones(y.size, dtype=bool)
        keep[rng.choice(y.size, size=n, replace=False, p=weights)] = False
        observed = np.where(keep.reshape(y.shape), y, np.nan)
        counts = np.isfinite(observed).sum(axis=0)
        if np.any(counts == 0):
            failed += 1
            continue
        observed_mean = np.nansum(observed, axis=0) / counts
        fit = center(observed_mean)
        out["interaction_rms_error"].append(rms(fit - full))
        out["peak_absolute_error"].append(float(abs(fit - full).max()))
        out["max_absolute_fitted_interaction"].append(float(abs(fit).max()))
        out["strict_rank_reversals"].append(compare_ranks(fit, full))
        out["severity_rank_reversals"].append(compare_ranks(observed_mean, full_mean))
    return dict(removed_cells=n, attempted=N_MASK, failed_empty_grid=failed,
                metrics={k: stats(v) for k, v in out.items()},
                replicates_with_rank_reversal=sum(v > 0 for v in out["strict_rank_reversals"]))


def main():
    y, tasks, langs, judges, metadata = load()
    rng = np.random.default_rng(SEED)
    task_beta = center(y)
    beta = center(y.mean(axis=0))
    assert np.allclose(task_beta.mean(axis=0), beta)
    # Resample whole tasks. The 95th percentile of the largest absolute
    # deviation provides an unstudentized simultaneous band over 48 cells.
    draws = rng.integers(0, len(y), size=(N_BOOT, len(y)))
    boot = task_beta[draws].mean(axis=1)
    max_dev = abs(boot - beta).max(axis=(1, 2))
    radius = float(np.quantile(max_dev, .95))
    l, j = langs.index("Spanish"), judges.index("GPT-4o")
    groups = {"at_most_6": [], "at_least_7": []}
    excluded = []
    for i, name in enumerate(tasks):
        number = int(name[:2])
        count, gold, equal = metadata[number]
        if not equal or count != gold:
            excluded.append(number)
        elif count <= 6:
            groups["at_most_6"].append(i)
        else:
            groups["at_least_7"].append(i)
    assert sum(map(len, groups.values())) + len(excluded) == 55
    group_result = {}
    for train, test in (("at_most_6", "at_least_7"), ("at_least_7", "at_most_6")):
        fit = task_beta[groups[train]].mean(axis=0)
        target = task_beta[groups[test]].mean(axis=0)
        group_result[train + "_to_" + test] = dict(
            train_tasks=len(groups[train]), test_tasks=len(groups[test]),
            rms_before=rms(target), rms_after=rms(target - fit),
            task_rms_before=rms(task_beta[groups[test]]),
            task_rms_after=rms(task_beta[groups[test]] - fit),
            fitted_interaction_rms=rms(fit),
            gpt4o_spanish_train=float(fit[l, j]),
            gpt4o_spanish_test=float(target[l, j]))
    result = dict(
        design=dict(seed=SEED, mask_replicates=N_MASK, bootstrap_replicates=N_BOOT,
                    units="Score points on 0 to 100 scale",
                    inputs=["analysis/task_level_scores.csv", "acl/analysis/provenance/workspaces.csv"],
                    missingness="Uniform without replacement at 5% and 10%; score dependent at 10% uses weights exp(-score/20), without replacement. Round number removed to nearest integer.",
                    fitting="Average available task scores per language and judge, then double center. Each task has equal weight where observed.",
                    rank_definition="Strict evaluator pair reversals within each language between masked and complete estimates, measured separately on interaction matrices and raw task means. There are 120 language and evaluator pair comparisons per replicate. Ties excluded at tolerance 1e-9.",
                    bootstrap="Resample tasks with replacement. Use the 95th percentile of the maximum absolute deviation over 48 cells for a common simultaneous radius.",
                    group_definition="Use criterion counts from workspace provenance, excluding tasks whose criterion and gold counts disagree. Fit on one group and evaluate on the other. RMS before is RMS of mean test interaction; after is RMS of mean test interaction minus training interaction. Task RMS pools individual centered task matrices.",
                    limitations="Scores are task averages across frameworks. Missingness is simulated, including a single arbitrary score-dependent mechanism. Complete data are the reference for this sensitivity check, not truth. Task bootstrap assumes exchangeable tasks and does not capture provider variation. The centered task matrices include task-specific interactions and measurement variation. Group sizes and criteria counts are observational. Group differences may reflect task composition. The group test does not establish transfer to unseen languages or judges."),
        full=dict(tasks=55, languages=langs, judges=judges,
                  interaction_rms=rms(beta), max_absolute_interaction=float(abs(beta).max()),
                  centered_task_residual_rms=rms(task_beta - beta),
                  centered_task_rms=rms(task_beta)),
        missingness={name: masks(y, rng, rate, dependent) for name, rate, dependent in
                     (("uniform_5pct", .05, False), ("uniform_10pct", .10, False),
                      ("score_dependent_10pct", .10, True))},
        simultaneous_band=dict(radius_95=radius, gpt4o_spanish_estimate=float(beta[l, j]),
                               lower=float(beta[l, j] - radius), upper=float(beta[l, j] + radius),
                               point_estimates={a: {b: float(beta[i, k]) for k, b in enumerate(judges)}
                                                for i, a in enumerate(langs)}),
        groups=dict(excluded_mismatched_tasks=excluded, results=group_result))
    (HERE / "robustness.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")


if __name__ == "__main__":
    main()
