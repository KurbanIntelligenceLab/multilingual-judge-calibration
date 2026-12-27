"""Matched five task calibration comparison for saved task level scores.

Run with Python, NumPy, and pandas:
    python matched_refresh_calibration.py

All inputs are local saved score tables. The script makes no provider calls.
"""

from __future__ import annotations

from itertools import combinations
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PAPER = REPO
ANALYSIS = PAPER / "analysis"
OUTPUT = HERE / "matched_refresh_calibration.json"
GATE = 25.0
EPS = 1e-9
METHODS = ("raw", "cbc", "one_se", "two_se", "protect_ties")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def double_center(x: np.ndarray) -> np.ndarray:
    return x - x.mean(-1, keepdims=True) - x.mean(-2, keepdims=True) + x.mean(
        (-1, -2), keepdims=True
    )


def fit(train: np.ndarray) -> dict[str, np.ndarray | int]:
    """Fit an equal task weighted language by judge interaction."""
    if train.ndim != 3 or train.shape[0] != 5 or not np.isfinite(train).all():
        raise ValueError("Calibration must contain five complete task matrices")
    task_interactions = double_center(train)
    return {
        "beta": task_interactions.mean(0),
        "se": task_interactions.std(0, ddof=1) / np.sqrt(len(train)),
        "n": len(train),
    }


def decisions(scores: np.ndarray, fitted: dict) -> dict[str, np.ndarray]:
    beta = fitted["beta"]
    se = fitted["se"]
    if scores.shape[-2:] != beta.shape or not np.isfinite(scores).all():
        raise ValueError("Test scores do not match the fit")
    raw = scores > GATE + EPS
    corrected = scores - beta
    cbc = corrected > GATE + EPS
    one = np.where(
        scores > GATE + EPS,
        corrected >= GATE - se - EPS,
        (scores < GATE - EPS) & (corrected > GATE + se + EPS),
    )
    two = np.where(
        scores > GATE + EPS,
        corrected >= GATE - 2 * se - EPS,
        (scores < GATE - EPS) & (corrected > GATE + 2 * se + EPS),
    )
    movable = np.abs(scores - GATE) > EPS
    return {
        "raw": raw,
        "cbc": cbc,
        "one_se": one,
        "two_se": two,
        "protect_ties": np.where(movable, cbc, raw),
    }


def pair_disagreement(decision: np.ndarray) -> np.ndarray:
    """Return task x unordered language pair x judge binary disagreement."""
    left, right = np.triu_indices(decision.shape[-2], 1)
    return decision[..., left, :] != decision[..., right, :]


def summarize(scores: np.ndarray, fitted: dict) -> dict:
    methods = decisions(scores, fitted)
    raw = methods["raw"]
    raw_pairs = pair_disagreement(raw)
    result = {}
    for method in METHODS:
        decision = methods[method]
        pairs = pair_disagreement(decision)
        result[method] = {
            "decisions": int(raw.size),
            "language_pairs": int(raw_pairs.size),
            "raw_passes": int(raw.sum()),
            "passes": int(decision.sum()),
            "switches": int((decision != raw).sum()),
            "resolved_disagreements": int((raw_pairs & ~pairs).sum()),
            "introduced_disagreements": int((~raw_pairs & pairs).sum()),
            "raw_disagreements": int(raw_pairs.sum()),
            "disagreements": int(pairs.sum()),
            "raw_disagreement_rate_pct": float(100 * raw_pairs.mean()),
            "disagreement_rate_pct": float(100 * pairs.mean()),
            "reduction_pp": float(100 * (raw_pairs.mean() - pairs.mean())),
        }
    return result


def aggregate_splits(rows: list[dict]) -> list[dict]:
    output = []
    for source in ("recent_five_pooled", "original_five_metagpt"):
        for method in METHODS:
            selected = [r for r in rows if r["calibration"] == source and r["method"] == method]
            rates = np.array([r["disagreement_rate_pct"] for r in selected])
            reductions = np.array([r["reduction_pp"] for r in selected])
            output.append({
                "calibration": source,
                "method": method,
                "splits": len(selected),
                "mean_raw_disagreement_rate_pct": float(np.mean(
                    [r["raw_disagreement_rate_pct"] for r in selected]
                )),
                "mean_disagreement_rate_pct": float(rates.mean()),
                "mean_reduction_pp": float(reductions.mean()),
                "reduction_split_percentiles_2_5_97_5": [
                    float(x) for x in np.quantile(reductions, [0.025, 0.975])
                ],
                "min_reduction_pp": float(reductions.min()),
                "max_reduction_pp": float(reductions.max()),
                "better_splits": int((reductions > EPS).sum()),
                "unchanged_splits": int((np.abs(reductions) <= EPS).sum()),
                "worse_splits": int((reductions < -EPS).sum()),
                "mean_switches": float(np.mean([r["switches"] for r in selected])),
                "mean_resolved": float(np.mean([r["resolved_disagreements"] for r in selected])),
                "mean_introduced": float(np.mean([r["introduced_disagreements"] for r in selected])),
            })
    return output


def paired_source_contrast(rows: list[dict]) -> list[dict]:
    output = []
    for method in METHODS:
        old = {
            r["split"]: r for r in rows
            if r["calibration"] == "original_five_metagpt" and r["method"] == method
        }
        recent = {
            r["split"]: r for r in rows
            if r["calibration"] == "recent_five_pooled" and r["method"] == method
        }
        keys = sorted(old)
        delta = np.array([
            recent[k]["disagreement_rate_pct"] - old[k]["disagreement_rate_pct"]
            for k in keys
        ])
        output.append({
            "method": method,
            "paired_splits": len(keys),
            "mean_recent_minus_original_disagreement_pp": float(delta.mean()),
            "paired_difference_percentiles_2_5_97_5": [
                float(x) for x in np.quantile(delta, [0.025, 0.975])
            ],
            "min_difference_pp": float(delta.min()),
            "max_difference_pp": float(delta.max()),
            "recent_lower_rate_splits": int((delta < -EPS).sum()),
            "same_rate_splits": int((np.abs(delta) <= EPS).sum()),
            "recent_higher_rate_splits": int((delta > EPS).sum()),
        })
    return output


def source_diagnostics(
    original: np.ndarray,
    repeated: list[np.ndarray],
    pooled: np.ndarray,
    tasks: list[str],
    languages: list[str],
    judges: list[str],
) -> dict:
    """Describe score drift between archived labels and pooled later repeats."""
    delta = pooled - original
    repeat_sd = np.stack(repeated).std(0, ddof=1)

    def metrics(x: np.ndarray) -> dict:
        return {
            "cells": int(x.size),
            "mean_later_minus_original_score_points": float(x.mean()),
            "mean_absolute_score_difference_points": float(np.abs(x).mean()),
            "median_absolute_score_difference_points": float(np.median(np.abs(x))),
            "rmse_score_points": float(np.sqrt(np.square(x).mean())),
        }

    return {
        "comparison": "pooled mean of three later repeats minus original MetaGPT scores on the same ten task IDs",
        "all_cells": {
            **metrics(delta),
            "pearson_correlation": float(np.corrcoef(original.ravel(), pooled.ravel())[0, 1]),
        },
        "by_language": {
            language: metrics(delta[:, i, :]) for i, language in enumerate(languages)
        },
        "by_judge": {judge: metrics(delta[:, :, j]) for j, judge in enumerate(judges)},
        "within_later_repeats": {
            "mean_cellwise_sd_score_points": float(repeat_sd.mean()),
            "median_cellwise_sd_score_points": float(np.median(repeat_sd)),
            "p90_cellwise_sd_score_points": float(np.quantile(repeat_sd, 0.9)),
        },
        "task_ids_are_anonymized": True,
        "task_count": len(tasks),
    }


def single_repeat_fit_sensitivity(
    repeated: list[np.ndarray], pooled: np.ndarray
) -> dict:
    """Check whether recent-training results depend on averaging three repeats."""
    split_rows = []
    pooled_baseline = {}
    for train_positions in combinations(range(10), 5):
        test_positions = tuple(i for i in range(10) if i not in train_positions)
        test = pooled[list(test_positions)]
        split_id = f"split_{len(split_rows) // (3 * len(METHODS)) + 1:03d}"
        pooled_fit = fit(pooled[list(train_positions)])
        pooled_summary = summarize(test, pooled_fit)
        for method, values in pooled_summary.items():
            pooled_baseline[(split_id, method)] = values
        for repeat_id, repeat_cube in enumerate(repeated):
            fitted = fit(repeat_cube[list(train_positions)])
            for method, values in summarize(test, fitted).items():
                split_rows.append({
                    "split": split_id,
                    "repeat": repeat_id,
                    "method": method,
                    **values,
                })
    if len(split_rows) != 252 * 3 * len(METHODS):
        raise AssertionError("Incomplete single-repeat training sensitivity")
    result = []
    for repeat_id in range(3):
        for method in METHODS:
            selected = [
                r for r in split_rows if r["repeat"] == repeat_id and r["method"] == method
            ]
            reductions = np.array([r["reduction_pp"] for r in selected])
            paired_delta = np.array([
                r["disagreement_rate_pct"]
                - pooled_baseline[(r["split"], method)]["disagreement_rate_pct"]
                for r in selected
            ])
            result.append({
                "training_repeat": repeat_id,
                "method": method,
                "splits": len(selected),
                "mean_raw_disagreement_rate_pct": float(np.mean(
                    [r["raw_disagreement_rate_pct"] for r in selected]
                )),
                "mean_disagreement_rate_pct": float(np.mean(
                    [r["disagreement_rate_pct"] for r in selected]
                )),
                "mean_reduction_pp": float(reductions.mean()),
                "reduction_split_percentiles_2_5_97_5": [
                    float(x) for x in np.quantile(reductions, [0.025, 0.975])
                ],
                "better_splits": int((reductions > EPS).sum()),
                "unchanged_splits": int((np.abs(reductions) <= EPS).sum()),
                "worse_splits": int((reductions < -EPS).sum()),
                "mean_switches": float(np.mean([r["switches"] for r in selected])),
                "mean_resolved": float(np.mean([r["resolved_disagreements"] for r in selected])),
                "mean_introduced": float(np.mean([r["introduced_disagreements"] for r in selected])),
                "mean_repeat_minus_pooled_disagreement_pp": float(paired_delta.mean()),
                "repeat_lower_rate_splits": int((paired_delta < -EPS).sum()),
                "same_rate_splits": int((np.abs(paired_delta) <= EPS).sum()),
                "repeat_higher_rate_splits": int((paired_delta > EPS).sum()),
            })
    return {
        "description": "Fit each individual later repeat on the same five task IDs, while holding the pooled three-repeat test matrices fixed.",
        "per_repeat": result,
    }


def main() -> None:
    task_path = ANALYSIS / "task_level_scores.csv"
    run_path = ANALYSIS / "run_level_scores.csv"
    retest_path = ANALYSIS / "archive/results/replication_scores.csv"
    task_scores = pd.read_csv(task_path, dtype={"task": str})
    old = pd.read_csv(run_path, dtype={"task": str})
    fresh = pd.read_csv(retest_path, dtype={"task": str})

    cube_frame = task_scores.pivot(
        index="task", columns=["language", "backbone"], values="score"
    ).sort_index().sort_index(axis=1)
    task_ids = list(cube_frame.index)
    languages = sorted(task_scores.language.unique())
    judges = sorted(task_scores.backbone.unique())
    archive = cube_frame.to_numpy(float).reshape(len(task_ids), len(languages), len(judges))
    if archive.shape != (55, 8, 6):
        raise ValueError("Expected 55 tasks, eight languages and six judges")

    original_meta = old.query("framework == 'MetaGPT'")
    original_grid = original_meta.pivot(
        index="task", columns=["language", "backbone"], values="score"
    ).reindex(index=task_ids, columns=pd.MultiIndex.from_product([languages, judges]))
    if original_grid.isna().any().any():
        raise ValueError("Original MetaGPT panel is incomplete")
    original_cube = original_grid.to_numpy(float).reshape(55, 8, 6)

    fresh = fresh.query("status == 'ok' and framework == 'MetaGPT'").copy()
    if set(fresh.repeat.unique()) != {0, 1, 2}:
        raise ValueError("Expected three completed repeat runs")
    fresh_tasks = sorted(fresh.task.unique())
    if len(fresh_tasks) != 10 or not set(fresh_tasks).issubset(set(task_ids)):
        raise ValueError("Expected ten rerun tasks contained in the original archive")
    repeated_cubes = []
    for repeat in (0, 1, 2):
        block = fresh[fresh.repeat == repeat].pivot(
            index="task", columns=["language", "evaluator"], values="score"
        ).reindex(index=fresh_tasks, columns=pd.MultiIndex.from_product([languages, judges]))
        if block.isna().any().any():
            raise ValueError(f"Repeat {repeat} is incomplete")
        repeated_cubes.append(block.to_numpy(float).reshape(10, 8, 6))
    pooled = np.mean(repeated_cubes, axis=0)
    fresh_task_to_index = {task: i for i, task in enumerate(fresh_tasks)}
    old_task_to_index = {task: i for i, task in enumerate(task_ids)}

    # Every split uses the same five held-out task IDs for all calibration sources.
    split_rows = []
    task_rows = []
    split_index = 0
    for train_positions in combinations(range(10), 5):
        test_positions = tuple(i for i in range(10) if i not in train_positions)
        train_ids = [fresh_tasks[i] for i in train_positions]
        test_ids = [fresh_tasks[i] for i in test_positions]
        recent_train = np.stack([pooled[fresh_task_to_index[t]] for t in train_ids])
        original_train = np.stack([original_cube[old_task_to_index[t]] for t in train_ids])
        test = np.stack([pooled[fresh_task_to_index[t]] for t in test_ids])
        recent_fit = fit(recent_train)
        original_fit = fit(original_train)
        split_label = f"split_{split_index + 1:03d}"
        for source, fitted in (
            ("recent_five_pooled", recent_fit),
            ("original_five_metagpt", original_fit),
        ):
            summary = summarize(test, fitted)
            for method, values in summary.items():
                split_rows.append({
                    "split": split_label,
                    "calibration": source,
                    "method": method,
                    "training_tasks": [f"refresh_task_{i + 1:02d}" for i in train_positions],
                    "test_tasks": [f"refresh_task_{i + 1:02d}" for i in test_positions],
                    **values,
                })
        for test_task in test_ids:
            i = fresh_task_to_index[test_task]
            test_one = pooled[i : i + 1]
            for source, fitted in (
                ("recent_five_pooled", recent_fit),
                ("original_five_metagpt", original_fit),
            ):
                summary = summarize(test_one, fitted)
                for method, values in summary.items():
                    task_rows.append({
                        "split": split_label,
                        "task": f"refresh_task_{i + 1:02d}",
                        "calibration": source,
                        "method": method,
                        **values,
                    })
        split_index += 1
    if split_index != 252:
        raise AssertionError("Expected all 252 exhaustive 5/5 splits")

    grouped_task_rows = []
    for source in ("recent_five_pooled", "original_five_metagpt"):
        for task in sorted({r["task"] for r in task_rows}):
            for method in METHODS:
                selected = [
                    r for r in task_rows
                    if r["task"] == task and r["calibration"] == source and r["method"] == method
                ]
                rates = [r["disagreement_rate_pct"] for r in selected]
                reductions = [r["reduction_pp"] for r in selected]
                grouped_task_rows.append({
                    "task": task,
                    "calibration": source,
                    "method": method,
                    "held_out_split_occurrences": len(selected),
                    "mean_disagreement_rate_pct": float(np.mean(rates)),
                    "mean_reduction_pp": float(np.mean(reductions)),
                    "min_reduction_pp": float(min(reductions)),
                    "max_reduction_pp": float(max(reductions)),
                })

    # An additional older score source averages the three original framework labels.
    # This is a sensitivity check, since it uses a different calibration protocol.
    framework_means = []
    for task in fresh_tasks:
        block = old[old.task.eq(task)]
        grid = block.groupby(["language", "backbone"], as_index=False)["score"].mean().pivot(
            index="language", columns="backbone", values="score"
        )
        grid = grid.reindex(index=languages, columns=judges)
        if grid.isna().any().any():
            raise ValueError(f"Incomplete old framework average for {task}")
        framework_means.append(grid.to_numpy(float))
    framework_original_cube = np.stack(framework_means)
    for row in split_rows:
        if row["calibration"] != "original_five_metagpt":
            continue
        train_indices = [int(x.rsplit("_", 1)[-1]) - 1 for x in row["training_tasks"]]
        test_indices = [int(x.rsplit("_", 1)[-1]) - 1 for x in row["test_tasks"]]
        fitted = fit(framework_original_cube[train_indices])
        values = summarize(pooled[test_indices], fitted)[row["method"]]
        row["framework_averaged_sensitivity"] = values

    original_selected = np.stack([original_cube[old_task_to_index[t]] for t in fresh_tasks])

    split_text = "".join(
        r["split"] + "|" + ",".join(r["training_tasks"]) + "|"
        + ",".join(r["test_tasks"]) + "\n"
        for r in split_rows if r["method"] == "raw" and r["calibration"] == "recent_five_pooled"
    )
    report = {
        "schema_version": 1,
        "question": "Does a five-task CBC fit from pooled recent repeats behave differently from a five-task fit on the same task IDs using the original MetaGPT scores?",
        "score_rule": {
            "score": "100 times unweighted satisfied requirements divided by total requirements",
            "gate": "strictly greater than 25",
            "adjusted_scores_clipped": False,
            "tie_tolerance": EPS,
        },
        "inputs": {
            "archive_task_means": "paper/analysis/task_level_scores.csv",
            "original_framework_scores": "paper/analysis/run_level_scores.csv",
            "later_repeats": "paper/analysis/archive/results/replication_scores.csv",
            "sha256": {
                "task_level_scores.csv": sha256(task_path),
                "run_level_scores.csv": sha256(run_path),
                "replication_scores.csv": sha256(retest_path),
            },
        },
        "panel": {
            "tasks": 10,
            "calibration_tasks": 5,
            "test_tasks": 5,
            "languages": languages,
            "judges": judges,
            "repeats_pooled": 3,
            "exhaustive_splits": 252,
            "anonymous_task_labels": "Sorted task IDs mapped to refresh_task_01 through refresh_task_10",
        },
        "methods": {
            "raw": "No correction.",
            "cbc": "Subtract the unshrunk equal-task double-centered interaction.",
            "one_se": "Subtract CBC only when the corrected score crosses the gate by at least one training-task standard error.",
            "two_se": "Subtract CBC only when the corrected score crosses the gate by at least two training-task standard errors.",
            "protect_ties": "Use CBC except on raw scores within 1e-9 of 25, which retain the strict raw failure.",
        },
        "split_assignment_sha256": hashlib.sha256(split_text.encode("utf-8")).hexdigest(),
        "summary_by_calibration": aggregate_splits(split_rows),
        "paired_calibration_contrast": paired_source_contrast(split_rows),
        "single_repeat_fit_sensitivity": single_repeat_fit_sensitivity(repeated_cubes, pooled),
        "score_source_diagnostics": source_diagnostics(
            original_selected, repeated_cubes, pooled, fresh_tasks, languages, judges
        ),
        "by_task_across_test_occurrences": grouped_task_rows,
        "splits": split_rows,
        "methodological_limits": [
            "The 252 splits overlap and are descriptive partitions of ten selected tasks, not 252 independent experiments.",
            "The later test matrices pool three calls on each task, so this endpoint does not measure variation among individual calls.",
            "The calibration source comparison changes the age and collection protocol of scores. The later fit averages three fresh repeats, while the older fit uses one original MetaGPT-labeled panel score per task.",
            "Task IDs match, but matching IDs alone do not establish byte-identical historical and later workspaces or identical provider snapshots.",
            "Language disagreement is aligned with the interaction correction and is not a measure of human correctness.",
            "The two-SE rule uses only five calibration tasks, so its standard-error estimate is unstable and should be treated as a sensitivity check.",
        ],
    }
    OUTPUT.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                      encoding="utf-8", newline="\n")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
