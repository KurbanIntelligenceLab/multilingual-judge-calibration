#!/usr/bin/env python3
"""Paired task-bootstrap check of CBC offsets on saved reruns.

No model/API calls. Fits fixed offsets on the original score tables, then
applies them to the three-repeat, ten-task MetaGPT rerun panel.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parent
ANALYSIS = OUT.parents[2] / "analysis"
RUNS_PATH = ANALYSIS / "archive/results/replication_scores.csv"
PANEL_PATH = ANALYSIS / "task_level_scores.csv"
META_PATH = ANALYSIS / "run_level_scores.csv"
BOOTSTRAP_REPS = 10_000
BOOTSTRAP_SEED = 20261121


def fit_offsets(df: pd.DataFrame) -> pd.DataFrame:
    means = df.groupby(["language", "evaluator"], as_index=False).score.mean()
    cell = means.pivot(index="language", columns="evaluator", values="score")
    return cell.sub(cell.mean(axis=0), axis=1).sub(cell.mean(axis=1), axis=0) + cell.values.mean()


def kendall_tau_mean(matrix: np.ndarray) -> float:
    """Mean tau-b of evaluator severity ranks over all language pairs."""
    evaluator_pairs = np.triu_indices(matrix.shape[1], k=1)
    paired_differences = matrix[:, evaluator_pairs[0]] - matrix[:, evaluator_pairs[1]]
    signs = np.where(np.abs(paired_differences) <= 1e-9, 0., np.sign(paired_differences))
    tau_values: list[float] = []
    for left_language in range(matrix.shape[0]):
        for right_language in range(left_language + 1, matrix.shape[0]):
            left = signs[left_language]
            right = signs[right_language]
            denominator = np.sqrt(np.count_nonzero(left) * np.count_nonzero(right))
            tau_values.append(float(np.dot(left, right) / denominator) if denominator else 0.0)
    return float(np.mean(tau_values))


def gate_spread(scores: np.ndarray) -> float:
    """Mean across evaluator columns of max-min language pass rate, pp."""
    rates = (scores > 25 + 1e-9).mean(axis=2)  # evaluator x language
    return float(np.mean(rates.max(axis=1) - rates.min(axis=1)) * 100)


def metrics(task_values: np.ndarray, offsets: np.ndarray) -> dict[str, float]:
    """task_values has shape task x language x evaluator."""
    means = task_values.mean(axis=0)
    corrected = means - offsets
    return {
        "tau": kendall_tau_mean(means),
        "gate25_spread_pp": gate_spread(task_values.transpose(2, 1, 0)),
        "tau_corrected": kendall_tau_mean(corrected),
        "gate25_spread_corrected_pp": gate_spread(
            (task_values - offsets[None, :, :]).transpose(2, 1, 0)
        ),
    }


def quantile_interval(values: list[float]) -> list[float]:
    return [float(x) for x in np.quantile(np.asarray(values, dtype=float), [0.025, 0.975])]


def main() -> None:
    reruns = pd.read_csv(RUNS_PATH)
    reruns = reruns.loc[reruns.status.eq("ok")].copy()
    if reruns.framework.nunique() != 1 or reruns.framework.iloc[0] != "MetaGPT":
        raise ValueError("Expected reruns of the single MetaGPT framework")
    if set(reruns.repeat.unique()) != {0, 1, 2}:
        raise ValueError("Expected exactly three saved repeats")
    tasks = sorted(reruns.task.unique())
    languages = sorted(reruns.language.unique())
    evaluators = sorted(reruns.evaluator.unique())
    if (len(tasks), len(languages), len(evaluators)) != (10, 8, 6):
        raise ValueError("Unexpected rerun panel dimensions")

    full_panel = pd.read_csv(PANEL_PATH).rename(columns={"backbone": "evaluator"})
    full_offsets = fit_offsets(full_panel)
    original_meta = pd.read_csv(META_PATH)
    original_meta = original_meta.loc[original_meta.framework.eq("MetaGPT")].rename(
        columns={"backbone": "evaluator"}
    )
    repeated_task_set = set(tasks)
    train_meta = original_meta.loc[~original_meta.task.isin(repeated_task_set)].copy()
    if repeated_task_set.intersection(train_meta.task.unique()):
        raise ValueError("The disjoint offset-fit set overlaps rerun tasks")
    if train_meta.task.nunique() != 45:
        raise ValueError(f"Expected 45 disjoint original MetaGPT tasks, found {train_meta.task.nunique()}")
    disjoint_offsets = fit_offsets(train_meta)

    original_full_tasks = set(full_panel.task.unique())
    overlap = repeated_task_set.intersection(original_full_tasks)
    if len(overlap) != 10:
        raise ValueError(f"Expected ten rerun tasks to overlap original full panel, found {len(overlap)}")

    matrices: dict[int, np.ndarray] = {}
    for repeat_id in (0, 1, 2):
        block = reruns.loc[reruns.repeat.eq(repeat_id)]
        pivot = block.pivot(index="task", columns=["language", "evaluator"], values="score")
        pivot = pivot.reindex(index=tasks, columns=pd.MultiIndex.from_product([languages, evaluators]))
        if pivot.isna().any().any():
            raise ValueError(f"Incomplete rerun block {repeat_id}")
        matrices[repeat_id] = pivot.to_numpy().reshape(len(tasks), len(languages), len(evaluators))

    offset_arrays = {
        "full_panel_frozen": full_offsets.reindex(index=languages, columns=evaluators).to_numpy(),
        "disjoint_45_meta_frozen": disjoint_offsets.reindex(index=languages, columns=evaluators).to_numpy(),
    }
    if any(not np.isfinite(a).all() for a in offset_arrays.values()):
        raise ValueError("Missing offsets for rerun language/evaluator cells")

    # Compare offsets on the same ten task IDs and the same original arm.
    original_subset = original_meta.loc[original_meta.task.isin(repeated_task_set)]
    if original_subset.task.nunique() != 10:
        raise ValueError("Original MetaGPT records missing rerun task IDs")
    original_subset_beta = fit_offsets(original_subset).reindex(index=languages, columns=evaluators).to_numpy()

    repeat_rows: list[dict] = []
    for repeat_id, values in matrices.items():
        result = metrics(values, offset_arrays["full_panel_frozen"])
        result2 = metrics(values, offset_arrays["disjoint_45_meta_frozen"])
        repeat_rows.append({
            "repeat": repeat_id,
            "n_tasks": len(tasks),
            "raw_tau": result["tau"],
            "full_panel_frozen_tau": result["tau_corrected"],
            "disjoint45_frozen_tau": result2["tau_corrected"],
            "raw_gate25_spread_pp": result["gate25_spread_pp"],
            "full_panel_frozen_gate25_spread_pp": result["gate25_spread_corrected_pp"],
            "disjoint45_frozen_gate25_spread_pp": result2["gate25_spread_corrected_pp"],
        })

    pooled = np.mean(np.stack([matrices[r] for r in (0, 1, 2)], axis=0), axis=0)
    pooled_results = metrics(pooled, offset_arrays["full_panel_frozen"])
    pooled_disjoint = metrics(pooled, offset_arrays["disjoint_45_meta_frozen"])
    repeat_df = pd.DataFrame(repeat_rows)
    repeat_df.to_csv(OUT / "repeat_metrics.csv", index=False)

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap_rows: list[dict] = []
    # Same sampled task indices are used for all methods and repeats, preserving
    # paired comparisons across the three judging runs for each artifact.
    for draw in range(BOOTSTRAP_REPS):
        indices = rng.integers(0, len(tasks), size=len(tasks))
        for repeat_id in (0, 1, 2):
            block = matrices[repeat_id][indices]
            raw = metrics(block, offset_arrays["full_panel_frozen"])
            disjoint = metrics(block, offset_arrays["disjoint_45_meta_frozen"])
            bootstrap_rows.append({
                "draw": draw,
                "slice": f"repeat_{repeat_id + 1}",
                "raw_tau": raw["tau"],
                "full_panel_frozen_tau": raw["tau_corrected"],
                "disjoint45_frozen_tau": disjoint["tau_corrected"],
                "raw_gate25_spread_pp": raw["gate25_spread_pp"],
                "full_panel_frozen_gate25_spread_pp": raw["gate25_spread_corrected_pp"],
                "disjoint45_frozen_gate25_spread_pp": disjoint["gate25_spread_corrected_pp"],
            })
        block = pooled[indices]
        raw = metrics(block, offset_arrays["full_panel_frozen"])
        disjoint = metrics(block, offset_arrays["disjoint_45_meta_frozen"])
        bootstrap_rows.append({
            "draw": draw,
            "slice": "pooled_mean_of_three_repeats",
            "raw_tau": raw["tau"],
            "full_panel_frozen_tau": raw["tau_corrected"],
            "disjoint45_frozen_tau": disjoint["tau_corrected"],
            "raw_gate25_spread_pp": raw["gate25_spread_pp"],
            "full_panel_frozen_gate25_spread_pp": raw["gate25_spread_corrected_pp"],
            "disjoint45_frozen_gate25_spread_pp": disjoint["gate25_spread_corrected_pp"],
        })
    boot = pd.DataFrame(bootstrap_rows)
    # Paired draws are regenerated in memory to keep the archive small.

    intervals: dict[str, dict[str, list[float]]] = {}
    for slice_name, frame in boot.groupby("slice", sort=False):
        intervals[slice_name] = {}
        for method_col in ("raw_tau", "full_panel_frozen_tau", "disjoint45_frozen_tau",
                           "raw_gate25_spread_pp", "full_panel_frozen_gate25_spread_pp",
                           "disjoint45_frozen_gate25_spread_pp"):
            intervals[slice_name][method_col] = quantile_interval(frame[method_col].tolist())
        intervals[slice_name]["full_panel_minus_raw_tau"] = quantile_interval(
            (frame.full_panel_frozen_tau - frame.raw_tau).tolist()
        )
        intervals[slice_name]["disjoint45_minus_raw_tau"] = quantile_interval(
            (frame.disjoint45_frozen_tau - frame.raw_tau).tolist()
        )
        intervals[slice_name]["full_panel_minus_raw_gate_spread_pp"] = quantile_interval(
            (frame.full_panel_frozen_gate25_spread_pp - frame.raw_gate25_spread_pp).tolist()
        )
        intervals[slice_name]["disjoint45_minus_raw_gate_spread_pp"] = quantile_interval(
            (frame.disjoint45_frozen_gate25_spread_pp - frame.raw_gate25_spread_pp).tolist()
        )

    def offset_agreement(values: np.ndarray) -> dict:
        means = values.mean(axis=0)
        beta = means - means.mean(axis=0, keepdims=True) - means.mean(axis=1, keepdims=True) + means.mean()
        return {
            "spearman_rho": float(spearmanr(original_subset_beta.ravel(), beta.ravel()).statistic),
            "same_sign_cells": int(np.sum(np.sign(original_subset_beta) == np.sign(beta))),
            "total_cells": int(beta.size),
            "gpt4o_spanish_offset": float(beta[languages.index("Spanish"), evaluators.index("GPT-4o")]),
        }

    summary = {
        "title": "Task-cluster bootstrap for frozen CBC offsets on saved MetaGPT reruns",
        "source_files": {
            "reruns": "paper/analysis/archive/results/replication_scores.csv",
            "original_full_panel": "paper/analysis/task_level_scores.csv",
            "original_metagpt_runs": "paper/analysis/run_level_scores.csv",
        },
        "panel": {
            "tasks": tasks,
            "n_tasks": len(tasks),
            "languages": languages,
            "evaluators": evaluators,
            "n_repeats": 3,
            "scores_per_repeat": int(len(tasks) * len(languages) * len(evaluators)),
            "scores_total": int(len(reruns)),
        },
        "offset_fits": {
            "full_panel_frozen": {
                "source": "task_level_scores.csv, framework-averaged original panel",
                "n_source_tasks": len(original_full_tasks),
                "overlap_tasks": sorted(overlap),
                "n_overlapping_tasks": len(overlap),
                "overlap_fraction": len(overlap) / len(original_full_tasks),
                "overlap_note": "All ten rerun task identities occur in the 55-task full-panel offset fit, so this transfer score is not an independent holdout.",
                "beta_by_language_evaluator": full_offsets.reindex(index=languages, columns=evaluators).to_dict(),
            },
            "disjoint_45_meta_frozen": {
                "source": "run_level_scores.csv filtered to framework=MetaGPT, excluding all ten rerun tasks",
                "n_source_tasks": train_meta.task.nunique(),
                "overlap_tasks": [],
                "n_overlapping_tasks": 0,
                "beta_by_language_evaluator": disjoint_offsets.reindex(index=languages, columns=evaluators).to_dict(),
            },
        },
        "pooled_three_repeat_point_estimates": {
            "raw_tau": pooled_results["tau"],
            "full_panel_frozen_tau": pooled_results["tau_corrected"],
            "disjoint45_frozen_tau": pooled_disjoint["tau_corrected"],
            "raw_gate25_spread_pp": pooled_results["gate25_spread_pp"],
            "full_panel_frozen_gate25_spread_pp": pooled_results["gate25_spread_corrected_pp"],
            "disjoint45_frozen_gate25_spread_pp": pooled_disjoint["gate25_spread_corrected_pp"],
        },
        "interaction_reproducibility": {
            "source": "Original MetaGPT scores on the same ten task IDs",
            "original_gpt4o_spanish_offset": float(original_subset_beta[languages.index("Spanish"), evaluators.index("GPT-4o")]),
            "pooled_reruns": offset_agreement(pooled),
            "per_repeat": [offset_agreement(matrices[r]) for r in (0, 1, 2)],
        },
        "repeat_point_estimates": repeat_rows,
        "paired_task_bootstrap": {
            "replicates": BOOTSTRAP_REPS,
            "seed": BOOTSTRAP_SEED,
            "method": "Resample the ten shared task IDs with replacement. In each bootstrap draw, use the identical task sample for raw, full-panel-fixed, and disjoint-45-fixed scores and for each repeat. For pooled scores average each sampled task over its three repeats. Refitting is disabled and offset-estimation uncertainty is not included.",
            "ci_type": "percentile 95% intervals, conditional on the frozen offsets",
            "by_slice": intervals,
        },
        "limitations": [
            "The full-panel frozen offsets were estimated using all 55 original task IDs, including all ten rerun tasks. Their apparent improvement is exposed to training-evaluation overlap.",
            "Task-bootstrap intervals quantify task-sample uncertainty conditional on estimated offsets. They do not include offset-fit uncertainty or new-call provider variance.",
            "The disjoint fit is independent by task ID but still compares original MetaGPT calls with later reruns on the same task set.",
        ],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "pooled": summary["pooled_three_repeat_point_estimates"],
        "repeats": repeat_rows,
        "overlap": {
            "full_panel": summary["offset_fits"]["full_panel_frozen"]["n_overlapping_tasks"],
            "disjoint45": summary["offset_fits"]["disjoint_45_meta_frozen"]["n_overlapping_tasks"],
        },
        "intervals": intervals["pooled_mean_of_three_repeats"],
    }, indent=2))


if __name__ == "__main__":
    main()

