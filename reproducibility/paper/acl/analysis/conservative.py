"""Reproduce conservative gate checks from saved ACL score tables.

Run from any directory with Python, NumPy and pandas installed:
    python paper/acl/analysis/conservative.py

The JSON uses anonymous task labels and contains no human or AI reference
labels. No model/provider calls are made.
"""

from __future__ import annotations

from itertools import combinations
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
ANALYSIS = PAPER / "analysis"
OUT = HERE / "conservative.json"
EPS = 1e-9
GATE = 25.0
SEED = 20261224
N_BOOT = 10_000
METHODS = ("raw", "cbc", "protect_ties", "deletion", "one_se", "two_se")


def dc(y: np.ndarray) -> np.ndarray:
    return (
        y - y.mean(-1, keepdims=True) - y.mean(-2, keepdims=True) + y.mean((-1, -2), keepdims=True)
    )


def passes(x: np.ndarray) -> np.ndarray:
    return x > GATE + EPS


class Fit:
    def __init__(self, training: np.ndarray):
        if training.ndim != 3 or len(training) < 3 or not np.isfinite(training).all():
            raise ValueError("Expected complete task x language x judge training data")
        self.n = len(training)
        per_task = dc(training)
        self.beta = per_task.mean(0)
        leave_one_out = (self.n * self.beta[None] - per_task) / (self.n - 1)
        self.minimum = leave_one_out.min(0)
        self.maximum = leave_one_out.max(0)
        self.se = per_task.std(0, ddof=1) / np.sqrt(self.n)
        # The proof uses the standard error of the full calibration fit.
        assert np.all(np.abs(leave_one_out - self.beta) <= self.se + EPS)

    @classmethod
    def train(cls, training: np.ndarray) -> "Fit":
        return cls(training)

    def policies(self, scores: np.ndarray) -> dict[str, np.ndarray]:
        if scores.shape[-2:] != self.beta.shape or not np.isfinite(scores).all():
            raise ValueError("Test panel does not match fitted language/judge cells")
        raw = passes(scores)
        corrected_score = scores - self.beta
        cbc = passes(corrected_score)
        movable = np.abs(scores - GATE) > EPS
        all_deletes_cross = np.where(
            raw,
            (scores - self.minimum < GATE - EPS) & (corrected_score < GATE - EPS),
            (scores - self.maximum > GATE + EPS) & (corrected_score > GATE + EPS),
        )
        two_se = np.where(
            scores > GATE + EPS,
            corrected_score >= GATE - 2 * self.se - EPS,
            (scores < GATE - EPS) & (corrected_score > GATE + 2 * self.se + EPS),
        )
        one_se = np.where(
            scores > GATE + EPS,
            corrected_score >= GATE - self.se - EPS,
            (scores < GATE - EPS) & (corrected_score > GATE + self.se + EPS),
        )
        # A change accepted with the larger margin must also survive every
        # omission with the original decision threshold, including the tie rule.
        assert not np.any((raw != two_se) & (~movable | ~all_deletes_cross))
        return {
            "raw": raw,
            "cbc": cbc,
            "protect_ties": np.where(movable, cbc, raw),
            "deletion": np.where(movable & all_deletes_cross, cbc, raw),
            "one_se": one_se,
            "two_se": two_se,
        }


def load_cube(path: Path, framework: str | None = None, repeats: bool = False):
    frame = pd.read_csv(path, dtype={"task": str})
    if framework is not None:
        frame = frame[frame["framework"] == framework].copy()
    tasks = sorted(frame["task"].unique())
    languages = sorted(frame["language"].unique())
    judge_col = next((key for key in ("judge", "evaluator", "backbone") if key in frame), None)
    if judge_col is None:
        raise ValueError(f"No judge column in {path}")
    judges = sorted(frame[judge_col].unique())
    if repeats:
        result = []
        for r in sorted(frame["repeat"].unique()):
            block = frame[frame["repeat"] == r]
            grid = block.pivot(index="task", columns=["language", judge_col], values="score")
            grid = grid.reindex(
                index=tasks, columns=pd.MultiIndex.from_product([languages, judges])
            )
            if grid.isna().any().any():
                raise ValueError(f"Incomplete repeated panel in {path}")
            result.append(grid.to_numpy(float).reshape(len(tasks), len(languages), len(judges)))
        return np.stack(result), tasks, languages, judges
    grid = frame.pivot(index="task", columns=["language", judge_col], values="score")
    grid = grid.reindex(index=tasks, columns=pd.MultiIndex.from_product([languages, judges]))
    if grid.isna().any().any():
        raise ValueError(f"Incomplete panel in {path}")
    return (
        grid.to_numpy(float).reshape(len(tasks), len(languages), len(judges)),
        tasks,
        languages,
        judges,
    )


def disagreement(x: np.ndarray) -> np.ndarray:
    """One Boolean per task/checkpoint and unordered language pair and judge."""
    pair_i, pair_j = np.triu_indices(x.shape[-2], 1)
    d = x[..., :, pair_i, :] != x[..., :, pair_j, :]
    return d


def predict(scores: np.ndarray, fit: Fit | list[Fit]) -> dict:
    if isinstance(fit, list):
        rows = [f.policies(s) for f, s in zip(fit, scores, strict=True)]
        return {m: np.stack([r[m] for r in rows]) for m in METHODS}
    return fit.policies(scores)


def counts(scores: np.ndarray, fit: Fit | list[Fit], labels: list[str], judges: list[str]) -> dict:
    methods = predict(scores, fit)
    raw = methods["raw"]
    raw_pairs = disagreement(raw)
    n_tasks = len(scores)
    per_task = []
    per_judge = []
    result_methods = {}
    for method, decisions in methods.items():
        pairs = disagreement(decisions)
        changed = decisions != raw
        resolved = raw_pairs & ~pairs
        introduced = ~raw_pairs & pairs
        tie_mask = np.abs(scores - GATE) <= EPS
        if method in ("deletion", "two_se"):
            ordinary = methods["cbc"] != raw
            flags = ordinary & ~changed
        else:
            flags = np.zeros_like(raw, dtype=bool)
        result_methods[method] = {
            "decisions": int(raw.size),
            "pairs": int(raw_pairs.size),
            "raw_passes": int(raw.sum()),
            "passes": int(decisions.sum()),
            "raw_ties": int(tie_mask.sum()),
            "switches": int(changed.sum()),
            "tie_switches": int((changed & tie_mask).sum()),
            "affected_tasks": int(changed.reshape(n_tasks, -1).any(1).sum()),
            "review_flags": int(flags.sum()),
            "raw_disagreements": int(raw_pairs.sum()),
            "disagreements": int(pairs.sum()),
            "resolved": int(resolved.sum()),
            "introduced": int(introduced.sum()),
            "reduction_pp": float(100 * (raw_pairs.mean() - pairs.mean())),
        }
        for i, label in enumerate(labels):
            per_task.append(
                {
                    "task": label,
                    "method": method,
                    "decisions": int(raw[i].size),
                    "pairs": int(raw_pairs[i].size),
                    "raw_disagreements": int(raw_pairs[i].sum()),
                    "disagreements": int(pairs[i].sum()),
                    "resolved": int(resolved[i].sum()),
                    "introduced": int(introduced[i].sum()),
                    "switches": int(changed[i].sum()),
                    "review_flags": int(flags[i].sum()),
                }
            )
        # Last axis is judge, preceding axes are task and language-pair.
        for j, judge in enumerate(judges):
            rj = raw_pairs[..., j]
            pj = pairs[..., j]
            sj = changed[..., j]
            fj = flags[..., j]
            per_judge.append(
                {
                    "judge": judge,
                    "method": method,
                    "decisions": int(raw[..., j].size),
                    "pairs": int(rj.size),
                    "raw_disagreements": int(rj.sum()),
                    "disagreements": int(pj.sum()),
                    "resolved": int((rj & ~pj).sum()),
                    "introduced": int((~rj & pj).sum()),
                    "switches": int(sj.sum()),
                    "review_flags": int(fj.sum()),
                }
            )
    return {"methods": result_methods, "by_task": per_task, "by_judge": per_judge}


def task_bootstrap(scores: np.ndarray, fit: Fit | list[Fit]) -> dict:
    """Paired percentile ranges over task/checkpoint clusters, conditional on fits."""
    rng = np.random.default_rng(SEED)
    # The caller supplies equal-sized task clusters. Task resampling preserves
    # each full language x judge block and never treats cells as independent.
    meth = predict(scores, fit)
    raw = meth["raw"]
    raw_by_task = disagreement(raw).mean(axis=(1, 2))
    cbc_by_task = disagreement(meth["cbc"]).mean(axis=(1, 2))
    out = {}
    draws = rng.integers(0, len(scores), size=(N_BOOT, len(scores)))
    for method in METHODS:
        after = disagreement(meth[method]).mean(axis=(1, 2))
        delta = raw_by_task - after
        delta_vs_cbc = cbc_by_task - after
        sample = delta[draws].mean(1) * 100
        lo, hi = np.quantile(sample, [0.025, 0.975])
        sample_vs_cbc = delta_vs_cbc[draws].mean(1) * 100
        lo_vs_cbc, hi_vs_cbc = np.quantile(sample_vs_cbc, [0.025, 0.975])
        out[method] = {
            "mean_reduction_pp": float(delta.mean() * 100),
            "paired_task_bootstrap_95": [float(lo), float(hi)],
            "mean_reduction_vs_cbc_pp": float(delta_vs_cbc.mean() * 100),
            "paired_task_bootstrap_95_vs_cbc": [float(lo_vs_cbc), float(hi_vs_cbc)],
            "tasks_improved": int((delta > EPS).sum()),
            "tasks_unchanged": int((np.abs(delta) <= EPS).sum()),
            "tasks_worse": int((delta < -EPS).sum()),
        }
    return out


def panel_result(
    name: str, scores: np.ndarray, fit: Fit | list[Fit], labels: list[str], judges: list[str]
) -> dict:
    return {
        "panel": name,
        "training_tasks_per_fit": (sorted({f.n for f in fit}) if isinstance(fit, list) else fit.n),
        **counts(scores, fit, labels, judges),
        "paired_task_bootstrap": task_bootstrap(scores, fit),
    }


def main() -> None:
    original, tasks, languages, judges = load_cube(ANALYSIS / "task_level_scores.csv")
    if original.shape != (55, 8, 6):
        raise ValueError("Expected the 55 x 8 x 6 archive panel")
    archive_fits = [Fit(np.delete(original, i, axis=0)) for i in range(len(tasks))]
    archive = panel_result(
        "archive_leave_one_task_out",
        original,
        archive_fits,
        [f"archive_task_{i + 1:02d}" for i in range(len(tasks))],
        judges,
    )
    archive_subsets = []
    subset_specs = [
        (
            "english_spanish_four_judges",
            ("English", "Spanish"),
            ("GPT-4o", "GPT-5.4", "Sonnet", "Gemini"),
        ),
        ("english_spanish_three_judges", ("English", "Spanish"), ("GPT-5.4", "Sonnet", "Gemini")),
        ("no_gpt4o", tuple(languages), tuple(j for j in judges if j != "GPT-4o")),
        ("no_qwen", tuple(languages), tuple(j for j in judges if j != "Qwen")),
        ("no_both", tuple(languages), tuple(j for j in judges if j not in ("GPT-4o", "Qwen"))),
    ]
    for name, selected_languages, selected_judges in subset_specs:
        li = [languages.index(value) for value in selected_languages]
        ji = [judges.index(value) for value in selected_judges]
        subset = original[:, li][:, :, ji]
        fits = [Fit(np.delete(subset, i, axis=0)) for i in range(len(tasks))]
        archive_subsets.append(
            panel_result(
                name,
                subset,
                fits,
                [f"archive_task_{i + 1:02d}" for i in range(len(tasks))],
                list(selected_judges),
            )
        )

    repeated, repeated_tasks, rlangs, rjudges = load_cube(
        ANALYSIS / "archive/results/replication_scores.csv",
        framework="MetaGPT",
        repeats=True,
    )
    if repeated.shape != (3, 10, 8, 6) or (rlangs, rjudges) != (languages, judges):
        raise ValueError("Expected the three-repeat 10 x 8 x 6 MetaGPT rerun panel")
    target = set(repeated_tasks)
    task_grid, grid_tasks, _, _ = load_cube(
        ANALYSIS / "run_level_scores.csv",
        framework="MetaGPT",
    )
    if set(grid_tasks) != set(tasks):
        raise ValueError("Original MetaGPT task set differs from archive task set")
    original_meta_frame = pd.read_csv(
        ANALYSIS / "run_level_scores.csv", dtype={"task": str}
    ).query("framework == 'MetaGPT'")
    train_tasks = sorted(set(original_meta_frame["task"]) - target)
    if len(train_tasks) != 45 or target & set(train_tasks):
        raise ValueError("The frozen training set is not the disjoint 45-task panel")
    train_grid = (
        original_meta_frame[original_meta_frame.task.isin(train_tasks)]
        .pivot(index="task", columns=["language", "backbone"], values="score")
        .reindex(index=train_tasks, columns=pd.MultiIndex.from_product([languages, judges]))
    )
    if train_grid.isna().any().any():
        raise ValueError("Incomplete frozen training panel")
    frozen = Fit(train_grid.to_numpy(float).reshape(45, 8, 6))
    pooled = repeated.mean(0)
    test_fit = {
        "original_ten": np.stack([task_grid[grid_tasks.index(t)] for t in repeated_tasks]),
        "repeat_1": repeated[0],
        "repeat_2": repeated[1],
        "repeat_3": repeated[2],
        "pooled_repeats": pooled,
    }
    frozen_results = [
        panel_result(
            label, value, frozen, [f"refresh_task_{i + 1:02d}" for i in range(10)], judges
        )
        for label, value in test_fit.items()
    ]
    repeated_frame = pd.read_csv(
        ANALYSIS / "archive/results/replication_scores.csv", dtype={"task": str}
    )
    missing_case = (
        repeated_frame.task.str.startswith("51_")
        & repeated_frame.language.eq("Hindi")
        & repeated_frame.evaluator.eq("Qwen")
        & repeated_frame.repeat.eq(0)
    )
    if (
        int(missing_case.sum()) != 1
        or float(repeated_frame.loc[missing_case, "score"].iloc[0]) != 0.0
    ):
        raise ValueError("Expected the documented single zero-score sensitivity cell")
    repeated_frame.loc[missing_case, "score"] = 100.0 / 3.0
    changed_block = (
        repeated_frame[repeated_frame.repeat.eq(0)]
        .pivot(index="task", columns=["language", "evaluator"], values="score")
        .reindex(index=repeated_tasks, columns=pd.MultiIndex.from_product([languages, judges]))
    )
    changed_repeats = repeated.copy()
    changed_repeats[0] = changed_block.to_numpy(float).reshape(10, 8, 6)
    missing_verdict_sensitivity = panel_result(
        "pooled_with_one_missing_hindi_qwen_verdict_set_satisfied",
        changed_repeats.mean(0),
        frozen,
        [f"refresh_task_{i + 1:02d}" for i in range(10)],
        judges,
    )

    refresh = []
    split_assignments = []
    for train_idx in combinations(range(10), 5):
        train_idx = tuple(train_idx)
        test_idx = tuple(i for i in range(10) if i not in train_idx)
        if len(train_idx) != 5 or len(test_idx) != 5 or set(train_idx) & set(test_idx):
            raise AssertionError("Invalid 5/5 refresh split")
        split_assignments.append((train_idx, test_idx))
        fresh_fit = Fit(pooled[list(train_idx)])
        for regime, fit in (("frozen_45", frozen), ("refit_5", fresh_fit)):
            x = pooled[list(test_idx)]
            labels = [f"refresh_task_{i + 1:02d}" for i in test_idx]
            summary = counts(x, fit, labels, judges)["methods"]
            for method in METHODS:
                m = summary[method]
                refresh.append(
                    {
                        "regime": regime,
                        "method": method,
                        "training_tasks": [f"refresh_task_{i + 1:02d}" for i in train_idx]
                        if regime == "refit_5"
                        else "frozen original 45",
                        "testing_tasks": labels,
                        **m,
                    }
                )
    if (
        len(split_assignments) != 252
        or len(set(split_assignments)) != 252
        or len(
            {
                (
                    r["regime"],
                    tuple(r["training_tasks"])
                    if isinstance(r["training_tasks"], list)
                    else r["training_tasks"],
                    tuple(r["testing_tasks"]),
                    r["method"],
                )
                for r in refresh
            }
        )
        != 252 * 2 * len(METHODS)
    ):
        raise AssertionError("Expected exactly 252 distinct 5/5 splits per regime")
    split_text = "".join(
        ",".join(map(str, train)) + "|" + ",".join(map(str, test)) + "\n"
        for train, test in split_assignments
    )

    refresh_summary = []
    for regime in ("frozen_45", "refit_5"):
        for method in METHODS:
            rows = [r for r in refresh if r["regime"] == regime and r["method"] == method]
            reductions = np.array([r["reduction_pp"] for r in rows], float)
            lo, hi = np.quantile(reductions, [0.025, 0.975])
            refresh_summary.append(
                {
                    "regime": regime,
                    "method": method,
                    "splits": len(rows),
                    "mean_reduction_pp": float(reductions.mean()),
                    "mean_disagreement_percent": float(
                        100 * np.mean([r["disagreements"] / r["pairs"] for r in rows])
                    ),
                    "decisions_per_split": rows[0]["decisions"],
                    "pairs_per_split": rows[0]["pairs"],
                    "split_percentile_95": [float(lo), float(hi)],
                    "better_splits": int((reductions > EPS).sum()),
                    "unchanged_splits": int((np.abs(reductions) <= EPS).sum()),
                    "worse_splits": int((reductions < -EPS).sum()),
                    "mean_switches": float(np.mean([r["switches"] for r in rows])),
                    "mean_resolved": float(np.mean([r["resolved"] for r in rows])),
                    "mean_introduced": float(np.mean([r["introduced"] for r in rows])),
                }
            )

    report = {
        "schema_version": 1,
        "provenance": "Offline recomputation from public repository score tables. No labels, responses or API calls used.",
        "score_rule": {
            "score": "100 times the unweighted fraction of satisfied requirements",
            "threshold": 25,
            "pass": "score > 25",
            "correction": "subtract the equal-task, equally weighted double-centered language by judge training interaction; do not clip",
            "ties": "scores within 1e-9 of 25 count as failures; protected methods retain the raw decision on an exact threshold tie",
        },
        "method_definitions": {
            "raw": "Apply the strict threshold to the unadjusted score.",
            "cbc": "Apply the strict threshold after subtracting the full fitted interaction.",
            "protect_ties": "Apply CBC unless the raw score is tied at the threshold, in which case retain the raw failure.",
            "deletion": "Apply CBC only when the crossing remains on the same side after omitting each single training task in turn. Raw ties remain failures.",
            "one_se": "Allow a change only if the corrected score crosses by more than one standard error of the offset. Raw ties remain failures.",
            "two_se": "Conservative CBC permits a change only if the corrected score crosses by more than two standard errors of the offset. Raw ties remain failures.",
        },
        "data": {
            "archive": "analysis/task_level_scores.csv",
            "refresh": "analysis/archive/results/replication_scores.csv",
            "archive_shape": [55, 8, 6],
            "refresh_shape_repeat_by_task_language_judge": [3, 10, 8, 6],
            "archive_task_labels": "sorted anonymous indices, archive_task_01 through archive_task_55",
            "refresh_task_labels": "sorted anonymous indices, refresh_task_01 through refresh_task_10",
            "languages": languages,
            "judges": judges,
            "refresh_fit": "Original MetaGPT scores for the 45 task IDs absent from the rerun set",
        },
        "uncertainty": {
            "archive_and_frozen_panels": "Paired task-cluster percentile bootstrap with 10,000 draws, seed 20261224, conditional on fitted offsets. These overlapping and selected task samples do not support population-level claims.",
            "refresh_splits": "Descriptive percentile range over all overlapping 5/5 splits, not a confidence interval.",
        },
        "archive_leave_one_out": archive,
        "archive_leave_one_task_out_subsets": archive_subsets,
        "frozen_45_vs_ten": frozen_results,
        "pooled_missing_verdict_sensitivity": {
            "description": "One zero-score Hindi/Qwen criterion is hypothetically set satisfied, changing that score to 100/3 before averaging repeats. This is a sensitivity scenario, not an observed correction.",
            "result": missing_verdict_sensitivity,
        },
        "refresh_5_of_10_splits": {
            "split_count": 252,
            "split_assignments_sha256": hashlib.sha256(split_text.encode("ascii")).hexdigest(),
            "units": "Pooled repeat score per task, language and judge. Each split fits on five tasks and evaluates the other five. Frozen 45 is a sensitivity fit.",
            "summary": refresh_summary,
        },
    }
    OUT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
