#!/usr/bin/env python3
"""Compare raw, CBC, empirical-Bayes, and crossed random-effects offsets.

Uses only the saved task-level DevAI score matrix. Recreates the paper's
seed-7, 1,000-replicate task-bootstrap/OOB protocol, including the eight
random-control row permutations per fold so subsequent bootstrap samples
match the original RNG stream. No model-provider calls are made.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

OUT = Path(__file__).resolve().parent
ANALYSIS = OUT.parents[2] / "analysis"
INPUT = ANALYSIS / "task_level_scores.csv"
CANONICAL_REPLICATES = ANALYSIS / "calibration_bootstrap_replicates.csv"
N_REPS = 1000
SEED = 7
GATE = 25.0


def task_key(name: str) -> tuple[int, str]:
    prefix = name.split("_", 1)[0]
    try:
        return int(prefix), name
    except ValueError:
        return 9999, name


def double_center(a: np.ndarray) -> np.ndarray:
    """Project the last two dimensions onto language-by-judge contrasts."""
    return (
        a
        - a.mean(axis=-1, keepdims=True)
        - a.mean(axis=-2, keepdims=True)
        + a.mean(axis=(-2, -1), keepdims=True)
    )


def mean_pairwise_tau(matrix: np.ndarray) -> float:
    values = []
    for left, right in combinations(range(matrix.shape[0]), 2):
        tau = kendalltau(matrix[left].round(9), matrix[right].round(9)).statistic
        if np.isfinite(tau):
            values.append(float(tau))
    return float(np.mean(values)) if values else 0.0


def gate_spread(cube: np.ndarray, offset: np.ndarray) -> float:
    """Mean evaluator-specific max-minus-min language pass rate (pp)."""
    corrected = cube - offset[None, :, :]
    rates = (corrected > GATE + 1e-9).mean(axis=0).T  # evaluator x language
    return float(np.mean(rates.max(axis=1) - rates.min(axis=1)) * 100.0)


def evaluate(eval_cube: np.ndarray, beta: np.ndarray, shrink: float) -> tuple[float, float]:
    eval_matrix = eval_cube.mean(axis=0)
    adjusted_matrix = eval_matrix - shrink * beta
    return mean_pairwise_tau(adjusted_matrix), gate_spread(eval_cube, shrink * beta)


def bootstrap_weights(tasks: list[str], rng: np.random.Generator) -> dict[str, int]:
    sampled = rng.choice(tasks, size=len(tasks), replace=True)
    weights = dict.fromkeys(tasks, 0)
    for task in sampled:
        weights[str(task)] += 1
    return weights


def summarize(frame: pd.DataFrame) -> dict:
    result: dict[str, dict] = {}
    for method, group in frame.groupby("method", sort=False):
        result[method] = {}
        for metric in ("mean_pairwise_tau", "gate25_spread_pp"):
            values = group[metric].to_numpy(dtype=float)
            result[method][metric] = {
                "mean": float(values.mean()),
                "ci95_percentile": [float(x) for x in np.quantile(values, [0.025, 0.975])],
            }
        if method != "Raw":
            result[method]["mean_lambda"] = float(group["lambda"].mean())
            result[method]["lambda_ci95_percentile"] = [
                float(x) for x in np.quantile(group["lambda"].to_numpy(), [0.025, 0.975])
            ]
    paired: dict[str, dict] = {}
    for method in ("CBC", "Matched EB", "Crossed RE (precision-weighted)"):
        method_rows = frame[frame.method.eq(method)].set_index("replicate")
        raw_rows = frame[frame.method.eq("Raw")].set_index("replicate")
        paired[method] = {}
        for metric in ("mean_pairwise_tau", "gate25_spread_pp"):
            difference = method_rows[metric] - raw_rows[metric]
            paired[method][f"{metric}_minus_raw"] = {
                "mean": float(difference.mean()),
                "ci95_percentile": [float(x) for x in np.quantile(difference, [0.025, 0.975])],
            }
    paired_cbc: dict[str, dict] = {}
    cbc_rows = frame[frame.method.eq("CBC")].set_index("replicate")
    for method in ("Matched EB", "Crossed RE (precision-weighted)"):
        method_rows = frame[frame.method.eq(method)].set_index("replicate")
        paired_cbc[method] = {}
        for metric in ("mean_pairwise_tau", "gate25_spread_pp"):
            difference = method_rows[metric] - cbc_rows[metric]
            paired_cbc[method][f"{metric}_minus_cbc"] = {
                "mean": float(difference.mean()),
                "ci95_percentile": [float(x) for x in np.quantile(difference, [0.025, 0.975])],
            }
    return {
        "methods": result,
        "paired_differences_vs_raw": paired,
        "paired_differences_vs_cbc": paired_cbc,
    }


def main() -> None:
    df = pd.read_csv(INPUT)
    required = {"task", "language", "backbone", "score"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing input columns: {sorted(required - set(df.columns))}")
    task_order = sorted(df.task.astype(str).unique(), key=task_key)
    languages = sorted(df.language.astype(str).unique())
    judges = sorted(df.backbone.astype(str).unique())
    expected = (55, 8, 6)
    if (len(task_order), len(languages), len(judges)) != expected:
        raise ValueError(f"Expected tasks/languages/judges={expected}, got {(len(task_order), len(languages), len(judges))}")
    pivot = df.pivot(index="task", columns=["language", "backbone"], values="score")
    cube = pivot.reindex(index=task_order, columns=pd.MultiIndex.from_product([languages, judges])).to_numpy(dtype=float)
    cube = cube.reshape(len(task_order), len(languages), len(judges))
    if not np.isfinite(cube).all():
        raise ValueError("Expected a complete finite task-language-judge panel")

    rank = (len(languages) - 1) * (len(judges) - 1)
    rng = np.random.default_rng(SEED)
    rows: list[dict] = []
    fold_checks: list[dict] = []
    oob_rows: list[dict] = []
    for rep in range(N_REPS):
        weights_dict = bootstrap_weights(task_order, rng)
        weights = np.array([weights_dict[t] for t in task_order], dtype=float)
        oob = np.flatnonzero(weights == 0)
        if not len(oob):
            raise RuntimeError(f"Unexpected all-in-bag replicate {rep}")
        # The canonical analysis includes Random control after sampling each
        # fold; preserve its RNG use (one permutation of six judges per language).
        for _ in languages:
            rng.permutation(len(judges))

        total = float(weights.sum())
        if total != len(task_order):
            raise AssertionError("Bootstrap sample size changed")
        train_mean = np.einsum("t,tij->ij", weights, cube) / total
        beta = double_center(train_mean)
        q = double_center(cube)
        residual = q - beta[None, :, :]
        sse_w = float(np.einsum("t,tij,tij->", weights, residual, residual))
        n_unique = int(np.count_nonzero(weights))
        sum_w2 = float(np.dot(weights, weights))
        norm2_per_dim = float(np.sum(beta * beta) / rank)

        # Existing effective-N empirical-Bayes moments. The weighted sample
        # variance estimates across-task interaction noise; the uncertainty of
        # the weighted mean uses n_eff = W^2 / sum(w^2).
        df_weighted = total - sum_w2 / total
        if df_weighted <= 0:
            raise RuntimeError("Insufficient weighted task degrees of freedom")
        variance_eb = sse_w / (rank * df_weighted)
        noise_eb = variance_eb * sum_w2 / (total * total)
        lambda_eb = 0.0 if norm2_per_dim <= 0 else max(0.0, 1.0 - noise_eb / norm2_per_dim)

        # Projected crossed random-effects model: q_t = theta + epsilon_t,
        # theta ~ N(0, tau^2 I_rank), epsilon_t ~ N(0, sigma^2 / w_t I_rank).
        # Restricted residual variance uses m distinct task clusters; the
        # posterior mean of theta is lambda_RE * beta.
        if n_unique < 2:
            raise RuntimeError("Need two or more unique in-bag tasks")
        sigma2_re = sse_w / (rank * (n_unique - 1))
        noise_re = sigma2_re / total
        lambda_re = 0.0 if norm2_per_dim <= 0 else max(0.0, 1.0 - noise_re / norm2_per_dim)

        eval_cube = cube[oob]
        oob_rows.extend({"replicate": rep, "task": task_order[int(idx)]} for idx in oob)
        estimates = [
            ("Raw", np.zeros_like(beta), np.nan),
            ("CBC", beta, 1.0),
            ("Matched EB", lambda_eb * beta, lambda_eb),
            ("Crossed RE (precision-weighted)", lambda_re * beta, lambda_re),
        ]
        local: dict[str, float] = {}
        for method, offset, shrink in estimates:
            tau = mean_pairwise_tau(eval_cube.mean(axis=0) - offset)
            spread = gate_spread(eval_cube, offset)
            rows.append({
                "replicate": rep,
                "n_eval_tasks": len(oob),
                "n_train_unique_tasks": n_unique,
                "method": method,
                "lambda": float(shrink) if np.isfinite(shrink) else np.nan,
                "mean_pairwise_tau": tau,
                "gate25_spread_pp": spread,
            })
            local[method] = tau
        fold_checks.append({
            "replicate": rep,
            "n_eval_tasks": len(oob),
            "weighted_sse": sse_w,
            "rank": rank,
            "n_train_unique_tasks": n_unique,
            "lambda_eb": lambda_eb,
            "lambda_crossed_re": lambda_re,
            "tau_raw": local["Raw"],
            "tau_cbc": local["CBC"],
        })

    out = pd.DataFrame(rows)
    # Summaries are written below; fold metrics can be derived by rerunning.


    canonical = pd.read_csv(CANONICAL_REPLICATES)
    canonical = canonical[canonical.method.isin(["Raw (no calibration)", "CBC"])].copy()
    own = out[out.method.isin(["Raw", "CBC"])].copy()
    canonical_method = {"Raw (no calibration)": "Raw", "CBC": "CBC"}
    comparisons = {}
    for original_method, own_method in canonical_method.items():
        expected = canonical[canonical.method.eq(original_method)].sort_values("replicate")
        actual = own[own.method.eq(own_method)].sort_values("replicate")
        tau_diff = actual.mean_pairwise_tau.to_numpy() - expected.mean_pairwise_tau.to_numpy()
        eval_counts_match = bool(np.array_equal(actual.n_eval_tasks.to_numpy(), expected.n_eval_tasks.to_numpy()))
        comparisons[own_method] = {
            "n_replicates": int(len(actual)),
            "n_eval_task_counts_matching": int(np.count_nonzero(actual.n_eval_tasks.to_numpy() == expected.n_eval_tasks.to_numpy())),
            "all_eval_task_counts_match": eval_counts_match,
            "n_tau_differences_over_1e-12": int(np.count_nonzero(np.abs(tau_diff) > 1e-12)),
            "max_abs_tau_difference": float(np.max(np.abs(tau_diff))),
            "mean_abs_tau_difference": float(np.mean(np.abs(tau_diff))),
        }
    summary = {
        "protocol": {
            "source": "paper/analysis/task_level_scores.csv",
            "input_rows": int(len(df)),
            "tasks": len(task_order),
            "languages": languages,
            "judges": judges,
            "bootstrap_replicates": N_REPS,
            "seed": SEED,
            "resampling": "55 task IDs sampled with replacement; all 8 languages x 6 judges retained; evaluate omitted tasks",
            "rng_reproduction": "After each task draw, consume one rng.permutation(6) per language, matching the canonical Random control's RNG use before the next draw",
            "gate": ">25 satisfaction percentage; evaluator-wise max-minus-min pass-rate across languages; averaged across evaluators",
            "kendall": "Mean pairwise Kendall tau-b across the 28 language pairs for evaluator severity rankings",
            "projected_interaction_rank": rank,
            "providers_called": False,
        },
        **summarize(out),
        "validation_against_released_replicates": {
            "reference": "paper/analysis/calibration_bootstrap_replicates.csv",
            "comparison": comparisons,
            "note": "Rank means are rounded to nine decimals for numerical ties. Differences from the historic unrounded calculations are counted above.",
        },
        "variance_component_estimators": {
            "matched_eb": {
                "formula": "s2=SSE_w/[r*(W-sum(w^2)/W)]; noise=s2*sum(w^2)/W^2; lambda=max(0,1-noise/(||beta||^2/r))",
                "interpretation": "effective-N weighted empirical-Bayes scalar shrinkage of the same double-centered CBC interaction",
            },
            "crossed_re": {
                "model": "after projection onto the 35-dim language-by-judge contrast subspace, q_t=theta+epsilon_t; theta~N(0,tau^2 I); epsilon_t~N(0,sigma^2/w_t I)",
                "formula": "REML residual scale sigma2=SSE_w/[r*(m-1)]; noise=sigma2/W; tau2=max(0,||beta||^2/r-noise); BLUP lambda=tau2/(tau2+noise)",
                "interpretation": "precision-weighted crossed random interaction BLUP with REML residual scale and a nonnegative moment estimate for interaction variance; task random intercept and fixed language/judge main effects vanish under double-centering",
                "limits": "Working inverse-frequency residual variance assumes bootstrap frequency weights act as precisions; it is a sensitivity baseline, not a uniquely identified generative model. No task-specific language-by-judge random slope is estimated.",
            },
        },
    }
    (OUT / "baseline_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["methods"], indent=2))


if __name__ == "__main__":
    main()
